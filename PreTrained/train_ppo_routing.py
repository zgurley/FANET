"""
train_routing_ppo.py
────────────────────
Trains a PPO routing network on top of the frozen PPO movement policy.

- Movement: loaded from fanet_ppo_dynamic2_final.zip, weights frozen
- Routing:  PPO trained from scratch, decides which neighbor to forward
            packets to (or hold) at each hop

Routing observation per forwarding decision:
  [own_x, own_y,                          # current node position
   src_x, src_y,                          # source position
   dst_x, dst_y,                          # destination position
   n0_x, n0_y, n0_dist_to_dst,           # neighbor 0
   n1_x, n1_y, n1_dist_to_dst,           # neighbor 1
   ...                                    # up to MAX_NEIGHBORS
   pkt_hops, pkt_age]                     # packet state

Routing action space: 0..MAX_NEIGHBORS-1 = forward to neighbor N
                      MAX_NEIGHBORS      = hold packet

Rewards:
  +10.0  packet delivered to DST
  +10.0  ACK delivered back to SRC
  -0.1   per hop (encourages shortest path)
  -0.3   for holding (discourages unnecessary delay)
  -5.0   packet dropped / loop detected
  -2.0   routing to already-visited node

PPO collects all routing decisions across the episode as one trajectory
then updates once per episode — same approach as the movement PPO.
"""

import os
import json
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical
from stable_baselines3 import PPO

from fanet_env import FANETEnv


# ── CONSTANTS ─────────────────────────────────────────────────────────────────
MAX_NEIGHBORS  = 6
ROUTE_OBS_DIM  = 2 + 2 + 2 + (MAX_NEIGHBORS * 3) + 2   # = 24
ROUTE_ACTIONS  = MAX_NEIGHBORS + 1                        # neighbors + hold

REWARD_DELIVERED = 10.0
REWARD_ACK       = 10.0
REWARD_HOP       = -0.1
REWARD_HOLD      = -0.3    # higher than DQN version to discourage holding
REWARD_DROP      = -5.0
REWARD_LOOP      = -2.0


# ── PACKET ────────────────────────────────────────────────────────────────────
class Packet:
    _seq = 0

    def __init__(self, src, dst, step):
        self.src     = src
        self.dst     = dst
        self.seq     = Packet._seq
        Packet._seq += 1
        self.created = step
        self.hops    = 0
        self.is_ack  = False
        self.visited = [src]


# ── CONNECTIVITY ──────────────────────────────────────────────────────────────
def node_pos(node, dp, src_pos, dst_pos):
    if node == 'src': return src_pos.astype(float)
    if node == 'dst': return dst_pos.astype(float)
    return dp[node].astype(float)


def get_neighbors(node, dp, src_pos, dst_pos, comm_range):
    pos = node_pos(node, dp, src_pos, dst_pos)
    neighbors = []
    for j in range(len(dp)):
        if j == node: continue
        if np.linalg.norm(pos - dp[j].astype(float)) <= comm_range:
            neighbors.append(j)
    if node != 'src' and np.linalg.norm(pos - src_pos.astype(float)) <= comm_range:
        neighbors.append('src')
    if node != 'dst' and np.linalg.norm(pos - dst_pos.astype(float)) <= comm_range:
        neighbors.append('dst')
    return neighbors


def chain_exists(dp, src_pos, dst_pos, comm_range):
    visited = set()
    queue   = ['src']
    while queue:
        n = queue.pop(0)
        if n == 'dst': return True
        for nb in get_neighbors(n, dp, src_pos, dst_pos, comm_range):
            if nb not in visited:
                visited.add(nb)
                queue.append(nb)
    return False


# ── ROUTING OBSERVATION ───────────────────────────────────────────────────────
def build_routing_obs(node, neighbors, pkt, dp, src_pos, dst_pos, grid_size):
    g   = float(grid_size)
    pos = node_pos(node, dp, src_pos, dst_pos)

    obs = [
        pos[0] / g, pos[1] / g,
        src_pos[0] / g, src_pos[1] / g,
        dst_pos[0] / g, dst_pos[1] / g,
    ]

    for k in range(MAX_NEIGHBORS):
        if k < len(neighbors):
            nb    = neighbors[k]
            nb_p  = node_pos(nb, dp, src_pos, dst_pos)
            d_dst = np.linalg.norm(nb_p - dst_pos.astype(float)) / (g * 1.414)
            obs  += [nb_p[0] / g, nb_p[1] / g, d_dst]
        else:
            obs += [0.0, 0.0, 1.0]

    obs += [
        min(pkt.hops, 20) / 20.0,
        0.0,
    ]

    return np.array(obs, dtype=np.float32)


# ── PPO ROUTING NETWORK ───────────────────────────────────────────────────────
class RoutingPPONet(nn.Module):
    def __init__(self, obs_dim=ROUTE_OBS_DIM, action_dim=ROUTE_ACTIONS):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(obs_dim, 128), nn.ReLU(),
            nn.Linear(128, 128),     nn.ReLU(),
        )
        self.policy_head = nn.Linear(128, action_dim)
        self.value_head  = nn.Linear(128, 1)

    def forward(self, x):
        x      = self.shared(x)
        logits = self.policy_head(x)
        value  = self.value_head(x).squeeze(-1)
        return logits, value


# ── PPO ROUTING CONTROLLER ────────────────────────────────────────────────────
class RoutingPPOController:
    def __init__(self, net, optimizer, device,
                 gamma=0.99, lam=0.95,
                 clip_eps=0.2, ppo_epochs=4,
                 value_coef=0.5, entropy_coef=0.01):

        self.net          = net
        self.optimizer    = optimizer
        self.device       = device
        self.gamma        = gamma
        self.lam          = lam
        self.clip_eps     = clip_eps
        self.ppo_epochs   = ppo_epochs
        self.value_coef   = value_coef
        self.entropy_coef = entropy_coef

        self.episode_reward = 0.0

        # trajectory buffer — collects all routing decisions this episode
        # keyed by pkt.seq so interleaved packets stay separate
        self.pending    = {}   # pkt.seq → (obs, action, logprob, value)
        self.trajectory = []   # completed (obs, action, reward, logprob, value, done)

    def pick_action(self, node, neighbors, pkt, dp, src_pos, dst_pos, grid_size):
        """
        Sample action from policy. Masks invalid neighbor slots.
        Returns (action_idx, neighbor_or_none)
        """
        obs = build_routing_obs(node, neighbors, pkt, dp, src_pos, dst_pos, grid_size)
        obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits, value = self.net(obs_t)

        # mask out padding neighbor slots — only valid neighbors + hold
        valid_actions = list(range(len(neighbors))) + [MAX_NEIGHBORS]
        mask = torch.full(logits.shape, float('-inf'), device=self.device)
        for a in valid_actions:
            mask[0, a] = 0.0
        masked_logits = logits + mask

        dist   = Categorical(logits=masked_logits)
        action = dist.sample()
        logprob = dist.log_prob(action).item()

        self.pending[pkt.seq] = (obs, action.item(), logprob, value.item())

        if action.item() == MAX_NEIGHBORS:
            return action.item(), None
        elif action.item() < len(neighbors):
            return action.item(), neighbors[action.item()]
        else:
            return MAX_NEIGHBORS, None

    def give_reward(self, pkt_seq, reward, done):
        if pkt_seq not in self.pending:
            return
        obs, action, logprob, value = self.pending.pop(pkt_seq)
        self.trajectory.append((obs, action, reward, logprob, value, done))
        self.episode_reward += reward

    def update(self):
        """Run PPO update on all routing decisions collected this episode."""
        if len(self.trajectory) < 2:
            self.trajectory = []
            return

        # GAE
        adv    = []
        ret    = []
        gae    = 0.0
        nextv  = 0.0

        for t in reversed(range(len(self.trajectory))):
            obs, action, reward, logprob, value, done = self.trajectory[t]
            mask  = 1.0 - float(done)
            delta = reward + self.gamma * nextv * mask - value
            gae   = delta + self.gamma * self.lam * mask * gae
            adv.insert(0, gae)
            ret.insert(0, gae + value)
            nextv = value

        # tensors
        obs_t     = torch.FloatTensor(
            np.array([t[0] for t in self.trajectory])).to(self.device)
        acts_t    = torch.LongTensor(
            [t[1] for t in self.trajectory]).to(self.device)
        oldlp_t   = torch.FloatTensor(
            [t[3] for t in self.trajectory]).to(self.device)
        adv_t     = torch.FloatTensor(adv).to(self.device)
        ret_t     = torch.FloatTensor(ret).to(self.device)

        # normalise advantages
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        for _ in range(self.ppo_epochs):
            logits, values = self.net(obs_t)

            # reapply masks — each obs has a fixed valid action set
            # simpler: just compute log probs over full distribution
            dist   = Categorical(logits=logits)
            newlp  = dist.log_prob(acts_t)
            ratio  = torch.exp(newlp - oldlp_t)

            s1 = ratio * adv_t
            s2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * adv_t

            policy_loss = -torch.min(s1, s2).mean()
            value_loss  = F.mse_loss(values, ret_t)
            entropy     = dist.entropy().mean()

            loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
            self.optimizer.step()

        self.trajectory = []


# ── PACKET SIMULATION ─────────────────────────────────────────────────────────
class PacketSim:
    def __init__(self, comm_range, routing_ctrl, grid_size,
                 timeout=20, max_retries=2, max_hold=15):
        self.comm_range   = comm_range
        self.rc           = routing_ctrl
        self.grid_size    = grid_size
        self.timeout      = timeout
        self.max_retries  = max_retries
        self.max_hold     = max_hold

        self.send_queues  = {}
        self.recv_queues  = {}
        self.held_packets = {}
        self.in_flight    = []
        self.unacked      = {}

        self.total_sent      = 0
        self.total_delivered = 0
        self.total_dropped   = 0
        self.rtts            = []

    def _ensure(self, node):
        if node not in self.send_queues:  self.send_queues[node]  = []
        if node not in self.recv_queues:  self.recv_queues[node]  = []
        if node not in self.held_packets: self.held_packets[node] = []

    def send_packet(self, src, dst, dp, src_pos, dst_pos, step):
        pkt = Packet(src, dst, step)
        self.unacked[pkt.seq] = (pkt, step, 0)
        self.total_sent += 1
        self._ensure(src)

        neighbors = get_neighbors(src, dp, src_pos, dst_pos, self.comm_range)
        neighbors = [n for n in neighbors if n != src]

        if not neighbors:
            self.total_dropped += 1
            del self.unacked[pkt.seq]
            return

        action, next_hop = self.rc.pick_action(
            src, neighbors, pkt, dp, src_pos, dst_pos, self.grid_size)

        if next_hop is not None:
            self.send_queues[src].append((pkt, next_hop))
        else:
            self.held_packets[src].append((pkt, step))

    def transmit(self, dp, src_pos, dst_pos, step):
        for node, queue in list(self.send_queues.items()):
            if queue:
                pkt, receiver = queue.pop(0)
                s    = node_pos(node,     dp, src_pos, dst_pos)
                r    = node_pos(receiver, dp, src_pos, dst_pos)
                dist = np.linalg.norm(s - r)
                if dist <= self.comm_range:
                    self.in_flight.append((pkt, receiver, step + 1, node, 1))
                else:
                    self.rc.give_reward(pkt.seq, REWARD_DROP, done=True)
                    self.total_dropped += 1

    def process_in_flight(self, step):
        delivered = []
        for entry in self.in_flight:
            pkt, receiver, deliver_at, sender, delay = entry
            if deliver_at <= step:
                self._ensure(receiver)
                self.recv_queues[receiver].append(pkt)
                delivered.append(entry)
        for d in delivered:
            self.in_flight.remove(d)

    def process_received(self, dp, src_pos, dst_pos, step):
        for node in list(self.recv_queues.keys()):
            new_sends = []
            for pkt in self.recv_queues[node]:

                if pkt.dst == node:
                    if not pkt.is_ack:
                        self.rc.give_reward(pkt.seq, REWARD_DELIVERED, done=True)

                        ack        = Packet(node, pkt.src, step)
                        ack.is_ack = True
                        ack.visited = [node]
                        neighbors  = get_neighbors(node, dp, src_pos, dst_pos, self.comm_range)
                        neighbors  = [n for n in neighbors if n not in ack.visited]

                        if neighbors:
                            action, next_hop = self.rc.pick_action(
                                node, neighbors, ack, dp, src_pos, dst_pos, self.grid_size)
                            if next_hop is not None:
                                self._ensure(node)
                                new_sends.append((ack, next_hop))
                            else:
                                self._ensure(node)
                                self.held_packets[node].append((ack, step))
                    else:
                        for seq, (orig_pkt, sent_step, _) in list(self.unacked.items()):
                            if orig_pkt.src == pkt.dst and orig_pkt.dst == pkt.src:
                                self.rtts.append(step - sent_step)
                                self.total_delivered += 1
                                self.rc.give_reward(pkt.seq, REWARD_ACK, done=True)
                                del self.unacked[seq]
                                break
                else:
                    if node in pkt.visited:
                        self.rc.give_reward(pkt.seq, REWARD_LOOP, done=True)
                        self.total_dropped += 1
                        continue

                    pkt.visited.append(node)
                    pkt.hops += 1

                    self.rc.give_reward(pkt.seq, REWARD_HOP, done=False)

                    neighbors = get_neighbors(node, dp, src_pos, dst_pos, self.comm_range)
                    neighbors = [n for n in neighbors if n not in pkt.visited]

                    if not neighbors:
                        self.rc.give_reward(pkt.seq, REWARD_DROP, done=True)
                        self.total_dropped += 1
                        continue

                    action, next_hop = self.rc.pick_action(
                        node, neighbors, pkt, dp, src_pos, dst_pos, self.grid_size)

                    if next_hop is not None:
                        self._ensure(node)
                        new_sends.append((pkt, next_hop))
                    else:
                        self.rc.give_reward(pkt.seq, REWARD_HOLD, done=False)
                        self._ensure(node)
                        self.held_packets[node].append((pkt, step))

            self.recv_queues[node] = []
            self._ensure(node)
            self.send_queues[node].extend(new_sends)

    def retry_held(self, dp, src_pos, dst_pos, step):
        for node in list(self.held_packets.keys()):
            still_held = []
            for pkt, held_since in self.held_packets[node]:
                if step - held_since > self.max_hold:
                    self.rc.give_reward(pkt.seq, REWARD_DROP, done=True)
                    self.total_dropped += 1
                    continue

                neighbors = get_neighbors(node, dp, src_pos, dst_pos, self.comm_range)
                neighbors = [n for n in neighbors if n not in pkt.visited]

                if neighbors:
                    action, next_hop = self.rc.pick_action(
                        node, neighbors, pkt, dp, src_pos, dst_pos, self.grid_size)
                    if next_hop is not None:
                        self._ensure(node)
                        self.send_queues[node].append((pkt, next_hop))
                    else:
                        still_held.append((pkt, held_since))
                else:
                    still_held.append((pkt, held_since))

            self.held_packets[node] = still_held

    def check_timeouts(self, dp, src_pos, dst_pos, step):
        for seq in list(self.unacked.keys()):
            pkt, sent_step, retries = self.unacked[seq]
            if step - sent_step > self.timeout:
                if retries >= self.max_retries:
                    self.total_dropped += 1
                    del self.unacked[seq]
                    continue
                pkt.visited = [pkt.src]
                neighbors   = get_neighbors(pkt.src, dp, src_pos, dst_pos, self.comm_range)
                if neighbors:
                    action, next_hop = self.rc.pick_action(
                        pkt.src, neighbors, pkt, dp, src_pos, dst_pos, self.grid_size)
                    if next_hop is not None:
                        self._ensure(pkt.src)
                        self.send_queues[pkt.src].append((pkt, next_hop))
                self.unacked[seq] = (pkt, step, retries + 1)

    @property
    def active(self):
        return (self.in_flight
                or any(q for q in self.send_queues.values())
                or any(q for q in self.held_packets.values()))


# ── SAVE / LOAD ───────────────────────────────────────────────────────────────
def save_checkpoint(net, optimizer, episode, reward_history, ep_reward_history, path):
    torch.save({
        "episode":              episode,
        "net_state_dict":       net.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "reward_history":       reward_history,
        "ep_reward_history":    ep_reward_history,
    }, os.path.join("SavePoints", path))
    print(f"Checkpoint saved → SavePoints/{path}")


def load_checkpoint(net, optimizer, path, device):
    ckpt = torch.load(
        os.path.join("SavePoints", path),
        map_location=device, weights_only=False)
    net.load_state_dict(ckpt["net_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    print(f"Checkpoint loaded ← SavePoints/{path}")
    return (ckpt["episode"],
            ckpt["reward_history"],
            ckpt.get("ep_reward_history", []))


# ── SETUP ─────────────────────────────────────────────────────────────────────
MOVE_MODEL_PATH = "fanet_ppo_dynamic2_final"
ROUTE_SAVE_PATH = "fanet_routing_ppo_v1.pth"
EPISODES        = 6000
MAX_STEPS       = 200
SEND_EVERY      = 10

os.makedirs("SavePoints", exist_ok=True)
os.makedirs("Logs",       exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# load frozen movement model
move_model = PPO.load(MOVE_MODEL_PATH)
move_model.policy.set_training_mode(False)
print(f"Movement model loaded from {MOVE_MODEL_PATH}")

# routing PPO
net       = RoutingPPONet().to(device)
optimizer = optim.Adam(net.parameters(), lr=3e-4)

start_episode     = 0
reward_history    = []
ep_reward_history = []

full_path = os.path.join("SavePoints", ROUTE_SAVE_PATH)
if os.path.exists(full_path):
    start_episode, reward_history, ep_reward_history = load_checkpoint(
        net, optimizer, ROUTE_SAVE_PATH, device)
else:
    print("Starting new routing PPO training")

routing_ctrl = RoutingPPOController(net, optimizer, device)

env = FANETEnv(comm_range=6)


# ── TRAINING LOOP ─────────────────────────────────────────────────────────────
if __name__ == "__main__":

    log_path = "Logs/routing_ppo_training.csv"
    csv_file = open(log_path, "a")
    if os.path.getsize(log_path) == 0:
        csv_file.write("episode,ep_reward,avg_reward_100,psr,avg_psr_100,delivered,dropped,avg_rtt,chain_pct\n")
    print(f"Logging → {log_path}")

    for ep in range(start_episode, EPISODES):

        obs, _ = env.reset()
        sim    = PacketSim(
            comm_range   = env.comm_range,
            routing_ctrl = routing_ctrl,
            grid_size    = env.grid_size,
        )

        chain_count = 0
        routing_ctrl.episode_reward = 0.0

        for step in range(MAX_STEPS):

            action, _ = move_model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, _ = env.step(action)

            dp      = env.drones
            src_pos = env.source
            dst_pos = env.dest

            chain = chain_exists(dp, src_pos, dst_pos, env.comm_range)
            if chain:
                chain_count += 1

            if step % SEND_EVERY == 0 and chain:
                sim.send_packet('src', 'dst', dp, src_pos, dst_pos, step)

            sim.transmit(dp, src_pos, dst_pos, step)
            sim.process_in_flight(step)
            sim.process_received(dp, src_pos, dst_pos, step)
            sim.retry_held(dp, src_pos, dst_pos, step)
            sim.check_timeouts(dp, src_pos, dst_pos, step)

            if not sim.active and chain:
                sim.send_packet('src', 'dst', dp, src_pos, dst_pos, step)

            if terminated or truncated:
                break

        # PPO update on all routing decisions from this episode
        routing_ctrl.update()

        # episode metrics
        total_pkts = sim.total_delivered + sim.total_dropped
        psr        = sim.total_delivered / total_pkts if total_pkts else 0.0
        avg_rtt    = float(np.mean(sim.rtts)) if sim.rtts else 0.0
        chain_pct  = chain_count / max(step + 1, 1)
        ep_reward  = routing_ctrl.episode_reward

        reward_history.append(psr)
        ep_reward_history.append(ep_reward)
        avg_psr_100    = float(np.mean(reward_history[-100:]))
        avg_reward_100 = float(np.mean(ep_reward_history[-100:]))

        csv_file.write(
            f"{ep+1},{ep_reward:.4f},{avg_reward_100:.4f},"
            f"{psr:.4f},{avg_psr_100:.4f},"
            f"{sim.total_delivered},{sim.total_dropped},"
            f"{avg_rtt:.2f},{chain_pct:.3f}\n"
        )
        csv_file.flush()

        if (ep + 1) % 100 == 0:
            print(
                f"Ep {ep+1:4d} | "
                f"Reward={ep_reward:.1f} | "
                f"AvgReward={avg_reward_100:.1f} | "
                f"PSR={psr:.2f} | "
                f"AvgPSR={avg_psr_100:.2f} | "
                f"Delivered={sim.total_delivered} | "
                f"Dropped={sim.total_dropped} | "
                f"RTT={avg_rtt:.1f} | "
                f"ChainPct={chain_pct:.2f}"
            )
            save_checkpoint(
                net, optimizer,
                ep + 1, reward_history, ep_reward_history, ROUTE_SAVE_PATH
            )

    csv_file.close()

    summary = {
        "total_episodes": EPISODES - start_episode,
        "final_avg_psr":  round(float(np.mean(reward_history[-100:])), 4),
        "final_avg_reward": round(float(np.mean(ep_reward_history[-100:])), 4),
    }
    with open("Logs/routing_ppo_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Done. {summary}")