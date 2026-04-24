"""
train_routing.py
────────────────
Trains a DQN routing network on top of the frozen PPO movement policy.

- Movement: loaded from fanet_ppo_random_final.zip, weights frozen
- Routing:  DQN trained from scratch, decides which neighbor to forward
            packets to (or hold) at each hop

Routing observation per forwarding decision:
  [own_x, own_y,                          # current node position
   src_x, src_y,                          # source position
   dst_x, dst_y,                          # destination position
   n0_x, n0_y, n0_dist_to_dst,           # neighbor 0
   n1_x, n1_y, n1_dist_to_dst,           # neighbor 1
   ...                                    # up to MAX_NEIGHBORS
   pkt_hops, pkt_age,                     # packet state
   hold_action]                           # 1 if hold is valid

Routing action space: 0..MAX_NEIGHBORS-1 = forward to neighbor N
                      MAX_NEIGHBORS      = hold packet

Rewards:
  +10.0  packet delivered to DST
  +10.0  ACK delivered back to SRC
  -0.1   per hop (encourages shortest path)
  -0.05  for holding (discourages unnecessary delay)
  -5.0   packet dropped / loop detected
  -2.0   routing to already-visited node
"""

import os
import csv
import json
import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from stable_baselines3 import PPO

from fanet_env import FANETEnv


# ── CONSTANTS ─────────────────────────────────────────────────────────────────
MAX_NEIGHBORS  = 6    # max neighbors any node can have
ROUTE_OBS_DIM  = 2 + 2 + 2 + (MAX_NEIGHBORS * 3) + 2   # = 24
ROUTE_ACTIONS  = MAX_NEIGHBORS + 1                        # neighbors + hold

REWARD_DELIVERED = 10.0
REWARD_ACK       = 10.0
REWARD_HOP       = -0.1
REWARD_HOLD      = -0.05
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
    """
    Build a fixed-size observation vector for the routing DQN.
    Pads to MAX_NEIGHBORS if fewer neighbors available.
    """
    g = float(grid_size)
    pos = node_pos(node, dp, src_pos, dst_pos)

    obs = [
        pos[0] / g, pos[1] / g,                   # own position
        src_pos[0] / g, src_pos[1] / g,            # src position
        dst_pos[0] / g, dst_pos[1] / g,            # dst position
    ]

    # neighbor features — padded to MAX_NEIGHBORS
    for k in range(MAX_NEIGHBORS):
        if k < len(neighbors):
            nb    = neighbors[k]
            nb_p  = node_pos(nb, dp, src_pos, dst_pos)
            d_dst = np.linalg.norm(nb_p - dst_pos.astype(float)) / (g * 1.414)
            obs += [nb_p[0] / g, nb_p[1] / g, d_dst]
        else:
            obs += [0.0, 0.0, 1.0]   # padding — far from DST

    # packet state
    obs += [
        min(pkt.hops, 20) / 20.0,   # normalized hop count
        0.0,                          # placeholder for age (filled below)
    ]

    return np.array(obs, dtype=np.float32)


# ── ROUTING DQN NETWORK ───────────────────────────────────────────────────────
class RoutingQNet(nn.Module):
    def __init__(self, obs_dim=ROUTE_OBS_DIM, action_dim=ROUTE_ACTIONS):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(obs_dim, 128), nn.ReLU(),
            nn.Linear(128, 128),     nn.ReLU(),
            nn.Linear(128, action_dim)
        )

    def forward(self, x):
        return self.fc(x)


# ── REPLAY BUFFER ─────────────────────────────────────────────────────────────
class ReplayBuffer:
    def __init__(self, capacity=50000):
        self.buffer = deque(maxlen=capacity)

    def push(self, obs, action, reward, next_obs, done):
        self.buffer.append((obs, action, reward, next_obs, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        obs, actions, rewards, next_obs, dones = zip(*batch)
        return (
            torch.FloatTensor(np.array(obs)),
            torch.LongTensor(np.array(actions)),
            torch.FloatTensor(np.array(rewards)),
            torch.FloatTensor(np.array(next_obs)),
            torch.FloatTensor(np.array(dones)),
        )

    def __len__(self):
        return len(self.buffer)


# ── ROUTING CONTROLLER ────────────────────────────────────────────────────────
class RoutingController:
    def __init__(self, policy_net, target_net, optimizer, buffer, device,
                 epsilon=1.0, epsilon_min=0.05, epsilon_decay=0.9995,
                 gamma=0.99, batch_size=64, target_update=200):

        self.policy      = policy_net
        self.target      = target_net
        self.optimizer   = optimizer
        self.buffer      = buffer
        self.device      = device
        self.epsilon     = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.gamma       = gamma
        self.batch_size  = batch_size
        self.target_update = target_update
        self.steps       = 0
        self.episode_reward = 0.0

        self.last_decisions = {}   # pkt.seq → (obs, action)

    def pick_action(self, node, neighbors, pkt, dp, src_pos, dst_pos, grid_size):
        """
        Choose which neighbor to forward to, or hold.
        Returns (action_idx, neighbor_or_none)
        action_idx 0..len(neighbors)-1 = forward to that neighbor
        action_idx MAX_NEIGHBORS       = hold
        """
        obs = build_routing_obs(node, neighbors, pkt, dp, src_pos, dst_pos, grid_size)

        # mask invalid actions — can't pick neighbors that don't exist
        valid_actions = list(range(len(neighbors))) + [MAX_NEIGHBORS]

        if random.random() < self.epsilon:
            action = random.choice(valid_actions)
        else:
            with torch.no_grad():
                q = self.policy(torch.FloatTensor(obs).unsqueeze(0).to(self.device))
                # mask out padding neighbor slots
                mask = torch.full(q.shape, float('-inf'), device=self.device)
                for a in valid_actions:
                    mask[0, a] = 0.0
                q = q + mask
                action = q.argmax().item()

        self.last_decisions[pkt.seq] = (obs, action)

        if action == MAX_NEIGHBORS:
            return action, None   # hold
        elif action < len(neighbors):
            return action, neighbors[action]
        else:
            return MAX_NEIGHBORS, None   # fallback to hold

    def give_reward(self, pkt_seq, reward, next_obs, done):
        if pkt_seq not in self.last_decisions:
            return
        obs, action = self.last_decisions.pop(pkt_seq)
        self.buffer.push(obs, action, reward, next_obs, float(done))
        self._train()
        self.steps += 1
        if self.steps % self.target_update == 0:
            self.target.load_state_dict(self.policy.state_dict())
        self.episode_reward += reward

    def _train(self):
        if len(self.buffer) < self.batch_size:
            return
        obs, actions, rewards, next_obs, dones = self.buffer.sample(self.batch_size)
        obs, actions, rewards, next_obs, dones = (
            obs.to(self.device), actions.to(self.device),
            rewards.to(self.device), next_obs.to(self.device),
            dones.to(self.device),
        )
        q_values   = self.policy(obs).gather(1, actions.unsqueeze(1)).squeeze()
        with torch.no_grad():
            td_targets = rewards + self.gamma * self.target(next_obs).max(1)[0] * (1 - dones)
        loss = F.mse_loss(q_values, td_targets)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
        self.optimizer.step()


# ── PACKET SIMULATION ─────────────────────────────────────────────────────────
class PacketSim:
    def __init__(self, comm_range, routing_ctrl, grid_size,
                 timeout=20, max_retries=2, max_hold=15):
        self.comm_range    = comm_range
        self.rc            = routing_ctrl
        self.grid_size     = grid_size
        self.timeout       = timeout
        self.max_retries   = max_retries
        self.max_hold      = max_hold

        self.send_queues   = {}
        self.recv_queues   = {}
        self.held_packets  = {}   # node → [(pkt, held_since)]
        self.in_flight     = []   # (pkt, receiver, deliver_at, sender, delay)
        self.unacked       = {}   # seq → (pkt, sent_step, retries)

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
            # hold at source
            self.held_packets[src].append((pkt, step))

    def transmit(self, dp, src_pos, dst_pos, step):
        for node, queue in list(self.send_queues.items()):
            if queue:
                pkt, receiver = queue.pop(0)
                s = node_pos(node,     dp, src_pos, dst_pos)
                r = node_pos(receiver, dp, src_pos, dst_pos)
                dist = np.linalg.norm(s - r)
                if dist <= self.comm_range:
                    delay = 1   # fast delivery — 1 step per hop
                    self.in_flight.append((pkt, receiver, step + delay, node, delay))
                else:
                    # link broke before transmit
                    obs = build_routing_obs(
                        node, [], pkt, dp, src_pos, dst_pos, self.grid_size)
                    self.rc.give_reward(pkt.seq, REWARD_DROP, obs, done=True)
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
                        # reached DST — reward the last routing decision
                        obs = build_routing_obs(
                            node, [], pkt, dp, src_pos, dst_pos, self.grid_size)
                        self.rc.give_reward(pkt.seq, REWARD_DELIVERED, obs, done=True)

                        # send ACK back
                        ack         = Packet(node, pkt.src, step)
                        ack.is_ack  = True
                        ack.visited = [node]
                        neighbors   = get_neighbors(node, dp, src_pos, dst_pos, self.comm_range)
                        neighbors   = [n for n in neighbors if n not in ack.visited]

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
                        # ACK back at SRC — full delivery complete
                        for seq, (orig_pkt, sent_step, _) in list(self.unacked.items()):
                            if orig_pkt.src == pkt.dst and orig_pkt.dst == pkt.src:
                                rtt = step - sent_step
                                self.rtts.append(rtt)
                                self.total_delivered += 1

                                obs = build_routing_obs(
                                    node, [], pkt, dp, src_pos, dst_pos, self.grid_size)
                                self.rc.give_reward(pkt.seq, REWARD_ACK, obs, done=True)
                                del self.unacked[seq]
                                break
                else:
                    # forwarding
                    if node in pkt.visited:
                        obs = build_routing_obs(
                            node, [], pkt, dp, src_pos, dst_pos, self.grid_size)
                        self.rc.give_reward(pkt.seq, REWARD_LOOP, obs, done=True)
                        self.total_dropped += 1
                        continue

                    pkt.visited.append(node)
                    pkt.hops += 1

                    # small hop penalty — encourages shortest path
                    obs_before = build_routing_obs(
                        node, [], pkt, dp, src_pos, dst_pos, self.grid_size)
                    self.rc.give_reward(pkt.seq, REWARD_HOP, obs_before, done=False)

                    neighbors = get_neighbors(node, dp, src_pos, dst_pos, self.comm_range)
                    neighbors = [n for n in neighbors if n not in pkt.visited]

                    if not neighbors:
                        obs = build_routing_obs(
                            node, [], pkt, dp, src_pos, dst_pos, self.grid_size)
                        self.rc.give_reward(pkt.seq, REWARD_DROP, obs, done=True)
                        self.total_dropped += 1
                        continue

                    action, next_hop = self.rc.pick_action(
                        node, neighbors, pkt, dp, src_pos, dst_pos, self.grid_size)

                    if next_hop is not None:
                        self._ensure(node)
                        new_sends.append((pkt, next_hop))
                    else:
                        # hold — small penalty
                        obs = build_routing_obs(
                            node, [], pkt, dp, src_pos, dst_pos, self.grid_size)
                        self.rc.give_reward(pkt.seq, REWARD_HOLD, obs, done=False)
                        self._ensure(node)
                        self.held_packets[node].append((pkt, step))

            self.recv_queues[node] = []
            self._ensure(node)
            self.send_queues[node].extend(new_sends)

    def retry_held(self, dp, src_pos, dst_pos, step):
        """Retry held packets each step — store-and-forward."""
        for node in list(self.held_packets.keys()):
            still_held = []
            for pkt, held_since in self.held_packets[node]:
                if step - held_since > self.max_hold:
                    obs = build_routing_obs(
                        node, [], pkt, dp, src_pos, dst_pos, self.grid_size)
                    self.rc.give_reward(pkt.seq, REWARD_DROP, obs, done=True)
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
def save_checkpoint(policy_net, target_net, optimizer, episode, epsilon,
                    reward_history, ep_reward_history, path):
    torch.save({
        "episode":              episode,
        "policy_state_dict":    policy_net.state_dict(),
        "target_state_dict":    target_net.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epsilon":              epsilon,
        "reward_history":       reward_history,
        "ep_reward_history":   ep_reward_history,
    }, os.path.join("SavePoints", path))
    print(f"Checkpoint saved → SavePoints/{path}")


def load_checkpoint(policy_net, target_net, optimizer, path, device):
    ckpt = torch.load(
        os.path.join("SavePoints", path),
        map_location=device, weights_only=False)
    policy_net.load_state_dict(ckpt["policy_state_dict"])
    target_net.load_state_dict(ckpt["target_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    print(f"Checkpoint loaded ← SavePoints/{path}")
    return ckpt["episode"], ckpt["epsilon"], ckpt["reward_history"], ckpt.get("ep_reward_history", [])


# ── SETUP ─────────────────────────────────────────────────────────────────────
MOVE_MODEL_PATH = "fanet_ppo_dynamic2_final"
ROUTE_SAVE_PATH = "fanet_routing_dqn_v1.pth"
EPISODES = 2000
MAX_STEPS = 200
SEND_EVERY = 10

os.makedirs("SavePoints", exist_ok=True)
os.makedirs("Logs",       exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# load frozen movement model
move_model = PPO.load(MOVE_MODEL_PATH)
move_model.policy.set_training_mode(False)
print(f"Movement model loaded from {MOVE_MODEL_PATH}")

# routing DQN
policy_net = RoutingQNet().to(device)
target_net = RoutingQNet().to(device)
target_net.load_state_dict(policy_net.state_dict())
optimizer  = optim.Adam(policy_net.parameters(), lr=1e-4)
buffer     = ReplayBuffer(capacity=50000)

start_episode  = 0
epsilon        = 1.0
reward_history = []
ep_reward_history = []

full_path = os.path.join("SavePoints", ROUTE_SAVE_PATH)
if os.path.exists(full_path):
    start_episode, epsilon, reward_history, ep_reward_history = load_checkpoint(
        policy_net, target_net, optimizer, ROUTE_SAVE_PATH, device)
else:
    print("Starting new routing training")

routing_ctrl = RoutingController(
    policy_net, target_net, optimizer, buffer, device,
    epsilon=epsilon,
)

env = FANETEnv(comm_range=6)


# ── TRAINING LOOP ─────────────────────────────────────────────────────────────
if __name__ == "__main__":

    log_path = "Logs/routing_dqn_training.csv"
    csv_file = open(log_path, "a")
    if os.path.getsize(log_path) == 0:
        csv_file.write("episode,ep_reward,avg_reward_100,psr,avg_psr_100,delivered,dropped,avg_rtt,chain_pct,epsilon\n")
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

            # movement — frozen PPO
            action, _ = move_model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, _ = env.step(action)

            dp      = env.drones
            src_pos = env.source
            dst_pos = env.dest

            chain = chain_exists(dp, src_pos, dst_pos, env.comm_range)
            if chain:
                chain_count += 1

            # send packets only when chain exists
            if step % SEND_EVERY == 0 and chain:
                sim.send_packet('src', 'dst', dp, src_pos, dst_pos, step)

            # packet lifecycle
            sim.transmit(dp, src_pos, dst_pos, step)
            sim.process_in_flight(step)
            sim.process_received(dp, src_pos, dst_pos, step)
            sim.retry_held(dp, src_pos, dst_pos, step)
            sim.check_timeouts(dp, src_pos, dst_pos, step)

            # resend if nothing active and chain exists
            if not sim.active and chain:
                sim.send_packet('src', 'dst', dp, src_pos, dst_pos, step)

            if terminated or truncated:
                break

        # episode metrics
        total_pkts = sim.total_delivered + sim.total_dropped
        psr        = sim.total_delivered / total_pkts if total_pkts else 0.0
        avg_rtt    = float(np.mean(sim.rtts)) if sim.rtts else 0.0
        chain_pct  = chain_count / max(step + 1, 1)

        reward_history.append(psr)
        avg_psr_100 = float(np.mean(reward_history[-100:]))
        ep_reward = routing_ctrl.episode_reward
        ep_reward_history.append(ep_reward)
        avg_reward_100 = float(np.mean(ep_reward_history[-100:]))

        routing_ctrl.epsilon = max(routing_ctrl.epsilon_min, routing_ctrl.epsilon * routing_ctrl.epsilon_decay)

        csv_file.write(
            f"{ep+1},{ep_reward:.4f},{avg_reward_100:.4f},"
            f"{psr:.4f},{avg_psr_100:.4f},"
            f"{sim.total_delivered},{sim.total_dropped},"
            f"{avg_rtt:.2f},{chain_pct:.3f},{routing_ctrl.epsilon:.5f}\n"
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
                f"ChainPct={chain_pct:.2f} | "
                f"ε={routing_ctrl.epsilon:.3f}"
            )
            save_checkpoint(
                policy_net, target_net, optimizer,
                ep + 1, routing_ctrl.epsilon, reward_history, ep_reward_history, ROUTE_SAVE_PATH
            )

    csv_file.close()

    summary = {
        "total_episodes": EPISODES - start_episode,
        "final_avg_psr":  round(float(np.mean(reward_history[-100:])), 4),
        "final_epsilon":  round(routing_ctrl.epsilon, 5),
    }
    with open("Logs/routing_dqn_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Done. {summary}")