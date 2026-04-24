"""
train_joint.py
──────────────
Joint training of movement PPO and routing PPO from scratch.

Movement PPO:
  - positions drones to form a relay chain from SRC to DST
  - reward includes base chain reward + packet delivery bonus

Routing PPO:
  - decides which neighbor to forward packets to (or hold)
  - reward based on delivery, hops, drops

Both networks train simultaneously each episode.
Movement gets extra reward when packets are delivered,
so it learns to hold positions that keep packets flowing.

Movement observation: [src_pos, src_vel, dst_pos, dst_vel, drone0..N] normalised
Routing observation:  [own_pos, src, dst, neighbor_features, pkt_state]

Save paths:
  checkpoints/joint_move_v1.pth
  checkpoints/joint_route_v1.pth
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

from fanet_env import FANETEnv


# ── CONSTANTS ─────────────────────────────────────────────────────────────────
MAX_NEIGHBORS = 6
ROUTE_OBS_DIM = 2 + 2 + 2 + (MAX_NEIGHBORS * 3) + 2   # 24

ROUTE_ACTIONS = MAX_NEIGHBORS + 1   # neighbors + hold

# movement rewards
MOVE_REWARD_CHAIN    =  2.0
MOVE_REWARD_ISOLATED = -0.3
MOVE_PENALTY_HOVER   = -0.02
MOVE_PENALTY_WALL    = -0.05
MOVE_PKT_DELIVERED   =  3.0   # bonus when a packet gets delivered
MOVE_PKT_DROPPED     = -1.0   # penalty when a packet gets dropped

# routing rewards
REWARD_DELIVERED =  10.0
REWARD_ACK       =  10.0
REWARD_HOP       =  -0.1
REWARD_HOLD      =  -0.3
REWARD_DROP      =  -5.0
REWARD_LOOP      =  -2.0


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
            nb   = neighbors[k]
            nb_p = node_pos(nb, dp, src_pos, dst_pos)
            d    = np.linalg.norm(nb_p - dst_pos.astype(float)) / (g * 1.414)
            obs += [nb_p[0] / g, nb_p[1] / g, d]
        else:
            obs += [0.0, 0.0, 1.0]
    obs += [min(pkt.hops, 20) / 20.0, 0.0]
    return np.array(obs, dtype=np.float32)


# ── MOVEMENT OBSERVATION ──────────────────────────────────────────────────────
def build_move_obs(env):
    """
    Flat vector including SRC/DST velocities for dynamic topology.
    Layout: [src_x, src_y, src_vx, src_vy, dst_x, dst_y, dst_vx, dst_vy,
             drone0_x, drone0_y, ... droneN_x, droneN_y]
    All normalised to [0, 1].
    """
    src_vel_norm = (env.source_vel + 1) / 2.0   # [-1,1] to [0,1]
    dst_vel_norm = (env.dest_vel   + 1) / 2.0
    obs = np.concatenate([
        env.source / env.grid_size,
        src_vel_norm,
        env.dest   / env.grid_size,
        dst_vel_norm,
        env.drones.flatten() / env.grid_size,
    ]).astype(np.float32)
    return obs


# ── MOVEMENT PPO NETWORK ──────────────────────────────────────────────────────
class MovePPONet(nn.Module):
    def __init__(self, obs_dim, num_drones, actions_per_drone=5):
        super().__init__()
        self.num_drones       = num_drones
        self.actions_per_drone = actions_per_drone

        self.shared = nn.Sequential(
            nn.Linear(obs_dim, 128), nn.ReLU(),
            nn.Linear(128, 128),     nn.ReLU(),
        )
        # one policy head and one value head per drone
        self.policy_heads = nn.ModuleList(
            [nn.Linear(128, actions_per_drone) for _ in range(num_drones)]
        )
        self.value_head = nn.Linear(128, 1)

    def forward(self, x):
        shared = self.shared(x)
        logits = [head(shared) for head in self.policy_heads]
        value  = self.value_head(shared).squeeze(-1)
        return logits, value

    def get_actions(self, obs_t):
        logits_list, value = self.forward(obs_t)
        actions, logprobs = [], []
        for logits in logits_list:
            dist = Categorical(logits=logits)
            a    = dist.sample()
            actions.append(a.item())
            logprobs.append(dist.log_prob(a).item())
        return actions, logprobs, value.item()


# ── ROUTING PPO NETWORK ───────────────────────────────────────────────────────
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


# ── PPO UPDATE ────────────────────────────────────────────────────────────────
def ppo_update(net, optimizer, trajectory, device,
               gamma=0.99, lam=0.95, clip_eps=0.2,
               ppo_epochs=4, value_coef=0.5, entropy_coef=0.01,
               is_move=False, num_drones=None):
    """
    Generic PPO update. Works for both movement and routing.
    For movement, trajectory steps have lists of per-drone actions/logprobs.
    For routing, trajectory steps have single action/logprob.
    """
    if len(trajectory) < 2:
        return

    # GAE
    adv   = []
    ret   = []
    gae   = 0.0
    nextv = 0.0

    for t in reversed(range(len(trajectory))):
        if is_move:
            obs, actions, rewards, logprobs, value, done = trajectory[t]
            r = sum(rewards)   # sum rewards across drones
        else:
            obs, action, reward, logprob, value, done = trajectory[t]
            r = reward

        mask  = 1.0 - float(done)
        delta = r + gamma * nextv * mask - value
        gae   = delta + gamma * lam * mask * gae
        adv.insert(0, gae)
        ret.insert(0, gae + value)
        nextv = value

    adv_t = torch.FloatTensor(adv).to(device)
    ret_t = torch.FloatTensor(ret).to(device)
    adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

    if is_move:
        obs_t    = torch.FloatTensor(
            np.array([t[0] for t in trajectory])).to(device)
        # per drone: shape (T, num_drones)
        acts_t   = torch.LongTensor(
            np.array([t[1] for t in trajectory])).to(device)
        oldlps_t = torch.FloatTensor(
            np.array([t[3] for t in trajectory])).to(device)

        for _ in range(ppo_epochs):
            logits_list, values = net(obs_t)
            policy_loss = torch.tensor(0.0, device=device)
            entropy     = torch.tensor(0.0, device=device)

            for d in range(num_drones):
                dist   = Categorical(logits=logits_list[d])
                newlp  = dist.log_prob(acts_t[:, d])
                oldlp  = oldlps_t[:, d]
                ratio  = torch.exp(newlp - oldlp)
                s1     = ratio * adv_t
                s2     = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * adv_t
                policy_loss = policy_loss - torch.min(s1, s2).mean()
                entropy     = entropy + dist.entropy().mean()

            policy_loss = policy_loss / num_drones
            entropy     = entropy / num_drones
            value_loss  = F.mse_loss(values, ret_t)
            loss = policy_loss + value_coef * value_loss - entropy_coef * entropy

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            optimizer.step()

    else:
        obs_t   = torch.FloatTensor(
            np.array([t[0] for t in trajectory])).to(device)
        acts_t  = torch.LongTensor(
            [t[1] for t in trajectory]).to(device)
        oldlp_t = torch.FloatTensor(
            [t[3] for t in trajectory]).to(device)

        for _ in range(ppo_epochs):
            logits, values = net(obs_t)
            dist    = Categorical(logits=logits)
            newlp   = dist.log_prob(acts_t)
            ratio   = torch.exp(newlp - oldlp_t)
            s1      = ratio * adv_t
            s2      = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * adv_t
            p_loss  = -torch.min(s1, s2).mean()
            v_loss  = F.mse_loss(values, ret_t)
            entropy = dist.entropy().mean()
            loss    = p_loss + value_coef * v_loss - entropy_coef * entropy
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            optimizer.step()


# ── ROUTING CONTROLLER ────────────────────────────────────────────────────────
class RoutingController:
    def __init__(self, net, optimizer, device):
        self.net        = net
        self.optimizer  = optimizer
        self.device     = device
        self.pending    = {}
        self.trajectory = []
        self.episode_reward = 0.0

    def pick_action(self, node, neighbors, pkt, dp, src_pos, dst_pos, grid_size):
        obs   = build_routing_obs(node, neighbors, pkt, dp, src_pos, dst_pos, grid_size)
        obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits, value = self.net(obs_t)

        valid_actions = list(range(len(neighbors))) + [MAX_NEIGHBORS]
        mask = torch.full(logits.shape, float('-inf'), device=self.device)
        for a in valid_actions:
            mask[0, a] = 0.0
        dist   = Categorical(logits=logits + mask)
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
        ppo_update(self.net, self.optimizer, self.trajectory,
                   self.device, is_move=False)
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
        newly_delivered = 0
        newly_dropped   = 0

        for node in list(self.recv_queues.keys()):
            new_sends = []
            for pkt in self.recv_queues[node]:

                if pkt.dst == node:
                    if not pkt.is_ack:
                        self.rc.give_reward(pkt.seq, REWARD_DELIVERED, done=True)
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
                        for seq, (orig_pkt, sent_step, _) in list(self.unacked.items()):
                            if orig_pkt.src == pkt.dst and orig_pkt.dst == pkt.src:
                                self.rtts.append(step - sent_step)
                                self.total_delivered += 1
                                newly_delivered += 1
                                self.rc.give_reward(pkt.seq, REWARD_ACK, done=True)
                                del self.unacked[seq]
                                break
                else:
                    if node in pkt.visited:
                        self.rc.give_reward(pkt.seq, REWARD_LOOP, done=True)
                        self.total_dropped += 1
                        newly_dropped += 1
                        continue

                    pkt.visited.append(node)
                    pkt.hops += 1
                    self.rc.give_reward(pkt.seq, REWARD_HOP, done=False)

                    neighbors = get_neighbors(node, dp, src_pos, dst_pos, self.comm_range)
                    neighbors = [n for n in neighbors if n not in pkt.visited]

                    if not neighbors:
                        self.rc.give_reward(pkt.seq, REWARD_DROP, done=True)
                        self.total_dropped += 1
                        newly_dropped += 1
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

        return newly_delivered, newly_dropped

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
def save_checkpoint(move_net, route_net, move_opt, route_opt,
                    episode, histories, move_path, route_path):
    os.makedirs("checkpoints", exist_ok=True)
    torch.save({
        "episode":              episode,
        "net_state_dict":       move_net.state_dict(),
        "optimizer_state_dict": move_opt.state_dict(),
        "reward_history":       histories["move_reward"],
        "psr_history":          histories["psr"],
    }, os.path.join("checkpoints", move_path))

    torch.save({
        "episode":              episode,
        "net_state_dict":       route_net.state_dict(),
        "optimizer_state_dict": route_opt.state_dict(),
        "reward_history":       histories["route_reward"],
        "psr_history":          histories["psr"],
    }, os.path.join("checkpoints", route_path))
    print(f"Checkpoints saved → checkpoints/{move_path}, {route_path}")


def load_checkpoint(net, optimizer, path, device):
    ckpt = torch.load(
        os.path.join("checkpoints", path),
        map_location=device, weights_only=False)
    net.load_state_dict(ckpt["net_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    print(f"Checkpoint loaded ← checkpoints/{path}")
    return (ckpt["episode"],
            ckpt.get("reward_history", []),
            ckpt.get("psr_history", []))


# ── SETUP ─────────────────────────────────────────────────────────────────────
MOVE_SAVE_PATH  = "joint_move_v1.pth"
ROUTE_SAVE_PATH = "joint_route_v1.pth"
EPISODES        = 8000
MAX_STEPS       = 200
SEND_EVERY      = 10

os.makedirs("checkpoints", exist_ok=True)
os.makedirs("Logs",        exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

env      = FANETEnv(comm_range=6)
obs_dim  = (env.num_drones * 2) + 8   # positions + velocities for src and dst

move_net  = MovePPONet(obs_dim, env.num_drones).to(device)
route_net = RoutingPPONet().to(device)
move_opt  = optim.Adam(move_net.parameters(),  lr=3e-4)
route_opt = optim.Adam(route_net.parameters(), lr=3e-4)

start_episode = 0
histories = {
    "move_reward":  [],
    "route_reward": [],
    "psr":          [],
}

move_full  = os.path.join("checkpoints", MOVE_SAVE_PATH)
route_full = os.path.join("checkpoints", ROUTE_SAVE_PATH)

if os.path.exists(move_full) and os.path.exists(route_full):
    start_episode, histories["move_reward"], histories["psr"] = load_checkpoint(
        move_net, move_opt, MOVE_SAVE_PATH, device)
    _, histories["route_reward"], _ = load_checkpoint(
        route_net, route_opt, ROUTE_SAVE_PATH, device)
else:
    print("Starting new joint training from scratch")

routing_ctrl = RoutingController(route_net, route_opt, device)


# ── TRAINING LOOP ─────────────────────────────────────────────────────────────
if __name__ == "__main__":

    log_path = "Logs/joint_training.csv"
    csv_file = open(log_path, "a")
    if os.path.getsize(log_path) == 0:
        csv_file.write(
            "episode,move_reward,avg_move_100,route_reward,avg_route_100,"
            "psr,avg_psr_100,delivered,dropped,avg_rtt,chain_pct\n"
        )
    print(f"Logging → {log_path}")

    for ep in range(start_episode, EPISODES):

        env.reset()
        obs = build_move_obs(env)

        sim = PacketSim(
            comm_range   = env.comm_range,
            routing_ctrl = routing_ctrl,
            grid_size    = env.grid_size,
        )

        move_trajectory = []   # (obs, actions, rewards, logprobs, value, done)
        routing_ctrl.episode_reward = 0.0
        chain_count    = 0
        move_ep_reward = 0.0

        for step in range(MAX_STEPS):

            # movement decision
            obs_t = torch.FloatTensor(obs).unsqueeze(0).to(device)
            with torch.no_grad():
                actions, logprobs, value = move_net.get_actions(obs_t)

            # apply movement actions to env
            action_array = np.array(actions)
            # manually step movement (same logic as FANETEnv.step)
            for i, a in enumerate(action_array):
                if a == 0: env.drones[i][1] -= 1
                elif a == 1: env.drones[i][1] += 1
                elif a == 2: env.drones[i][0] -= 1
                elif a == 3: env.drones[i][0] += 1
            env.drones = np.clip(env.drones, 0, env.grid_size - 1).astype(np.int32)
            env.steps += 1

            dp      = env.drones
            src_pos = env.source
            dst_pos = env.dest

            # base movement rewards
            move_rewards = []
            nodes     = [src_pos] + list(dp) + [dst_pos]
            total_lnk = len(nodes) - 1
            src_vec   = dst_pos - src_pos
            proj      = [np.dot(d - src_pos, src_vec) for d in dp]
            sorted_dp = dp[np.argsort(proj)]
            sorted_nodes = [src_pos] + list(sorted_dp) + [dst_pos]

            conn = sum(
                1 for i in range(total_lnk)
                if np.linalg.norm(
                    sorted_nodes[i].astype(float) - sorted_nodes[i+1].astype(float)
                ) <= env.comm_range
            )
            chain = conn == total_lnk
            if chain:
                chain_count += 1

            for i in range(env.num_drones):
                r = MOVE_REWARD_CHAIN if chain else 0.0
                nb = get_neighbors(i, dp, src_pos, dst_pos, env.comm_range)
                if len(nb) == 0:
                    r += MOVE_REWARD_ISOLATED
                if actions[i] == 4:
                    r += MOVE_PENALTY_HOVER
                move_rewards.append(r)

            prev_delivered = sim.total_delivered
            prev_dropped   = sim.total_dropped

            # packet lifecycle
            if step % SEND_EVERY == 0 and chain:
                sim.send_packet('src', 'dst', dp, src_pos, dst_pos, step)

            sim.transmit(dp, src_pos, dst_pos, step)
            sim.process_in_flight(step)
            newly_del, newly_drp = sim.process_received(dp, src_pos, dst_pos, step)
            sim.retry_held(dp, src_pos, dst_pos, step)
            sim.check_timeouts(dp, src_pos, dst_pos, step)

            if not sim.active and chain:
                sim.send_packet('src', 'dst', dp, src_pos, dst_pos, step)

            # add packet outcome bonus to movement rewards
            for i in range(env.num_drones):
                move_rewards[i] += newly_del * MOVE_PKT_DELIVERED
                move_rewards[i] += newly_drp * MOVE_PKT_DROPPED

            move_ep_reward += sum(move_rewards)

            truncated = env.steps >= MAX_STEPS
            done      = truncated

            move_trajectory.append(
                (obs, list(actions), move_rewards, logprobs, value, done)
            )

            obs = build_move_obs(env)

            if truncated:
                break

        # update both networks
        ppo_update(move_net, move_opt, move_trajectory, device,
                   is_move=True, num_drones=env.num_drones)
        routing_ctrl.update()

        # metrics
        total_pkts = sim.total_delivered + sim.total_dropped
        psr        = sim.total_delivered / total_pkts if total_pkts else 0.0
        avg_rtt    = float(np.mean(sim.rtts)) if sim.rtts else 0.0
        chain_pct  = chain_count / max(env.steps, 1)
        route_rew  = routing_ctrl.episode_reward

        histories["move_reward"].append(move_ep_reward)
        histories["route_reward"].append(route_rew)
        histories["psr"].append(psr)

        avg_move_100  = float(np.mean(histories["move_reward"][-100:]))
        avg_route_100 = float(np.mean(histories["route_reward"][-100:]))
        avg_psr_100   = float(np.mean(histories["psr"][-100:]))

        csv_file.write(
            f"{ep+1},{move_ep_reward:.2f},{avg_move_100:.2f},"
            f"{route_rew:.2f},{avg_route_100:.2f},"
            f"{psr:.4f},{avg_psr_100:.4f},"
            f"{sim.total_delivered},{sim.total_dropped},"
            f"{avg_rtt:.2f},{chain_pct:.3f}\n"
        )
        csv_file.flush()

        if (ep + 1) % 100 == 0:
            print(
                f"Ep {ep+1:4d} | "
                f"MoveR={move_ep_reward:.1f} | AvgMoveR={avg_move_100:.1f} | "
                f"RouteR={route_rew:.1f} | AvgRouteR={avg_route_100:.1f} | "
                f"PSR={psr:.2f} | AvgPSR={avg_psr_100:.2f} | "
                f"Delivered={sim.total_delivered} | Dropped={sim.total_dropped} | "
                f"RTT={avg_rtt:.1f} | ChainPct={chain_pct:.2f}"
            )
            save_checkpoint(
                move_net, route_net, move_opt, route_opt,
                ep + 1, histories, MOVE_SAVE_PATH, ROUTE_SAVE_PATH
            )

    csv_file.close()

    summary = {
        "total_episodes":   EPISODES - start_episode,
        "final_avg_psr":    round(float(np.mean(histories["psr"][-100:])), 4),
        "final_avg_move_r": round(float(np.mean(histories["move_reward"][-100:])), 2),
        "final_avg_route_r":round(float(np.mean(histories["route_reward"][-100:])), 2),
    }
    with open("Logs/joint_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Done. {summary}")