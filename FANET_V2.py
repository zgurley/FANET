import os
import random
from collections import deque

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical
from gymnasium import spaces

import csv
import json
import time

REWARD_DELIVERY  =  10
REWARD_DROP      =  -20
REWARD_ISOLATED  =  -2
REWARD_HOP       =  0.5

MAX_NEIGHBORS    = 5
MOVEMENT_ACTIONS = 5
ROUTING_ACTIONS  = MAX_NEIGHBORS


# ── ENVIRONMENT DATASET ───────────────────────────────────────────────────────
class EnvironmentDataset:

    def __init__(self, grid_size, base_path="Environments"):
        file_path = os.path.join(base_path, f"Environment_{grid_size}.npz")
        data = np.load(file_path)

        self.obstacles = data["obstacles"]
        self.targets   = data["targets"]
        self.num_envs  = self.obstacles.shape[0]
        self.grid_size = grid_size

    def sample(self):
        idx = np.random.randint(0, self.num_envs)
        return self.obstacles[idx], self.targets[idx]


# ── PACKET ────────────────────────────────────────────────────────────────────
class Packet:
    def __init__(self, src_idx, dst_idx, seq, created_time):
        self.src_idx      = src_idx
        self.dst_idx      = dst_idx
        self.seq          = seq
        self.created_time = created_time
        self.hops         = 0
        self.is_ack       = False
        self.visited      = {src_idx}


# ── ENVIRONMENT ───────────────────────────────────────────────────────────────
class GridWorldEnv(gym.Env):

    def __init__(self, dataset, num_relays=3, comm_range=6, R=3, max_steps=200, render_mode=None):
        super().__init__()

        self.dataset     = dataset
        self.size        = dataset.grid_size
        self.R           = R
        self.window_size = 2 * R + 1
        self.max_steps   = max_steps
        self.num_relays  = num_relays
        self.num_agents  = num_relays + 2
        self.RELAYS      = list(range(2, self.num_agents))
        self.comm_range  = comm_range
        self.render_mode = render_mode

        self._action_to_direction = {
            0: np.array([-1,  0]),
            1: np.array([ 1,  0]),
            2: np.array([ 0, -1]),
            3: np.array([ 0,  1]),
            4: np.array([ 0,  0]),
        }

        self.observation_space = spaces.Box(
            low=0.0, high=1.0,
            shape=(4, self.window_size, self.window_size),
            dtype=np.float32
        )
        self.action_space = spaces.Discrete(5)

        self.link_breaks     = 0
        self.link_formations = 0
        self.total_sent      = 0
        self.total_delivered = 0
        self.total_dropped   = 0
        self.rtts            = []

        self.send_queues = [[] for _ in range(self.num_agents)]
        self.recv_queues = [[] for _ in range(self.num_agents)]
        self.unacked     = [{} for _ in range(self.num_agents)]
        self.seq_nums    = [0  for _ in range(self.num_agents)]
        self.in_flight   = []

    def link(self, i, j):
        return np.linalg.norm(
            self._agent_locations[i] - self._agent_locations[j]
        ) <= self.comm_range

    def get_neighbors(self, agent_idx):
        return [j for j in range(self.num_agents)
                if j != agent_idx and self.link(agent_idx, j)]

    def _get_obs(self, agent_idx):
        obs = np.zeros((4, self.window_size, self.window_size), dtype=np.float32)
        ax, ay = self._agent_locations[agent_idx]

        for dx in range(-self.R, self.R + 1):
            for dy in range(-self.R, self.R + 1):
                gx, gy = ax + dx, ay + dy
                wx, wy = dx + self.R, dy + self.R
                if gx < 0 or gx >= self.size or gy < 0 or gy >= self.size:
                    obs[0, wx, wy] = 1.0
                    continue
                if self._obstacle_mask[gx, gy]:
                    obs[0, wx, wy] = 1.0
                if gx == ax and gy == ay:
                    obs[1, wx, wy] = 1.0

        dx2 = self._agent_locations[self._dst_idx][0] - ax + self.R
        dy2 = self._agent_locations[self._dst_idx][1] - ay + self.R
        if 0 <= dx2 < self.window_size and 0 <= dy2 < self.window_size:
            obs[2, dx2, dy2] = 1.0

        for j in range(self.num_agents):
            if j == agent_idx or not self.link(agent_idx, j):
                continue
            njx = self._agent_locations[j][0] - ax + self.R
            njy = self._agent_locations[j][1] - ay + self.R
            if 0 <= njx < self.window_size and 0 <= njy < self.window_size:
                obs[3, njx, njy] = 1.0

        return obs

    def _get_all_obs(self):
        return [self._get_obs(i) for i in range(self.num_agents)]

    def _get_info(self):
        return {
            "link_breaks":     self.link_breaks,
            "link_formations": self.link_formations,
            "delivered":       self.total_delivered,
            "dropped":         self.total_dropped,
        }

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        obstacle_mask, _ = self.dataset.sample()
        self._obstacle_mask = obstacle_mask
        self._agent_locations = []
        occupied = set()

        while True:
            pos = np.random.randint(0, self.size, size=2)
            if not obstacle_mask[pos[0], pos[1]]:
                occupied.add(tuple(pos))
                self._agent_locations.append(pos.copy())
                break

        while True:
            pos = np.random.randint(0, self.size, size=2)
            dist = np.linalg.norm(pos - self._agent_locations[0])
            if not obstacle_mask[pos[0], pos[1]] and tuple(pos) not in occupied and dist >= self.size // 2:
                occupied.add(tuple(pos))
                self._agent_locations.append(pos.copy())
                break

        mid = (self._agent_locations[0] + self._agent_locations[1]) / 2.0
        for _ in range(self.num_relays):
            while True:
                noise = np.random.randint(-5, 6, size=2)
                pos   = np.clip(mid.astype(int) + noise, 0, self.size - 1)
                if not obstacle_mask[pos[0], pos[1]] and tuple(pos) not in occupied:
                    occupied.add(tuple(pos))
                    self._agent_locations.append(pos.copy())
                    break

        self._src_idx = 0
        self._dst_idx = 1

        self.current_step    = 0
        self.link_breaks     = 0
        self.link_formations = 0
        self.total_sent      = 0
        self.total_delivered = 0
        self.total_dropped   = 0
        self.rtts            = []
        self.in_flight       = []

        self.send_queues = [[] for _ in range(self.num_agents)]
        self.recv_queues = [[] for _ in range(self.num_agents)]
        self.unacked     = [{} for _ in range(self.num_agents)]
        self.seq_nums    = [0  for _ in range(self.num_agents)]

        return self._get_all_obs(), self._get_info()

    def step(self, actions):
        prev_neighbors = [set(self.get_neighbors(i)) for i in range(self.num_agents)]
        rewards = [0.0] * self.num_agents
 
        for i in self.RELAYS:
            action       = actions[i]
            direction    = self._action_to_direction[action]
            old_position = self._agent_locations[i].copy()
            new_position = np.clip(self._agent_locations[i] + direction, 0, self.size - 1)
            if not self._obstacle_mask[new_position[0], new_position[1]]:
                self._agent_locations[i] = new_position
            if action == 4:
                rewards[i] -= -1.0
            elif np.array_equal(self._agent_locations[i], old_position):
                # tried to move but didn't — hit a wall or obstacle
                rewards[i] -= -1.0
 
        adj = {}
        for i in range(self.num_agents):
            for j in self.get_neighbors(i):
                adj.setdefault(i, set()).add(j)
 
        # check full src→dst connectivity
        visited = {self._src_idx}
        queue   = [self._src_idx]
        chain_complete = False
        while queue:
            node = queue.pop(0)
            if node == self._dst_idx:
                chain_complete = True
                break
            for nb in adj.get(node, []):
                if nb not in visited:
                    visited.add(nb)
                    queue.append(nb)
 
        for i in self.RELAYS:
            curr_neighbors = set(self.get_neighbors(i))
            self.link_breaks     += len(prev_neighbors[i] - curr_neighbors)
            self.link_formations += len(curr_neighbors - prev_neighbors[i])
 
            if len(curr_neighbors) == 0:
                rewards[i] += REWARD_ISOLATED   # -2 for being isolated
            elif chain_complete:
                rewards[i] += 1.0
 
        self.current_step += 1
        truncated  = self.current_step >= self.max_steps
        terminated = [False] * self.num_agents
 
        return self._get_all_obs(), rewards, terminated, truncated, self._get_info()

    def send_packet(self, src_idx, dst_idx, controller):
        pkt = Packet(src_idx, dst_idx, self.seq_nums[src_idx], self.current_step)
        self.unacked[src_idx][pkt.seq] = (pkt, self.current_step, 0)
        self.seq_nums[src_idx] += 1
        self.total_sent += 1

        obs      = self._get_obs(src_idx)
        next_hop = controller.pick_next_hop(src_idx, self.get_neighbors(src_idx), obs)
        if next_hop is not None:
            self.send_queues[src_idx].append((pkt, next_hop))
        else:
            self.total_dropped += 1
            controller.give_route_reward(src_idx, REWARD_DROP, done=True)

    def transmit(self):
        for i in range(self.num_agents):
            if self.send_queues[i]:
                pkt, receiver_idx = self.send_queues[i].pop(0)
                if self.link(i, receiver_idx):
                    dist  = np.linalg.norm(
                        self._agent_locations[i] - self._agent_locations[receiver_idx])
                    delay = max(1, int(np.ceil(dist / 5.0)))
                    self.in_flight.append((pkt, receiver_idx, self.current_step + delay))
                else:
                    self.total_dropped += 1

    def process_in_flight(self):
        delivered = []
        for entry in self.in_flight:
            pkt, receiver_idx, deliver_at = entry
            if deliver_at <= self.current_step:
                self.recv_queues[receiver_idx].append(pkt)
                delivered.append(entry)
        for d in delivered:
            self.in_flight.remove(d)

    def process_received(self, controller):
        for i in range(self.num_agents):
            new_packets = []
            for pkt in self.recv_queues[i]:

                if pkt.dst_idx == i:
                    if not pkt.is_ack:
                        ack        = Packet(i, pkt.src_idx, pkt.seq, self.current_step)
                        ack.is_ack = True
                        obs        = self._get_obs(i)
                        next_hop   = controller.pick_next_hop(i, self.get_neighbors(i), obs)
                        if next_hop is not None:
                            self.send_queues[i].append((ack, next_hop))
                    else:
                        src = pkt.dst_idx
                        if pkt.seq in self.unacked[src]:
                            rtt = self.current_step - self.unacked[src][pkt.seq][1]
                            self.rtts.append(rtt)
                            self.total_delivered += 1
                            controller.give_route_reward(src, REWARD_DELIVERY, done=True)
                            # KEY CHANGE: give all relay agents a share of the delivery
                            # reward in their movement trajectory — couples positioning
                            # to packet success, which is what drives movement learning
                            for j in self.RELAYS:
                                controller.add_delivery_bonus(j, REWARD_DELIVERY)
                            del self.unacked[src][pkt.seq]
                else:
                    if i in pkt.visited:
                        self.total_dropped += 1
                        controller.give_route_reward(i, REWARD_DROP, done=True)
                        continue

                    pkt.visited.add(i)
                    pkt.hops += 1
                    obs      = self._get_obs(i)
                    next_hop = controller.pick_next_hop(i, self.get_neighbors(i), obs)
                    if next_hop is not None:
                        new_packets.append((pkt, next_hop))
                        controller.give_route_reward(i, REWARD_HOP, done=False)
                    else:
                        self.total_dropped += 1
                        controller.give_route_reward(i, REWARD_DROP, done=True)

            self.recv_queues[i] = []
            self.send_queues[i].extend(new_packets)

    def check_timeouts(self, controller, timeout=10, max_retries=3):
        for i in range(self.num_agents):
            for seq in list(self.unacked[i].keys()):
                pkt, send_time, retries = self.unacked[i][seq]
                if self.current_step - send_time > timeout:
                    if retries >= max_retries:
                        self.total_dropped += 1
                        del self.unacked[i][seq]
                        continue
                    pkt.visited = {i}
                    obs      = self._get_obs(i)
                    next_hop = controller.pick_next_hop(i, self.get_neighbors(i), obs)
                    if next_hop is not None:
                        self.send_queues[i].append((pkt, next_hop))
                    self.unacked[i][seq] = (pkt, self.current_step, retries + 1)

    def render(self):
        grid = np.full((self.size, self.size), ".", dtype=str)
        for ox, oy in np.argwhere(self._obstacle_mask):
            grid[ox, oy] = "#"
        for i, loc in enumerate(self._agent_locations):
            grid[loc[0], loc[1]] = str(i)
        print("\n".join(" ".join(row) for row in grid))
        print()


# ── PPO MOVEMENT NETWORK ──────────────────────────────────────────────────────
# Actor-critic. policy_head → softmax probs. value_head → V(s).
# softmax + Categorical(probs=) is more stable than raw logits — probs are
# guaranteed in [0,1] and sum to 1, preventing NaN blowup during training.

class PPOMoveNetwork(nn.Module):

    def __init__(self, window_size):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(4, 16, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU()
        )
        self.flatten_size = 32 * window_size * window_size
        self.shared = nn.Sequential(
            nn.Linear(self.flatten_size, 128), nn.ReLU()
        )
        self.policy_head = nn.Linear(128, MOVEMENT_ACTIONS)
        self.value_head  = nn.Linear(128, 1)

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        x = self.shared(x)
        action_probs = torch.softmax(self.policy_head(x), dim=-1)
        state_value  = self.value_head(x)
        return action_probs, state_value

    def get_action(self, obs_tensor):
        action_probs, value = self.forward(obs_tensor)
        dist   = Categorical(probs=action_probs)
        action = dist.sample()
        return action, dist.log_prob(action).detach(), dist.entropy(), value


# ── PPO ROUTING NETWORK ───────────────────────────────────────────────────────
# Same architecture. policy_head outputs MAX_NEIGHBORS logits.
# Invalid neighbor slots are masked to -inf before sampling.

class PPORouteNetwork(nn.Module):

    def __init__(self, window_size):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(4, 16, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU()
        )
        self.flatten_size = 32 * window_size * window_size
        self.shared = nn.Sequential(
            nn.Linear(self.flatten_size, 128), nn.ReLU()
        )
        self.policy_head = nn.Linear(128, ROUTING_ACTIONS)
        self.value_head  = nn.Linear(128, 1)

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        x = self.shared(x)
        action_probs = torch.softmax(self.policy_head(x), dim=-1)
        state_value  = self.value_head(x)
        return action_probs, state_value

    def get_action(self, obs_tensor, num_neighbors):
        action_probs, value = self.forward(obs_tensor)
        # zero out invalid neighbor slots then renormalise
        masked = action_probs.clone()
        masked[0, num_neighbors:] = 0.0
        masked = masked / (masked.sum() + 1e-8)
        dist   = Categorical(probs=masked)
        action = dist.sample()
        return action, dist.log_prob(action).detach(), value


# ── PPO TRAJECTORY BUFFER ─────────────────────────────────────────────────────
# Used for both movement (per-step) and routing (per-decision).

class PPOTrajectoryBuffer:

    def __init__(self):
        self.clear()

    def store(self, obs, action, reward, logprob, value, done):
        self.obs.append(obs)
        self.actions.append(action)
        self.rewards.append(reward)
        self.logprobs.append(logprob)
        self.values.append(value)
        self.dones.append(done)

    def clear(self):
        self.obs      = []
        self.actions  = []
        self.rewards  = []
        self.logprobs = []
        self.values   = []
        self.dones    = []

    def __len__(self):
        return len(self.obs)


# ── SAVE / LOAD ───────────────────────────────────────────────────────────────
def save_checkpoint(move_net, move_optimizer,
                    route_net, route_optimizer,
                    episode, reward_history, path):
    torch.save({
        "episode":                   episode,
        "move_state_dict":           move_net.state_dict(),
        "move_optimizer_state_dict": move_optimizer.state_dict(),
        "route_state_dict":          route_net.state_dict(),
        "route_optimizer_state_dict":route_optimizer.state_dict(),
        "reward_history":            reward_history,
    }, os.path.join("SavePoints", path))
    print(f"Checkpoint saved to SavePoints/{path}")


def load_checkpoint(move_net, move_optimizer,
                    route_net, route_optimizer,
                    path, device):
    checkpoint = torch.load(os.path.join("SavePoints", path), map_location=device)
    move_net.load_state_dict(checkpoint["move_state_dict"])
    move_optimizer.load_state_dict(checkpoint["move_optimizer_state_dict"])
    route_net.load_state_dict(checkpoint["route_state_dict"])
    route_optimizer.load_state_dict(checkpoint["route_optimizer_state_dict"])
    print(f"Checkpoint loaded from SavePoints/{path}")
    return checkpoint["episode"], checkpoint["reward_history"]


# ── CONTROLLER ────────────────────────────────────────────────────────────────
# Full PPO for both movement and routing.
#
# Movement — dense per-step rewards, trajectory collected across episode,
#            updated once at episode end via GAE + PPO clip.
#
# Routing  — sparse per-decision rewards. Each (obs, action, reward) triplet
#            is treated as a single-step trajectory. Advantages computed as
#            reward - V(s) with no bootstrapping since each decision is
#            effectively terminal (reward arrives asynchronously).
#
# Delivery bonus — when a packet is delivered, REWARD_DELIVERY is added to
#            the most recent reward in every relay agent's movement trajectory.
#            This couples positioning directly to packet success.

class Controller:

    def __init__(self, move_net, move_optimizer,
                 route_net, route_optimizer,
                 device,
                 gamma=0.99, lam=0.95,
                 ppo_epochs=4, ppo_clip=0.2,
                 entropy_coef=0.01, value_coef=0.5):

        self.move_net       = move_net
        self.move_optimizer = move_optimizer
        self.route_net      = route_net
        self.route_optimizer= route_optimizer
        self.device         = device

        self.gamma        = gamma
        self.lam          = lam
        self.ppo_epochs   = ppo_epochs
        self.ppo_clip     = ppo_clip
        self.entropy_coef = entropy_coef
        self.value_coef   = value_coef

        # one movement trajectory buffer per relay agent
        self.move_bufs  = {}
        # one routing trajectory buffer per agent (all agents can route)
        self.route_bufs = {}
        # holds (obs, action, logprob, value) between pick and give for routing
        self.route_pending = {}

    # ── MOVEMENT ──────────────────────────────────────────────────────────────

    def _get_move_buf(self, agent_idx):
        if agent_idx not in self.move_bufs:
            self.move_bufs[agent_idx] = PPOTrajectoryBuffer()
        return self.move_bufs[agent_idx]

    def _get_route_buf(self, agent_idx):
        if agent_idx not in self.route_bufs:
            self.route_bufs[agent_idx] = PPOTrajectoryBuffer()
        return self.route_bufs[agent_idx]

    def pick_move(self, agent_idx, obs):
        obs_t  = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
        action, logprob, _, value = self.move_net.get_action(obs_t)
        # stash until reward arrives
        self._get_move_buf(agent_idx)._pending = (
            obs, action.item(), logprob.item(), value.item()
        )
        return action.item()

    def give_move_reward(self, agent_idx, reward, done=False):
        buf = self._get_move_buf(agent_idx)
        if not hasattr(buf, '_pending'):
            return
        obs, action, logprob, value = buf._pending
        buf.store(obs, action, reward, logprob, value, float(done))
        del buf._pending

    def add_delivery_bonus(self, agent_idx, bonus):
        """Add delivery bonus to the most recent reward in the movement
        trajectory. This couples positioning to packet success."""
        buf = self._get_move_buf(agent_idx)
        if len(buf.rewards) > 0:
            buf.rewards[-1] += bonus

    def ppo_move_update(self, relay_agents):
        all_obs, all_actions, all_returns, all_advantages, all_logprobs = [], [], [], [], []

        for i in relay_agents:
            buf = self._get_move_buf(i)
            if len(buf) == 0:
                continue

            advantages, returns = [], []
            gae        = 0.0
            next_value = 0.0

            for t in reversed(range(len(buf.rewards))):
                if buf.dones[t]:
                    next_value = 0.0
                    gae        = 0.0
                delta = buf.rewards[t] + self.gamma * next_value - buf.values[t]
                gae   = delta + self.gamma * self.lam * gae
                advantages.insert(0, gae)
                returns.insert(0, gae + buf.values[t])
                next_value = buf.values[t]

            all_obs.extend(buf.obs)
            all_actions.extend(buf.actions)
            all_returns.extend(returns)
            all_advantages.extend(advantages)
            all_logprobs.extend(buf.logprobs)
            buf.clear()

        if not all_obs:
            return

        self._ppo_update(
            self.move_net, self.move_optimizer,
            all_obs, all_actions, all_returns, all_advantages, all_logprobs,
        )

    # ── ROUTING ───────────────────────────────────────────────────────────────

    def pick_next_hop(self, agent_idx, neighbors, obs):
        if not neighbors:
            return None

        obs_t  = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
        action, logprob, value = self.route_net.get_action(obs_t, len(neighbors))
        self.route_pending[agent_idx] = (
            obs, action.item(), logprob.item(), value.item(), len(neighbors)
        )
        return neighbors[action.item()]

    def give_route_reward(self, agent_idx, reward, done=False):
        if agent_idx not in self.route_pending:
            return
        obs, action, logprob, value, _ = self.route_pending.pop(agent_idx)
        # each routing decision is a single-step episode — no bootstrapping
        self._get_route_buf(agent_idx).store(
            obs, action, reward, logprob, value, done=1.0
        )

    def ppo_route_update(self):
        all_obs, all_actions, all_returns, all_advantages, all_logprobs = [], [], [], [], []

        for buf in self.route_bufs.values():
            if len(buf) == 0:
                continue
            for t in range(len(buf.rewards)):
                adv = buf.rewards[t] - buf.values[t]
                all_obs.append(buf.obs[t])
                all_actions.append(buf.actions[t])
                all_returns.append(buf.rewards[t])
                all_advantages.append(adv)
                all_logprobs.append(buf.logprobs[t])
            buf.clear()

        # need at least 2 samples to compute a meaningful std for normalisation
        if len(all_obs) < 2:
            return

        self._ppo_update(
            self.route_net, self.route_optimizer,
            all_obs, all_actions, all_returns, all_advantages, all_logprobs,
        )

    # ── SHARED PPO UPDATE ─────────────────────────────────────────────────────

    def _ppo_update(self, network, optimizer,
                    all_obs, all_actions, all_returns, all_advantages, all_logprobs):

        obs_t     = torch.FloatTensor(np.array(all_obs)).to(self.device)
        actions_t = torch.LongTensor(all_actions).to(self.device)
        returns_t = torch.FloatTensor(all_returns).to(self.device)
        old_lp_t  = torch.FloatTensor(all_logprobs).to(self.device)

        adv_t = torch.FloatTensor(all_advantages).to(self.device)
        # FIX 1: use max(std, 1e-4) so near-identical advantages don't produce
        # astronomically large normalised values that blow up gradients
        adv_std = max(adv_t.std().item(), 1e-4)
        adv_t   = (adv_t - adv_t.mean()) / adv_std

        for _ in range(self.ppo_epochs):
            action_probs, values = network(obs_t)

            # guard against NaN — skip epoch if detected
            if torch.isnan(action_probs).any():
                print("WARNING: NaN detected in action probs, skipping PPO epoch")
                break

            dist    = Categorical(probs=action_probs)
            new_lp  = dist.log_prob(actions_t)

            ratio = (new_lp - old_lp_t).exp()
            ratio = torch.clamp(ratio, 0.0, 10.0)
            surr1 = ratio * adv_t
            surr2 = torch.clamp(ratio, 1 - self.ppo_clip, 1 + self.ppo_clip) * adv_t

            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss  = F.mse_loss(values.squeeze(), returns_t)
            # no entropy term — matches assign3, simpler and more stable
            loss        = policy_loss + self.value_coef * value_loss

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(network.parameters(), 0.3)
            optimizer.step()


# ── SETUP ─────────────────────────────────────────────────────────────────────
dataset = EnvironmentDataset(20)
env     = GridWorldEnv(dataset, num_relays=3, comm_range=6)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

move_net        = PPOMoveNetwork(env.window_size).to(device)
move_optimizer  = optim.Adam(move_net.parameters(), lr=3e-4)

route_net       = PPORouteNetwork(env.window_size).to(device)
route_optimizer = optim.Adam(route_net.parameters(), lr=1e-4)  # lower lr — sparse signal

start_episode  = 0
reward_history = []

version   = 3
save_path = f"gridworld_ppo_v{version}.pth"

os.makedirs("SavePoints", exist_ok=True)

full_path = os.path.join("SavePoints", save_path)
if os.path.exists(full_path):
    start_episode, reward_history = load_checkpoint(
        move_net, move_optimizer,
        route_net, route_optimizer,
        save_path, device
    )
else:
    print("Starting new training")

controller = Controller(
    move_net, move_optimizer,
    route_net, route_optimizer,
    device,
    gamma=0.99, lam=0.95,
    ppo_epochs=4, ppo_clip=0.2,
    entropy_coef=0.01, value_coef=0.5,
)

episodes = 1


# ── TRAINING LOOP ─────────────────────────────────────────────────────────────
if __name__ == "__main__":

    os.makedirs("Logs", exist_ok=True)
    _log_path   = f"Logs/metrics_ppo_v{version}.csv"
    _csv_file   = open(_log_path, "w", newline="")
    _csv_writer = csv.DictWriter(_csv_file, fieldnames=[
        "episode", "avg_reward_100", "ep_reward",
        "psr", "avg_rtt", "link_breaks", "link_formations",
        "total_delivered", "total_dropped", "total_sent", "success",
    ])
    _csv_writer.writeheader()
    print(f"Logging metrics to {_log_path}")

    total_successes = 0

    for episode in range(start_episode, episodes):
        obs_list, _ = env.reset()
        ep_reward   = 0.0

        env.send_packet(env._src_idx, env._dst_idx, controller)

        for step in range(env.max_steps):

            actions = [4, 4]
            for i in env.RELAYS:
                actions.append(controller.pick_move(i, obs_list[i]))

            next_obs_list, rewards, terminated, truncated, info = env.step(actions)

            done = truncated or all(terminated)
            for i in env.RELAYS:
                controller.give_move_reward(i, rewards[i], done=done)
                ep_reward += rewards[i]

            env.transmit()
            env.process_in_flight()
            env.process_received(controller)
            env.check_timeouts(controller)

            if not env.in_flight and not any(env.send_queues):
                env.send_packet(env._src_idx, env._dst_idx, controller)

            obs_list = next_obs_list

            if truncated:
                break

        # update both networks once per episode from their full trajectories
        controller.ppo_move_update(env.RELAYS)
        controller.ppo_route_update()

        reward_history.append(ep_reward)

        if env.total_delivered > 0:
            total_successes += 1

        _total_pkts = env.total_delivered + env.total_dropped
        _csv_writer.writerow({
            "episode":         episode + 1,
            "avg_reward_100":  round(float(np.mean(reward_history[-100:])), 4),
            "ep_reward":       round(ep_reward, 4),
            "psr":             round(env.total_delivered / _total_pkts, 4) if _total_pkts else 0.0,
            "avg_rtt":         round(float(np.mean(env.rtts)), 4) if env.rtts else 0.0,
            "link_breaks":     env.link_breaks,
            "link_formations": env.link_formations,
            "total_delivered": env.total_delivered,
            "total_dropped":   env.total_dropped,
            "total_sent":      env.total_sent,
            "success":         int(env.total_delivered > 0),
        })
        _csv_file.flush()

        if (episode + 1) % 100 == 0:
            avg_reward   = np.mean(reward_history[-100:])
            success_rate = total_successes / (episode + 1)
            total        = env.total_delivered + env.total_dropped
            psr          = env.total_delivered / total if total else 0
            avg_rtt      = np.mean(env.rtts) if env.rtts else 0

            print(
                f"Ep {episode+1:4d} | "
                f"AvgReward={avg_reward:7.3f} | PSR={psr:.2f} | "
                f"RTT={avg_rtt:.2f} | LinkBreaks={env.link_breaks} | "
                f"SuccessRate={success_rate:.2f}"
            )
            save_checkpoint(
                move_net, move_optimizer,
                route_net, route_optimizer,
                episode + 1, reward_history, save_path,
            )

    _csv_file.close()

    _summary = {
        "total_episodes":       episodes - start_episode,
        "total_successes":      total_successes,
        "overall_success_rate": round(total_successes / max(1, episodes - start_episode), 4),
        "mean_ep_reward":       round(float(np.mean(reward_history)), 4),
    }
    with open(f"Logs/summary_ppo_v{version}.json", "w") as _f:
        json.dump(_summary, _f, indent=2)
    print(f"Metrics saved. Summary: {_summary}")


    def visualize_episode(env, controller):
        obs_list, _ = env.reset()
        env.send_packet(env._src_idx, env._dst_idx, controller)

        rec_positions = []
        rec_links     = []
        rec_hud       = []

        for _ in range(env.max_steps):

            pos_snapshot = np.array(
                [loc.copy() for loc in env._agent_locations], dtype=np.int32)
            rec_positions.append(pos_snapshot)

            edges = []
            drawn = set()
            for i in range(env.num_agents):
                for j in env.get_neighbors(i):
                    key = (min(i, j), max(i, j))
                    if key not in drawn:
                        drawn.add(key)
                        edges.append(key)
            rec_links.append(edges)

            total_pkts = env.total_delivered + env.total_dropped
            psr        = env.total_delivered / total_pkts if total_pkts else 0.0
            rec_hud.append(
                f"Step {env.current_step:>3}/{env.max_steps}   "
                f"PSR: {psr:.2f}   "
                f"Delivered: {env.total_delivered}   "
                f"Dropped: {env.total_dropped}"
            )

            # greedy argmax during visualization — no stochastic sampling
            actions = [4, 4]
            for i in env.RELAYS:
                obs_t = torch.FloatTensor(obs_list[i]).unsqueeze(0).to(device)
                with torch.no_grad():
                    action_probs, _ = move_net(obs_t)
                actions.append(action_probs.argmax().item())

            next_obs_list, _, _, truncated, _ = env.step(actions)

            env.transmit()
            env.process_in_flight()
            env.process_received(controller)
            env.check_timeouts(controller)

            if not env.in_flight and not any(env.send_queues):
                env.send_packet(env._src_idx, env._dst_idx, controller)

            obs_list = next_obs_list
            if truncated:
                break

        replay_path = f"Logs/replay_ppo_v{version}.npz"
        np.savez(
            replay_path,
            obstacle_mask   = env._obstacle_mask,
            agent_positions = np.array(rec_positions, dtype=np.int32),
            links           = np.array(rec_links,     dtype=object),
            hud             = np.array(rec_hud,       dtype=object),
            src_idx         = env._src_idx,
            dst_idx         = env._dst_idx,
            comm_range      = env.comm_range,
            num_agents      = env.num_agents,
            grid_size       = env.size,
        )
        print(f"Replay saved → {replay_path}  ({len(rec_positions)} steps)")
        print("Run  python visualise.py  to watch the episode.")

    visualize_episode(env, controller)