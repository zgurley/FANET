import os
import random
from collections import deque

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from gymnasium import spaces

import matplotlib.pyplot as plt
import matplotlib.animation as animation

import sys
import csv
import json
import time

random.seed(0)
np.random.seed(0)
torch.manual_seed(0)

REWARD_DELIVERY = 10
REWARD_DROP = -2
REWARD_CONNECTED = 2
REWARD_ISOLATED = -0.5
REWARD_HOP = +0.5

MAX_NEIGHBORS = 5
MOVEMENT_ACTIONS = 5
ROUTING_ACTIONS = MAX_NEIGHBORS

RUN_PRESETS = {
    "randmove_randroute": {
        "run_name": "randmove_randroute",
        "movement_mode": "random",
        "routing_mode": "random",
        "comm_range": 6,
        "episodes": 10,
    },
    "randmove_greedy": {
        "run_name": "randmove_greedy",
        "movement_mode": "random",
        "routing_mode": "greedy",
        "comm_range": 6,
        "episodes": 10,
    },
    "randmove_shortest": {
        "run_name": "randmove_shortest",
        "movement_mode": "random",
        "routing_mode": "shortest_path",
        "comm_range": 6,
        "episodes": 10,
    },
    "rlmove_rlroute": {
        "run_name": "rlmove_rlroute",
        "movement_mode": "rl",
        "routing_mode": "rl",
        "comm_range": 6,
        "episodes": 10,
    },
}

class EnvironmentDataset:

    def __init__(self, grid_size, base_path="Environments"):
        file_path = os.path.join(
            base_path,
            f"Environment_{grid_size}.npz"
        )

        data = np.load(file_path)

        self.obstacles = data["obstacles"]
        # self.agents = data["agents"]
        self.targets = data["targets"]

        self.num_envs = self.obstacles.shape[0]
        self.grid_size = grid_size

    def sample(self):
        idx = np.random.randint(0, self.num_envs)

        return (
            self.obstacles[idx],
            # self.agents[idx],
            self.targets[idx]
        )
    
class Packet:
    def __init__(self, src_idx, dst_idx, seq, created_time):
        self.src_idx = src_idx
        self.dst_idx = dst_idx
        self.seq = seq
        self.created_time = created_time
        self.hops = 0
        self.is_ack = False
        self.visited = {src_idx}
    

class GridWorldEnv(gym.Env):

    def __init__(self, dataset, num_agents = 5, comm_range = 3, R = 3, max_steps = 200, render_mode=None, movement_mode="rl", routing_mode="rl",):
        super().__init__()

        self.dataset = dataset
        self.size = dataset.grid_size

        self.R = R
        self.window_size = 2 * R + 1

        self.max_steps = max_steps

        self.num_agents = num_agents
        self.comm_range = comm_range
        self.render_mode  = render_mode

        self.movement_mode = movement_mode
        self.routing_mode = routing_mode

        self._action_to_direction = {
            0: np.array([-1,  0]),  # up
            1: np.array([ 1,  0]),  # down
            2: np.array([ 0, -1]),  # left
            3: np.array([ 0,  1]),  # right
            4: np.array([ 0,  0]),  # hover
        }

        self.observation_space = spaces.Box(
            low = 0.0,
            high = 1.0,
            shape = (4, self.window_size, self.window_size),
            dtype = np.float32
        )


        # Rendering
        self._fig = None
        self._ax  = None
        self._im  = None

        self.action_space = spaces.Discrete(5)

        self.link_breaks = 0
        self.link_formations = 0

        self.total_sent = 0
        self.total_delivered = 0
        self.total_dropped = 0
        self.rtts = []

        self.total_packets_created = 0
        self.total_transmissions = 0
        self.delivered_hops = []

        self.send_queues = []
        for _ in range(num_agents):
            self.send_queues.append([])

        self.recv_queues = []
        for _ in range(num_agents):
            self.recv_queues.append([])

        self.unacked = []
        for _ in range(num_agents):
            self.unacked.append({})

        self.seq_nums = []
        for _ in range(num_agents):
            self.seq_nums.append(0)

        self.in_flight = []

    def link(self, i, j):
        a = self._agent_locations[i]
        b = self._agent_locations[j]
        return np.linalg.norm(a - b) <= self.comm_range

    def get_neighbors(self, agent_idx):
        return [j for j in range(self.num_agents)
                if j != agent_idx and self.link(agent_idx, j)]


    # def _get_obs(self):

    #     obs = np.zeros((3, self.window_size, self.window_size), dtype=np.float32)
    #     ax, ay = self._agent_location

    #     for dx in range(-self.R, self.R + 1):
    #         for dy in range(-self.R, self.R + 1):

    #             gx = ax + dx
    #             gy = ay + dy

    #             wx = dx + self.R
    #             wy = dy + self.R

    #             # Treat out-of-bounds as wall
    #             if gx < 0 or gx >= self.size or gy < 0 or gy >= self.size:
    #                 obs[0, wx, wy] = 1.0
    #                 continue

    #             # Obstacles
    #             if self._obstacle_mask[gx, gy]:
    #                 obs[0, wx, wy] = 1.0

    #             # Agent
    #             if gx == ax and gy == ay:
    #                 obs[1, wx, wy] = 1.0

    #             # Target
    #             if gx == self._target_location[0] and gy == self._target_location[1]:
    #                 obs[2, wx, wy] = 1.0

    #     return obs

    def _get_obs(self, agent_idx):
        obs = np.zeros((4, self.window_size, self.window_size), dtype=np.float32)
        ax, ay = self._agent_locations[agent_idx]

        for dx in range(-self.R, self.R + 1):
            for dy in range(-self.R, self.R + 1):
                gx = ax + dx
                gy = ay + dy

                wx = dx + self.R
                wy = dy + self.R

                if gx < 0 or gx >= self.size or gy < 0 or gy >= self.size:
                    obs[0, wx, wy] = 1.0    # out-of-bounds → wall
                    continue

                if self._obstacle_mask[gx, gy]:
                    obs[0, wx, wy] = 1.0    # obstacle

                if gx == ax and gy == ay:
                    obs[1, wx, wy] = 1.0    # self

        # Ch 2 — packet destination agent position (if within window)
        dx2 = self._agent_locations[self._dst_idx][0] - ax + self.R
        dy2 = self._agent_locations[self._dst_idx][1] - ay + self.R

        if 0 <= dx2 < self.window_size and 0 <= dy2 < self.window_size:
            obs[2, dx2, dy2] = 1.0

        # Ch 3 — neighbor agents in comm range (if within window)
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
            "link_breaks": self.link_breaks,
            "link_formations": self.link_formations,
            "delivered": self.total_delivered,
            "dropped": self.total_dropped,
        }


    # def reset(self, seed=None, options=None):
    #     super().reset(seed=seed)

    #     # O(1) sampling
    #     obstacle_mask, agent_pos, target_pos = self.dataset.sample()

    #     self._obstacle_mask = obstacle_mask
    #     self._agent_location = agent_pos.copy()
    #     self._target_location = target_pos.copy()
    #     self.current_step = 0

    #     return self._get_obs(), self._get_info()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        obstacle_mask, _ = self.dataset.sample()
        self._obstacle_mask = obstacle_mask

        self._agent_locations = []
        occupied = set()

        while True:
            pos = np.random.randint(0, self.size, size=2)
            key = tuple(pos)
            if not obstacle_mask[pos[0], pos[1]]:
                occupied.add(key)
                self._agent_locations.append(pos.copy())
                break

        # place dst randomly, must be at least half the grid away from src
        while True:
            pos = np.random.randint(0, self.size, size=2)
            key = tuple(pos)
            dist = np.linalg.norm(pos - self._agent_locations[0])
            if not obstacle_mask[pos[0], pos[1]] and key not in occupied and dist >= self.size // 4:
                occupied.add(key)
                self._agent_locations.append(pos.copy())
                break

        for _ in range(self.num_agents - 2):
            while True:
                pos = np.random.randint(0, self.size, size=2)
                key = tuple(pos)
                if not obstacle_mask[pos[0], pos[1]] and key not in occupied:
                    occupied.add(key)
                    self._agent_locations.append(pos.copy())
                    break

        self._src_idx = 0
        self._dst_idx = 1

        self.current_step = 0
        self.link_breaks = 0
        self.link_formations = 0
        self.total_sent = 0
        self.total_delivered = 0
        self.total_dropped = 0
        self.rtts = []
        self.in_flight = []

        self.total_packets_created = 0
        self.total_transmissions = 0
        self.delivered_hops = []

        self.send_queues = []
        for _ in range(self.num_agents):
            self.send_queues.append([])

        self.recv_queues = []
        for _ in range(self.num_agents):
            self.recv_queues.append([])

        self.unacked = []
        for _ in range(self.num_agents):
            self.unacked.append({})

        self.seq_nums = []
        for _ in range(self.num_agents):
            self.seq_nums.append(0)

        return self._get_all_obs(), self._get_info()

    def step(self, actions):
        prev_neighbors = [set(self.get_neighbors(i)) for i in range(self.num_agents)]

        rewards = [0.0] * self.num_agents

        for i, action in enumerate(actions):
            if i == self._src_idx or i == self._dst_idx:
                continue

            # 🔧 CHANGE: penalize hovering
            if action == 4:
                rewards[i] -= 0.1

            direction = self._action_to_direction[action]
            new_position = np.clip(self._agent_locations[i] + direction, 0, self.size - 1)

            if not self._obstacle_mask[new_position[0], new_position[1]]:
                self._agent_locations[i] = new_position


        # positioning reward — outside the action loop
        src_pos = self._agent_locations[self._src_idx]
        dst_pos = self._agent_locations[self._dst_idx]
        full_dist = np.linalg.norm(dst_pos - src_pos)

        for j in range(self.num_agents):
            if j == self._src_idx or j == self._dst_idx:
                continue

            pos = self._agent_locations[j]
            d_to_src = np.linalg.norm(pos - src_pos)
            d_to_dst = np.linalg.norm(pos - dst_pos)

            # continuous progress reward
            progress = (full_dist - (d_to_src + d_to_dst)) / (full_dist + 1e-6)
            rewards[j] += progress * 2.0

        # connectivity rewards
        for i in range(self.num_agents):
            if i == self._src_idx or i == self._dst_idx:
                continue

            curr_neighbors = set(self.get_neighbors(i))
            self.link_breaks += len(prev_neighbors[i] - curr_neighbors)
            self.link_formations += len(curr_neighbors - prev_neighbors[i])

            if len(curr_neighbors) == 0:
                rewards[i] += REWARD_ISOLATED
            rewards[i] += 0.3 * len(curr_neighbors)

        self.current_step += 1
        truncated = self.current_step >= self.max_steps
        terminated = [False] * self.num_agents

        return self._get_all_obs(), rewards, terminated, truncated, self._get_info()
    

    def send_packet(self, src_idx, dst_idx, controller=None):
        pkt = Packet(src_idx, dst_idx, self.seq_nums[src_idx], self.current_step)
        self.unacked[src_idx][pkt.seq] = (pkt, self.current_step, 0)
        self.seq_nums[src_idx] += 1
        self.total_sent += 1

        next_hop = self.select_next_hop(src_idx, pkt, controller)

        if next_hop is not None:
            self.send_queues[src_idx].append((pkt, next_hop))
        else:
            self.total_dropped += 1
            if controller is not None and self.routing_mode == "rl":
                next_obs = self._get_obs(src_idx)
                controller.give_route_reward(src_idx, REWARD_DROP, next_obs, done=True)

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

    def process_received(self, controller=None):
        for i in range(self.num_agents):
            new_packets = []

            for pkt in self.recv_queues[i]:

                if pkt.dst_idx == i:

                    if not pkt.is_ack:
                        ack = Packet(i, pkt.src_idx, pkt.seq, self.current_step)
                        ack.is_ack = True

                        next_hop = self.select_next_hop(i, ack, controller)

                        if next_hop is not None:
                            new_packets.append((ack, next_hop))
                            if controller is not None and self.routing_mode == "rl":
                                next_obs = self._get_obs(i)
                                controller.give_route_reward(i, REWARD_HOP, next_obs, done=False)
                        else:
                            self.total_dropped += 1
                            if controller is not None and self.routing_mode == "rl":
                                next_obs = self._get_obs(i)
                                controller.give_route_reward(i, REWARD_DROP, next_obs, done=True)

                    else:
                        src = pkt.dst_idx

                        if pkt.seq in self.unacked[src]:
                            if controller is not None and self.movement_mode == "rl":
                                for j in range(self.num_agents):
                                    if j != self._src_idx and j != self._dst_idx:
                                        next_obs_j = self._get_obs(j)
                                        controller.give_move_reward(j, REWARD_DELIVERY, next_obs_j, done=True)

                            rtt = self.current_step - self.unacked[src][pkt.seq][1]
                            self.rtts.append(rtt)
                            self.total_delivered += 1

                            if controller is not None and self.routing_mode == "rl":
                                next_obs = self._get_obs(i)
                                controller.give_route_reward(i, REWARD_DELIVERY, next_obs, done=True)

                            del self.unacked[src][pkt.seq]

                else:
                    if i in pkt.visited:
                        self.total_dropped += 1

                        if controller is not None and self.routing_mode == "rl":
                            next_obs = self._get_obs(i)
                            controller.give_route_reward(i, REWARD_DROP, next_obs, done=True)

                        if controller is not None and self.movement_mode == "rl":
                            for j in range(self.num_agents):
                                if j != self._src_idx and j != self._dst_idx:
                                    next_obs_j = self._get_obs(j)
                                    controller.give_move_reward(j, REWARD_DROP, next_obs_j, done=True)

                        continue

                    pkt.visited.add(i)
                    pkt.hops += 1

                    next_hop = self.select_next_hop(i, pkt, controller)

                    if next_hop is not None:
                        new_packets.append((pkt, next_hop))
                        if controller is not None and self.routing_mode == "rl":
                            next_obs = self._get_obs(i)
                            controller.give_route_reward(i, REWARD_HOP, next_obs, done=False)
                    else:
                        self.total_dropped += 1
                        if controller is not None and self.routing_mode == "rl":
                            next_obs = self._get_obs(i)
                            controller.give_route_reward(i, REWARD_DROP, next_obs, done=True)

            self.recv_queues[i] = []
            self.send_queues[i].extend(new_packets)

    def check_timeouts(self, controller=None, timeout=10, max_retries=3):
        for i in range(self.num_agents):
            for seq in list(self.unacked[i].keys()):
                pkt, send_time, retries = self.unacked[i][seq]
                if self.current_step - send_time > timeout:
                    if retries >= max_retries:
                        self.total_dropped += 1
                        del self.unacked[i][seq]
                        continue

                    pkt.visited = {i}
                    next_hop = self.select_next_hop(i, pkt, controller)

                    if next_hop is not None:
                        self.send_queues[i].append((pkt, next_hop))
                    else:
                        self.total_dropped += 1
                        if controller is not None and self.routing_mode == "rl":
                            next_obs = self._get_obs(i)
                            controller.give_route_reward(i, REWARD_DROP, next_obs, done=True)

                    self.unacked[i][seq] = (pkt, self.current_step, retries + 1)


    def render(self):
        grid = np.full((self.size, self.size), ".", dtype=str)

        for ox, oy in np.argwhere(self._obstacle_mask):
            grid[ox, oy] = "#"

        for i, loc in enumerate(self._agent_locations):
            grid[loc[0], loc[1]] = str(i)

        print("\n".join(" ".join(row) for row in grid))
        print()

    def random_movement_actions(self):
        actions = []

        for i in range(self.num_agents):
            if i == self._src_idx or i == self._dst_idx:
                actions.append(4)  # This ensures source and destination drones don't move, just like the step() method
            else:
                actions.append(np.random.randint(0, MOVEMENT_ACTIONS))

        return actions

    def select_movement_actions(self, obs_list, controller=None):
        if self.movement_mode == "random":
            return self.random_movement_actions()

        if self.movement_mode == "rl":
            if controller is None:
                raise ValueError("RL movement requires a controller.")

            actions = []
            for i in range(self.num_agents):
                if i == self._src_idx or i == self._dst_idx:
                    actions.append(4)
                else:
                    actions.append(controller.pick_move(i, obs_list[i]))
            return actions

        raise ValueError(f"Unknown movement mode: {self.movement_mode}")

    def get_valid_routing_neighbors(self, agent_idx, pkt):
        return [
            j for j in self.get_neighbors(agent_idx)
            if j not in pkt.visited
        ][:MAX_NEIGHBORS]


    def random_next_hop(self, agent_idx, pkt):
        neighbors = self.get_valid_routing_neighbors(agent_idx, pkt)
        if not neighbors:
            return None
        return random.choice(neighbors)


    def greedy_next_hop(self, agent_idx, pkt):
        neighbors = self.get_valid_routing_neighbors(agent_idx, pkt)
        if not neighbors:
            return None

        best = None
        best_dist = float("inf")
        for n in neighbors:
            dist = np.linalg.norm(
                self._agent_locations[n] - self._agent_locations[pkt.dst_idx]
            )
            if dist < best_dist:
                best_dist = dist
                best = n
        return best


    def shortest_path_next_hop(self, agent_idx, pkt):
        queue = deque([(agent_idx, [])])
        seen = {agent_idx}
        blocked = set(pkt.visited)

        while queue:
            node, path = queue.popleft()
            for neighbor in self.get_neighbors(node):
                if neighbor in seen:
                    continue
                if neighbor in blocked and neighbor != pkt.dst_idx:
                    continue

                new_path = path + [neighbor]
                if neighbor == pkt.dst_idx:
                    return new_path[0]

                seen.add(neighbor)
                queue.append((neighbor, new_path))

        return None


    def select_next_hop(self, agent_idx, pkt, controller=None):
        if self.routing_mode == "random":
            return self.random_next_hop(agent_idx, pkt)

        if self.routing_mode == "greedy":
            return self.greedy_next_hop(agent_idx, pkt)

        if self.routing_mode == "shortest_path":
            return self.shortest_path_next_hop(agent_idx, pkt)

        if self.routing_mode == "rl":
            if controller is None:
                raise ValueError("RL routing requires a controller.")

            neighbors = self.get_valid_routing_neighbors(agent_idx, pkt)
            if not neighbors:
                return None

            obs = self._get_obs(agent_idx)
            return controller.pick_next_hop(agent_idx, neighbors, obs)

        raise ValueError(f"Unknown routing mode: {self.routing_mode}")

class Combined_QNetwork(nn.Module):

    def __init__(self, window_size):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(4, 16, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU()
        )

        self.flatten_size = 32 * window_size * window_size

        self.shared_fc = nn.Sequential(
            nn.Linear(self.flatten_size, 128),
            nn.ReLU(),
        )

        self.movement_head = nn.Linear(128, MOVEMENT_ACTIONS)
        self.routing_head  = nn.Linear(128, ROUTING_ACTIONS)

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        x = self.shared_fc(x)
        return self.movement_head(x), self.routing_head(x)
    


class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
    
        return (
            torch.FloatTensor(np.array(states)),
            torch.LongTensor(np.array(actions)),
            torch.FloatTensor(np.array(rewards)),
            torch.FloatTensor(np.array(next_states)),
            torch.FloatTensor(np.array(dones)),
        )

    def __len__(self):
        return len(self.buffer)
    

# Saving function
def save_checkpoint(policy_net, target_net, optimizer, episode, epsilon, reward_history, path):
    checkpoint = {
        "episode": episode,
        "policy_state_dict": policy_net.state_dict(),
        "target_state_dict": target_net.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epsilon": epsilon,
        "reward_history": reward_history,
    }

    torch.save(checkpoint, os.path.join("SavePoints", path))
    print(f"Checkpoint saved to SavePoints/{path}")




def load_checkpoint(policy_net, target_net, optimizer, path, device):

    checkpoint = torch.load(
        os.path.join("SavePoints", path),
        map_location=device
    )

    policy_net.load_state_dict(checkpoint["policy_state_dict"])
    target_net.load_state_dict(checkpoint["target_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    episode = checkpoint["episode"]
    epsilon = checkpoint["epsilon"]
    reward_history = checkpoint["reward_history"]

    print(f"Checkpoint loaded from SavePoints/{path}")

    return episode, epsilon, reward_history


class CombinedController:

    def __init__(self, policy_net, target_net, optimizer,
                 move_buffer, route_buffer,
                 epsilon, device,
                 gamma=0.99, batch_size=64,
                 epsilon_min=0.1, epsilon_decay=0.999,
                 target_update=10):

        self.policy = policy_net
        self.target = target_net
        self.optimizer = optimizer
        self.move_buffer = move_buffer
        self.route_buffer = route_buffer
        self.epsilon = epsilon
        self.device = device
        self.gamma = gamma
        self.batch_size = batch_size
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.target_update = target_update
        self.steps = 0

        self.move_last  = {}
        self.route_last = {}

    def pick_move(self, agent_idx, obs):
        if random.random() < self.epsilon:
            action = random.randint(0, MOVEMENT_ACTIONS - 1)
        else:
            with torch.no_grad():
                move_q, _ = self.policy(
                    torch.FloatTensor(obs).unsqueeze(0).to(self.device))
                action = move_q.argmax().item()

        self.move_last[agent_idx] = (obs, action)
        return action

    def give_move_reward(self, agent_idx, reward_val, next_obs, done=False):
        if agent_idx not in self.move_last:
            return
        obs, action = self.move_last.pop(agent_idx)
        self.move_buffer.push(obs, action, reward_val, next_obs, float(done))
        self._train_move()

    def pick_next_hop(self, agent_idx, neighbors, obs):
        if not neighbors:
            return None

        if random.random() < self.epsilon:
            action = random.randint(0, len(neighbors) - 1)
        else:
            with torch.no_grad():
                _, route_q = self.policy(
                    torch.FloatTensor(obs).unsqueeze(0).to(self.device))
                action = route_q[0, :len(neighbors)].argmax().item()

        self.route_last[agent_idx] = (obs, action, neighbors)
        return neighbors[action]

    def give_route_reward(self, agent_idx, reward_val, next_obs, done=False):
        if agent_idx not in self.route_last:
            return

        obs, action, _ = self.route_last.pop(agent_idx)
        self.route_buffer.push(obs, action, reward_val, next_obs, float(done))

        self._train_route()

    def _train_move(self):
        if len(self.move_buffer) < self.batch_size:
            return
        states, actions, rewards, next_states, dones = self.move_buffer.sample(self.batch_size)
        states, actions, rewards, next_states, dones = (
            states.to(self.device),  actions.to(self.device),
            rewards.to(self.device), next_states.to(self.device),
            dones.to(self.device),
        )
        move_q, _ = self.policy(states)
        q_values  = move_q.gather(1, actions.unsqueeze(1)).squeeze()
        with torch.no_grad():
            move_tq, _ = self.target(next_states)
            td_targets  = rewards + self.gamma * move_tq.max(1)[0] * (1 - dones)
        loss = F.mse_loss(q_values, td_targets)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def _train_route(self):
        if len(self.route_buffer) < self.batch_size:
            return
        states, actions, rewards, next_states, dones = self.route_buffer.sample(self.batch_size)
        states, actions, rewards, next_states, dones = (
            states.to(self.device),  actions.to(self.device),
            rewards.to(self.device), next_states.to(self.device),
            dones.to(self.device),
        )
        _, route_q = self.policy(states)
        q_values   = route_q.gather(1, actions.unsqueeze(1)).squeeze()
        with torch.no_grad():
            _, route_tq = self.target(next_states)
            td_targets = rewards + self.gamma * route_tq.max(1)[0] * (1 - dones)
        loss = F.mse_loss(q_values, td_targets)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        self.steps  += 1
        if self.steps % self.target_update == 0:
            self.target.load_state_dict(self.policy.state_dict())


dataset = EnvironmentDataset(20)
# env = GridWorldEnv(dataset, num_agents=5, comm_range=6, movement_mode="random", routing_mode="random")
# env = GridWorldEnv(dataset, num_agents=5, comm_range=6, movement_mode="random", routing_mode="greedy")
# env = GridWorldEnv(dataset, num_agents=5, comm_range=6, movement_mode="random", routing_mode="shortest_path")
# env = GridWorldEnv(dataset, num_agents=5, comm_range=6, movement_mode="rl", routing_mode="rl")
# RUN_CONFIG = {
#     "run_name": "randmove_randroute",
#     "movement_mode": "random",
#     "routing_mode": "random",
#     "comm_range": 6,
#     "episodes": 1000,
# }
# RUN_CONFIG = RUN_PRESETS["randmove_randroute"]
preset_name = sys.argv[1] if len(sys.argv) > 1 else "randmove_randroute"
RUN_CONFIG = RUN_PRESETS[preset_name]

env = GridWorldEnv(
    dataset,
    num_agents=5,
    comm_range=RUN_CONFIG["comm_range"],
    movement_mode=RUN_CONFIG["movement_mode"],
    routing_mode=RUN_CONFIG["routing_mode"],
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

action_dim = env.action_space.n

policy_net = Combined_QNetwork(env.window_size).to(device)
target_net = Combined_QNetwork(env.window_size).to(device)

target_net.load_state_dict(policy_net.state_dict())

optimizer = optim.Adam(policy_net.parameters(), lr=1e-3)
move_buffer  = ReplayBuffer(10000)
route_buffer = ReplayBuffer(10000)

gamma = 0.99
batch_size = 64
epsilon = 1.0
epsilon_decay = 0.999
epsilon_min = 0.1
target_update = 10

start_episode = 0
reward_history = []

# run_name = "randmove_randroute"
run_name = RUN_CONFIG["run_name"]
save_path = f"{run_name}.pth"
_log_path = f"Logs/{run_name}.csv"
summary_path = f"Logs/{run_name}_summary.json"
replay_path = f"Logs/{run_name}_replay.npz"

# Ensure SavePoints folder exists
os.makedirs("SavePoints", exist_ok=True)

# Load checkpoint if it exists
full_path = os.path.join("SavePoints", save_path)
if os.path.exists(full_path):
    start_episode, epsilon, reward_history = load_checkpoint(
        policy_net,
        target_net,
        optimizer,
        save_path,  # pass only the filename
        device
    )
    # start_episode = 0
    # epsilon = 1.0
    # print("Starting new training")
else:
    start_episode = 0
    epsilon = 1.0  # or your starting epsilon
    print("Starting new training")


controller = CombinedController(
    policy_net, target_net, optimizer,
    move_buffer, route_buffer,
    epsilon, device,
    gamma = gamma, batch_size = batch_size,
    epsilon_min = epsilon_min, epsilon_decay = epsilon_decay,
    target_update = target_update,
)

# episodes = 1000
episodes = RUN_CONFIG["episodes"]

if __name__ == "__main__":

    os.makedirs("Logs", exist_ok=True)
    #_log_path = f"Logs/metrics_v{run_name}.csv"
    _csv_file  = open(_log_path, "w", newline="")
    _csv_writer = csv.DictWriter(_csv_file, fieldnames=[
        "episode", "epsilon", "avg_reward_100", "ep_reward",
        "psr", "avg_rtt", "link_breaks", "link_formations",
        "total_delivered", "total_dropped", "total_sent", "success",
    ])
    _csv_writer.writeheader()
    print(f"Logging metrics to {_log_path}")


    total_successes = 0

    for episode in range(start_episode, episodes):
        obs_list, _ = env.reset()
        ep_reward = 0.0
        movement_controller = controller if env.movement_mode == "rl" else None
        routing_controller = controller if env.routing_mode == "rl" else None

        # send the first packet at the start of the episode
        #env.send_packet(env._src_idx, env._dst_idx, controller)
        env.send_packet(env._src_idx, env._dst_idx, routing_controller)

        for _ in range(env.max_steps):

            actions = env.select_movement_actions(obs_list, movement_controller)

            next_obs_list, rewards, terminated, truncated, info = env.step(actions)

            for i in range(env.num_agents):
                if i == env._src_idx or i == env._dst_idx:
                    continue
                ep_reward += rewards[i]
                if env.movement_mode == "rl":
                    controller.give_move_reward(i, rewards[i], next_obs_list[i])

            # packet lifecycle each step
            env.transmit()
            env.process_in_flight()
            # env.process_received(controller)
            # env.check_timeouts(controller)
            env.process_received(routing_controller)
            env.check_timeouts(routing_controller)

            # resend when no packets are active
            if not env.in_flight and not any(env.send_queues):
                #env.send_packet(env._src_idx, env._dst_idx, controller)
                env.send_packet(env._src_idx, env._dst_idx, routing_controller)

            obs_list = next_obs_list

            if truncated:
                break

        if env.movement_mode == "rl" or env.routing_mode == "rl":
            controller.decay_epsilon()
        reward_history.append(ep_reward)

        if env.total_delivered > 0:
            total_successes += 1

        _total_pkts = env.total_delivered + env.total_dropped
        _csv_writer.writerow({
            "episode":         episode + 1,
            "epsilon":         round(controller.epsilon, 5),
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

        if (episode + 1) % 1 == 0:
            avg_reward = np.mean(reward_history[-100:])
            success_rate = total_successes / (episode + 1)
            total = env.total_delivered + env.total_dropped
            psr = env.total_delivered / total if total else 0
            avg_rtt = np.mean(env.rtts) if env.rtts else 0

            print(
                f"Ep {episode+1:4d} | ε={controller.epsilon:.3f} | "
                f"AvgReward={avg_reward:7.3f} | PSR={psr:.2f} | "
                f"RTT={avg_rtt:.2f} | LinkBreaks={env.link_breaks} | "
                f"SuccessRate={success_rate:.2f}"
            )
            save_checkpoint(
                policy_net, target_net, optimizer,
                episode + 1, controller.epsilon, reward_history, save_path,
            )

    _csv_file.close()

    _summary = {
        "total_episodes":      episodes - start_episode,
        "total_successes":     total_successes,
        "overall_success_rate":round(total_successes / max(1, episodes - start_episode), 4),
        "final_epsilon":       round(controller.epsilon, 5),
        "mean_ep_reward":      round(float(np.mean(reward_history)), 4),
    }
    # with open(f"Logs/summary_v{run_name}.json", "w") as _f:
    with open(summary_path, "w") as _f:
        json.dump(_summary, _f, indent=2)
    print(f"Metrics saved. Summary: {_summary}") 


    def visualize_episode(env, controller):
        obs_list, _ = env.reset()
        movement_controller = controller if env.movement_mode == "rl" else None
        routing_controller = controller if env.routing_mode == "rl" else None

        old_epsilon = controller.epsilon
        controller.epsilon = 0.0

        env.send_packet(env._src_idx, env._dst_idx, routing_controller)

        rec_positions = []   # list of (num_agents, 2) arrays
        rec_links     = []   # list of edge-lists  [(i,j), ...]
        rec_hud       = []   # list of HUD strings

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
            psr = env.total_delivered / total_pkts if total_pkts else 0.0
            rec_hud.append(
                f"Step {env.current_step:>3}/{env.max_steps}   "
                f"PSR: {psr:.2f}   "
                f"Delivered: {env.total_delivered}   "
                f"Dropped: {env.total_dropped}"
            )

            # actions = env.select_movement_actions(obs_list, controller)
            actions = env.select_movement_actions(obs_list, movement_controller)
            next_obs_list, _, _, truncated, _ = env.step(actions)

            env.transmit()
            env.process_in_flight()
            # env.process_received(controller)
            # env.check_timeouts(controller)
            env.process_received(routing_controller)
            env.check_timeouts(routing_controller)

            if not env.in_flight and not any(env.send_queues):
                #env.send_packet(env._src_idx, env._dst_idx, controller)
                env.send_packet(env._src_idx, env._dst_idx, routing_controller)

            obs_list = next_obs_list
            if truncated:
                break

        # replay_path = f"Logs/replay_v{run_name}.npz"
        np.savez(
            replay_path,
            obstacle_mask  = env._obstacle_mask,
            agent_positions= np.array(rec_positions, dtype=np.int32),
            links          = np.array(rec_links,     dtype=object),
            hud            = np.array(rec_hud,       dtype=object),
            src_idx        = env._src_idx,
            dst_idx        = env._dst_idx,
            comm_range     = env.comm_range,
            num_agents     = env.num_agents,
            grid_size      = env.size,
        )
        print(f"Replay saved → {replay_path}  ({len(rec_positions)} steps)")
        print("Run  python visualise.py  to watch the episode.")
        controller.epsilon = old_epsilon

    visualize_episode(env, controller)