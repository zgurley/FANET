import csv
import json
import os
import random
import time
from collections import deque

import gymnasium as gym
import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from gymnasium import spaces

REWARD_DELIVERY = 10
REWARD_DROP = -2
REWARD_CONNECTED = 2
REWARD_ISOLATED = -0.5
REWARD_HOP = +0.5

MAX_NEIGHBORS = 5
MOVEMENT_ACTIONS = 5
ROUTING_ACTIONS = MAX_NEIGHBORS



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

    def __init__(self, dataset,num_agents = 5, comm_range = 3, R = 3, max_steps = 200, render_mode=None):
        super().__init__()

        self.dataset = dataset
        self.size = dataset.grid_size

        self.R = R
        self.window_size = 2 * R + 1

        self.max_steps = max_steps

        self.num_agents = num_agents
        self.comm_range = comm_range
        self.render_mode  = render_mode

        self._action_to_direction = {
            0: np.array([-1,  0]),  # up
            1: np.array([ 1,  0]),  # down
            2: np.array([ 0, -1]),  # left
            3: np.array([ 0,  1]),  # right
            4: np.array([ 0,  0]),  # hover
        }


        #   Ch 0: walls / out-of-bounds
        #   Ch 1: self
        #   Ch 2: destination agent position
        #   Ch 3: src agent — only if within comm range
        #   Ch 4: dst agent — only if within comm range
        #   Ch 5: regular relay neighbours
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(6, self.window_size, self.window_size),
            dtype=np.float32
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
    
    def is_connected(self):
        visited = set()
        stack = [self._src_idx]

        while stack:
            node = stack.pop()
            if node == self._dst_idx:
                return True
            for n in self.get_neighbors(node):
                if n not in visited:
                    visited.add(n)
                    stack.append(n)
        return False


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
        obs = np.zeros((6, self.window_size, self.window_size), dtype=np.float32)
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

         # Ch 3 — src agent, only if within comm range
        if self.link(agent_idx, self._src_idx):
            sx = self._agent_locations[self._src_idx][0] - ax + self.R
            sy = self._agent_locations[self._src_idx][1] - ay + self.R
            if 0 <= sx < self.window_size and 0 <= sy < self.window_size:
                obs[3, sx, sy] = 1.0

        # Ch 4 — dst agent, only if within comm range
        if self.link(agent_idx, self._dst_idx):
            dx4 = self._agent_locations[self._dst_idx][0] - ax + self.R
            dy4 = self._agent_locations[self._dst_idx][1] - ay + self.R
            if 0 <= dx4 < self.window_size and 0 <= dy4 < self.window_size:
                obs[4, dx4, dy4] = 1.0

        # Ch 5 — relay neighbours only (excludes src and dst)
        for j in range(self.num_agents):
            if j == agent_idx or j == self._src_idx or j == self._dst_idx:
                continue
            if not self.link(agent_idx, j):
                continue
            njx = self._agent_locations[j][0] - ax + self.R
            njy = self._agent_locations[j][1] - ay + self.R
            if 0 <= njx < self.window_size and 0 <= njy < self.window_size:
                obs[5, njx, njy] = 1.0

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

        self._prev_locations = [loc.copy() for loc in self._agent_locations]

        return self._get_all_obs(), self._get_info()

    def step(self, actions):
        prev_neighbors = [set(self.get_neighbors(i)) for i in range(self.num_agents)]

        rewards = [0.0] * self.num_agents

<<<<<<< HEAD

=======
>>>>>>> 36a429312447f10b0765e64750eed3eea45fc751
        if self.is_connected():
            for j in range(self.num_agents):
                if j != self._src_idx and j != self._dst_idx:
                    rewards[j] += 2.0

<<<<<<< HEAD

=======
>>>>>>> 36a429312447f10b0765e64750eed3eea45fc751
        self._prev_locations = [loc.copy() for loc in self._agent_locations]

        for i, action in enumerate(actions):
            if i == self._src_idx or i == self._dst_idx:
                continue

            # penalize hovering
            if action == 4:
                rewards[i] -= 0.5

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

            pos      = self._agent_locations[j]
            prev_pos = self._prev_locations[j]

            prev_d_to_src = np.linalg.norm(prev_pos - src_pos)
            prev_d_to_dst = np.linalg.norm(prev_pos - dst_pos)
            curr_d_to_src = np.linalg.norm(pos - src_pos)
            curr_d_to_dst = np.linalg.norm(pos - dst_pos)

            delta = (prev_d_to_src + prev_d_to_dst) - (curr_d_to_src + curr_d_to_dst)
            rewards[j] += delta * 0.5

        # connectivity rewards
        for i in range(self.num_agents):
            if i == self._src_idx or i == self._dst_idx:
                continue

            curr_neighbors = set(self.get_neighbors(i))
            self.link_breaks += len(prev_neighbors[i] - curr_neighbors)
            self.link_formations += len(curr_neighbors - prev_neighbors[i])

            if len(curr_neighbors) == 0:
                rewards[i] += REWARD_ISOLATED

            connected_to_src = self._src_idx in curr_neighbors
            connected_to_dst = self._dst_idx in curr_neighbors
            relay_neighbors  = [n for n in curr_neighbors if n != self._src_idx and n != self._dst_idx]

            if connected_to_src or connected_to_dst:
                # anchored to an endpoint — valuable position
                rewards[i] += 0.5
            if connected_to_src and relay_neighbors:
                # bridge: src-side anchor with relay chain continuing
                rewards[i] += 0.4
            if connected_to_dst and relay_neighbors:
                # bridge: dst-side anchor with relay chain continuing
                rewards[i] += 0.4
            if relay_neighbors:
                # baseline connectivity reward (scaled back from 0.3 * N)
                rewards[i] += 0.2 * len(relay_neighbors)
<<<<<<< HEAD

=======
>>>>>>> 36a429312447f10b0765e64750eed3eea45fc751
            if not connected_to_src and not connected_to_dst:
                rewards[i] -= 0.3
        self.current_step += 1
        truncated = self.current_step >= self.max_steps
        terminated = [False] * self.num_agents

        return self._get_all_obs(), rewards, terminated, truncated, self._get_info()
    

    def send_packet(self, src_idx, dst_idx, controller):
        pkt = Packet(src_idx, dst_idx, self.seq_nums[src_idx], self.current_step)
        self.unacked[src_idx][pkt.seq] = (pkt, self.current_step, 0)
        self.seq_nums[src_idx] += 1
        self.total_sent += 1

        obs = self._get_obs(src_idx)
        next_hop = controller.pick_next_hop(src_idx, self.get_neighbors(src_idx), obs)

        if next_hop is not None:
            self.send_queues[src_idx].append((pkt, next_hop))
        else:
            self.total_dropped += 1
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

    def process_received(self, controller):
        for i in range(self.num_agents):
            new_packets = []

            for pkt in self.recv_queues[i]:

                # DESTINATION REACHED
                if pkt.dst_idx == i:

                    if not pkt.is_ack:
                        # Send ACK back
                        ack = Packet(i, pkt.src_idx, pkt.seq, self.current_step)
                        ack.is_ack = True

                        obs = self._get_obs(i)
                        next_hop = controller.pick_next_hop(i, self.get_neighbors(i), obs)

                        if next_hop is not None:
                            new_packets.append((ack, next_hop))
                            controller.give_route_reward(i, REWARD_HOP, obs, done=False)
                        else:
                            self.total_dropped += 1
                            controller.give_route_reward(i, REWARD_DROP, obs, done=True)

                    else:
                        # ACK ARRIVED → SUCCESS
                        src = pkt.dst_idx

                        if pkt.seq in self.unacked[src]:

                            for j in range(self.num_agents):
                                if j != self._src_idx and j != self._dst_idx:
                                    next_obs_j = self._get_obs(j)
                                    controller.give_move_reward(j, REWARD_DELIVERY, next_obs_j, done=True)

                            rtt = self.current_step - self.unacked[src][pkt.seq][1]
                            self.rtts.append(rtt)

                            self.total_delivered += 1

                            obs = self._get_obs(i)
                            controller.give_route_reward(i, REWARD_DELIVERY, obs, done=True)

                            del self.unacked[src][pkt.seq]

                # FORWARDING
                else:

                    # LOOP DETECTED
                    if i in pkt.visited:
                        self.total_dropped += 1

                        obs = self._get_obs(i)
                        controller.give_route_reward(i, REWARD_DROP, obs, done=True)

                        for j in range(self.num_agents):
                            if j != self._src_idx and j != self._dst_idx:
                                next_obs_j = self._get_obs(j)
                                controller.give_move_reward(j, REWARD_DROP, next_obs_j, done=True)

                        continue

                    pkt.visited.add(i)
                    pkt.hops += 1

                    obs = self._get_obs(i)
                    next_hop = controller.pick_next_hop(i, self.get_neighbors(i), obs)

                    if next_hop is not None:
                        new_packets.append((pkt, next_hop))

                        # GOOD HOP (NOT TERMINAL)
                        controller.give_route_reward(i, REWARD_HOP, obs, done=False)

                    else:
                        # DEAD END
                        self.total_dropped += 1
                        controller.give_route_reward(i, REWARD_DROP, obs, done=True)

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


class Combined_QNetwork(nn.Module):

    def __init__(self, window_size):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(6, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1)
        )

        self.shared_fc = nn.Sequential(
            nn.Linear(32, 128),
            nn.ReLU()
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
        map_location=device,
        weights_only=False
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
                 _src_idx, _dst_idx,
                 gamma=0.99, batch_size=64,
<<<<<<< HEAD
                 epsilon_min=0.05, epsilon_decay=0.9995,
=======
                 epsilon_min=0.5, epsilon_decay=0.9995,
>>>>>>> 36a429312447f10b0765e64750eed3eea45fc751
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
        self._src_idx = _src_idx
        self._dst_idx = _dst_idx

        self.move_last  = {}
        self.route_last = {}

    def pick_move(self, agent_idx, obs):

        if agent_idx == self.src_idx or agent_idx == self.dst_idx:
            return 4  # hover for endpoints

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


        is_endpoint = (agent_idx == self._src_idx or agent_idx == self._dst_idx)
        if random.random() < self.epsilon:
            action = random.randint(0, len(neighbors) - 1)
        else:
            with torch.no_grad():
                _, route_q = self.policy(
                    torch.FloatTensor(obs).unsqueeze(0).to(self.device))
                q_vals = route_q[0]
                mask = torch.full_like(q_vals, -1e9)
                mask[:len(neighbors)] = 0
                q_vals = q_vals + mask
                action = q_vals.argmax().item()
        if not is_endpoint:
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
env = GridWorldEnv(dataset, num_agents=5, comm_range=6)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

action_dim = env.action_space.n

policy_net = Combined_QNetwork(env.window_size).to(device)
target_net = Combined_QNetwork(env.window_size).to(device)

target_net.load_state_dict(policy_net.state_dict())

optimizer = optim.Adam(policy_net.parameters(), lr=1e-3)
move_buffer  = ReplayBuffer(5000)
route_buffer = ReplayBuffer(5000)

gamma = 0.99
batch_size = 64
epsilon = 1.0
epsilon_decay = 0.9995
epsilon_min = 0.05
target_update = 200

start_episode = 0
reward_history = []

version = 5
save_path = f"gridworld_multi_dqn{version}.pth"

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
    _src_idx = 0,
    _dst_idx = 1,
)

episodes = 3500

if __name__ == "__main__":

    os.makedirs("Logs", exist_ok=True)
    _log_path = f"Logs/metrics_v{version}.csv"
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
        controller.src_idx = env._src_idx
        controller.dst_idx = env._dst_idx

        # send the first packet at the start of the episode
        env.send_packet(env._src_idx, env._dst_idx, controller)

        for step in range(env.max_steps):

            actions = []
            for i in range(env.num_agents):
                if i == env._src_idx or i == env._dst_idx:
                    actions.append(4)
                else:
                    actions.append(controller.pick_move(i, obs_list[i]))
                    #controller.give_move_reward(i, rewards[i], next_obs_list[i])

            next_obs_list, rewards, terminated, truncated, info = env.step(actions)

            for i in range(env.num_agents):
                if i == env._src_idx or i == env._dst_idx:
                    continue
                controller.give_move_reward(i, rewards[i], next_obs_list[i])
                ep_reward += rewards[i]

            # packet lifecycle each step
            env.transmit()
            env.process_in_flight()
            env.process_received(controller)
            env.check_timeouts(controller)

            if step % 10 == 0:
                env.send_packet(env._src_idx, env._dst_idx, controller)
            elif not env.in_flight and not any(env.send_queues):
                env.send_packet(env._src_idx, env._dst_idx, controller)

            obs_list = next_obs_list

            if truncated:
                break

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

        if (episode + 1) % 100 == 0:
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
    with open(f"Logs/summary_v{version}.json", "w") as _f:
        json.dump(_summary, _f, indent=2)
    print(f"Metrics saved. Summary: {_summary}") 


    def visualize_episode(env, controller):
        obs_list, _ = env.reset()
        env.send_packet(env._src_idx, env._dst_idx, controller)
        controller.epsilon = 0.0

        rec_positions = []   # list of (num_agents, 2) arrays
        rec_links     = []   # list of edge-lists  [(i,j), ...]
        rec_hud       = []   # list of HUD strings

        for step in range(env.max_steps):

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

            actions = [controller.pick_move(i, obs_list[i]) for i in range(env.num_agents)]
            next_obs_list, _, _, truncated, _ = env.step(actions)

            env.transmit()
            env.process_in_flight()
            env.process_received(controller)
            env.check_timeouts(controller)

            if step % 10 == 0:
                env.send_packet(env._src_idx, env._dst_idx, controller)
            elif not env.in_flight and not any(env.send_queues):
                env.send_packet(env._src_idx, env._dst_idx, controller)

            obs_list = next_obs_list
            if truncated:
                break

        replay_path = f"Logs/replay_v{version}.npz"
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

    visualize_episode(env, controller)