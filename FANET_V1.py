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


class EnvironmentDataset:

    def __init__(self, grid_size, base_path="Environments"):
        file_path = os.path.join(
            base_path,
            f"Environment_{grid_size}.npz"
        )

        data = np.load(file_path)

        self.obstacles = data["obstacles"]
        self.agents = data["agents"]
        self.targets = data["targets"]

        self.num_envs = self.obstacles.shape[0]
        self.grid_size = grid_size

    def sample(self):
        idx = np.random.randint(0, self.num_envs)

        return (
            self.obstacles[idx],
            self.agents[idx],
            self.targets[idx]
        )
    

class GridWorldEnv(gym.Env):

    def __init__(self, dataset, R=3, max_steps=200):
        super().__init__()

        self.dataset = dataset
        self.size = dataset.grid_size

        self.R = R
        self.window_size = 2 * R + 1

        self.max_steps = max_steps

        self._action_to_direction = {
            0: np.array([-1,  0]),  # up
            1: np.array([ 1,  0]),  # down
            2: np.array([ 0, -1]),  # left
            3: np.array([ 0,  1]),  # right
            4: np.array([ 0,  0]),  # hover
        }

        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(3, self.window_size, self.window_size),
            dtype=np.float32
        )

        self.action_space = spaces.Discrete(5)


    def _get_obs(self):

        obs = np.zeros((3, self.window_size, self.window_size), dtype=np.float32)

        ax, ay = self._agent_location

        for dx in range(-self.R, self.R + 1):
            for dy in range(-self.R, self.R + 1):

                gx = ax + dx
                gy = ay + dy

                wx = dx + self.R
                wy = dy + self.R

                # Treat out-of-bounds as wall
                if gx < 0 or gx >= self.size or gy < 0 or gy >= self.size:
                    obs[0, wx, wy] = 1.0
                    continue

                # Obstacles
                if self._obstacle_mask[gx, gy]:
                    obs[0, wx, wy] = 1.0

                # Agent
                if gx == ax and gy == ay:
                    obs[1, wx, wy] = 1.0

                # Target
                if gx == self._target_location[0] and gy == self._target_location[1]:
                    obs[2, wx, wy] = 1.0

        return obs


    def _get_info(self):
        return {
            "distance": np.linalg.norm(
                self._agent_location - self._target_location, ord=1
            )
        }


    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # O(1) sampling
        obstacle_mask, agent_pos, target_pos = self.dataset.sample()

        self._obstacle_mask = obstacle_mask
        self._agent_location = agent_pos.copy()
        self._target_location = target_pos.copy()
        self.current_step = 0

        return self._get_obs(), self._get_info()


    def step(self, action):
        direction = self._action_to_direction[action]

        new_position = np.clip(self._agent_location + direction, 0, self.size - 1)

        # Boolean mask check instead of set lookup
        if not self._obstacle_mask[new_position[0], new_position[1]]:
            self._agent_location = new_position

        terminated = np.array_equal(
            self._agent_location,
            self._target_location
        )

        reward = (
            1.0 if terminated
            else -0.1 * np.linalg.norm(
                self._agent_location - self._target_location,
                ord=1
            ) / (self.size - 1)
        )

        self.current_step += 1
        truncated = self.current_step >= self.max_steps

        return self._get_obs(), reward, terminated, truncated, self._get_info()


    def render(self):
        grid = np.full((self.size, self.size), ".", dtype=str)

        ax, ay = self._agent_location
        tx, ty = self._target_location

        grid[ax, ay] = "A"
        grid[tx, ty] = "T"

        # convert mask to coordinates
        obstacle_positions = np.argwhere(self._obstacle_mask)

        for ox, oy in obstacle_positions:
            grid[ox, oy] = "#"

        print("\n".join(" ".join(row) for row in grid))
        print()


class CNN_QNetwork(nn.Module):

    def __init__(self, window_size, num_actions):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU()
        )

        self.flatten_size = 32 * window_size * window_size

        self.fc = nn.Sequential(
            nn.Linear(self.flatten_size, 128),
            nn.ReLU(),
            nn.Linear(128, num_actions)
        )

    def forward(self, x):

        x = self.conv(x)

        x = x.view(x.size(0), -1)

        return self.fc(x)
    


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


dataset = EnvironmentDataset(10)
env = GridWorldEnv(dataset)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

action_dim = env.action_space.n

policy_net = CNN_QNetwork(env.window_size, action_dim).to(device)
target_net = CNN_QNetwork(env.window_size, action_dim).to(device)

target_net.load_state_dict(policy_net.state_dict())

optimizer = optim.Adam(policy_net.parameters(), lr=1e-3)
replay_buffer = ReplayBuffer(10000)

gamma = 0.99
batch_size = 64
epsilon = 1.0
epsilon_decay = 0.995
epsilon_min = 0.05
target_update = 10

start_episode = 0
reward_history = []

version = 5
save_path = f"gridworld_dqn{version}.pth"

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
else:
    start_episode = 0
    epsilon = 1.0  # or your starting epsilon
    print("Starting new training")

episodes = 2000

if __name__ == "__main__":
    steps_done = 0
    successes  = 0

    for episode in range(start_episode, episodes):
        obs, _       = env.reset()
        total_reward = 0.0
        done         = False

        while not done:
            # ε-greedy action selection
            if random.random() < epsilon:
                action = env.action_space.sample()
            else:
                with torch.no_grad():
                    q      = policy_net(torch.FloatTensor(obs).unsqueeze(0).to(device))
                    action = q.argmax().item()

            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            replay_buffer.push(obs, action, reward, next_obs, float(done))
            obs = next_obs
            total_reward += reward
            steps_done += 1

            # gradient update
            if len(replay_buffer) >= batch_size:
                states, actions, rewards, next_states, dones = replay_buffer.sample(batch_size)
                states, actions, rewards, next_states, dones = (
                    states.to(device),  actions.to(device),
                    rewards.to(device), next_states.to(device),
                    dones.to(device),
                )

                q_values   = policy_net(states).gather(1, actions.unsqueeze(1)).squeeze()
                with torch.no_grad():
                    td_targets = rewards + gamma * target_net(next_states).max(1)[0] * (1 - dones)

                loss = F.mse_loss(q_values, td_targets)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            # sync target network
            if steps_done % target_update == 0:
                target_net.load_state_dict(policy_net.state_dict())

        # decay epsilon after each episode
        epsilon = max(epsilon_min, epsilon * epsilon_decay)
        reward_history.append(total_reward)

        if terminated:
            successes += 1

        if (episode + 1) % 100 == 0:
            avg_reward   = np.mean(reward_history[-100:])
            success_rate = successes / (episode + 1)

            print(
                f"Ep {episode+1:4d} | ε={epsilon:.3f} | "
                f"AvgReward={avg_reward:7.3f} | SuccessRate={success_rate:.2f}"
            )
            save_checkpoint(
                policy_net, target_net, optimizer,
                episode + 1, epsilon, reward_history, save_path,
            )