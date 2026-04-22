# import os
# import json
# import csv
# import numpy as np
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import torch.optim as optim
# from torch.distributions import Categorical
# import gymnasium as gym
# from gymnasium import spaces

# # ---------------- CONSTANTS ----------------
# MOVEMENT_ACTIONS = 5
# REWARD_ISOLATED = -0.3
# REWARD_CHAIN = 2.0
# PENALTY_HOVER = -0.02
# PENALTY_WALL = -0.05

# # ---------------- DATASET ----------------
# class EnvironmentDataset:
#     def __init__(self, grid_size, base_path='Environments'):
#         data = np.load(os.path.join(base_path, f'Environment_{grid_size}.npz'))
#         self.obstacles = data['obstacles']
#         self.targets = data['targets']
#         self.num_envs = self.obstacles.shape[0]
#         self.grid_size = grid_size

#     def sample(self):
#         idx = np.random.randint(0, self.num_envs)
#         return self.obstacles[idx], self.targets[idx]

# # ---------------- ENV ----------------
# class ChainEnv(gym.Env):
#     def __init__(self, dataset, num_relays=5, comm_range=6, R=5, max_steps=200):
#         super().__init__()
#         self.dataset = dataset
#         self.size = dataset.grid_size
#         self.num_relays = num_relays
#         self.num_agents = num_relays + 2
#         self.RELAYS = list(range(2, self.num_agents))
#         self.comm_range = comm_range
#         self.R = R
#         self.window_size = 2 * R + 1
#         self.max_steps = max_steps
#         self.observation_space = spaces.Box(low=0, high=1, shape=(4, self.window_size, self.window_size), dtype=np.float32)
#         self.action_space = spaces.Discrete(MOVEMENT_ACTIONS)
#         self._dirs = {
#             0: np.array([-1,0]), 1: np.array([1,0]), 2: np.array([0,-1]), 3: np.array([0,1]), 4: np.array([0,0])
#         }

#     def _link(self, i, j):
#         return np.linalg.norm(self._locs[i] - self._locs[j]) <= self.comm_range

#     def _neighbors(self, i):
#         return [j for j in range(self.num_agents) if j != i and self._link(i,j)]

#     def _chain_exists(self):
#         q = [0]
#         seen = {0}
#         while q:
#             n = q.pop(0)
#             if n == 1:
#                 return True
#             for j in range(self.num_agents):
#                 if j not in seen and self._link(n,j):
#                     seen.add(j)
#                     q.append(j)
#         return False

#     def _get_obs(self, idx):
#         obs = np.zeros((4, self.window_size, self.window_size), dtype=np.float32)
#         ax, ay = self._locs[idx]
#         for dx in range(-self.R, self.R+1):
#             for dy in range(-self.R, self.R+1):
#                 gx, gy = ax+dx, ay+dy
#                 wx, wy = dx+self.R, dy+self.R
#                 if gx < 0 or gy < 0 or gx >= self.size or gy >= self.size:
#                     obs[0,wx,wy] = 1
#                     continue
#                 if self._obstacle[gx,gy]:
#                     obs[0,wx,wy] = 1
#                 if gx == ax and gy == ay:
#                     obs[1,wx,wy] = 1
#         dx2 = self._locs[1][0] - ax + self.R
#         dy2 = self._locs[1][1] - ay + self.R
#         if 0 <= dx2 < self.window_size and 0 <= dy2 < self.window_size:
#             obs[2,dx2,dy2] = 1
#         for j in range(self.num_agents):
#             if j == idx or not self._link(idx,j):
#                 continue
#             nx = self._locs[j][0] - ax + self.R
#             ny = self._locs[j][1] - ay + self.R
#             if 0 <= nx < self.window_size and 0 <= ny < self.window_size:
#                 obs[3,nx,ny] = 1
#         return obs

#     def _all_obs(self):
#         return [self._get_obs(i) for i in range(self.num_agents)]

#     def reset(self, seed=None, options=None):
#         super().reset(seed=seed)
#         self._obstacle, _ = self.dataset.sample()
#         self._locs = []
#         used = set()
#         while True:
#             p = np.random.randint(0,self.size,2)
#             if not self._obstacle[p[0],p[1]]:
#                 self._locs.append(p.copy()); used.add(tuple(p)); break
#         while True:
#             p = np.random.randint(0,self.size,2)
#             if tuple(p) not in used and not self._obstacle[p[0],p[1]] and np.linalg.norm(p-self._locs[0]) >= self.size//3:
#                 self._locs.append(p.copy()); used.add(tuple(p)); break
#         mid = (self._locs[0] + self._locs[1]) / 2.0
#         for _ in range(self.num_relays):
#             while True:
#                 noise = np.random.randint(-5,6,2)
#                 p = np.clip(mid.astype(int)+noise,0,self.size-1)
#                 if tuple(p) not in used and not self._obstacle[p[0],p[1]]:
#                     self._locs.append(p.copy()); used.add(tuple(p)); break
#         self.current_step = 0
#         self.chain_steps = 0
#         self.link_formations = 0
#         return self._all_obs(), {}

#     def step(self, actions):
#         prev = [set(self._neighbors(i)) for i in range(self.num_agents)]
#         rewards = [0.0]*self.num_agents
#         for i in self.RELAYS:
#             a = actions[i]
#             old = self._locs[i].copy()
#             new = np.clip(self._locs[i] + self._dirs[a], 0, self.size-1)
#             if not self._obstacle[new[0],new[1]]:
#                 self._locs[i] = new
#             if a == 4:
#                 rewards[i] += PENALTY_HOVER
#             elif np.array_equal(old, self._locs[i]):
#                 rewards[i] += PENALTY_WALL
#         chain = self._chain_exists()
#         if chain:
#             self.chain_steps += 1
#         src = self._locs[0].astype(float)
#         dst = self._locs[1].astype(float)
#         full = np.linalg.norm(dst-src)
#         for i in self.RELAYS:
#             curr = set(self._neighbors(i))
#             self.link_formations += max(0, len(curr - prev[i]))
#             if len(curr) == 0:
#                 rewards[i] += REWARD_ISOLATED
#             elif chain:
#                 rewards[i] += REWARD_CHAIN
#             else:
#                 pos = self._locs[i].astype(float)
#                 prog = 1.0 - (np.linalg.norm(pos-src)+np.linalg.norm(pos-dst)) / (full*1.5 + 1e-6)
#                 rewards[i] += max(0.0, prog) * 0.3
#         self.current_step += 1
#         trunc = self.current_step >= self.max_steps
#         return self._all_obs(), rewards, [False]*self.num_agents, trunc, {'chain_steps': self.chain_steps, 'chain_exists': chain}

# # ---------------- PPO NET ----------------
# class PPONet(nn.Module):
#     def __init__(self, window):
#         super().__init__()
#         self.conv = nn.Sequential(
#             nn.Conv2d(4,16,3,padding=1), nn.ReLU(),
#             nn.Conv2d(16,32,3,padding=1), nn.ReLU()
#         )
#         self.flatten = nn.Flatten()
#         self.shared = nn.Sequential(nn.Linear(32*window*window,128), nn.ReLU())
#         self.policy = nn.Linear(128, MOVEMENT_ACTIONS)
#         self.value = nn.Linear(128,1)

#     def forward(self,x):
#         x = self.conv(x)
#         x = self.flatten(x)
#         x = self.shared(x)
#         return self.policy(x), self.value(x).squeeze(-1)

# # ---------------- TRAIN ----------------
# def train():
#     dataset = EnvironmentDataset(20)
#     env = ChainEnv(dataset)
#     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#     net = PPONet(env.window_size).to(device)
#     opt = optim.Adam(net.parameters(), lr=3e-4)
#     gamma, lam, clip_eps = 0.99, 0.95, 0.2
#     episodes = 2000
#     rewards_hist = []
#     os.makedirs('Logs', exist_ok=True)

#     for ep in range(episodes):
#         obs,_ = env.reset()
#         traj = []
#         ep_reward = 0.0
#         done = False
#         while not done:
#             actions = [4]*env.num_agents
#             vals = {}
#             lps = {}
#             for i in env.RELAYS:
#                 t = torch.tensor(obs[i], dtype=torch.float32, device=device).unsqueeze(0)
#                 logits, v = net(t)
#                 dist = Categorical(logits=logits)
#                 a = dist.sample()
#                 actions[i] = a.item()
#                 vals[i] = v.item()
#                 lps[i] = dist.log_prob(a).item()
#             nobs, rew, term, trunc, info = env.step(actions)
#             done = trunc or all(term)
#             for i in env.RELAYS:
#                 traj.append((obs[i], actions[i], rew[i], lps[i], vals[i], done))
#                 ep_reward += rew[i]
#             obs = nobs
#         # GAE
#         states=[]; acts=[]; oldlp=[]; adv=[]; ret=[]
#         gae=0; nextv=0
#         for t in reversed(range(len(traj))):
#             s,a,r,lp,v,d = traj[t]
#             mask = 1.0 - float(d)
#             delta = r + gamma*nextv*mask - v
#             gae = delta + gamma*lam*mask*gae
#             adv.insert(0,gae)
#             ret.insert(0,gae+v)
#             states.insert(0,s); acts.insert(0,a); oldlp.insert(0,lp)
#             nextv=v
#         states = torch.tensor(np.array(states), dtype=torch.float32, device=device)
#         acts = torch.tensor(acts, dtype=torch.long, device=device)
#         oldlp = torch.tensor(oldlp, dtype=torch.float32, device=device)
#         adv = torch.tensor(adv, dtype=torch.float32, device=device)
#         ret = torch.tensor(ret, dtype=torch.float32, device=device)
#         adv = (adv-adv.mean())/(adv.std()+1e-8)
#         for _ in range(4):
#             logits, values = net(states)
#             dist = Categorical(logits=logits)
#             newlp = dist.log_prob(acts)
#             ratio = torch.exp(newlp-oldlp)
#             s1 = ratio*adv
#             s2 = torch.clamp(ratio,1-clip_eps,1+clip_eps)*adv
#             policy_loss = -torch.min(s1,s2).mean()
#             value_loss = F.mse_loss(values, ret)
#             entropy = dist.entropy().mean()
#             loss = policy_loss + 0.5*value_loss - 0.01*entropy
#             opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(),0.5); opt.step()
#         rewards_hist.append(ep_reward)
#         if (ep+1)%100 == 0:
#             print(f'Ep {ep+1:4d} | AvgReward {np.mean(rewards_hist[-100:]):7.2f} | ChainPct {env.chain_steps/max(env.current_step,1):.2f}')

# if __name__ == '__main__':
#     train()


import os
import json
import csv
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical
import gymnasium as gym
from gymnasium import spaces

# ---------------- CONSTANTS ----------------
MOVEMENT_ACTIONS = 5
REWARD_ISOLATED  = -0.3
REWARD_CHAIN     =  2.0
PENALTY_HOVER    = -0.02
PENALTY_WALL     = -0.05

# ---------------- DATASET ----------------
class EnvironmentDataset:
    def __init__(self, grid_size, base_path='Environments'):
        data = np.load(os.path.join(base_path, f'Environment_{grid_size}.npz'))
        self.obstacles = data['obstacles']
        self.targets   = data['targets']
        self.num_envs  = self.obstacles.shape[0]
        self.grid_size = grid_size

    def sample(self):
        idx = np.random.randint(0, self.num_envs)
        return self.obstacles[idx], self.targets[idx]


# ---------------- ENV ----------------
class ChainEnv(gym.Env):
    def __init__(self, dataset, num_relays=4, comm_range=6, R=5, max_steps=200):
        super().__init__()
        self.dataset    = dataset
        self.size       = dataset.grid_size
        self.num_relays = num_relays
        self.num_agents = num_relays + 2
        self.RELAYS     = list(range(2, self.num_agents))
        self.comm_range = comm_range
        self.R          = R
        self.window_size = 2 * R + 1
        self.max_steps  = max_steps
        self.observation_space = spaces.Box(low=0, high=1, shape=(4, self.window_size, self.window_size), dtype=np.float32)
        self.action_space = spaces.Discrete(MOVEMENT_ACTIONS)
        self._dirs = {
            0: np.array([-1, 0]), 1: np.array([1, 0]),
            2: np.array([0, -1]), 3: np.array([0, 1]),
            4: np.array([0,  0])
        }

    def _link(self, i, j):
        return np.linalg.norm(self._locs[i] - self._locs[j]) <= self.comm_range

    def _neighbors(self, i):
        return [j for j in range(self.num_agents) if j != i and self._link(i, j)]

    def _chain_exists(self):
        q = [0]
        seen = {0}
        while q:
            n = q.pop(0)
            if n == 1:
                return True
            for j in range(self.num_agents):
                if j not in seen and self._link(n, j):
                    seen.add(j)
                    q.append(j)
        return False

    def _get_obs(self, idx):
        obs = np.zeros((4, self.window_size, self.window_size), dtype=np.float32)
        ax, ay = self._locs[idx]
        for dx in range(-self.R, self.R + 1):
            for dy in range(-self.R, self.R + 1):
                gx, gy = ax + dx, ay + dy
                wx, wy = dx + self.R, dy + self.R
                if gx < 0 or gy < 0 or gx >= self.size or gy >= self.size:
                    obs[0, wx, wy] = 1
                    continue
                if self._obstacle[gx, gy]:
                    obs[0, wx, wy] = 1
                if gx == ax and gy == ay:
                    obs[1, wx, wy] = 1
        dx2 = self._locs[1][0] - ax + self.R
        dy2 = self._locs[1][1] - ay + self.R
        if 0 <= dx2 < self.window_size and 0 <= dy2 < self.window_size:
            obs[2, dx2, dy2] = 1
        for j in range(self.num_agents):
            if j == idx or not self._link(idx, j):
                continue
            nx = self._locs[j][0] - ax + self.R
            ny = self._locs[j][1] - ay + self.R
            if 0 <= nx < self.window_size and 0 <= ny < self.window_size:
                obs[3, nx, ny] = 1
        return obs

    def _all_obs(self):
        return [self._get_obs(i) for i in range(self.num_agents)]

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._obstacle, _ = self.dataset.sample()
        self._locs = []
        used = set()
        while True:
            p = np.random.randint(0, self.size, 2)
            if not self._obstacle[p[0], p[1]]:
                self._locs.append(p.copy()); used.add(tuple(p)); break
        while True:
            p = np.random.randint(0, self.size, 2)
            if tuple(p) not in used and not self._obstacle[p[0], p[1]] and np.linalg.norm(p - self._locs[0]) >= self.size // 3:
                self._locs.append(p.copy()); used.add(tuple(p)); break
        mid = (self._locs[0] + self._locs[1]) / 2.0
        for _ in range(self.num_relays):
            while True:
                noise = np.random.randint(-5, 6, 2)
                p = np.clip(mid.astype(int) + noise, 0, self.size - 1)
                if tuple(p) not in used and not self._obstacle[p[0], p[1]]:
                    self._locs.append(p.copy()); used.add(tuple(p)); break
        self.current_step   = 0
        self.chain_steps    = 0
        self.link_formations = 0
        return self._all_obs(), {}

    def step(self, actions):
        prev = [set(self._neighbors(i)) for i in range(self.num_agents)]
        rewards = [0.0] * self.num_agents
        for i in self.RELAYS:
            a   = actions[i]
            old = self._locs[i].copy()
            new = np.clip(self._locs[i] + self._dirs[a], 0, self.size - 1)
            if not self._obstacle[new[0], new[1]]:
                self._locs[i] = new
            if a == 4:
                rewards[i] += PENALTY_HOVER
            elif np.array_equal(old, self._locs[i]):
                rewards[i] += PENALTY_WALL
        chain = self._chain_exists()
        if chain:
            self.chain_steps += 1
        src  = self._locs[0].astype(float)
        dst  = self._locs[1].astype(float)
        full = np.linalg.norm(dst - src)
        for i in self.RELAYS:
            curr = set(self._neighbors(i))
            self.link_formations += max(0, len(curr - prev[i]))
            if len(curr) == 0:
                rewards[i] += REWARD_ISOLATED
            elif chain:
                rewards[i] += REWARD_CHAIN
            else:
                pos  = self._locs[i].astype(float)
                prog = 1.0 - (np.linalg.norm(pos - src) + np.linalg.norm(pos - dst)) / (full * 1.5 + 1e-6)
                rewards[i] += max(0.0, prog) * 0.3
        self.current_step += 1
        trunc = self.current_step >= self.max_steps
        return self._all_obs(), rewards, [False] * self.num_agents, trunc, {
            'chain_steps': self.chain_steps, 'chain_exists': chain
        }


# ---------------- PPO NET ----------------
class PPONet(nn.Module):
    def __init__(self, window):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(4, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU()
        )
        self.flatten = nn.Flatten()
        self.shared  = nn.Sequential(nn.Linear(32 * window * window, 128), nn.ReLU())
        self.policy  = nn.Linear(128, MOVEMENT_ACTIONS)
        self.value   = nn.Linear(128, 1)

    def forward(self, x):
        x = self.conv(x)
        x = self.flatten(x)
        x = self.shared(x)
        return self.policy(x), self.value(x).squeeze(-1)


# ---------------- SAVE / LOAD ----------------
def save_checkpoint(net, optimizer, episode, reward_history, path):
    torch.save({
        "episode":              episode,
        "net_state_dict":       net.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "reward_history":       reward_history,
    }, os.path.join("SavePoints", path))
    print(f"Checkpoint saved to SavePoints/{path}")


def load_checkpoint(net, optimizer, path, device):
    checkpoint = torch.load(
        os.path.join("SavePoints", path),
        map_location=device,
        weights_only=False
    )
    net.load_state_dict(checkpoint["net_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    print(f"Checkpoint loaded from SavePoints/{path}")
    return checkpoint["episode"], checkpoint["reward_history"]


# ---------------- SETUP ----------------
dataset = EnvironmentDataset(20)
env = ChainEnv(dataset)
device  = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

net = PPONet(env.window_size).to(device)
opt = optim.Adam(net.parameters(), lr=1e-4)

gamma    = 0.99
lam      = 0.95
clip_eps = 0.2
episodes = 4000

version   = 1
save_path = f"fanet_ppo_v{version}.pth"

os.makedirs("SavePoints", exist_ok=True)

start_episode  = 0
reward_history = []

full_path = os.path.join("SavePoints", save_path)
if os.path.exists(full_path):
    start_episode, reward_history = load_checkpoint(net, opt, save_path, device)
else:
    print("Starting new training")


# ---------------- TRAIN ----------------
if __name__ == '__main__':

    os.makedirs("Logs", exist_ok=True)
    _log_path   = f"Logs/simple_ppo_v{version}.csv"
    _csv_file   = open(_log_path, "w", newline="")
    _csv_writer = csv.DictWriter(_csv_file, fieldnames=[
        "episode", "avg_reward_100", "ep_reward",
        "chain_steps", "chain_pct", "link_formations",
    ])
    _csv_writer.writeheader()
    print(f"Logging metrics to {_log_path}")

    total_successes = 0

    for ep in range(start_episode, episodes):
        obs, _ = env.reset()
        traj   = []
        ep_reward = 0.0
        done = False

        while not done:
            actions = [4] * env.num_agents
            vals = {}
            lps  = {}
            for i in env.RELAYS:
                t = torch.tensor(obs[i], dtype=torch.float32, device=device).unsqueeze(0)
                logits, v = net(t)
                dist      = Categorical(logits=logits)
                a         = dist.sample()
                actions[i] = a.item()
                vals[i]    = v.item()
                lps[i]     = dist.log_prob(a).item()

            nobs, rew, term, trunc, info = env.step(actions)
            done = trunc or all(term)

            for i in env.RELAYS:
                traj.append((obs[i], actions[i], rew[i], lps[i], vals[i], done))
                ep_reward += rew[i]
            obs = nobs

        # GAE
        states = []; acts = []; oldlp = []; adv = []; ret = []
        gae = 0; nextv = 0
        for t in reversed(range(len(traj))):
            s, a, r, lp, v, d = traj[t]
            mask  = 1.0 - float(d)
            delta = r + gamma * nextv * mask - v
            gae   = delta + gamma * lam * mask * gae
            adv.insert(0, gae)
            ret.insert(0, gae + v)
            states.insert(0, s)
            acts.insert(0, a)
            oldlp.insert(0, lp)
            nextv = v

        states_t = torch.tensor(np.array(states), dtype=torch.float32, device=device)
        acts_t   = torch.tensor(acts,             dtype=torch.long,    device=device)
        oldlp_t  = torch.tensor(oldlp,            dtype=torch.float32, device=device)
        adv_t    = torch.tensor(adv,              dtype=torch.float32, device=device)
        ret_t    = torch.tensor(ret,              dtype=torch.float32, device=device)
        adv_t    = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        for _ in range(4):
            logits, values = net(states_t)
            dist    = Categorical(logits=logits)
            newlp   = dist.log_prob(acts_t)
            ratio   = torch.exp(newlp - oldlp_t)
            s1      = ratio * adv_t
            s2      = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * adv_t
            p_loss  = -torch.min(s1, s2).mean()
            v_loss  = F.mse_loss(values, ret_t)
            entropy = dist.entropy().mean()
            loss    = p_loss + 0.5 * v_loss - 0.01 * entropy
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            opt.step()

        reward_history.append(ep_reward)

        if env.chain_steps > 0:
            total_successes += 1

        chain_pct = env.chain_steps / max(env.current_step, 1)

        _csv_writer.writerow({
            "episode":        ep + 1,
            "avg_reward_100": round(float(np.mean(reward_history[-100:])), 4),
            "ep_reward":      round(ep_reward, 4),
            "chain_steps":    env.chain_steps,
            "chain_pct":      round(chain_pct, 3),
            "link_formations":env.link_formations,
        })
        _csv_file.flush()

        if (ep + 1) % 100 == 0:
            avg_reward = np.mean(reward_history[-100:])
            print(
                f"Ep {ep+1:4d} | "
                f"AvgReward={avg_reward:8.2f} | "
                f"ChainPct={chain_pct:.2f} | "
                f"ChainSteps={env.chain_steps}/{env.current_step}"
            )
            save_checkpoint(net, opt, ep + 1, reward_history, save_path)

    _csv_file.close()

    _summary = {
        "total_episodes":  episodes - start_episode,
        "total_successes": total_successes,
        "mean_ep_reward":  round(float(np.mean(reward_history)), 4),
    }
    with open(f"Logs/simple_ppo_summary_v{version}.json", "w") as _f:
        json.dump(_summary, _f, indent=2)
    print(f"Done. {_summary}")


    # ---------------- VISUALIZE ----------------
    def visualize_episode(env, net, device, version):
        obs, _ = env.reset()
        rec_positions, rec_links, rec_hud = [], [], []

        for _ in range(env.max_steps):
            rec_positions.append(np.array([l.copy() for l in env._locs], dtype=np.int32))

            edges, drawn = [], set()
            for i in range(env.num_agents):
                for j in env._neighbors(i):
                    key = (min(i, j), max(i, j))
                    if key not in drawn:
                        drawn.add(key)
                        edges.append(key)
            rec_links.append(edges)

            chain = env._chain_exists()
            rec_hud.append(
                f"Step {env.current_step:>3}/{env.max_steps}  "
                f"Chain: {'YES' if chain else 'NO '}"
            )

            actions = [4] * env.num_agents
            for i in env.RELAYS:
                t = torch.tensor(obs[i], dtype=torch.float32, device=device).unsqueeze(0)
                with torch.no_grad():
                    logits, _ = net(t)
                actions[i] = logits.argmax().item()

            obs, _, _, truncated, _ = env.step(actions)
            if truncated:
                break

        replay_path = f"Logs/replay_simple_ppo_v{version}.npz"
        np.savez(
            replay_path,
            obstacle_mask   = env._obstacle,
            agent_positions = np.array(rec_positions, dtype=np.int32),
            links           = np.array(rec_links,     dtype=object),
            hud             = np.array(rec_hud,       dtype=object),
            src_idx         = np.int32(0),
            dst_idx         = np.int32(1),
            comm_range      = np.int32(env.comm_range),
            num_agents      = np.int32(env.num_agents),
            grid_size       = np.int32(env.size),
        )
        print(f"Replay saved → {replay_path}")
        print("Run  python visualise.py  to watch.")

    visualize_episode(env, net, device, version)