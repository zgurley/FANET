# import numpy as np
# import gymnasium as gym
# from gymnasium import spaces


# class FANETEnv(gym.Env):
#     """
#     Grid-based Flying Ad-Hoc Network (FANET) environment.

#     Goal:
#     Drones must learn to form a multi-hop relay chain
#     from source to destination using PPO.
#     """

#     def __init__(self, grid_size=20, num_drones=5, comm_range=6):
#         super().__init__()

#         self.grid_size  = grid_size
#         self.num_drones = num_drones
#         self.comm_range = comm_range

#         # Actions: 0 up, 1 down, 2 left, 3 right, 4 stay
#         self.action_space = spaces.MultiDiscrete([5] * num_drones)

#         # Observation (normalized in _get_obs)
#         self.observation_space = spaces.Box(
#             low=0.0,
#             high=1.0,
#             shape=((num_drones + 2) * 2,),
#             dtype=np.float32
#         )

#         self.reset()

#     def reset(self, seed=None, options=None):
#         super().reset(seed=seed)
#         self.steps = 0

#         while True:
#             self.source = np.random.randint(0, self.grid_size, size=2).astype(np.int32)
#             candidate   = np.random.randint(0, self.grid_size, size=2).astype(np.int32)
#             dist        = np.linalg.norm(candidate - self.source)
#             if self.grid_size * 4 // 5 <= dist <= self.grid_size * 9 // 10:
#                 self.dest = candidate
#                 break

#         self.drones = np.random.randint(
#             0, self.grid_size,
#             size=(self.num_drones, 2),
#             dtype=np.int32
#         )

#         return self._get_obs(), {}

#     # ---------------- STEP ----------------
#     def step(self, action):
#         self.steps += 1

#         for i, a in enumerate(action):
#             if a == 0:
#                 self.drones[i][1] -= 1
#             elif a == 1:
#                 self.drones[i][1] += 1
#             elif a == 2:
#                 self.drones[i][0] -= 1
#             elif a == 3:
#                 self.drones[i][0] += 1

#         self.drones = np.clip(self.drones, 0, self.grid_size - 1).astype(np.int32)

#         reward = self._compute_reward()

#         # terminate on full chain, not on reward threshold
#         nodes         = [self.source] + list(self.drones) + [self.dest]
#         total_links   = len(nodes) - 1
#         connected     = sum(
#             1 for i in range(total_links)
#             if self._distance(nodes[i], nodes[i + 1]) <= self.comm_range
#         )
#         terminated = connected == total_links
#         truncated  = self.steps >= 100

#         return self._get_obs(), reward, terminated, truncated, {}

#     # ---------------- OBSERVATION ----------------
#     def _get_obs(self):
#         obs = np.vstack([self.source, self.dest, self.drones]).flatten()
#         return (obs / self.grid_size).astype(np.float32)

#     # ---------------- DISTANCE ----------------
#     def _distance(self, a, b):
#         return np.linalg.norm(a - b)

#     # ---------------- REWARD FUNCTION ----------------
#     def _compute_reward(self):
#         reward = 0.0

#         src_vec     = self.dest - self.source
#         projections = [np.dot(d - self.source, src_vec) for d in self.drones]
#         sorted_drones = [self.drones[i] for i in np.argsort(projections)]
#         nodes = [self.source] + sorted_drones + [self.dest]
#         total_links = len(nodes) - 1

#         connected_links = 0

#         # ---- Connectivity shaping ----
#         for i in range(total_links):
#             dist = self._distance(nodes[i], nodes[i + 1])

#             if dist <= self.comm_range:
#                 connected_links += 1

#             # smooth distance shaping
#             reward += 0.1 * np.exp(-dist / self.comm_range)

#         # ---- Full chain bonus ----
#         if connected_links == total_links:
#             reward += 10.0

#         # ---- Partial connectivity reward ----
#         reward += 0.5 * connected_links

#         # ---- Penalty for broken links ----
#         reward -= 0.05 * (total_links - connected_links)

#         # ---- Penalty for clustering (drones on same cell) ----
#         for i in range(len(self.drones)):
#             for j in range(i + 1, len(self.drones)):
#                 if np.array_equal(self.drones[i], self.drones[j]):
#                     reward -= 0.5

#         # ---- Small step penalty (prevents wandering) ----
#         reward -= 0.01

#         return reward

# ABOVE IS A WORKING FANET ENV FOR STATIC SRC AND DST NODES, THIS WORKS WITH FANET PPO RANDOM AND RANDOM 2

import numpy as np
import gymnasium as gym
from gymnasium import spaces


class FANETEnv(gym.Env):
    """
    Grid-based Flying Ad-Hoc Network (FANET) environment.
    SRC and DST now move each step — dynamic topology.
    """

    def __init__(self, grid_size=20, num_drones=5, comm_range=6):
        super().__init__()

        self.grid_size  = grid_size
        self.num_drones = num_drones
        self.comm_range = comm_range

        self.action_space = spaces.MultiDiscrete([5] * num_drones)

        # ── CHANGE 1: observation expanded from (num_drones+2)*2 to include
        #   velocities of SRC and DST — drones need to see where they're heading
        #   layout: [src_x, src_y, src_vx, src_vy, dst_x, dst_y, dst_vx, dst_vy,
        #            drone0_x, drone0_y, ... droneN_x, droneN_y]
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=((num_drones * 2) + 8,),   # was (num_drones+2)*2
            dtype=np.float32
        )

        self.reset()

    # ---------------- RESET ----------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0

        # ── CHANGE 2: random SRC and DST placement with min distance
        while True:
            self.source = np.random.randint(0, self.grid_size, size=2).astype(np.int32)
            candidate   = np.random.randint(0, self.grid_size, size=2).astype(np.int32)
            dist        = np.linalg.norm(candidate - self.source)
            if self.grid_size // 2 <= dist <= self.grid_size * 3 // 4:
                self.dest = candidate
                break

        # ── CHANGE 3: random velocities for SRC and DST — each moves 0 or 1
        #   cell per step in a random direction, bounces off walls
        self.source_vel = np.random.choice([-1, 0, 1], size=2).astype(np.int32)
        self.dest_vel   = np.random.choice([-1, 0, 1], size=2).astype(np.int32)

        self.drones = np.random.randint(
            0, self.grid_size,
            size=(self.num_drones, 2),
            dtype=np.int32
        )

        return self._get_obs(), {}

    # ---------------- STEP ----------------
    def step(self, action):
        self.steps += 1

        # ── CHANGE 4: move SRC and DST each step, bounce off walls
        self.source = self.source + self.source_vel
        if np.any(self.source < 0) or np.any(self.source >= self.grid_size):
            self.source_vel = -self.source_vel   # reverse direction
            self.source = np.clip(self.source, 0, self.grid_size - 1)

        self.dest = self.dest + self.dest_vel
        if np.any(self.dest < 0) or np.any(self.dest >= self.grid_size):
            self.dest_vel = -self.dest_vel
            self.dest = np.clip(self.dest, 0, self.grid_size - 1)

        # drone movement — unchanged
        for i, a in enumerate(action):
            if a == 0:
                self.drones[i][1] -= 1
            elif a == 1:
                self.drones[i][1] += 1
            elif a == 2:
                self.drones[i][0] -= 1
            elif a == 3:
                self.drones[i][0] += 1

        self.drones = np.clip(self.drones, 0, self.grid_size - 1).astype(np.int32)

        reward = self._compute_reward()

        terminated = False   # ── CHANGE 5: never terminate early — dynamic env
        truncated  = self.steps >= 100

        return self._get_obs(), reward, terminated, truncated, {}

    # ---------------- OBSERVATION ----------------
    def _get_obs(self):
        # ── CHANGE 6: include SRC and DST velocities so drones can anticipate
        #   movement. Velocities normalised to [-1,1] → shifted to [0,1]
        src_vel_norm = (self.source_vel + 1) / 2.0
        dst_vel_norm = (self.dest_vel   + 1) / 2.0

        obs = np.concatenate([
            self.source / self.grid_size,       # src position
            src_vel_norm,                        # src velocity
            self.dest   / self.grid_size,       # dst position
            dst_vel_norm,                        # dst velocity
            self.drones.flatten() / self.grid_size,  # drone positions
        ]).astype(np.float32)

        return obs

    # ---------------- DISTANCE ----------------
    def _distance(self, a, b):
        return np.linalg.norm(a - b)

    # ---------------- REWARD FUNCTION ----------------
    def _compute_reward(self):
        reward = 0.0

        # ── CHANGE 7: sort drones by projection onto src→dst vector
        #   so sequential link check reflects actual chain geometry
        src_vec     = self.dest - self.source
        projections = [np.dot(d - self.source, src_vec) for d in self.drones]
        sorted_idx  = np.argsort(projections)
        sorted_drones = self.drones[sorted_idx]

        nodes       = [self.source] + list(sorted_drones) + [self.dest]
        total_links = len(nodes) - 1
        connected_links = 0

        for i in range(total_links):
            dist = self._distance(nodes[i], nodes[i + 1])
            if dist <= self.comm_range:
                connected_links += 1
            reward += 0.1 * np.exp(-dist / self.comm_range)

        if connected_links == total_links:
            reward += 10.0

        reward += 0.5 * connected_links
        reward -= 0.05 * (total_links - connected_links)

        # clustering penalty — unchanged
        for i in range(len(self.drones)):
            for j in range(i + 1, len(self.drones)):
                if np.array_equal(self.drones[i], self.drones[j]):
                    reward -= 0.5

        reward -= 0.01

        return reward