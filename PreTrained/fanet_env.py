import numpy as np
import gymnasium as gym
from gymnasium import spaces


class FANETEnv(gym.Env):
    """
    Grid-based Flying Ad-Hoc Network (FANET) environment.

    Goal:
    Drones must learn to form a multi-hop relay chain
    from source to destination using PPO.
    """

    def __init__(self, grid_size=20, num_drones=5, comm_range=6):
        super().__init__()

        self.grid_size  = grid_size
        self.num_drones = num_drones
        self.comm_range = comm_range

        # Actions: 0 up, 1 down, 2 left, 3 right, 4 stay
        self.action_space = spaces.MultiDiscrete([5] * num_drones)

        # Observation (normalized in _get_obs)
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=((num_drones + 2) * 2,),
            dtype=np.float32
        )

        self.reset()

    # ---------------- RESET ----------------
    # def reset(self, seed=None, options=None):
    #     super().reset(seed=seed)
    #     self.steps = 0

    #     self.source = np.array([0, 0], dtype=np.int32)
    #     self.dest   = np.array([14, 14], dtype=np.int32)  # closer than [19,19]

    #     self.drones = np.random.randint(
    #         0, self.grid_size,
    #         size=(self.num_drones, 2),
    #         dtype=np.int32
    #     )

    #     return self._get_obs(), {}

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0

        while True:
            self.source = np.random.randint(0, self.grid_size, size=2).astype(np.int32)
            candidate   = np.random.randint(0, self.grid_size, size=2).astype(np.int32)
            dist        = np.linalg.norm(candidate - self.source)
            if self.grid_size * 4 // 5 <= dist <= self.grid_size * 9 // 10:
                self.dest = candidate
                break

        self.drones = np.random.randint(
            0, self.grid_size,
            size=(self.num_drones, 2),
            dtype=np.int32
        )

        return self._get_obs(), {}

    # ---------------- STEP ----------------
    def step(self, action):
        self.steps += 1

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

        # terminate on full chain, not on reward threshold
        nodes         = [self.source] + list(self.drones) + [self.dest]
        total_links   = len(nodes) - 1
        connected     = sum(
            1 for i in range(total_links)
            if self._distance(nodes[i], nodes[i + 1]) <= self.comm_range
        )
        terminated = connected == total_links
        truncated  = self.steps >= 100

        return self._get_obs(), reward, terminated, truncated, {}

    # ---------------- OBSERVATION ----------------
    def _get_obs(self):
        obs = np.vstack([self.source, self.dest, self.drones]).flatten()
        return (obs / self.grid_size).astype(np.float32)

    # ---------------- DISTANCE ----------------
    def _distance(self, a, b):
        return np.linalg.norm(a - b)

    # ---------------- REWARD FUNCTION ----------------
    def _compute_reward(self):
        reward = 0.0

        src_vec     = self.dest - self.source
        projections = [np.dot(d - self.source, src_vec) for d in self.drones]
        sorted_drones = [self.drones[i] for i in np.argsort(projections)]
        nodes = [self.source] + sorted_drones + [self.dest]
        total_links = len(nodes) - 1

        connected_links = 0

        # ---- Connectivity shaping ----
        for i in range(total_links):
            dist = self._distance(nodes[i], nodes[i + 1])

            if dist <= self.comm_range:
                connected_links += 1

            # smooth distance shaping
            reward += 0.1 * np.exp(-dist / self.comm_range)

        # ---- Full chain bonus ----
        if connected_links == total_links:
            reward += 10.0

        # ---- Partial connectivity reward ----
        reward += 0.5 * connected_links

        # ---- Penalty for broken links ----
        reward -= 0.05 * (total_links - connected_links)

        # ---- Penalty for clustering (drones on same cell) ----
        for i in range(len(self.drones)):
            for j in range(i + 1, len(self.drones)):
                if np.array_equal(self.drones[i], self.drones[j]):
                    reward -= 0.5

        # ---- Small step penalty (prevents wandering) ----
        reward -= 0.01

        return reward