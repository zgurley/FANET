from stable_baselines3 import PPO
import numpy as np
import os
from fanet_env import FANETEnv


def run_and_record(model_path="fanet_ppo_dynamic2_final", out_file="Logs/replay_loaded_dynamic2.npz"):

    os.makedirs("Logs", exist_ok=True)

    model = PPO.load(model_path, device="cpu")
    env   = FANETEnv()

    positions = []
    links     = []
    hud       = []

    obs, _         = env.reset()
    done           = False
    episode_reward = 0.0

    n = env.num_drones   # drones are indices 0..n-1
                         # src  is index n
                         # dst  is index n+1

    while not done:

        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, _ = env.step(action)

        episode_reward += reward

        # positions: drones first, then src, then dst
        frame = np.vstack([
            env.drones,
            env.source[np.newaxis, :],
            env.dest[np.newaxis, :]
        ]).astype(np.int32)
        positions.append(frame)

        # build edges — drone-drone, drone-src, drone-dst
        edges = []

        for i in range(n):
            for j in range(i + 1, n):
                if np.linalg.norm(env.drones[i] - env.drones[j]) <= env.comm_range:
                    edges.append((i, j))

        for i in range(n):
            if np.linalg.norm(env.drones[i] - env.source) <= env.comm_range:
                edges.append((i, n))        # n   = src index

        for i in range(n):
            if np.linalg.norm(env.drones[i] - env.dest) <= env.comm_range:
                edges.append((i, n + 1))    # n+1 = dst index

        links.append(edges)

        # check full chain for HUD
        chain = _chain_exists(env.drones, env.source, env.dest, env.comm_range)
        hud.append(
            f"Ep reward: {episode_reward:.1f}  |  "
            f"Step: {reward:.2f}  |  "
            f"Chain: {'YES' if chain else 'NO'}"
        )

        done = terminated or truncated

    print(f"Episode reward: {episode_reward:.2f}")

    np.savez(
        out_file,
        agent_positions = np.array(positions, dtype=np.int32),
        links           = np.array(links, dtype=object),
        hud             = np.array(hud, dtype=object),
        grid_size       = env.grid_size,
        num_agents      = n + 2,          # drones + src + dst
        comm_range      = env.comm_range,
        src             = np.array(env.source, dtype=np.int32),
        dst             = np.array(env.dest,   dtype=np.int32),
        src_idx         = np.int32(n),
        dst_idx         = np.int32(n + 1),
    )

    print(f"Saved replay → {out_file}")


def _chain_exists(drones, source, dest, comm_range):
    """BFS from source through drones to dest."""
    visited = set()
    queue   = ['src']
    while queue:
        node = queue.pop(0)
        if node == 'dst':
            return True
        pos = source if node == 'src' else (dest if node == 'dst' else drones[node])
        for j in range(len(drones)):
            if j not in visited:
                if np.linalg.norm(pos.astype(float) - drones[j].astype(float)) <= comm_range:
                    visited.add(j)
                    queue.append(j)
        if 'dst' not in visited:
            if np.linalg.norm(pos.astype(float) - dest.astype(float)) <= comm_range:
                visited.add('dst')
                queue.append('dst')
    return False


if __name__ == "__main__":
    run_and_record()