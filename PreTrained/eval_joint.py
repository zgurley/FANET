"""
evaluate_joint.py
─────────────────
Runs one episode using the trained movement PPO and trained routing PPO.
Saves replay to Logs/replay_joint_eval.npz for visualise.py.
"""

import os
import numpy as np
import torch
from stable_baselines3 import PPO
from train_ppo_routing import (
    RoutingPPONet, RoutingPPOController, PacketSim,
    chain_exists, build_routing_obs, get_neighbors,
    node_pos, ROUTE_OBS_DIM
)
from fanet_env import FANETEnv


def run_eval(
    move_model_path  = "fanet_ppo_dynamic2_final",
    route_model_path = "SavePoints/fanet_routing_ppo_v1.pth",
    out_file         = "Logs/replay_joint_eval2.npz",
    max_steps        = 200,
    send_every       = 10,
):
    os.makedirs("Logs", exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # load movement model
    move_model = PPO.load(move_model_path, device="cpu")
    move_model.policy.set_training_mode(False)
    print(f"Movement model loaded: {move_model_path}")

    # load routing model
    route_net = RoutingPPONet().to(device)
    ckpt = torch.load(route_model_path, map_location=device, weights_only=False)
    route_net.load_state_dict(ckpt["net_state_dict"])
    route_net.eval()
    route_net.requires_grad_(False)
    print(f"Routing model loaded: {route_model_path}")

    # build a deterministic routing controller
    # set entropy_coef=0 so it always picks the best action
    routing_ctrl = RoutingPPOController(route_net, None, device)

    # patch pick_action to be deterministic (argmax not sample)
    def deterministic_pick(node, neighbors, pkt, dp, src_pos, dst_pos, grid_size):
        obs   = build_routing_obs(node, neighbors, pkt, dp, src_pos, dst_pos, grid_size)
        obs_t = torch.FloatTensor(obs).unsqueeze(0).to(device)
        with torch.no_grad():
            logits, value = route_net(obs_t)
        valid_actions = list(range(len(neighbors))) + [6]  # MAX_NEIGHBORS
        mask = torch.full(logits.shape, float('-inf'), device=device)
        for a in valid_actions:
            mask[0, a] = 0.0
        action = (logits + mask).argmax().item()
        routing_ctrl.pending[pkt.seq] = (obs, action, 0.0, value.item())
        if action == 6:
            return action, None
        elif action < len(neighbors):
            return action, neighbors[action]
        else:
            return 6, None

    routing_ctrl.pick_action = deterministic_pick

    env = FANETEnv(comm_range=6)
    obs, _ = env.reset()

    sim = PacketSim(
        comm_range   = env.comm_range,
        routing_ctrl = routing_ctrl,
        grid_size    = env.grid_size,
    )

    positions, links_rec, hud_rec, packets_rec = [], [], [], []
    n = env.num_drones

    for step in range(max_steps):
        action, _ = move_model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, _ = env.step(action)

        dp      = env.drones
        src_pos = env.source
        dst_pos = env.dest

        chain = chain_exists(dp, src_pos, dst_pos, env.comm_range)

        if step % send_every == 0 and chain:
            sim.send_packet('src', 'dst', dp, src_pos, dst_pos, step)

        sim.transmit(dp, src_pos, dst_pos, step)
        sim.process_in_flight(step)
        sim.process_received(dp, src_pos, dst_pos, step)
        sim.retry_held(dp, src_pos, dst_pos, step)
        sim.check_timeouts(dp, src_pos, dst_pos, step)

        if not sim.active and chain:
            sim.send_packet('src', 'dst', dp, src_pos, dst_pos, step)

        # record positions
        frame = np.vstack([
            dp,
            src_pos[np.newaxis, :],
            dst_pos[np.newaxis, :]
        ]).astype(np.int32)
        positions.append(frame)

        # record links
        edges = []
        for i in range(n):
            for j in range(i + 1, n):
                if np.linalg.norm(dp[i] - dp[j]) <= env.comm_range:
                    edges.append((i, j))
        for i in range(n):
            if np.linalg.norm(dp[i] - src_pos) <= env.comm_range:
                edges.append((i, n))
        for i in range(n):
            if np.linalg.norm(dp[i] - dst_pos) <= env.comm_range:
                edges.append((i, n + 1))
        links_rec.append(edges)

        # record packets
        pkt_frame = []
        for (pkt, receiver, deliver_at, sender, delay) in sim.in_flight:
            s_pos    = node_pos(sender,   dp, src_pos, dst_pos)
            r_pos    = node_pos(receiver, dp, src_pos, dst_pos)
            progress = min(1.0, max(0.0,
                1.0 - (deliver_at - step) / delay))
            pkt_frame.append((
                float(s_pos[1]), float(s_pos[0]),
                float(r_pos[1]), float(r_pos[0]),
                float(progress), int(pkt.is_ack),
            ))
        packets_rec.append(pkt_frame)

        total_pkts = sim.total_delivered + sim.total_dropped
        psr = sim.total_delivered / total_pkts if total_pkts else 0.0
        hud_rec.append(
            f"Step {step:>3}/{max_steps}  "
            f"Chain: {'YES' if chain else 'NO '}  "
            f"PSR: {psr:.2f}  "
            f"Delivered: {sim.total_delivered}  "
            f"Dropped: {sim.total_dropped}"
        )

        if terminated or truncated:
            break

    total_pkts = sim.total_delivered + sim.total_dropped
    psr = sim.total_delivered / total_pkts if total_pkts else 0.0
    print(f"Episode complete — PSR={psr:.2f} | "
          f"Delivered={sim.total_delivered} | "
          f"Dropped={sim.total_dropped} | "
          f"Steps={step+1}")

    np.savez(
        out_file,
        agent_positions = np.array(positions,   dtype=np.int32),
        links           = np.array(links_rec,   dtype=object),
        hud             = np.array(hud_rec,     dtype=object),
        packets         = np.array(packets_rec, dtype=object),
        grid_size       = env.grid_size,
        num_agents      = n + 2,
        comm_range      = env.comm_range,
        src             = np.array(src_pos, dtype=np.int32),
        dst             = np.array(dst_pos, dtype=np.int32),
        src_idx         = np.int32(n),
        dst_idx         = np.int32(n + 1),
    )
    print(f"Replay saved → {out_file}")
    print("Run  python visualise.py Logs/replay_joint_eval2.npz  to watch.")


if __name__ == "__main__":
    run_eval()