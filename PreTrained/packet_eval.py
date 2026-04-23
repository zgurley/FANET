# """
# fanet_packet_eval.py
# ────────────────────
# Runs the trained PPO movement policy and layers a full packet simulation
# on top. Routing is heuristic — each drone forwards to whichever connected
# neighbor is closest to DST.

# Metrics logged per episode:
#   - PSR  (packet success ratio = delivered / sent)
#   - RTT  (average round-trip time in steps)
#   - delivered, dropped, sent
#   - chain_pct (fraction of steps where full src→dst chain existed)

# Replay saved in the same .npz format as evaluate.py so visualise.py works.
# """

# import os
# import json
# import numpy as np
# from stable_baselines3 import PPO
# from fanet_env import FANETEnv


# # ── PACKET ────────────────────────────────────────────────────────────────────
# class Packet:
#     _next_seq = 0

#     def __init__(self, src, dst, created_step):
#         self.src          = src          # "src" or drone index
#         self.dst          = dst          # "dst" or drone index
#         self.seq          = Packet._next_seq
#         Packet._next_seq += 1
#         self.created_step = created_step
#         self.is_ack       = False
#         self.visited      = {src}
#         self.hops         = 0


# # ── HEURISTIC ROUTER ─────────────────────────────────────────────────────────
# def pick_next_hop(current, neighbors, drone_positions, dest_pos):
#     """
#     Forward to the neighbor closest to DST.
#     neighbors: list of node IDs ('src', 'dst', or drone index int)
#     current:   current node ID
#     """
#     if not neighbors:
#         return None

#     def dist_to_dst(n):
#         if n == 'dst':
#             return 0.0
#         if n == 'src':
#             return np.inf
#         return np.linalg.norm(drone_positions[n].astype(float) - dest_pos.astype(float))

#     return min(neighbors, key=dist_to_dst)


# # ── CONNECTIVITY ──────────────────────────────────────────────────────────────
# def get_neighbors(node, drone_positions, source, dest, comm_range):
#     """Return all nodes within comm_range of node."""
#     if node == 'src':
#         pos = source
#     elif node == 'dst':
#         pos = dest
#     else:
#         pos = drone_positions[node]

#     neighbors = []
#     for j in range(len(drone_positions)):
#         if j == node:
#             continue
#         if np.linalg.norm(pos.astype(float) - drone_positions[j].astype(float)) <= comm_range:
#             neighbors.append(j)

#     if node != 'src' and np.linalg.norm(pos.astype(float) - source.astype(float)) <= comm_range:
#         neighbors.append('src')

#     if node != 'dst' and np.linalg.norm(pos.astype(float) - dest.astype(float)) <= comm_range:
#         neighbors.append('dst')

#     return neighbors


# def chain_exists(drone_positions, source, dest, comm_range):
#     """BFS from source through drones to dest."""
#     visited = set()
#     queue   = ['src']
#     while queue:
#         node = queue.pop(0)
#         if node == 'dst':
#             return True
#         neighbors = get_neighbors(node, drone_positions, source, dest, comm_range)
#         for nb in neighbors:
#             if nb not in visited:
#                 visited.add(nb)
#                 queue.append(nb)
#     return False


# # ── PACKET SIMULATION ─────────────────────────────────────────────────────────
# class PacketSim:
#     def __init__(self, comm_range, timeout=15, max_retries=3):
#         self.comm_range  = comm_range
#         self.timeout     = timeout
#         self.max_retries = max_retries

#         self.send_queues = {}   # node → [(pkt, next_hop)]
#         self.recv_queues = {}   # node → [pkt]
#         self.in_flight   = []   # [(pkt, receiver, deliver_at_step)]
#         self.unacked     = {}   # seq → (pkt, sent_step, retries)

#         self.total_sent      = 0
#         self.total_delivered = 0
#         self.total_dropped   = 0
#         self.rtts            = []

#     def _node_ids(self, num_drones):
#         return ['src'] + list(range(num_drones)) + ['dst']

#     def _ensure_queues(self, node):
#         if node not in self.send_queues:
#             self.send_queues[node] = []
#         if node not in self.recv_queues:
#             self.recv_queues[node] = []

#     def send_packet(self, src, dst, drone_positions, source, dest, current_step):
#         pkt = Packet(src, dst, current_step)
#         self.unacked[pkt.seq] = (pkt, current_step, 0)
#         self.total_sent += 1
#         self._ensure_queues(src)

#         neighbors = get_neighbors(src, drone_positions, source, dest, self.comm_range)
#         next_hop  = pick_next_hop(src, neighbors, drone_positions, dest)

#         if next_hop is not None:
#             self.send_queues[src].append((pkt, next_hop))
#         else:
#             self.total_dropped += 1
#             del self.unacked[pkt.seq]

#     def transmit(self, drone_positions, source, dest, current_step):
#         for node, queue in self.send_queues.items():
#             if queue:
#                 pkt, receiver = queue.pop(0)
#                 pos_s = source if node     == 'src' else (dest if node     == 'dst' else drone_positions[node])
#                 pos_r = source if receiver == 'src' else (dest if receiver == 'dst' else drone_positions[receiver])
#                 dist  = np.linalg.norm(pos_s.astype(float) - pos_r.astype(float))
#                 if dist <= self.comm_range:
#                     delay = max(1, int(np.ceil(dist / 5.0)))
#                     self.in_flight.append((pkt, receiver, current_step + delay))
#                 else:
#                     self.total_dropped += 1

#     def process_in_flight(self, current_step):
#         delivered = []
#         for entry in self.in_flight:
#             pkt, receiver, deliver_at = entry
#             if deliver_at <= current_step:
#                 self._ensure_queues(receiver)
#                 self.recv_queues[receiver].append(pkt)
#                 delivered.append(entry)
#         for d in delivered:
#             self.in_flight.remove(d)

#     def process_received(self, drone_positions, source, dest, current_step):
#         for node in list(self.recv_queues.keys()):
#             new_sends = []
#             for pkt in self.recv_queues[node]:

#                 if pkt.dst == node:
#                     if not pkt.is_ack:
#                         # send ACK back
#                         ack          = Packet(node, pkt.src, current_step)
#                         ack.is_ack   = True
#                         ack.visited  = {node}
#                         neighbors    = get_neighbors(node, drone_positions, source, dest, self.comm_range)
#                         next_hop     = pick_next_hop(node, neighbors, drone_positions, source)
#                         if next_hop is not None:
#                             self._ensure_queues(node)
#                             new_sends.append((ack, next_hop))
#                     else:
#                         # ACK received by original sender
#                         orig_seq = pkt.seq  # ACK carries original seq
#                         # find matching unacked
#                         for seq, (orig_pkt, sent_step, _) in list(self.unacked.items()):
#                             if orig_pkt.src == pkt.dst and orig_pkt.dst == pkt.src:
#                                 rtt = current_step - sent_step
#                                 self.rtts.append(rtt)
#                                 self.total_delivered += 1
#                                 del self.unacked[seq]
#                                 break
#                 else:
#                     if node in pkt.visited:
#                         self.total_dropped += 1
#                         continue

#                     pkt.visited.add(node)
#                     pkt.hops += 1
#                     neighbors = get_neighbors(node, drone_positions, source, dest, self.comm_range)
#                     # exclude already-visited
#                     neighbors = [n for n in neighbors if n not in pkt.visited]
#                     next_hop  = pick_next_hop(node, neighbors, drone_positions, dest)

#                     if next_hop is not None:
#                         self._ensure_queues(node)
#                         new_sends.append((pkt, next_hop))
#                     else:
#                         self.total_dropped += 1

#             self.recv_queues[node] = []
#             self._ensure_queues(node)
#             self.send_queues[node].extend(new_sends)

#     def check_timeouts(self, drone_positions, source, dest, current_step):
#         for seq in list(self.unacked.keys()):
#             pkt, sent_step, retries = self.unacked[seq]
#             if current_step - sent_step > self.timeout:
#                 if retries >= self.max_retries:
#                     self.total_dropped += 1
#                     del self.unacked[seq]
#                     continue
#                 pkt.visited = {pkt.src}
#                 neighbors   = get_neighbors(pkt.src, drone_positions, source, dest, self.comm_range)
#                 next_hop    = pick_next_hop(pkt.src, neighbors, drone_positions, dest)
#                 if next_hop is not None:
#                     self._ensure_queues(pkt.src)
#                     self.send_queues[pkt.src].append((pkt, next_hop))
#                 self.unacked[seq] = (pkt, current_step, retries + 1)

#     @property
#     def active(self):
#         return (
#             self.in_flight
#             or any(q for q in self.send_queues.values())
#         )


# # ── MAIN EVALUATION ───────────────────────────────────────────────────────────
# def run_packet_eval(
#     model_path  = "fanet_ppo_random2_final",
#     out_file    = "Logs/replay_packet_eval.npz",
#     num_episodes= 1,
#     max_steps   = 200,
#     send_every  = 10,        # send a new packet every N steps
# ):
#     os.makedirs("Logs", exist_ok=True)

#     model = PPO.load(model_path, device="cpu")
#     model.policy.set_training_mode(False)

#     env = FANETEnv()

#     all_metrics = []

#     for ep in range(num_episodes):

#         obs, _ = env.reset()
#         sim    = PacketSim(comm_range=env.comm_range)

#         positions   = []
#         links_rec   = []
#         hud_rec     = []
#         chain_count = 0

#         n = env.num_drones

#         for step in range(max_steps):

#             # movement — use trained policy
#             action, _ = model.predict(obs, deterministic=True)
#             obs, _, terminated, truncated, _ = env.step(action)

#             dp = env.drones       # drone positions this step
#             src_pos = env.source
#             dst_pos = env.dest

#             # send packet periodically
#             if step % send_every == 0:
#                 sim.send_packet('src', 'dst', dp, src_pos, dst_pos, step)

#             # packet lifecycle
#             sim.transmit(dp, src_pos, dst_pos, step)
#             sim.process_in_flight(step)
#             sim.process_received(dp, src_pos, dst_pos, step)
#             sim.check_timeouts(dp, src_pos, dst_pos, step)

#             # resend if nothing active
#             if not sim.active:
#                 sim.send_packet('src', 'dst', dp, src_pos, dst_pos, step)

#             # record positions (drones + src + dst)
#             frame = np.vstack([dp, src_pos[np.newaxis, :], dst_pos[np.newaxis, :]]).astype(np.int32)
#             positions.append(frame)

#             # record links
#             edges = []
#             for i in range(n):
#                 for j in range(i + 1, n):
#                     if np.linalg.norm(dp[i] - dp[j]) <= env.comm_range:
#                         edges.append((i, j))
#             for i in range(n):
#                 if np.linalg.norm(dp[i] - src_pos) <= env.comm_range:
#                     edges.append((i, n))
#             for i in range(n):
#                 if np.linalg.norm(dp[i] - dst_pos) <= env.comm_range:
#                     edges.append((i, n + 1))
#             links_rec.append(edges)

#             # chain check
#             chain = chain_exists(dp, src_pos, dst_pos, env.comm_range)
#             if chain:
#                 chain_count += 1

#             total_pkts = sim.total_delivered + sim.total_dropped
#             psr        = sim.total_delivered / total_pkts if total_pkts else 0.0
#             avg_rtt    = np.mean(sim.rtts) if sim.rtts else 0.0

#             hud_rec.append(
#                 f"Step {step:>3}/{max_steps}  "
#                 f"Chain: {'YES' if chain else 'NO '}  "
#                 f"PSR: {psr:.2f}  "
#                 f"Delivered: {sim.total_delivered}  "
#                 f"Dropped: {sim.total_dropped}  "
#                 f"RTT: {avg_rtt:.1f}"
#             )

#             if terminated or truncated:
#                 break

#         # episode summary
#         total_pkts  = sim.total_delivered + sim.total_dropped
#         psr         = sim.total_delivered / total_pkts if total_pkts else 0.0
#         avg_rtt     = float(np.mean(sim.rtts)) if sim.rtts else 0.0
#         chain_pct   = chain_count / max(step + 1, 1)

#         metrics = {
#             "episode":       ep + 1,
#             "delivered":     sim.total_delivered,
#             "dropped":       sim.total_dropped,
#             "sent":          sim.total_sent,
#             "psr":           round(psr, 4),
#             "avg_rtt":       round(avg_rtt, 2),
#             "chain_pct":     round(chain_pct, 3),
#         }
#         all_metrics.append(metrics)

#         print(
#             f"Ep {ep+1} | "
#             f"PSR={psr:.2f} | "
#             f"Delivered={sim.total_delivered} | "
#             f"Dropped={sim.total_dropped} | "
#             f"AvgRTT={avg_rtt:.1f} | "
#             f"ChainPct={chain_pct:.2f}"
#         )

#         # save replay for the last episode
#         if ep == num_episodes - 1:
#             np.savez(
#                 out_file,
#                 agent_positions = np.array(positions, dtype=np.int32),
#                 links           = np.array(links_rec, dtype=object),
#                 hud             = np.array(hud_rec, dtype=object),
#                 grid_size       = env.grid_size,
#                 num_agents      = n + 2,
#                 comm_range      = env.comm_range,
#                 src             = np.array(src_pos, dtype=np.int32),
#                 dst             = np.array(dst_pos, dtype=np.int32),
#                 src_idx         = np.int32(n),
#                 dst_idx         = np.int32(n + 1),
#             )
#             print(f"Replay saved → {out_file}")

#     # save metrics summary
#     summary_path = out_file.replace(".npz", "_metrics.json")
#     with open(summary_path, "w") as f:
#         json.dump(all_metrics, f, indent=2)
#     print(f"Metrics saved → {summary_path}")

#     return all_metrics


# if __name__ == "__main__":
#     run_packet_eval(
#         model_path   = "fanet_ppo_random2_final",
#         out_file     = "Logs/replay_packet_eval.npz",
#         num_episodes = 5,
#         max_steps    = 200,
#         send_every   = 10,
#     )

"""
fanet_packet_eval.py
────────────────────
Runs the trained PPO movement policy and layers a full packet simulation
on top. Routing is heuristic — each drone forwards to whichever connected
neighbor is closest to DST.

Metrics logged per episode:
  - PSR  (packet success ratio = delivered / sent)
  - RTT  (average round-trip time in steps)
  - delivered, dropped, sent
  - chain_pct (fraction of steps where full src→dst chain existed)

Replay saved in the same .npz format as evaluate.py so visualise.py works.
Packets in-flight are saved per step so visualise.py can render them.
"""

import os
import json
import numpy as np
from stable_baselines3 import PPO
from fanet_env import FANETEnv


# ── PACKET ────────────────────────────────────────────────────────────────────
class Packet:
    _next_seq = 0

    def __init__(self, src, dst, created_step):
        self.src          = src
        self.dst          = dst
        self.seq          = Packet._next_seq
        Packet._next_seq += 1
        self.created_step = created_step
        self.is_ack       = False
        self.visited      = [src]   # ordered list so last = current sender
        self.hops         = 0


# ── HEURISTIC ROUTER ─────────────────────────────────────────────────────────
def pick_next_hop(current, neighbors, drone_positions, dest_pos):
    if not neighbors:
        return None

    def dist_to_dst(n):
        if n == 'dst':
            return 0.0
        if n == 'src':
            return np.inf
        return np.linalg.norm(drone_positions[n].astype(float) - dest_pos.astype(float))

    return min(neighbors, key=dist_to_dst)


# ── CONNECTIVITY ──────────────────────────────────────────────────────────────
def node_pos(node, drone_positions, source, dest):
    if node == 'src': return source
    if node == 'dst': return dest
    return drone_positions[node]


def get_neighbors(node, drone_positions, source, dest, comm_range):
    pos = node_pos(node, drone_positions, source, dest)
    neighbors = []
    for j in range(len(drone_positions)):
        if j == node:
            continue
        if np.linalg.norm(pos.astype(float) - drone_positions[j].astype(float)) <= comm_range:
            neighbors.append(j)
    if node != 'src' and np.linalg.norm(pos.astype(float) - source.astype(float)) <= comm_range:
        neighbors.append('src')
    if node != 'dst' and np.linalg.norm(pos.astype(float) - dest.astype(float)) <= comm_range:
        neighbors.append('dst')
    return neighbors


def chain_exists(drone_positions, source, dest, comm_range):
    visited = set()
    queue   = ['src']
    while queue:
        n = queue.pop(0)
        if n == 'dst':
            return True
        for nb in get_neighbors(n, drone_positions, source, dest, comm_range):
            if nb not in visited:
                visited.add(nb)
                queue.append(nb)
    return False


# ── PACKET SIMULATION ─────────────────────────────────────────────────────────
class PacketSim:
    def __init__(self, comm_range, timeout=15, max_retries=3):
        self.comm_range  = comm_range
        self.timeout     = timeout
        self.max_retries = max_retries

        self.send_queues = {}
        self.recv_queues = {}
        self.in_flight   = []   # [(pkt, receiver, deliver_at_step, sender, delay)]
        self.unacked     = {}   # seq → (pkt, sent_step, retries)

        self.total_sent      = 0
        self.total_delivered = 0
        self.total_dropped   = 0
        self.rtts            = []

    def _ensure(self, node):
        if node not in self.send_queues: self.send_queues[node] = []
        if node not in self.recv_queues: self.recv_queues[node] = []

    def send_packet(self, src, dst, dp, src_pos, dst_pos, step):
        pkt = Packet(src, dst, step)
        self.unacked[pkt.seq] = (pkt, step, 0)
        self.total_sent += 1
        self._ensure(src)
        neighbors = get_neighbors(src, dp, src_pos, dst_pos, self.comm_range)
        next_hop  = pick_next_hop(src, neighbors, dp, dst_pos)
        if next_hop is not None:
            self.send_queues[src].append((pkt, next_hop))
        else:
            self.total_dropped += 1
            del self.unacked[pkt.seq]

    def transmit(self, dp, src_pos, dst_pos, step):
        for n, queue in self.send_queues.items():
            if queue:
                pkt, receiver = queue.pop(0)
                s = node_pos(n,        dp, src_pos, dst_pos)
                r = node_pos(receiver, dp, src_pos, dst_pos)
                dist  = np.linalg.norm(s.astype(float) - r.astype(float))
                if dist <= self.comm_range:
                    delay = max(1, int(np.ceil(dist / 2.0)))
                    # store sender so visualiser knows where packet came from
                    self.in_flight.append((pkt, receiver, step + delay, n, delay))
                else:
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
        for n in list(self.recv_queues.keys()):
            new_sends = []
            for pkt in self.recv_queues[n]:
                if pkt.dst == n:
                    if not pkt.is_ack:
                        ack         = Packet(n, pkt.src, step)
                        ack.is_ack  = True
                        ack.visited = [n]
                        neighbors   = get_neighbors(n, dp, src_pos, dst_pos, self.comm_range)
                        next_hop    = pick_next_hop(n, neighbors, dp, src_pos)
                        if next_hop is not None:
                            self._ensure(n)
                            new_sends.append((ack, next_hop))
                    else:
                        for seq, (orig_pkt, sent_step, _) in list(self.unacked.items()):
                            if orig_pkt.src == pkt.dst and orig_pkt.dst == pkt.src:
                                self.rtts.append(step - sent_step)
                                self.total_delivered += 1
                                del self.unacked[seq]
                                break
                else:
                    if n in pkt.visited:
                        self.total_dropped += 1
                        continue
                    pkt.visited.append(n)
                    pkt.hops += 1
                    neighbors = get_neighbors(n, dp, src_pos, dst_pos, self.comm_range)
                    neighbors = [nb for nb in neighbors if nb not in pkt.visited]
                    next_hop  = pick_next_hop(n, neighbors, dp, dst_pos)
                    if next_hop is not None:
                        self._ensure(n)
                        new_sends.append((pkt, next_hop))
                    else:
                        self.total_dropped += 1
            self.recv_queues[n] = []
            self._ensure(n)
            self.send_queues[n].extend(new_sends)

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
                next_hop    = pick_next_hop(pkt.src, neighbors, dp, dst_pos)
                if next_hop is not None:
                    self._ensure(pkt.src)
                    self.send_queues[pkt.src].append((pkt, next_hop))
                self.unacked[seq] = (pkt, step, retries + 1)

    def get_packet_frames(self, step, dp, src_pos, dst_pos):
        """Return list of (xi, yi, xj, yj, progress, is_ack) for visualiser."""
        frames = []
        for (pkt, receiver, deliver_at, sender, delay) in self.in_flight:
            s_pos    = node_pos(sender,   dp, src_pos, dst_pos)
            r_pos    = node_pos(receiver, dp, src_pos, dst_pos)
            progress = 1.0 - max(0.0, (deliver_at - step) / delay)
            progress = min(1.0, max(0.0, progress))
            frames.append((
                float(s_pos[1]),   # sender   col (x in plot)
                float(s_pos[0]),   # sender   row (y in plot)
                float(r_pos[1]),   # receiver col
                float(r_pos[0]),   # receiver row
                float(progress),
                int(pkt.is_ack),
            ))
        return frames

    @property
    def active(self):
        return self.in_flight or any(q for q in self.send_queues.values())


# ── MAIN EVALUATION ───────────────────────────────────────────────────────────
def run_packet_eval(
    model_path   = "fanet_ppo_dynamic_final",
    out_file     = "Logs/replay_packet_eval_dynamic.npz",
    num_episodes = 1,
    max_steps    = 200,
    send_every   = 10,
):
    os.makedirs("Logs", exist_ok=True)

    model = PPO.load(model_path, device="cpu")
    model.policy.set_training_mode(False)

    env = FANETEnv()
    all_metrics = []

    for ep in range(num_episodes):

        obs, _ = env.reset()
        sim    = PacketSim(comm_range=env.comm_range)

        positions   = []
        links_rec   = []
        hud_rec     = []
        packets_rec = []   # in-flight packet positions per step
        chain_count = 0
        n = env.num_drones

        for step in range(max_steps):

            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, _ = env.step(action)

            dp      = env.drones
            src_pos = env.source
            dst_pos = env.dest

            if step % send_every == 0:
                sim.send_packet('src', 'dst', dp, src_pos, dst_pos, step)

            sim.transmit(dp, src_pos, dst_pos, step)
            sim.process_in_flight(step)

            # record in-flight packets BEFORE process_received removes them
            packets_rec.append(sim.get_packet_frames(step, dp, src_pos, dst_pos))

            sim.process_received(dp, src_pos, dst_pos, step)
            sim.check_timeouts(dp, src_pos, dst_pos, step)

            if not sim.active:
                sim.send_packet('src', 'dst', dp, src_pos, dst_pos, step)

            # positions
            frame = np.vstack([dp, src_pos[np.newaxis, :], dst_pos[np.newaxis, :]]).astype(np.int32)
            positions.append(frame)

            # links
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

            chain = chain_exists(dp, src_pos, dst_pos, env.comm_range)
            if chain:
                chain_count += 1

            total_pkts = sim.total_delivered + sim.total_dropped
            psr        = sim.total_delivered / total_pkts if total_pkts else 0.0
            avg_rtt    = np.mean(sim.rtts) if sim.rtts else 0.0

            hud_rec.append(
                f"Step {step:>3}/{max_steps}  "
                f"Chain: {'YES' if chain else 'NO '}  "
                f"PSR: {psr:.2f}  "
                f"Delivered: {sim.total_delivered}  "
                f"Dropped: {sim.total_dropped}  "
                f"RTT: {avg_rtt:.1f}"
            )

            if terminated or truncated:
                break

        total_pkts = sim.total_delivered + sim.total_dropped
        psr        = sim.total_delivered / total_pkts if total_pkts else 0.0
        avg_rtt    = float(np.mean(sim.rtts)) if sim.rtts else 0.0
        chain_pct  = chain_count / max(step + 1, 1)

        metrics = {
            "episode":   ep + 1,
            "delivered": sim.total_delivered,
            "dropped":   sim.total_dropped,
            "sent":      sim.total_sent,
            "psr":       round(psr, 4),
            "avg_rtt":   round(avg_rtt, 2),
            "chain_pct": round(chain_pct, 3),
        }
        all_metrics.append(metrics)

        print(
            f"Ep {ep+1} | PSR={psr:.2f} | "
            f"Delivered={sim.total_delivered} | Dropped={sim.total_dropped} | "
            f"AvgRTT={avg_rtt:.1f} | ChainPct={chain_pct:.2f}"
        )

        if ep == num_episodes - 1:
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

    summary_path = out_file.replace(".npz", "_metrics.json")
    with open(summary_path, "w") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"Metrics saved → {summary_path}")

    return all_metrics


if __name__ == "__main__":
    run_packet_eval(
        model_path   = "fanet_ppo_dynamic_final",
        out_file     = "Logs/replay_packet_eval_dynamic.npz",
        num_episodes = 5,
        max_steps    = 200,
        send_every   = 10,
    )