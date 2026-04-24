# import random

# import matplotlib.pyplot as plt
# import numpy as np


# class Agent:
#     def __init__(self, comm_range, grid_size, name):
#         self.name = name
#         self.comm_range = comm_range
#         self.grid_size = grid_size
#         self.comm_layer = Comm_Layer(comm_range)

#         self.x = np.random.randint(0, grid_size)
#         self.y = np.random.randint(0, grid_size)

#         self.send_queue = []
#         self.recv_queue = []
#         self.unacked = {}  # seq → (packet, send_time)
#         self.seq_num = 0

#         self.env = None



#     def move(self, x,y):
#         self.x = x
#         self.y = y

#     def link(self, agent):
#         return self.comm_layer.can_transmit(self, agent)
        
    

#     def send_packet(self, dst, current_time):
#         print(f"{self.name}: Send packet function")
#         pkt = Packet(self, dst, self.seq_num, current_time)
#         self.unacked[self.seq_num] = (pkt, current_time, 0)
        

#         next_hop = self.get_next_hop(dst, pkt)
#         if next_hop:
#             print(f"{self.name} → {next_hop.name}")
#             self.send_queue.append((pkt, next_hop))
#         else:
#             print(f"{self.name} has no route!")

#         self.seq_num += 1



#     def process_received(self, current_time):
#         new_packets = []

#         for pkt in self.recv_queue:
#             pkt.info()

#             if pkt.dst == self:
#                 if not pkt.is_ack:
#                     print(f"{self.name} received DATA → sending ACK")

#                     ack = Packet(self, pkt.src, pkt.seq, current_time)
#                     ack.is_ack = True

#                     next_hop = self.get_next_hop(pkt.src, ack)
#                     if next_hop:
#                         print(f"{self.name} ACK → {next_hop.name}")
#                         self.send_queue.append((ack, next_hop))

#                 else:
#                     if pkt.seq in self.unacked:
#                         rtt = current_time - self.unacked[pkt.seq][1]
#                         print(f"{self.name} received ACK | RTT = {rtt}")
#                         self.env.rtts.append(rtt)
#                         self.env.total_delivered += 1
#                         del self.unacked[pkt.seq]

#             else:
#                 pkt.hops += 1
#                 next_hop = self.get_next_hop(pkt.dst, pkt)

#                 if next_hop:
#                     print(f"{self.name} forwarding -> {next_hop.name}")
#                     new_packets.append((pkt, next_hop))
#                 else:
#                     print(f"{self.name} cannot forward packet")
#                     self.env.total_dropped += 1

#         self.recv_queue = []
#         self.send_queue.extend(new_packets)


#     def check_timeouts(self, current_time, timeout=10, max_retries=3):
#         for seq in list(self.unacked.keys()):
#             pkt, send_time, retries = self.unacked[seq]
#             if current_time - send_time > timeout:
#                 if retries >= max_retries:
#                     print(f"{self.name} seq {seq} exceeded max retries → giving up")
#                     self.env.total_dropped += 1
#                     del self.unacked[seq]
#                     continue
#                 pkt.visited = {self.name}
#                 print(f"{self.name} timeout → retransmitting seq {seq} (attempt {retries+1})")
#                 next_hop = self.get_next_hop(pkt.dst, pkt)
#                 if next_hop:
#                     self.send_queue.append((pkt, next_hop))
#                 self.unacked[seq] = (pkt, current_time, retries + 1)

#     def get_next_hop(self, dst, pkt=None):
#         best_agent = None
#         best_dist = float('inf')

#         for agent in self.env.agents:
#             if agent == self:
#                 continue
#             if pkt and agent.name in pkt.visited:
#                 continue

#             if self.link(agent):
#                 dist = np.sqrt((agent.x - dst.x)**2 + (agent.y - dst.y)**2)

#                 if dist < best_dist:
#                     best_dist = dist
#                     best_agent = agent

#         return best_agent

#     def move_random(self):
#         linked_before = {a.name for a in self.env.agents if a != self and self.link(a)}

#         dx, dy = random.choice([(0,1),(0,-1),(1,0),(-1,0), (0,0)])
#         self.x = np.clip(self.x + dx, 0, self.grid_size - 1)
#         self.y = np.clip(self.y + dy, 0, self.grid_size - 1)

#         linked_after = {a.name for a in self.env.agents if a != self and self.link(a)}

#         for name in linked_before - linked_after:
#             print(f"[LINK BROKEN]  {self.name} ↔ {name}")
#             self.env.link_breaks += 1
#         for name in linked_after - linked_before:
#             print(f"[LINK FORMED]  {self.name} ↔ {name}")
#             self.env.link_formations += 1

    
    

#     def obs(self):
#         print(f"Agent x: {self.x}, Agent y: {self.y}")


# class Comm_Layer:
#     def __init__(self, comm_distance, speed=5.0):
#         self.comm_distance = comm_distance
#         self.speed = speed  # units per timestep

#     def distance(self, a1, a2):
#         return np.sqrt((a1.x - a2.x)**2 + (a1.y - a2.y)**2)

#     def can_transmit(self, a1, a2):
#         return self.distance(a1, a2) <= self.comm_distance

#     def transmission_delay(self, a1, a2):
#         dist = self.distance(a1, a2)
#         return int(np.ceil(dist / self.speed))


# class Packet:
#     def __init__(self, src, dst, seq, created_time):
#         self.src = src
#         self.dst = dst
#         self.seq = seq
#         self.created_time = created_time
#         self.hops = 0
#         self.is_ack = False
#         self.visited = {src.name}

#     def info(self):
#         print(f"Seq: {self.seq} Src: {self.src.name} Dst: {self.dst.name} ACK: {self.is_ack}")


# class Environment:
#     def __init__(self, size, agents, obsticles = False):
#         self.time = 0
#         self.obsticles = obsticles
#         self.agents = agents
#         self.size = size
#         self.grid = np.zeros((size, size))
#         self.in_flight = []  # (packet, receiver, delivery_time)

#         self.total_sent = 0
#         self.total_delivered = 0
#         self.total_dropped = 0
#         self.rtts = []
#         self.link_breaks = 0
#         self.link_formations = 0
#         self.connectivity_history = []

#         for agent in self.agents:
#             agent.env = self

#     def get_connectivity_graph(self):
#         graph = {}
#         for agent in self.agents:
#             graph[agent.name] = []
#             for other in self.agents:
#                 if other != agent and agent.link(other):
#                     graph[agent.name].append(other.name)
#         return graph

#     def print_connectivity(self):
#         graph = self.get_connectivity_graph()
#         print("[CONNECTIVITY]")
#         for agent, neighbors in graph.items():
#             print(f"  {agent} ↔ {neighbors}")

#     def add_agent(self, agent):
#         self.agents.append(agent)
    
#     def reset(self):
#         pass
#     def plot_network(self):
#         plt.figure(figsize=(6, 6))

#         for agent in self.agents:
#             for other in self.agents:
#                 if agent.link(other):
#                     plt.plot([agent.x, other.x], [agent.y, other.y],
#                             'b-', alpha=0.3, linewidth=1)

#         # draw agents
#         for agent in self.agents:
#             plt.scatter(agent.x, agent.y, s=200, zorder=5)
#             plt.annotate(agent.name, (agent.x, agent.y),
#                         textcoords="offset points", xytext=(8, 8), fontsize=12)

#         plt.xlim(-1, self.size)
#         plt.ylim(-1, self.size)
#         plt.grid(True, alpha=0.3)
#         plt.title(f"Network at step {self.time}")
#         plt.show()

#     def step(self):
#         print("\n" + "="*25)
#         print(f"STEP {self.time}")
#         print("="*25)

#         for agent in self.agents:
#             agent.move_random()

#         self.print_connectivity()

#         self.connectivity_history.append(self.get_connectivity_graph())

#         self.time += 1

#         # Transmit
#         for agent in self.agents:
#             self.transmit(agent)

#         # Deliver packets
#         self.process_in_flight()

#         # Process received
#         for agent in self.agents:
#             agent.process_received(self.time)
#             agent.check_timeouts(self.time)

#     def process_in_flight(self):
#         delivered = []

#         print(f"[ENV PROCESS IN FLIGHT]")

#         for pkt, receiver, t in self.in_flight:
#             if t <= self.time:
#                 print(f"Packet delivered to {receiver.name}")
#                 receiver.recv_queue.append(pkt)
#                 delivered.append((pkt, receiver, t))

#         for d in delivered:
#             self.in_flight.remove(d)



        

#     def link_agents(self, agent1, agent2):
#         if agent1.link(agent2) and agent2.link(agent1):
#             print("Agents successfully linked")
#             return True
#         return False

    
#     def transmit(self, sender):
#         if sender.send_queue:
#             pkt, receiver = sender.send_queue.pop(0)

#             if sender.comm_layer.can_transmit(sender, receiver):
#                 delay = sender.comm_layer.transmission_delay(sender, receiver)
#                 delivery_time = self.time + delay

#                 print(f"{sender.name} → {receiver.name} | delay={delay}")
#                 self.total_sent += 1

#                 self.in_flight.append((pkt, receiver, delivery_time))
#             else:
#                 print(f"{sender.name} cannot reach {receiver.name} → dropped")
#                 self.total_dropped += 1

#     def metrics(self):
#         total = self.total_delivered + self.total_dropped
#         psr  = self.total_delivered / total if total else 0
#         rtt  = np.mean(self.rtts) if self.rtts else 0
#         tput = self.total_delivered / self.time if self.time else 0
#         stability = self.link_breaks / self.time if self.time else 0
#         print(f"\nPacket Success Ratio={psr:.2f} | Loss={1-psr:.2f} | RTT={rtt:.2f} | Throughput={tput:.4f} | LinkBreaks/step={stability:.3f}")


#     def display(self):
#         for i in range(self.grid.size):
#             print(self.grid[i])


# if __name__ == "__main__":
#     grid_size = 10

#     agent1 = Agent(comm_range=4, grid_size=grid_size, name='a1')
#     agent2 = Agent(comm_range=4, grid_size=grid_size, name='a2')
#     agent3 = Agent(comm_range=4, grid_size=grid_size, name='a3')
#     env = Environment(grid_size, [agent1, agent2, agent3])

    

#     agent1.move(0,0)
#     agent2.move(6,4)
#     agent3.move(3,2)

#     agent1.send_packet(agent2, current_time=0)
#     print("Agent 1 packet transmission started")

#     for step in range(50):
#         env.step()

#         if step % 10 == 0:
#             env.plot_network();

#         if step % 5 == 0: 
#             agent1.send_packet(agent2, current_time=env.time)

#     env.metrics()


import random
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np


# ── COMM LAYER ────────────────────────────────────────────────────────────────
class Comm_Layer:
    def __init__(self, comm_distance, speed=5.0):
        self.comm_distance = comm_distance
        self.speed         = speed

    def distance(self, a1, a2):
        return np.sqrt((a1.x - a2.x)**2 + (a1.y - a2.y)**2)

    def can_transmit(self, a1, a2):
        return self.distance(a1, a2) <= self.comm_distance

    def transmission_delay(self, a1, a2):
        return max(1, int(np.ceil(self.distance(a1, a2) / self.speed)))


# ── PACKET ────────────────────────────────────────────────────────────────────
class Packet:
    def __init__(self, src, dst, seq, created_time):
        self.src          = src
        self.dst          = dst
        self.seq          = seq
        self.created_time = created_time
        self.hops         = 0
        self.is_ack       = False
        self.visited      = {src.name}

    def info(self):
        print(f"  Seq:{self.seq} {self.src.name}→{self.dst.name} "
              f"ACK:{self.is_ack} hops:{self.hops}")


# ── AGENT ─────────────────────────────────────────────────────────────────────
class Agent:
    def __init__(self, comm_range, grid_size, name,
                 is_src=False, is_dst=False):
        self.name       = name
        self.comm_range = comm_range
        self.grid_size  = grid_size
        self.comm_layer = Comm_Layer(comm_range)
        self.is_src     = is_src
        self.is_dst     = is_dst

        self.x = np.random.randint(0, grid_size)
        self.y = np.random.randint(0, grid_size)

        # velocity for SRC/DST nodes
        self.vx = random.choice([-1, 0, 0, 1])
        self.vy = random.choice([-1, 0, 0, 1])

        self.send_queue = []
        self.recv_queue = []
        self.unacked    = {}
        self.seq_num    = 0
        self.env        = None

    def move(self, x, y):
        self.x = int(np.clip(x, 0, self.grid_size - 1))
        self.y = int(np.clip(y, 0, self.grid_size - 1))

    def link(self, agent):
        return self.comm_layer.can_transmit(self, agent)

    def send_packet(self, dst, current_time):
        pkt = Packet(self, dst, self.seq_num, current_time)
        self.unacked[self.seq_num] = (pkt, current_time, 0)
        next_hop = self.get_next_hop(dst, pkt)
        if next_hop:
            self.send_queue.append((pkt, next_hop))
            print(f"  {self.name} → {next_hop.name} (seq {self.seq_num})")
        else:
            print(f"  {self.name}: no route to {dst.name} → dropped")
            self.env.total_dropped += 1
            del self.unacked[self.seq_num]
        self.seq_num += 1

    def process_received(self, current_time):
        new_packets = []
        for pkt in self.recv_queue:
            if pkt.dst == self:
                if not pkt.is_ack:
                    print(f"  {self.name} received DATA seq:{pkt.seq} → ACK")
                    ack         = Packet(self, pkt.src, pkt.seq, current_time)
                    ack.is_ack  = True
                    next_hop    = self.get_next_hop(pkt.src, ack)
                    if next_hop:
                        self.send_queue.append((ack, next_hop))
                else:
                    if pkt.seq in self.unacked:
                        rtt = current_time - self.unacked[pkt.seq][1]
                        print(f"  {self.name} received ACK seq:{pkt.seq} RTT={rtt}")
                        self.env.rtts.append(rtt)
                        self.env.total_delivered += 1
                        del self.unacked[pkt.seq]
            else:
                if pkt.dst.name in pkt.visited:
                    print(f"  {self.name} detected loop → drop")
                    self.env.total_dropped += 1
                    continue
                pkt.hops    += 1
                pkt.visited.add(self.name)
                next_hop = self.get_next_hop(pkt.dst, pkt)
                if next_hop:
                    print(f"  {self.name} forwarding to {next_hop.name}")
                    new_packets.append((pkt, next_hop))
                else:
                    print(f"  {self.name}: dead end → drop")
                    self.env.total_dropped += 1
        self.recv_queue = []
        self.send_queue.extend(new_packets)

    def check_timeouts(self, current_time, timeout=10, max_retries=3):
        for seq in list(self.unacked.keys()):
            pkt, send_time, retries = self.unacked[seq]
            if current_time - send_time > timeout:
                if retries >= max_retries:
                    print(f"  {self.name} seq:{seq} max retries → drop")
                    self.env.total_dropped += 1
                    del self.unacked[seq]
                    continue
                pkt.visited = {self.name}
                next_hop = self.get_next_hop(pkt.dst, pkt)
                if next_hop:
                    self.send_queue.append((pkt, next_hop))
                self.unacked[seq] = (pkt, current_time, retries + 1)

    def get_next_hop(self, dst, pkt=None):
        best_agent = None
        best_dist  = float('inf')
        for agent in self.env.agents:
            if agent == self:
                continue
            if pkt and agent.name in pkt.visited:
                continue
            if self.link(agent):
                dist = np.sqrt((agent.x - dst.x)**2 + (agent.y - dst.y)**2)
                if dist < best_dist:
                    best_dist  = dist
                    best_agent = agent
        return best_agent

    def move_random(self):
        """Relay agents move randomly. SRC/DST move with velocity + bounce."""
        linked_before = {a.name for a in self.env.agents
                         if a != self and self.link(a)}

        if self.is_src or self.is_dst:
            # velocity-based movement with wall bounce
            nx = self.x + self.vx
            ny = self.y + self.vy
            if nx < 0 or nx >= self.grid_size:
                self.vx = -self.vx
                nx = np.clip(nx, 0, self.grid_size - 1)
            if ny < 0 or ny >= self.grid_size:
                self.vy = -self.vy
                ny = np.clip(ny, 0, self.grid_size - 1)
            self.x, self.y = int(nx), int(ny)
        else:
            dx, dy = random.choice([(0,1),(0,-1),(1,0),(-1,0),(0,0)])
            self.x = int(np.clip(self.x + dx, 0, self.grid_size - 1))
            self.y = int(np.clip(self.y + dy, 0, self.grid_size - 1))

        linked_after = {a.name for a in self.env.agents
                        if a != self and self.link(a)}
        for name in linked_before - linked_after:
            self.env.link_breaks     += 1
        for name in linked_after - linked_before:
            self.env.link_formations += 1


# ── ENVIRONMENT ───────────────────────────────────────────────────────────────
class Environment:
    def __init__(self, size, agents):
        self.time                 = 0
        self.agents               = agents
        self.size                 = size
        self.in_flight            = []
        self.total_sent           = 0
        self.total_delivered      = 0
        self.total_dropped        = 0
        self.rtts                 = []
        self.link_breaks          = 0
        self.link_formations      = 0
        self.connectivity_history = []

        # replay recording
        self.rec_positions = []
        self.rec_links     = []
        self.rec_inflight  = []
        self.rec_hud       = []

        for agent in agents:
            agent.env = self

    def get_connectivity_graph(self):
        graph = {}
        for agent in self.agents:
            graph[agent.name] = [
                other.name for other in self.agents
                if other != agent and agent.link(other)
            ]
        return graph

    def _record(self):
        positions = [(a.x, a.y) for a in self.agents]
        links     = []
        for i, a in enumerate(self.agents):
            for j, b in enumerate(self.agents):
                if j > i and a.link(b):
                    links.append((i, j))
        inflight = [(pkt, recv.name) for pkt, recv, _ in self.in_flight]

        total = self.total_delivered + self.total_dropped
        psr   = self.total_delivered / total if total else 0.0
        hud   = (f"Step {self.time:>3}  "
                 f"PSR:{psr:.2f}  "
                 f"Del:{self.total_delivered}  "
                 f"Drop:{self.total_dropped}  "
                 f"RTT:{np.mean(self.rtts):.1f}" if self.rtts else
                 f"Step {self.time:>3}  "
                 f"PSR:{psr:.2f}  "
                 f"Del:{self.total_delivered}  "
                 f"Drop:{self.total_dropped}  "
                 f"RTT:--")

        self.rec_positions.append(positions)
        self.rec_links.append(links)
        self.rec_inflight.append(inflight)
        self.rec_hud.append(hud)

    def step(self):
        print(f"\n{'='*30}  STEP {self.time}  {'='*30}")

        for agent in self.agents:
            agent.move_random()

        self.connectivity_history.append(self.get_connectivity_graph())
        self._record()
        self.time += 1

        for agent in self.agents:
            self.transmit(agent)

        self.process_in_flight()

        for agent in self.agents:
            agent.process_received(self.time)
            agent.check_timeouts(self.time)

    def transmit(self, sender):
        if sender.send_queue:
            pkt, receiver = sender.send_queue.pop(0)
            if sender.comm_layer.can_transmit(sender, receiver):
                delay         = sender.comm_layer.transmission_delay(sender, receiver)
                delivery_time = self.time + delay
                self.total_sent += 1
                self.in_flight.append((pkt, receiver, delivery_time))
                print(f"  {sender.name}→{receiver.name} delay={delay}")
            else:
                print(f"  {sender.name} can't reach {receiver.name} → drop")
                self.total_dropped += 1

    def process_in_flight(self):
        delivered = []
        for entry in self.in_flight:
            pkt, receiver, t = entry
            if t <= self.time:
                receiver.recv_queue.append(pkt)
                delivered.append(entry)
        for d in delivered:
            self.in_flight.remove(d)

    def metrics(self):
        total    = self.total_delivered + self.total_dropped
        psr      = self.total_delivered / total if total else 0
        rtt      = np.mean(self.rtts) if self.rtts else 0
        tput     = self.total_delivered / self.time if self.time else 0
        stability = self.link_breaks / self.time if self.time else 0
        print(f"\n{'='*60}")
        print(f"FINAL METRICS")
        print(f"  PSR:              {psr:.3f}")
        print(f"  Packet Loss:      {1-psr:.3f}")
        print(f"  Avg RTT:          {rtt:.2f} steps")
        print(f"  Throughput:       {tput:.4f} pkts/step")
        print(f"  Link Breaks/step: {stability:.3f}")
        print(f"  Total Delivered:  {self.total_delivered}")
        print(f"  Total Dropped:    {self.total_dropped}")
        print(f"{'='*60}")
        return {
            "psr": round(psr, 3), "rtt": round(rtt, 2),
            "throughput": round(tput, 4),
            "link_breaks_per_step": round(stability, 3),
            "delivered": self.total_delivered,
            "dropped":   self.total_dropped,
        }


# ── VISUALISER ────────────────────────────────────────────────────────────────
BG_COLOUR   = "#0d0d17"
LINK_COLOUR = "#00FFCC55"
COLOURS     = ["#00FFCC", "#FFD700", "#7B68EE", "#FF8C00", "#FF4466"]


def play_replay(env, fps=4):
    T         = len(env.rec_positions)
    agents    = env.agents
    grid_size = env.size

    # find src and dst indices
    src_idx = next(i for i, a in enumerate(agents) if a.is_src)
    dst_idx = next(i for i, a in enumerate(agents) if a.is_dst)

    fig, ax = plt.subplots(figsize=(7, 7))
    fig.patch.set_facecolor(BG_COLOUR)

    def draw(t):
        ax.cla()
        ax.set_facecolor(BG_COLOUR)
        ax.set_xlim(-0.5, grid_size - 0.5)
        ax.set_ylim(-0.5, grid_size - 0.5)
        ax.set_aspect("equal")
        ax.tick_params(left=False, bottom=False,
                       labelleft=False, labelbottom=False)
        for spine in ax.spines.values():
            spine.set_edgecolor("#222233")

        # grid lines
        for v in range(grid_size):
            ax.axvline(v - 0.5, color="#111122", lw=0.3)
            ax.axhline(v - 0.5, color="#111122", lw=0.3)

        positions = env.rec_positions[t]
        links     = env.rec_links[t]

        # links
        for (i, j) in links:
            xi, yi = positions[i]
            xj, yj = positions[j]
            ax.plot([xi, xj], [yi, yj], color=LINK_COLOUR, lw=1.4, zorder=3)

        # src / dst
        sx, sy = positions[src_idx]
        dx, dy = positions[dst_idx]
        ax.scatter(sx, sy, c="lime", s=160, marker="*", zorder=8)
        ax.scatter(dx, dy, c="red",  s=160, marker="X", zorder=8)
        ax.text(sx, sy + 0.6, "SRC", color="lime", ha="center", fontsize=7)
        ax.text(dx, dy + 0.6, "DST", color="red",  ha="center", fontsize=7)

        # relay agents
        for i, (x, y) in enumerate(positions):
            if i == src_idx or i == dst_idx:
                continue
            col = COLOURS[i % len(COLOURS)]
            ax.add_patch(plt.Circle((x, y), 0.4, color=col,
                                    alpha=0.25, zorder=4))
            ax.plot(x, y, "o", color=col, markersize=10,
                    markeredgecolor="white", markeredgewidth=0.5, zorder=6)
            ax.text(x, y + 0.55, agents[i].name,
                    ha="center", fontsize=6, color=col, zorder=7)

        # in-flight packets
        for pkt, recv_name in env.rec_inflight[t]:
            recv_idx = next(i for i, a in enumerate(agents)
                            if a.name == recv_name)
            sx2, sy2 = positions[src_idx if pkt.src.name == agents[src_idx].name
                                  else next(i for i, a in enumerate(agents)
                                            if a.name == pkt.src.name)]
            rx2, ry2 = positions[recv_idx]
            # draw midpoint dot
            mx, my = (sx2 + rx2) / 2, (sy2 + ry2) / 2
            col = "#FF4466" if pkt.is_ack else "#FFFFFF"
            ax.plot(mx, my, "o", color=col, markersize=6, zorder=9)
            ax.plot([sx2, rx2], [sy2, ry2], color=col,
                    lw=0.8, alpha=0.4, linestyle="dashed", zorder=8)

        ax.set_title(env.rec_hud[t], fontsize=8,
                     color="#aaaacc", fontfamily="monospace", pad=4)

    plt.ion()
    fig.tight_layout(pad=1.5)
    dt = 1.0 / fps

    try:
        for t in range(T):
            draw(t)
            fig.canvas.draw()
            fig.canvas.flush_events()
            plt.pause(dt)
    except KeyboardInterrupt:
        pass

    plt.ioff()
    plt.show()


# ── MAIN ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    grid_size  = 15
    comm_range = 4
    num_steps  = 80
    send_every = 8

    # SRC and DST — moving endpoints
    src = Agent(comm_range=comm_range, grid_size=grid_size,
                name="SRC", is_src=True)
    dst = Agent(comm_range=comm_range, grid_size=grid_size,
                name="DST", is_dst=True)

    # place SRC bottom-left, DST top-right
    src.move(1, 1)
    dst.move(grid_size - 2, grid_size - 2)

    # give them slow but consistent velocities
    src.vx, src.vy =  1,  1
    dst.vx, dst.vy = -1, -1

    # relay drones
    relays = [
        Agent(comm_range=comm_range, grid_size=grid_size, name=f"R{i}")
        for i in range(4)
    ]

    all_agents = [src, dst] + relays
    env = Environment(grid_size, all_agents)

    # place relays roughly along the diagonal
    positions = [(4,4), (7,7), (10,10), (6,9)]
    for relay, (x, y) in zip(relays, positions):
        relay.move(x, y)

    print("Starting simulation...")
    print(f"Grid: {grid_size}×{grid_size} | "
          f"comm_range: {comm_range} | steps: {num_steps}")
    print(f"SRC starts at ({src.x},{src.y}) velocity ({src.vx},{src.vy})")
    print(f"DST starts at ({dst.x},{dst.y}) velocity ({dst.vx},{dst.vy})")

    # run simulation
    for step in range(num_steps):
        env.step()

        # send packet periodically
        if step % send_every == 0:
            src.send_packet(dst, current_time=env.time)

    # print final metrics
    results = env.metrics()

    # visualise
    print("\nStarting visualisation... (close window to exit)")
    play_replay(env, fps=8)