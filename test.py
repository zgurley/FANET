import random

import matplotlib.pyplot as plt
import numpy as np


class Agent:
    def __init__(self, comm_range, grid_size, name):
        self.name = name
        self.comm_range = comm_range
        self.grid_size = grid_size
        self.comm_layer = Comm_Layer(comm_range)

        self.x = np.random.randint(0, grid_size)
        self.y = np.random.randint(0, grid_size)

        self.send_queue = []
        self.recv_queue = []
        self.unacked = {}  # seq → (packet, send_time)
        self.seq_num = 0

        self.env = None



    def move(self, x,y):
        self.x = x
        self.y = y

    def link(self, agent):
        return self.comm_layer.can_transmit(self, agent)
        
    

    def send_packet(self, dst, current_time):
        print(f"{self.name}: Send packet function")
        pkt = Packet(self, dst, self.seq_num, current_time)
        self.unacked[self.seq_num] = (pkt, current_time, 0)
        

        next_hop = self.get_next_hop(dst, pkt)
        if next_hop:
            print(f"{self.name} → {next_hop.name}")
            self.send_queue.append((pkt, next_hop))
        else:
            print(f"{self.name} has no route!")

        self.seq_num += 1



    def process_received(self, current_time):
        new_packets = []

        for pkt in self.recv_queue:
            pkt.info()

            if pkt.dst == self:
                if not pkt.is_ack:
                    print(f"{self.name} received DATA → sending ACK")

                    ack = Packet(self, pkt.src, pkt.seq, current_time)
                    ack.is_ack = True

                    next_hop = self.get_next_hop(pkt.src, ack)
                    if next_hop:
                        print(f"{self.name} ACK → {next_hop.name}")
                        self.send_queue.append((ack, next_hop))

                else:
                    if pkt.seq in self.unacked:
                        rtt = current_time - self.unacked[pkt.seq][1]
                        print(f"{self.name} received ACK | RTT = {rtt}")
                        self.env.rtts.append(rtt)
                        self.env.total_delivered += 1
                        del self.unacked[pkt.seq]

            else:
                pkt.hops += 1
                next_hop = self.get_next_hop(pkt.dst, pkt)

                if next_hop:
                    print(f"{self.name} forwarding -> {next_hop.name}")
                    new_packets.append((pkt, next_hop))
                else:
                    print(f"{self.name} cannot forward packet")
                    self.env.total_dropped += 1

        self.recv_queue = []
        self.send_queue.extend(new_packets)


    def check_timeouts(self, current_time, timeout=10, max_retries=3):
        for seq in list(self.unacked.keys()):
            pkt, send_time, retries = self.unacked[seq]
            if current_time - send_time > timeout:
                if retries >= max_retries:
                    print(f"{self.name} seq {seq} exceeded max retries → giving up")
                    self.env.total_dropped += 1
                    del self.unacked[seq]
                    continue
                pkt.visited = {self.name}
                print(f"{self.name} timeout → retransmitting seq {seq} (attempt {retries+1})")
                next_hop = self.get_next_hop(pkt.dst, pkt)
                if next_hop:
                    self.send_queue.append((pkt, next_hop))
                self.unacked[seq] = (pkt, current_time, retries + 1)

    def get_next_hop(self, dst, pkt=None):
        best_agent = None
        best_dist = float('inf')

        for agent in self.env.agents:
            if agent == self:
                continue
            if pkt and agent.name in pkt.visited:
                continue

            if self.link(agent):
                dist = np.sqrt((agent.x - dst.x)**2 + (agent.y - dst.y)**2)

                if dist < best_dist:
                    best_dist = dist
                    best_agent = agent

        return best_agent

    def move_random(self):
        linked_before = {a.name for a in self.env.agents if a != self and self.link(a)}

        dx, dy = random.choice([(0,1),(0,-1),(1,0),(-1,0), (0,0)])
        self.x = np.clip(self.x + dx, 0, self.grid_size - 1)
        self.y = np.clip(self.y + dy, 0, self.grid_size - 1)

        linked_after = {a.name for a in self.env.agents if a != self and self.link(a)}

        for name in linked_before - linked_after:
            print(f"[LINK BROKEN]  {self.name} ↔ {name}")
            self.env.link_breaks += 1
        for name in linked_after - linked_before:
            print(f"[LINK FORMED]  {self.name} ↔ {name}")
            self.env.link_formations += 1

    
    

    def obs(self):
        print(f"Agent x: {self.x}, Agent y: {self.y}")


class Comm_Layer:
    def __init__(self, comm_distance, speed=5.0):
        self.comm_distance = comm_distance
        self.speed = speed  # units per timestep

    def distance(self, a1, a2):
        return np.sqrt((a1.x - a2.x)**2 + (a1.y - a2.y)**2)

    def can_transmit(self, a1, a2):
        return self.distance(a1, a2) <= self.comm_distance

    def transmission_delay(self, a1, a2):
        dist = self.distance(a1, a2)
        return int(np.ceil(dist / self.speed))


class Packet:
    def __init__(self, src, dst, seq, created_time):
        self.src = src
        self.dst = dst
        self.seq = seq
        self.created_time = created_time
        self.hops = 0
        self.is_ack = False
        self.visited = {src.name}

    def info(self):
        print(f"Seq: {self.seq} Src: {self.src.name} Dst: {self.dst.name} ACK: {self.is_ack}")


class Environment:
    def __init__(self, size, agents, obsticles = False):
        self.time = 0
        self.obsticles = obsticles
        self.agents = agents
        self.size = size
        self.grid = np.zeros((size, size))
        self.in_flight = []  # (packet, receiver, delivery_time)

        self.total_sent = 0
        self.total_delivered = 0
        self.total_dropped = 0
        self.rtts = []
        self.link_breaks = 0
        self.link_formations = 0
        self.connectivity_history = []

        for agent in self.agents:
            agent.env = self

    def get_connectivity_graph(self):
        graph = {}
        for agent in self.agents:
            graph[agent.name] = []
            for other in self.agents:
                if other != agent and agent.link(other):
                    graph[agent.name].append(other.name)
        return graph

    def print_connectivity(self):
        graph = self.get_connectivity_graph()
        print("[CONNECTIVITY]")
        for agent, neighbors in graph.items():
            print(f"  {agent} ↔ {neighbors}")

    def add_agent(self, agent):
        self.agents.append(agent)
    
    def reset(self):
        pass
    def plot_network(self):
        plt.figure(figsize=(6, 6))

        for agent in self.agents:
            for other in self.agents:
                if agent.link(other):
                    plt.plot([agent.x, other.x], [agent.y, other.y],
                            'b-', alpha=0.3, linewidth=1)

        # draw agents
        for agent in self.agents:
            plt.scatter(agent.x, agent.y, s=200, zorder=5)
            plt.annotate(agent.name, (agent.x, agent.y),
                        textcoords="offset points", xytext=(8, 8), fontsize=12)

        plt.xlim(-1, self.size)
        plt.ylim(-1, self.size)
        plt.grid(True, alpha=0.3)
        plt.title(f"Network at step {self.time}")
        plt.show()

    def step(self):
        print("\n" + "="*25)
        print(f"STEP {self.time}")
        print("="*25)

        for agent in self.agents:
            agent.move_random()

        self.print_connectivity()

        self.connectivity_history.append(self.get_connectivity_graph())

        self.time += 1

        # Transmit
        for agent in self.agents:
            self.transmit(agent)

        # Deliver packets
        self.process_in_flight()

        # Process received
        for agent in self.agents:
            agent.process_received(self.time)
            agent.check_timeouts(self.time)

    def process_in_flight(self):
        delivered = []

        print(f"[ENV PROCESS IN FLIGHT]")

        for pkt, receiver, t in self.in_flight:
            if t <= self.time:
                print(f"Packet delivered to {receiver.name}")
                receiver.recv_queue.append(pkt)
                delivered.append((pkt, receiver, t))

        for d in delivered:
            self.in_flight.remove(d)



        

    def link_agents(self, agent1, agent2):
        if agent1.link(agent2) and agent2.link(agent1):
            print("Agents successfully linked")
            return True
        return False

    
    def transmit(self, sender):
        if sender.send_queue:
            pkt, receiver = sender.send_queue.pop(0)

            if sender.comm_layer.can_transmit(sender, receiver):
                delay = sender.comm_layer.transmission_delay(sender, receiver)
                delivery_time = self.time + delay

                print(f"{sender.name} → {receiver.name} | delay={delay}")
                self.total_sent += 1

                self.in_flight.append((pkt, receiver, delivery_time))
            else:
                print(f"{sender.name} cannot reach {receiver.name} → dropped")
                self.total_dropped += 1

    def metrics(self):
        total = self.total_delivered + self.total_dropped
        psr  = self.total_delivered / total if total else 0
        rtt  = np.mean(self.rtts) if self.rtts else 0
        tput = self.total_delivered / self.time if self.time else 0
        stability = self.link_breaks / self.time if self.time else 0
        print(f"\nPacket Success Ratio={psr:.2f} | Loss={1-psr:.2f} | RTT={rtt:.2f} | Throughput={tput:.4f} | LinkBreaks/step={stability:.3f}")


    def display(self):
        for i in range(self.grid.size):
            print(self.grid[i])


if __name__ == "__main__":
    grid_size = 10


    agent1 = Agent(comm_range=4, grid_size=grid_size, name='a1')
    agent2 = Agent(comm_range=4, grid_size=grid_size, name='a2')
    agent3 = Agent(comm_range=4, grid_size=grid_size, name='a3')
    env = Environment(grid_size, [agent1, agent2, agent3])

    

    agent1.move(0,0)
    agent2.move(6,4)
    agent3.move(3,2)

    agent1.send_packet(agent2, current_time=0)
    print("Agent 1 packet transmission started")

    for step in range(50):
        env.step()

        if step % 10 == 0:
            env.plot_network();

        if step % 5 == 0:
            agent1.send_packet(agent2, current_time=env.time)

    env.metrics()
