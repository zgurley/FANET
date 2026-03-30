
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



    def move(self, x,y):
        self.x = x
        self.y = y

    def link(self, agent):
        #TODO Update code to use the comm layer class to link agents, then return the time to send packets as distance * comm_rate

        dist = np.sqrt((self.x - agent.x)**2 + (self.y - agent.y)**2)
        return dist <= self.comm_range
        
    

    def send_packet(self, dst, current_time):
        pkt = Packet(self, dst, self.seq_num, current_time)
        self.unacked[self.seq_num] = (pkt, current_time)
        self.send_queue.append(pkt)
        self.seq_num += 1



    def process_received(self, current_time):
        new_packets = []

        for pkt in self.recv_queue:
            if pkt.dst == self:
                if not pkt.is_ack:
                    # Send ACK
                    ack = Packet(self, pkt.src, pkt.seq, current_time)
                    ack.is_ack = True
                    self.send_queue.append(ack)
                else:
                    # ACK received → remove from unacked
                    if pkt.seq in self.unacked:
                        rtt = current_time - self.unacked[pkt.seq][1]
                        print(f"{self.name} RTT for seq {pkt.seq}: {rtt}")
                        del self.unacked[pkt.seq]
            else:
                # Forward packet (basic routing)
                new_packets.append(pkt)
                pkt.hops += 1

        self.recv_queue = []
        self.send_queue.extend(new_packets)


    def check_timeouts(self, current_time, timeout=5):
        for seq in list(self.unacked.keys()):
            pkt, send_time = self.unacked[seq]
            if current_time - send_time > timeout:
                print(f"{self.name} retransmitting seq {seq}")
                self.send_queue.append(pkt)
                self.unacked[seq] = (pkt, current_time)

    def obs(self):
        print(f"Agent x: {self.x}, Agent y: {self.y}")


class Comm_Layer:
    def __init__(self, comm_distance, speed=1.0):
        self.comm_distance = comm_distance
        self.speed = speed  # units per timestep

    def can_transmit(self, a1, a2):
        dist = np.sqrt((a1.x - a2.x)**2 + (a1.y - a2.y)**2)
        return dist <= self.comm_distance

    def transmission_delay(self, a1, a2):
        dist = np.sqrt((a1.x - a2.x)**2 + (a1.y - a2.y)**2)
        return int(np.ceil(dist / self.speed))


class Packet:
    def __init__(self, src, dst, seq, created_time):
        self.src = src
        self.dst = dst
        self.seq = seq
        self.created_time = created_time
        self.hops = 0
        self.is_ack = False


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

    def add_agent(self, agent):
        self.agents.append(agent)
    
    def reset(self):
        pass

    def step(self):
        self.time += 1



        # transmit between all pairs (simple)
        for a1 in self.agents:
            for a2 in self.agents:
                if a1 != a2:
                    self.transmit(a1, a2)

        self.process_in_flight()

        for agent in self.agents:
            agent.process_received(self.time)
            agent.check_timeouts(self.time)



    def process_in_flight(self):
        delivered = []

        for pkt, receiver, t in self.in_flight:
            if t <= self.time:
                receiver.recv_queue.append(pkt)
                delivered.append((pkt, receiver, t))

        for d in delivered:
            self.in_flight.remove(d)



        

    def link_agents(self, agent1, agent2):
        if agent1.link(agent2) and agent2.link(agent1):
            print("Agents successfully linked")
            return True
        return False

    def transmit(self, sender, receiver):
        if sender.comm_layer.can_transmit(sender, receiver):
            if sender.send_queue:
                pkt = sender.send_queue.pop(0)
                delay = sender.comm_layer.transmission_delay(sender, receiver)
                delivery_time = self.time + delay

                self.in_flight.append((pkt, receiver, delivery_time))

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
    agent2.move(9,9)
    agent3.move(5,5)

    agent1.send_packet(agent2, current_time=0)

    for _ in range(10):
        env.step()

