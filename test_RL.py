import os
import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

# ──────────────────────────────────────────────
# OBSERVATION SPACE
# 3-channel grid image centered on the forwarding agent
# Channel 0: self position
# Channel 1: neighbors in comm range
# Channel 2: destination position
# ──────────────────────────────────────────────
NUM_CHANNELS = 3

def get_obs(agent, dst, grid_size):
    obs = np.zeros((NUM_CHANNELS, grid_size, grid_size), dtype=np.float32)

    # channel 0 — self
    obs[0, agent.x, agent.y] = 1.0

    # channel 1 — neighbors in range
    for other in agent.env.agents:
        if other != agent and agent.link(other):
            obs[1, other.x, other.y] = 1.0

    # channel 2 — destination
    obs[2, dst.x, dst.y] = 1.0

    return obs

MOVEMENT_ACTIONS = 5
ROUTING_ACTIONS = 5
MAX_NEIGHBORS = 5

MOVEMENT_MAP = {
    0: (0, 0),
    1: (0, 1),
    2: (0, -1),
    3: (1, 0),
    4: (-1, 0),
}

REWARD_DELIVERY =  10.0
REWARD_HOP =  -0.1
REWARD_DROP =  -5.0
REWARD_CONNECTED =   0.5
REWARD_ISOLATED  =  -2.0

# ──────────────────────────────────────────────
# MULTI-HEAD NETWORK
# Shared CNN backbone → two heads
# movement_head: Q values for movement actions
# routing_head:  Q values for routing actions
# ──────────────────────────────────────────────
class CombinedQNetwork(nn.Module):
    def __init__(self, grid_size):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU()
        )

        self.flatten_size = 32 * grid_size * grid_size

        self.shared_fc = nn.Sequential(
            nn.Linear(self.flatten_size, 128),
            nn.ReLU()
        )

        # two output heads
        self.movement_head = nn.Linear(128, MOVEMENT_ACTIONS)
        self.routing_head  = nn.Linear(128, ROUTING_ACTIONS)

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        x = self.shared_fc(x)
        return self.movement_head(x), self.routing_head(x)

# ──────────────────────────────────────────────
# REPLAY BUFFER
# Reused directly from GridWorld file
# ──────────────────────────────────────────────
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


# ──────────────────────────────────────────────
# SAVE / LOAD
# Reused directly from GridWorld file
# ──────────────────────────────────────────────
def save_checkpoint(policy_net, target_net, optimizer, episode, epsilon, reward_history, path):
    checkpoint = {
        "episode": episode,
        "policy_state_dict": policy_net.state_dict(),
        "target_state_dict": target_net.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epsilon": epsilon,
        "reward_history": reward_history,
    }
    os.makedirs("SavePoints", exist_ok=True)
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


# ──────────────────────────────────────────────
# COMBINED CONTROLLER
# One controller, one network, two heads
# Shared weights, single optimizer
# Separate replay buffers per task to avoid
# movement/routing experiences mixing
# ──────────────────────────────────────────────
class CombinedController:
    def __init__(self, policy_net, target_net, optimizer,
                 move_buffer, route_buffer,
                 epsilon, device, grid_size,
                 gamma=0.99, batch_size=64,
                 epsilon_min=0.05, epsilon_decay=0.995,
                 target_update=10):

        self.policy        = policy_net
        self.target        = target_net
        self.optimizer     = optimizer
        self.move_buffer   = move_buffer
        self.route_buffer  = route_buffer
        self.epsilon       = epsilon
        self.device        = device
        self.grid_size     = grid_size
        self.gamma         = gamma
        self.batch_size    = batch_size
        self.epsilon_min   = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.target_update = target_update
        self.steps         = 0

        self.move_last  = {}   # agent_name → (obs, action)
        self.route_last = {}   # agent_name → (obs, action, neighbors, dst)

    # ── MOVEMENT ──────────────────────────────
    def pick_move(self, agent, dst):
        obs = get_obs(agent, dst, self.grid_size)

        if random.random() < self.epsilon:
            action = random.randint(0, MOVEMENT_ACTIONS - 1)
        else:
            with torch.no_grad():
                move_q, _ = self.policy(
                    torch.FloatTensor(obs).unsqueeze(0).to(self.device))
                action = move_q.argmax().item()

        self.move_last[agent.name] = (obs, action)
        return MOVEMENT_MAP[action]

    def give_move_reward(self, agent_name, reward_val, next_obs, done=False):
        if agent_name not in self.move_last:
            return
        obs, action = self.move_last[agent_name]
        self.move_buffer.push(obs, action, reward_val, next_obs, float(done))
        del self.move_last[agent_name]
        self._train_move()

    # ── ROUTING ───────────────────────────────
    def pick_next_hop(self, agent, dst):
        neighbors = [a for a in agent.env.agents
                     if a != agent and agent.link(a)]
        if not neighbors:
            return None

        obs = get_obs(agent, dst, self.grid_size)

        if random.random() < self.epsilon:
            action = random.randint(0, len(neighbors) - 1)
        else:
            with torch.no_grad():
                _, route_q = self.policy(
                    torch.FloatTensor(obs).unsqueeze(0).to(self.device))
                action = route_q[0, :len(neighbors)].argmax().item()

        self.route_last[agent.name] = (obs, action, neighbors, dst)
        return neighbors[action]

    def give_route_reward(self, agent_name, reward_val, done=False):
        if agent_name not in self.route_last:
            return
        obs, action, neighbors, dst = self.route_last[agent_name]
        chosen   = neighbors[action]
        next_obs = get_obs(chosen, dst, self.grid_size)
        self.route_buffer.push(obs, action, reward_val, next_obs, float(done))
        del self.route_last[agent_name]
        self._train_route()

    # ── TRAINING ──────────────────────────────
    def _train_move(self):
        if len(self.move_buffer) < self.batch_size:
            return

        states, actions, rewards, next_states, dones = self.move_buffer.sample(self.batch_size)
        states, actions, rewards, next_states, dones = (
            states.to(self.device),  actions.to(self.device),
            rewards.to(self.device), next_states.to(self.device),
            dones.to(self.device)
        )

        move_q, _ = self.policy(states)
        q_values = move_q.gather(1, actions.unsqueeze(1))

        with torch.no_grad():
            move_tq, _ = self.target(next_states)
            td_targets  = rewards + self.gamma * move_tq.max(1)[0] * (1 - dones)

        loss = F.mse_loss(q_values.squeeze(), td_targets)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def _train_route(self):
        if len(self.route_buffer) < self.batch_size:
            return

        states, actions, rewards, next_states, dones = self.route_buffer.sample(self.batch_size)
        states, actions, rewards, next_states, dones = (
            states.to(self.device),  actions.to(self.device),
            rewards.to(self.device), next_states.to(self.device),
            dones.to(self.device)
        )

        _, route_q = self.policy(states)
        q_values   = route_q.gather(1, actions.unsqueeze(1))

        with torch.no_grad():
            _, route_tq = self.target(next_states)
            td_targets   = rewards + self.gamma * route_tq.max(1)[0] * (1 - dones)

        loss = F.mse_loss(q_values.squeeze(), td_targets)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def _decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        self.steps  += 1
        if self.steps % self.target_update == 0:
            self.target.load_state_dict(self.policy.state_dict())


# ──────────────────────────────────────────────
# AGENT
# ──────────────────────────────────────────────
class Agent:
    def __init__(self, comm_range, grid_size, name):
        self.name = name
        self.comm_range = comm_range
        self.grid_size  = grid_size
        self.comm_layer = Comm_Layer(comm_range)

        self.x = np.random.randint(0, grid_size)
        self.y = np.random.randint(0, grid_size)

        self.send_queue = []
        self.recv_queue = []
        self.unacked = {}
        self.seq_num = 0
        self.env = None
        self.controller = None  # CombinedController
        self.dst        = None  # destination agent

    def move(self, x, y):
        self.x = x
        self.y = y

    # def move_random(self):
    #     linked_before = {a.name for a in self.env.agents if a != self and self.link(a)}

    #     dx, dy = random.choice([(0, 1), (0, -1), (1, 0), (-1, 0), (0, 0)])
    #     self.x = np.clip(self.x + dx, 0, self.grid_size - 1)
    #     self.y = np.clip(self.y + dy, 0, self.grid_size - 1)

    #     linked_after = {a.name for a in self.env.agents if a != self and self.link(a)}

    #     for name in linked_before - linked_after:
    #         # print(f"[LINK BROKEN]  {self.name} ↔ {name}")
    #         self.env.link_breaks += 1
    #     for name in linked_after - linked_before:
    #         # print(f"[LINK FORMED]  {self.name} ↔ {name}")
    #         self.env.link_formations += 1

    def move_rl(self):
        dst = self.dst if self.dst else self

        dx, dy = self.controller.pick_move(self, dst)

        self.x = int(np.clip(self.x + dx, 0, self.grid_size - 1))
        self.y = int(np.clip(self.y + dy, 0, self.grid_size - 1))

        neighbors_after = [a for a in self.env.agents if a != self and self.link(a)]
        n_after = len(neighbors_after)

        if n_after == 0:
            move_reward = REWARD_ISOLATED
        else:
            move_reward = REWARD_CONNECTED * n_after

        for name in ({a.name for a in self.env.agents
                      if a != self and self.comm_layer.can_transmit(
                          type('p', (), {'x': self.x - dx, 'y': self.y - dy})(), a)} -
                     {a.name for a in neighbors_after}):
            # print(f"[LINK BROKEN]  {self.name} ↔ {name}")
            self.env.link_breaks += 1

        for name in ({a.name for a in neighbors_after} -
                     {a.name for a in self.env.agents
                      if a != self and self.comm_layer.can_transmit(
                          type('p', (), {'x': self.x - dx, 'y': self.y - dy})(), a)}):
            # print(f"[LINK FORMED]  {self.name} ↔ {name}")
            self.env.link_formations += 1

        next_obs = get_obs(self, dst, self.grid_size)
        self.controller.give_move_reward(self.name, move_reward, next_obs)

    def link(self, agent):
        return self.comm_layer.can_transmit(self, agent)

    def send_packet(self, dst, current_time):
        # print(f"{self.name}: Send packet function")
        self.dst = dst
        pkt = Packet(self, dst, self.seq_num, current_time)
        self.unacked[self.seq_num] = (pkt, current_time, 0)

        next_hop = self.get_next_hop(dst, pkt)
        if next_hop:
            # print(f"{self.name} → {next_hop.name}")
            self.send_queue.append((pkt, next_hop))
        else:
            # print(f"{self.name} has no route!")
            return

        self.seq_num += 1

    def process_received(self, current_time):
        new_packets = []

        for pkt in self.recv_queue:
            pkt.info()

            if pkt.dst == self:
                if not pkt.is_ack:
                    # print(f"{self.name} received DATA → sending ACK")
                    ack        = Packet(self, pkt.src, pkt.seq, current_time)
                    ack.is_ack = True
                    next_hop   = self.get_next_hop(pkt.src, ack)
                    if next_hop:
                        # print(f"{self.name} ACK → {next_hop.name}")
                        self.send_queue.append((ack, next_hop))
                else:
                    if pkt.seq in self.unacked:
                        rtt = current_time - self.unacked[pkt.seq][1]
                        # print(f"{self.name} received ACK | RTT = {rtt}")
                        self.env.rtts.append(rtt)
                        self.env.total_delivered += 1
                        if self.controller:
                            self.controller.give_route_reward(self.name, REWARD_DELIVERY, done=True)
                        del self.unacked[pkt.seq]

            else:
                if self.name in pkt.visited:
                    # print(f"{self.name} already visited → dropping")
                    self.env.total_dropped += 1
                    if self.controller:
                        self.controller.give_route_reward(self.name, REWARD_DROP, done=True)
                    continue

                pkt.visited.add(self.name)
                pkt.hops += 1

                next_hop = self.get_next_hop(pkt.dst, pkt)
                if next_hop:
                    # print(f"{self.name} forwarding → {next_hop.name}")
                    new_packets.append((pkt, next_hop))
                    if self.controller:
                        self.controller.give_route_reward(self.name, REWARD_HOP, done=False)
                else:
                    # print(f"{self.name} cannot forward packet")
                    self.env.total_dropped += 1
                    if self.controller:
                        self.controller.give_route_reward(self.name, REWARD_DROP, done=True)

        self.recv_queue = []
        self.send_queue.extend(new_packets)

    def check_timeouts(self, current_time, timeout=10, max_retries=3):
        for seq in list(self.unacked.keys()):
            pkt, send_time, retries = self.unacked[seq]
            if current_time - send_time > timeout:
                if retries >= max_retries:
                    # print(f"{self.name} seq {seq} exceeded max retries → giving up")
                    self.env.total_dropped += 1
                    del self.unacked[seq]
                    continue
                pkt.visited = {self.name}
                # print(f"{self.name} timeout → retransmitting seq {seq} (attempt {retries+1})")
                next_hop = self.get_next_hop(pkt.dst, pkt)
                if next_hop:
                    self.send_queue.append((pkt, next_hop))
                self.unacked[seq] = (pkt, current_time, retries + 1)

    def get_next_hop(self, dst, pkt=None):
        if self.controller:
            return self.controller.pick_next_hop(self, dst)
        best_agent, best_dist = None, float('inf')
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

    def obs(self):
        # print(f"Agent x: {self.x}, Agent y: {self.y}")
        return


# ──────────────────────────────────────────────
# COMM LAYER
# ──────────────────────────────────────────────
class Comm_Layer:
    def __init__(self, comm_distance, speed=5.0):
        self.comm_distance = comm_distance
        self.speed = speed

    def distance(self, a1, a2):
        return np.sqrt((a1.x - a2.x)**2 + (a1.y - a2.y)**2)

    def can_transmit(self, a1, a2):
        return self.distance(a1, a2) <= self.comm_distance

    def transmission_delay(self, a1, a2):
        return int(np.ceil(self.distance(a1, a2) / self.speed))


# ──────────────────────────────────────────────
# PACKET
# ──────────────────────────────────────────────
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
        # print(f"Seq: {self.seq} Src: {self.src.name} Dst: {self.dst.name} ACK: {self.is_ack}")
        return


# ──────────────────────────────────────────────
# ENVIRONMENT
# ──────────────────────────────────────────────
class Environment:
    def __init__(self, size, agents):
        self.time = 0
        self.agents = agents
        self.size = size
        self.grid = np.zeros((size, size))
        self.in_flight = []

        self.total_sent = 0
        self.total_delivered = 0
        self.total_dropped  = 0
        self.rtts = []
        self.link_breaks = 0
        self.link_formations = 0
        self.connectivity_history = []

        for agent in self.agents:
            agent.env = self

    def reset_metrics(self):
        self.total_sent = 0
        self.total_delivered = 0
        self.total_dropped = 0
        self.rtts = []
        self.time = 0
        self.in_flight = []

    def step(self):
        for agent in self.agents:
            agent.move_rl()

        self.connectivity_history.append(self.get_connectivity_graph())
        self.time += 1

        for agent in self.agents:
            self.transmit(agent)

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

    def transmit(self, sender):
        if sender.send_queue:
            pkt, receiver = sender.send_queue.pop(0)
            if sender.comm_layer.can_transmit(sender, receiver):
                delay = sender.comm_layer.transmission_delay(sender, receiver)
                delivery_time = self.time + delay
                self.total_sent += 1
                self.in_flight.append((pkt, receiver, delivery_time))
            else:
                # print(f"{sender.name} cannot reach {receiver.name} → dropped")
                self.total_dropped += 1
                if sender.controller:
                    sender.controller.give_route_reward(sender.name, REWARD_DROP, done=True)

    def get_connectivity_graph(self):
        return {agent.name: [a.name for a in self.agents if a != agent and agent.link(a)] for agent in self.agents}

    def metrics(self):
        total = self.total_delivered + self.total_dropped
        psr = self.total_delivered / total if total else 0
        rtt = np.mean(self.rtts) if self.rtts else 0
        tput = self.total_delivered / self.time if self.time else 0
        stab = self.link_breaks / self.time if self.time else 0
        print(f"PSR={psr:.2f} | Loss={1-psr:.2f} | RTT={rtt:.2f} | "
              f"Throughput={tput:.4f} | LinkBreaks/step={stab:.3f}")


# ──────────────────────────────────────────────
# SETUP
# ──────────────────────────────────────────────
grid_size = 10

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

policy_net = CombinedQNetwork(grid_size).to(device)
target_net = CombinedQNetwork(grid_size).to(device)
target_net.load_state_dict(policy_net.state_dict())

optimizer    = optim.Adam(policy_net.parameters(), lr=1e-3)
move_buffer  = ReplayBuffer(10000)
route_buffer = ReplayBuffer(10000)

gamma = 0.99
batch_size = 64
epsilon = 1.0
epsilon_decay = 0.995
epsilon_min = 0.05
target_update = 10

start_episode  = 0
reward_history = []

version   = 1
save_path = f"fanet_cnn_v{version}.pth"

os.makedirs("SavePoints", exist_ok=True)

full_path = os.path.join("SavePoints", save_path)
if os.path.exists(full_path):
    # start_episode, epsilon, reward_history = load_checkpoint(
    #     policy_net, target_net, optimizer, save_path, device
    # )
    start_episode = 0
    epsilon = 1.0
    print("Starting new training -- Change this")
else:
    start_episode = 0
    epsilon = 1.0
    print("Starting new training")


controller = CombinedController(
    policy_net, target_net, optimizer,
    move_buffer, route_buffer,
    epsilon, device, grid_size,
    gamma = gamma, batch_size = batch_size,
    epsilon_min = epsilon_min, epsilon_decay = epsilon_decay,
    target_update = target_update
)

episodes = 2000


# ──────────────────────────────────────────────
# TRAINING LOOP
# ──────────────────────────────────────────────
if __name__ == "__main__":
    agent1 = Agent(comm_range=5, grid_size=grid_size, name='a1')
    agent2 = Agent(comm_range=5, grid_size=grid_size, name='a2')
    agent3 = Agent(comm_range=5, grid_size=grid_size, name='a3')
    agent4 = Agent(comm_range=5, grid_size=grid_size, name='a4')
    agent5 = Agent(comm_range=5, grid_size=grid_size, name='a5')

    env = Environment(grid_size, [agent1, agent2, agent3, agent4, agent5])

    for a in [agent1, agent2, agent3, agent4, agent5]:
        a.controller = controller
        a.dst = agent2

    metrics = {"delivered": 0, "lost": 0, "total_steps": 0, "rtts": [], "total_reward": []}

    for episode in range(start_episode, episodes):
        agent1.move(0, 0)
        agent2.move(9, 9)
        agent3.move(3, 3)
        agent4.move(6, 3)
        agent5.move(3, 6)
        env.reset_metrics()

        agent1.send_packet(agent2, current_time=0)

        for _ in range(50):
            env.step()

        metrics["delivered"] += env.total_delivered
        metrics["lost"] += env.total_dropped
        metrics["total_steps"] += env.time
        metrics["rtts"].extend(env.rtts)

        reward_history.append(env.total_delivered)
        controller.epsilon = max(epsilon_min, controller.epsilon * epsilon_decay)
        metrics["total_reward"].append(env.total_delivered * 10 - env.total_dropped * 5)

        if (episode + 1) % 1 == 0:
            total = metrics["delivered"] + metrics["lost"]
            psr = metrics["delivered"] / total if total else 0
            rtt = np.mean(metrics["rtts"]) if metrics["rtts"] else 0
            tput = metrics["delivered"] / metrics["total_steps"] if metrics["total_steps"] else 0
            avg_reward = np.mean(metrics["total_reward"][-1:])

            print(f"Ep {episode+1} | ε={controller.epsilon:.3f} | PSR={psr:.2f} | "
                  f"Loss={1-psr:.2f} | RTT={rtt:.2f} | Throughput={tput:.4f} | AvgReward={avg_reward:.3f}")
            save_checkpoint(policy_net, target_net, optimizer, episode + 1, controller.epsilon, reward_history, save_path)