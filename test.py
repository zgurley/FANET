
import numpy as np


class Agent:
    def __init__(self, comm_range, grid_size):
        self.comm_range = comm_range
        self.grid_size = grid_size
        self.x = np.random.randint(0, self.grid_size)
        self.y = np.random.randint(0, self.grid_size)

    def move(self, x,y):
        self.x = x
        self.y = y

    def link(self, agent):
        if abs((self.x - agent.x) + (self.y - agent.y)) <= self.comm_range:
            return True
        
        return False
    
    def obs(self):
        print(f"Agent x: {self.x}, Agent y: {self.y}")


class Environment:
    def __init__(self, size, obsticles = False):
        self.obsticles = obsticles
        self.size = size
        self.grid = np.array((size,size))

    def reset(self):
        pass

    def link_agents(self, agent1, agent2):
        if agent1.link(agent2) and agent2.link(agent1):
            print("Agents successfully linked")
            return True
        return False

        

    def display(self):
        for i in range(self.grid.size):
            print(self.grid[i])


class Comm_Layer:
    def __init__(self, comm_distance):
        self.comm_distance = comm_distance








if __name__ == "__main__":
    grid_size = 10


    agent1 = Agent(comm_range=4, grid_size=grid_size)
    agent2 = Agent(comm_range=4, grid_size=grid_size)
    env = Environment(grid_size)

    #print("Agents created")
    #env.display()


    agent1.obs()
    agent2.obs()
    env.link_agents(agent1, agent2)

