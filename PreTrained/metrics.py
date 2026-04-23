import numpy as np

class MetricsTracker:
    def __init__(self):
        self.rewards = []
        self.successes = []

    def add(self, reward, success):
        self.rewards.append(reward)
        self.successes.append(success)

    def report(self, window=100):
        recent_r = self.rewards[-window:]
        recent_s = self.successes[-window:]

        avg_reward = np.mean(recent_r)
        success_rate = np.mean(recent_s)

        print(f"Avg Reward: {avg_reward:.2f}")
        print(f"Success Rate: {success_rate*100:.1f}%")