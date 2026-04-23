from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback
from fanet_env import FANETEnv
import numpy as np
import os
import torch


class TrainingLogger(BaseCallback):

    def __init__(self, save_folder="checkpoints"):
        super().__init__()
        self.episode_rewards = []
        self.episode_count = 0
        self.save_folder = save_folder

        os.makedirs(save_folder, exist_ok=True)

    def _on_step(self) -> bool:

        infos = self.locals.get("infos", [])

        for info in infos:
            if "episode" in info:

                self.episode_count += 1
                ep_reward = info["episode"]["r"]
                self.episode_rewards.append(ep_reward)

                if self.episode_count % 100 == 0:

                    avg_reward = np.mean(self.episode_rewards[-100:])

                    print(
                        f"\nEpisode {self.episode_count}"
                        f" | Avg Reward (last 100): {avg_reward:.2f}"
                    )

                    self.model.save(
                        f"{self.save_folder}/fanet_ppo_dynamic_ep{self.episode_count}"
                    )

                    torch.save(
                        self.model.policy.state_dict(),
                        f"{self.save_folder}/fanet_ppo_dynamic_ep{self.episode_count}.pth"
                    )

                    print("Checkpoint saved.")

        return True


# ---------------- TRAIN ----------------

env = FANETEnv()
check_env(env)
env = Monitor(env)

model_path = "fanet_ppo_dynamic_final"

if os.path.exists(model_path + ".zip"):
    print(f"Loading existing model from {model_path}")
    model = PPO.load(model_path, env=env)
else:
    print("Starting new model")
    model = PPO(
        "MlpPolicy",
        env,
        verbose=0,
        learning_rate=3e-4,
        n_steps=512,
        batch_size=64,
        gamma=0.99,
    )

model.learn(
    total_timesteps=400000,
    callback=TrainingLogger(),
    reset_num_timesteps=False
)

# model.learn(
#     total_timesteps=300_000,
#     callback=TrainingLogger()
# )

model.save("fanet_ppo_dynamic_final")
torch.save(model.policy.state_dict(), "fanet_ppo_dynamic_final.pth")

print("Training complete.")