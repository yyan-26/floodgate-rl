import argparse
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from env import FloodGateEnv

p = argparse.ArgumentParser()
p.add_argument("--steps", type=int, default=1_000_000)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--timing-sigma", type=float, default=0.0)
p.add_argument("--tag", default="")
a = p.parse_args()

env = make_vec_env(FloodGateEnv, n_envs=8, seed=a.seed,
                   env_kwargs={"timing_sigma": a.timing_sigma})
model = PPO("MlpPolicy", env, n_steps=256, batch_size=512, gamma=0.995,
            ent_coef=0.01, learning_rate=3e-4, seed=a.seed, verbose=0, device="cpu")
model.learn(total_timesteps=a.steps)
name = f"ppo_floodgate{a.tag}_seed{a.seed}"
model.save(name)
print("saved", name)
