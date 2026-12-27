"""Does PPO actually use the forecasts? Hide them at test time and see."""
import argparse, numpy as np
from stable_baselines3 import PPO
from env import FloodGateEnv

def run(policy, n=300, timing_sigma=0.0):
    costs = []
    for i in range(n):
        env = FloodGateEnv(timing_sigma=timing_sigma)
        obs, _ = env.reset(seed=100_000 + i)
        c, done = 0.0, False
        while not done:
            obs, r, done, _, _ = env.step(policy(obs))
            c -= r
        costs.append(c)
    return np.mean(costs)

p = argparse.ArgumentParser()
p.add_argument("--model", default="ppo_floodgate_seed0")
a = p.parse_args()
m = PPO.load(a.model, device="cpu")
act = lambda o: int(m.predict(o, deterministic=True)[0])

def hide(rain=False, sea=False):
    def pol(o):
        o = o.copy()
        if rain: o[5:8] = 0.0      # no rain forecast
        if sea:  o[2:5] = o[1]     # sea forecast = current sea (persistence)
        return act(o)
    return pol

print(f"{a.model}")
print(f"  full observations      {run(act):.3f}")
print(f"  no rain forecast       {run(hide(rain=True)):.3f}")
print(f"  no sea forecast        {run(hide(sea=True)):.3f}")
print(f"  no forecasts at all    {run(hide(rain=True, sea=True)):.3f}")
print(f"  forecast timing err 3h {run(act, timing_sigma=3):.3f}")
print(f"  forecast timing err 6h {run(act, timing_sigma=6):.3f}")
