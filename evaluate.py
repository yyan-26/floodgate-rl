"""Compare PPO with rule-based gate operation on held-out storms."""
import argparse, numpy as np
from stable_baselines3 import PPO
from env import FloodGateEnv, rule_policy, always_closed, SWITCH_COST, PUMP_COST

def run(policy, extreme, n, seed0, timing_sigma=0.0):
    dmg, sw = [], []
    for i in range(n):
        env = FloodGateEnv(extreme=extreme, timing_sigma=timing_sigma)
        obs, _ = env.reset(seed=seed0 + i)
        D = S = P = 0.0
        done = False
        while not done:
            obs, r, done, _, info = env.step(policy(obs))
            D += info["damage"]; S += info["switch"]; P += info["pump"]
        dmg.append(D); sw.append((S, P))
    return np.array(dmg), np.array(sw)

def boot_ci(x, B=2000, rng=np.random.default_rng(0)):
    m = rng.choice(x, (B, len(x))).mean(1)
    return np.percentile(m, [2.5, 97.5])

p = argparse.ArgumentParser()
p.add_argument("--model", default="ppo_floodgate_seed0")
p.add_argument("--timing-sigma", type=float, default=0.0, help="timing error of test forecasts (h)")
p.add_argument("--n", type=int, default=300)
a = p.parse_args()
model = PPO.load(a.model, device="cpu")
ppo = lambda o: int(model.predict(o, deterministic=True)[0])
for extreme in (False, True):
    print(f"\n== {'extreme (unseen, 1.4x surge and rain)' if extreme else 'typical'} storms, n={a.n}, "
          f"forecast timing error {a.timing_sigma} h ==")
    for name, pol in [("always closed", always_closed), ("rule, pump at 0.8 m", rule_policy), ("rule, pump at 1.0 m", lambda o: rule_policy(o, 1.0)), ("PPO", ppo)]:
        d, s = run(pol, extreme, a.n, seed0=100_000, timing_sigma=a.timing_sigma)
        cost = d + SWITCH_COST * s[:, 0] + PUMP_COST * s[:, 1]
        lo, hi = boot_ci(cost)
        print(f"{name:26s} total cost {cost.mean():.3f} [95% CI {lo:.3f}-{hi:.3f}]  "
              f"damage {d.mean():.3f}  pump h {s[:,1].mean():.1f}  gate moves {s[:,0].mean():.1f}")
