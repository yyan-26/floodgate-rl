# Flood-gate control with RL (toy environment)

A small exploratory project: can a PPO agent operate a coastal flood gate and a
pump during a storm better than the rule-based operation used in practice?

## The problem

A wall separates a city basin from the sea. Each hour of a 48-hour synthetic
storm, the agent chooses: gate closed or open, pump on or off.

- **Closing** keeps storm surge out, but rain then accumulates inside.
- **Opening** drains water by gravity, but only while the basin is higher than
  the sea; otherwise surge flows in.
- **Pumping** lowers the basin even against a high sea, but costs energy.

Storms combine tide, a surge peak and a rainfall peak whose timing and size are
random, so rain and surge sometimes arrive together (compound flooding). The
agent sees **noisy** water levels and **noisy** +1/+3/+6 h forecasts of sea level
and rainfall, so the problem is partially observed.

Reward = −(flood damage + 0.02 × gate moves + 0.01 × pump hours), where damage is
the squared exceedance of the basin above the flood level.

## Baselines

- **Always closed**
- **Rule-based** (common practice): open the gate when the basin is above the sea,
  otherwise close it; turn the pump on once the basin exceeds a threshold
  (0.8 m or 1.0 m).

## Results

PPO (Stable-Baselines3, 1M steps, 8 parallel envs, ~2 min on 2 CPU cores),
evaluated on 300 held-out storms. A rerun of seed 0 on a different machine gave
0.254 on typical storms (vs 0.250 below), so results reproduce up to small
numerical differences. Brackets: 95% bootstrap CI of mean total cost.

| Policy | Typical storms | Extreme, unseen storms (1.4× surge and rain) |
|---|---|---|
| Always closed | 11.62 [10.25–13.19] | 37.34 [33.47–41.34] |
| Rule, pump at 0.8 m | 0.348 [0.313–0.386] | 1.661 [1.412–1.939] |
| Rule, pump at 1.0 m | 0.337 [0.297–0.383] | 1.769 [1.511–2.063] |
| **PPO, seed 0** | **0.250** [0.218–0.291] | **1.381** [1.148–1.633] |
| **PPO, seed 1** | **0.240** [0.206–0.283] | 1.532 [1.250–1.841] |

- On typical storms, PPO cuts total cost by about **28%** versus the best rule,
  with **~40% fewer pump hours** (7.7 vs 13.2) and fewer gate moves, at similar
  flood damage. It learns to pump only when forecasts show rain arriving while
  the sea is high, instead of reacting to a fixed level.
- On **extreme storms outside the training distribution**, PPO is still lower on
  average, but the confidence intervals overlap with the rule and the gain
  varies by seed. Robustness to unseen extremes is the open problem.

## Experiment 2: forecasts that get the timing wrong

Real forecasts often get the *timing* of a peak wrong, not only its size. In the
first version, forecasts always knew which hour the peak would arrive. I added
a timing error (`timing_sigma`): each storm gets one bias for surge and one for
rain, so a forecast that is early stays early for the whole storm, and the
shift grows with lead time (+6 h is off by the full bias, +1 h by about a sixth).

**Does PPO actually use the forecasts?** Hiding them at test time
(`ablation.py`, typical storms, mean total cost; best rule = 0.337):

| Test condition | PPO seed 0 | PPO seed 1 |
|---|---|---|
| Full observations | 0.250 | 0.240 |
| No rain forecast | 0.409 | 0.279 |
| No sea-level forecast | 0.284 | 0.340 |
| No forecasts at all | 0.402 | 0.364 |
| Forecast timing error 3 h | 0.269 | 0.257 |
| Forecast timing error 6 h | 0.356 | 0.316 |

- Without forecasts PPO is **worse than the rule** (0.36–0.40 vs 0.34): its whole
  advantage comes from acting on forecasts. The two seeds lean on different
  forecasts (seed 0 on rain, seed 1 on sea level).
- A **3 h** timing error barely hurts (+7%), but with **6 h** the advantage over
  the rule mostly disappears.
- Retraining PPO with 3 h timing error in training (`--timing-sigma 3`) gave
  0.262 and 0.248 on the 3 h test, about the same as the original agents, so at
  this error level training on realistic forecasts was not needed.
- **Retraining with a 6 h timing error** (`--timing-sigma 6`, seed 0) partly
  recovers the edge: total cost **0.308** [0.260–0.364] on the 6 h test, versus
  0.356 for the agent trained on perfectly timed forecasts and 0.338
  [0.297–0.386] for the best rule. The intervals overlap, so the remaining gain
  over the rule is not significant. The retrained agent pumps less (8.2 h) and
  accepts more flood damage (0.147 vs 0.085): when forecasts are unreliable,
  acting early on them is often wasted, so it acts early less often.
- On extreme storms with a 6 h timing error, the retrained agent (1.633) and the
  rule (1.654) are essentially tied.

**Takeaway:** the value of the learned policy comes from forecasts, and it shrinks
as forecasts get less reliable. Training on realistically imperfect forecasts
helps, but does not fully close the gap.

## Limitations and next steps

- The hydraulics are a toy model, not a physical or emulated flood model.
- Rewards are unconstrained; a real system needs **hard safety constraints**
  (e.g., never open while surge inflow exceeds a threshold): constrained RL /
  shielding is a natural next step.
- Compare against a model-predictive control baseline that uses the same forecasts.
- Paired comparison over more seeds; recurrent policies for partial observability.

## Run

```bash
pip install -r requirements.txt
python train.py --seed 0          # ~2 min on CPU
python evaluate.py --model ppo_floodgate_seed0

# Experiment 2: forecast timing error
python evaluate.py --model ppo_floodgate_seed0 --timing-sigma 3
python train.py --seed 0 --timing-sigma 3 --tag _timing3
python ablation.py --model ppo_floodgate_seed0
```
