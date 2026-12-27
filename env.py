"""A toy flood-gate control environment (Gymnasium).

A coastal wall separates a city basin from the sea. Each hour of a synthetic
storm, the operator chooses whether the gate is open or closed and whether the
pump is on.

- Closing keeps storm surge out, but rain then accumulates inside the basin.
- Opening drains rain water out by gravity, but only while the basin is higher
  than the sea; if the sea is higher, surge flows in.

The agent observes noisy water levels and noisy short-term forecasts of sea
level and rainfall (a partially observed problem). A pump can lower the basin
even against a high sea, at an hourly cost. Reward is negative flood damage,
minus small costs for moving the gate and for pumping. This is a deliberately simple
stand-in for a real compound-flood emulator, built to study the control problem.
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces

HORIZON = 48            # hours per storm
FLOOD_LEVEL = 1.3       # basin level (m) above which damage starts
GATE_K = 0.35           # gate discharge coefficient (m per hour per sqrt(m))
BASIN_AREA_FACTOR = 1.0 # converts rainfall (m/h equivalent) to basin rise
OPENINGS = np.array([0.0, 1.0])      # gate closed / open
PUMP_RATE = 0.03                     # m/h removed by the pump, works against the sea
PUMP_COST = 0.01                     # cost per pumping hour (energy, wear)
SWITCH_COST = 0.02
# actions: 0 closed, 1 open, 2 closed + pump, 3 open + pump


def sample_storm(rng, extreme=False):
    """Return hourly sea level (m) and rainfall-driven inflow (m/h) arrays."""
    t = np.arange(HORIZON)
    tide = 0.5 * np.sin(2 * np.pi * (t / 12.42) + rng.uniform(0, 2 * np.pi))
    surge_peak = rng.uniform(0.8, 1.6) * (1.4 if extreme else 1.0)
    surge_t = rng.uniform(16, 32)
    surge_w = rng.uniform(4, 8)
    surge = surge_peak * np.exp(-0.5 * ((t - surge_t) / surge_w) ** 2)
    sea = 0.7 + tide + surge
    # rainfall peak may lead or lag the surge (compound flooding)
    rain_peak = rng.uniform(0.08, 0.16) * (1.4 if extreme else 1.0)
    rain_t = surge_t + rng.uniform(-10, 10)
    rain_w = rng.uniform(3, 7)
    rain = rain_peak * np.exp(-0.5 * ((t - rain_t) / rain_w) ** 2)
    return sea, rain


class FloodGateEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, obs_noise=0.05, forecast_noise=0.15, extreme=False,
                 timing_sigma=0.0):
        super().__init__()
        self.obs_noise = obs_noise
        self.forecast_noise = forecast_noise
        self.extreme = extreme
        # Std (hours) of the forecast's timing error at the +6 h lead.
        # 0 = forecasts always know when the peak arrives (original setting).
        self.timing_sigma = timing_sigma
        self.action_space = spaces.Discrete(4)
        # [basin level, sea level, sea fcst +1h/+3h/+6h, rain fcst +1h/+3h/+6h,
        #  current opening, time fraction]
        self.observation_space = spaces.Box(-10, 10, shape=(10,), dtype=np.float32)

    def _forecast(self, arr, lead, bias):
        # Timing error: the forecast looks at the wrong hour. The shift is fixed
        # for the whole storm (a forecast that is early stays early) and grows
        # with lead time: +6 h is off by `bias` hours, +1 h by about bias/6.
        shift = int(round(bias * lead / 6))
        i = int(np.clip(self.t + lead + shift, 0, HORIZON - 1))
        scale = self.forecast_noise * np.sqrt(lead)
        return arr[i] * (1 + self.np_random.normal(0, scale))

    def _obs(self):
        n = lambda: self.np_random.normal(0, self.obs_noise)
        return np.array([
            self.h_in + n(),
            self.sea[self.t] + n(),
            self._forecast(self.sea, 1, self.sea_bias),
            self._forecast(self.sea, 3, self.sea_bias),
            self._forecast(self.sea, 6, self.sea_bias),
            self._forecast(self.rain, 1, self.rain_bias) * 10,
            self._forecast(self.rain, 3, self.rain_bias) * 10,
            self._forecast(self.rain, 6, self.rain_bias) * 10,
            self.opening,
            self.t / HORIZON,
        ], dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.sea, self.rain = sample_storm(self.np_random, self.extreme)
        # One timing bias per storm for surge and one for rain (hours, +6 h lead)
        self.sea_bias = self.np_random.normal(0, self.timing_sigma) if self.timing_sigma else 0.0
        self.rain_bias = self.np_random.normal(0, self.timing_sigma) if self.timing_sigma else 0.0
        self.h_in = 0.5
        self.opening = 0.0
        self.t = 0
        return self._obs(), {}

    def step(self, action):
        a = int(action)
        new_opening = OPENINGS[a % 2]
        pump = a >= 2
        switch = abs(new_opening - self.opening)
        self.opening = new_opening
        sea = self.sea[self.t]
        diff = self.h_in - sea
        flow = GATE_K * self.opening * np.sign(diff) * np.sqrt(abs(diff))
        flow = np.clip(flow, -abs(diff), abs(diff))  # cannot overshoot equilibrium
        self.h_in = max(0.0, self.h_in + BASIN_AREA_FACTOR * self.rain[self.t] - flow
                        - (PUMP_RATE if pump else 0.0))
        excess = max(0.0, self.h_in - FLOOD_LEVEL)
        damage = excess ** 2
        reward = -(damage + SWITCH_COST * switch + (PUMP_COST if pump else 0.0))
        self.t += 1
        terminated = self.t >= HORIZON
        info = {"damage": damage, "switch": switch, "pump": float(pump)}
        obs = self._obs() if not terminated else np.zeros(10, dtype=np.float32)
        return obs, reward, terminated, False, info


def rule_policy(obs, pump_on=0.8):
    """Common practice: open the gate when the basin is higher than the sea,
    otherwise close it; switch the pump on once the basin passes a threshold."""
    h_in, sea = obs[0], obs[1]
    gate = 1 if h_in > sea + 0.05 else 0
    pump = h_in > pump_on
    return gate + (2 if pump else 0)


def always_closed(obs):
    return 0
