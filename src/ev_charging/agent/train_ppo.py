from __future__ import annotations

from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env

from ev_charging.env.charging_env import ChargingEnv
from ev_charging.simulation.arrivals import ArrivalConfig
from ev_charging.simulation.models import ChargePoint, Station
from ev_charging.simulation.simulator import Simulator

DEFAULT_N_CHARGE_POINTS = 15
DEFAULT_MAX_POWER_KW = 22.0
DEFAULT_TOTAL_BUDGET_KW = 100.0
DEFAULT_EPISODE_STEPS = 96


def make_default_env(seed: int | None = None) -> ChargingEnv:
    charge_points = [
        ChargePoint(id=i, max_power_kw=DEFAULT_MAX_POWER_KW)
        for i in range(DEFAULT_N_CHARGE_POINTS)
    ]
    station = Station(
        charge_points=charge_points, total_power_budget_kw=DEFAULT_TOTAL_BUDGET_KW
    )
    simulator = Simulator(
        station=station,
        arrival_config=ArrivalConfig(),
        episode_steps=DEFAULT_EPISODE_STEPS,
        seed=seed,
    )
    return ChargingEnv(simulator=simulator)


def train(total_timesteps: int = 200_000, seed: int = 0) -> PPO:
    env = make_default_env(seed=seed)
    check_env(env, warn=True)
    model = PPO("MlpPolicy", env, verbose=0, seed=seed)
    model.learn(total_timesteps=total_timesteps)
    return model


if __name__ == "__main__":
    trained_model = train()
    trained_model.save("ppo_ev_charging")
