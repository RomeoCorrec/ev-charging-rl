from ev_charging.agent.train_ppo import make_default_env, train
from ev_charging.env.charging_env import ChargingEnv


def test_make_default_env_returns_valid_charging_env():
    env = make_default_env(seed=0)
    assert isinstance(env, ChargingEnv)
    assert env.simulator.station.n_charge_points == 15
    assert env.simulator.station.total_power_budget_kw == 100.0


def test_train_runs_for_a_few_timesteps_without_error():
    model = train(total_timesteps=64, seed=0)
    assert model is not None
