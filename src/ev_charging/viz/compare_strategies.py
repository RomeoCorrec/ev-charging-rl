from __future__ import annotations

from stable_baselines3 import PPO

from ev_charging.agent.train_ppo import make_default_env
from ev_charging.baselines.policies import edf_policy, equal_share_policy, fcfs_policy
from ev_charging.viz.metrics import run_episode
from ev_charging.viz.plots import plot_strategy_comparison

SEED = 123
STRATEGIES = {
    "FCFS": fcfs_policy,
    "Répartition égale": equal_share_policy,
    "EDF": edf_policy,
}


def ppo_policy_factory(model: PPO):
    def policy(env, obs):
        action, _ = model.predict(obs, deterministic=True)
        return action

    return policy


def main() -> None:
    metrics_by_strategy = {}
    for name, policy_fn in STRATEGIES.items():
        env = make_default_env(seed=SEED)
        metrics, _ = run_episode(env, policy_fn, seed=SEED)
        metrics_by_strategy[name] = metrics

    try:
        model = PPO.load("ppo_ev_charging")
        env = make_default_env(seed=SEED)
        metrics, _ = run_episode(env, ppo_policy_factory(model), seed=SEED)
        metrics_by_strategy["PPO"] = metrics
    except FileNotFoundError:
        print("ppo_ev_charging.zip not found — skipping PPO in the comparison.")

    fig = plot_strategy_comparison(metrics_by_strategy)
    fig.savefig("comparison.png")
    print("Saved comparison.png")
    for name, m in metrics_by_strategy.items():
        print(name, m)


if __name__ == "__main__":
    main()
