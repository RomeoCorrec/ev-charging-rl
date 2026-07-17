from __future__ import annotations

import streamlit as st
from stable_baselines3 import PPO

from ev_charging.agent.train_ppo import make_default_env
from ev_charging.baselines.policies import edf_policy, equal_share_policy, fcfs_policy
from ev_charging.viz.compare_strategies import ppo_policy_factory
from ev_charging.viz.metrics import run_episode
from ev_charging.viz.plots import plot_soc_traces

BASELINE_STRATEGIES = {
    "FCFS": fcfs_policy,
    "Répartition égale": equal_share_policy,
    "EDF": edf_policy,
}


def main() -> None:
    st.title("Station de recharge VE — comparaison de stratégies")

    strategy_names = list(BASELINE_STRATEGIES.keys())
    model = None
    try:
        model = PPO.load("ppo_ev_charging")
        strategy_names.append("PPO")
    except FileNotFoundError:
        st.info("ppo_ev_charging.zip introuvable — seules les baselines sont disponibles.")

    strategy = st.selectbox("Stratégie", strategy_names)
    seed = st.number_input("Seed de l'épisode", value=0, step=1)

    if st.button("Rejouer l'épisode"):
        env = make_default_env(seed=int(seed))
        policy_fn = (
            ppo_policy_factory(model) if strategy == "PPO" else BASELINE_STRATEGIES[strategy]
        )
        metrics, trace = run_episode(env, policy_fn, seed=int(seed), collect_trace=True)

        st.subheader("Métriques de l'épisode")
        st.json(metrics.__dict__)

        st.subheader("SoC par véhicule dans le temps")
        ax = plot_soc_traces(trace, title=f"SoC par VE — {strategy}")
        st.pyplot(ax.figure)


if __name__ == "__main__":
    main()
