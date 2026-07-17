from __future__ import annotations

import json
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components
from stable_baselines3 import PPO

from ev_charging.agent.train_ppo import make_default_env
from ev_charging.baselines.policies import edf_policy, equal_share_policy, fcfs_policy
from ev_charging.viz.compare_strategies import ppo_policy_factory
from ev_charging.viz.metrics import run_episode
from ev_charging.viz.playback import build_playback_data
from ev_charging.viz.plots import plot_soc_traces

BASELINE_STRATEGIES = {
    "FCFS": fcfs_policy,
    "Répartition égale": equal_share_policy,
    "EDF": edf_policy,
}

PLAYBACK_TEMPLATE_PATH = Path(__file__).parent / "static" / "playback.html"


def _render_playback(frames: list[dict]) -> None:
    template = PLAYBACK_TEMPLATE_PATH.read_text(encoding="utf-8")
    html = template.replace("__PLAYBACK_DATA__", json.dumps(frames))
    components.html(html, height=420, scrolling=False)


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
        policy_fn = (
            ppo_policy_factory(model) if strategy == "PPO" else BASELINE_STRATEGIES[strategy]
        )

        metrics_tab, animated_tab = st.tabs(["Vue métriques", "Vue animée"])

        with metrics_tab:
            env = make_default_env(seed=int(seed))
            metrics, trace = run_episode(env, policy_fn, seed=int(seed), collect_trace=True)
            st.subheader("Métriques de l'épisode")
            st.json(metrics.__dict__)
            st.subheader("SoC par véhicule dans le temps")
            ax = plot_soc_traces(trace, title=f"SoC par VE — {strategy}")
            st.pyplot(ax.figure)

        with animated_tab:
            env = make_default_env(seed=int(seed))
            frames = build_playback_data(env, policy_fn, seed=int(seed))
            _render_playback(frames)


if __name__ == "__main__":
    main()
