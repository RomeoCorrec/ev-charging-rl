# Simulation de station de recharge VE + agent RL

Simulation d'une station de recharge de véhicules électriques à puissance totale limitée,
environnement Gymnasium, baselines (FCFS, répartition égale, Earliest Deadline First) et
agent PPO (stable-baselines3), avec visualisation matplotlib et dashboard Streamlit.

## Architecture

- `src/ev_charging/simulation/` — cœur physique pur (aucune dépendance Gymnasium/SB3) :
  modèle de bornes/véhicules, arrivées Poisson, allocation de puissance sous contraintes.
- `src/ev_charging/env/` — wrapper Gymnasium (`ChargingEnv`) autour de la simulation.
- `src/ev_charging/baselines/` — politiques FCFS, répartition égale, EDF.
- `src/ev_charging/agent/` — entraînement PPO.
- `src/ev_charging/viz/` — métriques, graphiques matplotlib, dashboard Streamlit.

## Installation

```bash
uv sync
```

## Tests

```bash
uv run pytest
uv run ruff check src/
```

## Entraîner l'agent PPO

```bash
uv run python -m ev_charging.agent.train_ppo
```

## Comparer les stratégies

```bash
uv run python -m ev_charging.viz.compare_strategies
```

## Dashboard interactif

```bash
uv run streamlit run src/ev_charging/viz/dashboard.py
```

## Périmètre v1 — pistes d'amélioration

- Prix de l'électricité variable / arbitrage économique.
- V2G, dégradation batterie, contraintes réseau au-delà du budget total de la station.
- Rejeu de données réelles (dataset public) plutôt que des arrivées synthétiques.
- Épisodes multi-jours.
