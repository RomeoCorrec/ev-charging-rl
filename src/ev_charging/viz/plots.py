from __future__ import annotations

import matplotlib.pyplot as plt

from ev_charging.viz.metrics import EpisodeMetrics


def plot_soc_traces(
    trace: list[dict], title: str, ax: plt.Axes | None = None
) -> plt.Axes:
    if ax is None:
        _, ax = plt.subplots()
    by_vehicle: dict[int, list[tuple[int, float]]] = {}
    for record in trace:
        by_vehicle.setdefault(record["vehicle_id"], []).append(
            (record["step"], record["soc"])
        )
    for vehicle_id, points in by_vehicle.items():
        points.sort()
        steps = [p[0] for p in points]
        socs = [p[1] for p in points]
        ax.plot(steps, socs, label=f"VE {vehicle_id}")
    ax.set_xlabel("Pas de temps (15 min)")
    ax.set_ylabel("SoC")
    ax.set_title(title)
    return ax


def plot_strategy_comparison(
    metrics_by_strategy: dict[str, EpisodeMetrics],
) -> plt.Figure:
    strategies = list(metrics_by_strategy.keys())
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].bar(strategies, [m.mean_deficit for m in metrics_by_strategy.values()])
    axes[0].set_title("Déficit SoC moyen au départ")
    axes[1].bar(strategies, [m.deficit_variance for m in metrics_by_strategy.values()])
    axes[1].set_title("Variance du déficit (équité)")
    axes[2].bar(strategies, [m.mean_utilization for m in metrics_by_strategy.values()])
    axes[2].set_title("Taux d'utilisation de la puissance")
    fig.tight_layout()
    return fig
