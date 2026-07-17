import matplotlib

matplotlib.use("Agg")

from ev_charging.viz.metrics import EpisodeMetrics
from ev_charging.viz.plots import plot_soc_traces, plot_strategy_comparison


def test_plot_soc_traces_returns_axes_with_one_line_per_vehicle():
    trace = [
        {"step": 0, "charge_point": 0, "vehicle_id": 1, "soc": 0.2},
        {"step": 1, "charge_point": 0, "vehicle_id": 1, "soc": 0.3},
        {"step": 0, "charge_point": 1, "vehicle_id": 2, "soc": 0.5},
    ]
    ax = plot_soc_traces(trace, title="test")
    assert len(ax.lines) == 2


def test_plot_strategy_comparison_returns_figure_with_three_axes():
    metrics_by_strategy = {
        "FCFS": EpisodeMetrics(0.0, 0.1, 0.01, 0.5, 10, 0),
        "EDF": EpisodeMetrics(0.0, 0.05, 0.005, 0.6, 10, 0),
    }
    fig = plot_strategy_comparison(metrics_by_strategy)
    assert len(fig.axes) == 3
