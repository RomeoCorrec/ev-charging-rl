from __future__ import annotations

import numpy as np


def allocate_power(
    requested_kw: np.ndarray,
    charge_point_max_kw: np.ndarray,
    total_budget_kw: float,
) -> np.ndarray:
    """Project requested power onto per-charge-point and station-wide constraints.

    Caps each request at its charge point's max, then scales the whole vector down
    proportionally if the sum still exceeds the station's total power budget.
    """
    budget = max(total_budget_kw, 0.0)
    capped = np.clip(requested_kw, 0.0, charge_point_max_kw)
    total = capped.sum()
    if total <= budget or total <= 0.0:
        return capped
    return capped * (budget / total)
