# Animated Video-Game-Style Playback Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a second tab to the existing Streamlit dashboard that plays back a whole
episode as an animated grid of charge points, with EVs appearing/charging/departing and
play/pause/speed controls, driven by a self-contained HTML/CSS/JS template.

**Architecture:** A new pure-Python data-prep function (`build_playback_data`) walks a full
episode via `ChargingEnv.reset()`/`step()` and produces one JSON-serializable frame per
time step (full charge-point grid, including empty slots). A static HTML/CSS/JS template
(no external JS dependencies) receives this data as an inlined JSON blob and animates it
client-side — no simulation logic in JS, only playback of already-computed frames. The
existing dashboard gains a `st.tabs(...)` split: the current metrics/SoC-curve view stays
in tab 1, the new animated view lives in tab 2.

**Tech Stack:** Python, Streamlit (`streamlit.components.v1.html`), vanilla HTML/CSS/JS
(no npm, no build step, no external JS libraries), pytest for the Python data-prep layer.

## Global Constraints

- No simulation logic duplicated in JS — the JS only renders pre-computed frames.
- No external JS/CSS dependencies (no CDN scripts) — the template must be fully
  self-contained inline HTML/CSS/JS.
- `build_playback_data` must not duplicate `ChargingEnv`'s action-scaling logic — it must
  drive the episode through `env.reset()`/`env.step()` exactly like `run_episode` does,
  never by calling `env.simulator.step()` directly.
- The existing "Vue métriques" tab's behavior (JSON metrics + SoC curve) must be
  unchanged.
- Episode length: 96 steps (from `Simulator.episode_steps`, already defaulted to 96 by
  `make_default_env`). Station: 15 charge points by default (from `make_default_env`) —
  the playback code must read `n_charge_points` from the env/simulator, never hardcode 15
  or 96.
- No automated test for the HTML/CSS/JS template itself (consistent with the rest of the
  dashboard) — verified by manual browser inspection.

---

### Task 1: Expose per-charge-point allocated power in `ChargingEnv`'s info dict

**Files:**
- Modify: `src/ev_charging/env/charging_env.py:61-83` (`_compute_reward` method)
- Modify: `tests/env/test_charging_env.py`

**Interfaces:**
- Consumes: `StepResult.allocated_kw` (a `np.ndarray`, already produced by
  `Simulator.step()` — see `src/ev_charging/simulation/simulator.py`).
- Produces: `ChargingEnv.step()`'s `info` dict now additionally contains
  `"allocated_kw": list[float]` — one entry per charge point, in the same order as
  `station.charge_points` / `simulator.assignments`. This is the exact kW delivered to
  each charge point (0.0 for an unoccupied one) during that step.

This is a small, additive change to an already-tested file: the existing five keys in
`info` (`deficit_penalty`, `fairness_penalty`, `utilization`, `deficits`,
`missed_arrivals`) are untouched; one new key is added.

- [ ] **Step 1: Write the failing test**

Add this test to `tests/env/test_charging_env.py` (append to the existing file, keep all
existing tests as they are):

```python
def test_info_includes_per_charge_point_allocated_power():
    env = make_env(n_charge_points=5, max_kw=22.0, budget_kw=50.0)
    env.reset(seed=1)
    action = np.ones(5, dtype=np.float32)
    _, _, _, _, info = env.step(action)
    assert "allocated_kw" in info
    assert len(info["allocated_kw"]) == 5
    assert isinstance(info["allocated_kw"], list)
    assert all(isinstance(v, float) for v in info["allocated_kw"])
    assert sum(info["allocated_kw"]) <= 50.0 + 1e-6
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/env/test_charging_env.py::test_info_includes_per_charge_point_allocated_power -v`
Expected: FAIL with `KeyError: 'allocated_kw'` (assertion `"allocated_kw" in info` fails)

- [ ] **Step 3: Add `allocated_kw` to the info dict**

In `src/ev_charging/env/charging_env.py`, modify `_compute_reward` (the `info` dict
construction) to add the new key. The method currently ends with:

```python
        info = {
            "deficit_penalty": deficit_penalty,
            "fairness_penalty": fairness_penalty,
            "utilization": utilization,
            "deficits": deficits,
            "missed_arrivals": result.missed_arrivals,
        }
        return reward, info
```

Change it to:

```python
        info = {
            "deficit_penalty": deficit_penalty,
            "fairness_penalty": fairness_penalty,
            "utilization": utilization,
            "deficits": deficits,
            "missed_arrivals": result.missed_arrivals,
            "allocated_kw": [float(v) for v in result.allocated_kw],
        }
        return reward, info
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/env/test_charging_env.py -v`
Expected: PASS (all tests in the file, including the new one — should be 6 passed)

- [ ] **Step 5: Run the full suite to confirm no regression**

Run: `uv run pytest -v`
Expected: PASS (all tests, one more than before this task)

- [ ] **Step 6: Lint and commit**

Run: `uv run ruff check src/ev_charging/env/charging_env.py tests/env/test_charging_env.py`
Expected: no errors.

```bash
git add src/ev_charging/env/charging_env.py tests/env/test_charging_env.py
git commit -m "feat: expose per-charge-point allocated power in ChargingEnv info dict"
```

---

### Task 2: `build_playback_data` — per-step full-grid data for animated playback

**Files:**
- Create: `src/ev_charging/viz/playback.py`
- Test: `tests/viz/test_playback.py`

**Interfaces:**
- Consumes: `ChargingEnv` (`env/charging_env.py`, including the `info["allocated_kw"]` key
  added in Task 1); any `policy_fn(env, obs) -> action` (e.g. `fcfs_policy` from
  `baselines/policies.py`).
- Produces: `build_playback_data(env: ChargingEnv, policy_fn, seed: int) -> list[dict]`.
  Each returned dict (one per time step) has this exact shape:
  ```python
  {
      "step": int,
      "hour_fraction": float,
      "total_power_kw": float,
      "budget_kw": float,
      "charge_points": [
          {"vehicle_id": int | None, "soc": float | None, "soc_target": float | None, "power_kw": float},
          # ... one entry per charge point, in station.charge_points order
      ],
  }
  ```
  `vehicle_id`/`soc`/`soc_target` are `None` together when a charge point is unoccupied
  during that step; `power_kw` is `0.0` in that case.

The function drives the episode via `env.reset()`/`env.step()` exactly like
`run_episode` (see `src/ev_charging/viz/metrics.py`) — it must capture, for each step, the
charge-point occupancy **as it was during that step** (before `env.step()` mutates
`env.simulator.assignments` for departures/new-arrivals), then read back the actual
delivered power from `info["allocated_kw"]` (indices line up with the pre-step occupancy,
since `Simulator.step()` builds its allocation array from the assignments as they stood at
the start of the call) and the resulting SoC directly from the same `Vehicle` object
references captured before the step (SoC is mutated in place on that object during the
call, so this correctly captures a vehicle's final SoC even on the step it departs).

- [ ] **Step 1: Write the failing tests**

```python
# tests/viz/test_playback.py
from ev_charging.baselines.policies import fcfs_policy
from ev_charging.env.charging_env import ChargingEnv
from ev_charging.simulation.arrivals import ArrivalConfig
from ev_charging.simulation.models import ChargePoint, Station
from ev_charging.simulation.simulator import Simulator
from ev_charging.viz.playback import build_playback_data


def make_env(arrival_rate=0.6, n_charge_points=5, max_kw=22.0, budget_kw=50.0, episode_steps=96):
    station = Station(
        charge_points=[ChargePoint(id=i, max_power_kw=max_kw) for i in range(n_charge_points)],
        total_power_budget_kw=budget_kw,
    )
    simulator = Simulator(
        station=station,
        arrival_config=ArrivalConfig(arrival_rate_per_step=arrival_rate),
        episode_steps=episode_steps,
    )
    return ChargingEnv(simulator=simulator)


def test_build_playback_data_has_one_frame_per_step_and_full_grid():
    env = make_env(n_charge_points=5, episode_steps=96)
    frames = build_playback_data(env, fcfs_policy, seed=0)
    assert len(frames) == 96
    for frame in frames:
        assert len(frame["charge_points"]) == 5
        assert frame["budget_kw"] == 50.0
        assert 0.0 <= frame["hour_fraction"] <= 1.0


def test_charge_point_fields_are_none_together_or_populated_together():
    env = make_env(n_charge_points=5)
    frames = build_playback_data(env, fcfs_policy, seed=0)
    for frame in frames:
        for cp in frame["charge_points"]:
            none_flags = [cp["vehicle_id"] is None, cp["soc"] is None, cp["soc_target"] is None]
            assert all(none_flags) or not any(none_flags)
            if cp["vehicle_id"] is None:
                assert cp["power_kw"] == 0.0


def test_soc_is_monotonic_while_the_same_vehicle_occupies_a_slot():
    env = make_env(n_charge_points=5)
    frames = build_playback_data(env, fcfs_policy, seed=0)
    for i in range(5):
        prev_vehicle_id = None
        prev_soc = None
        for frame in frames:
            cp = frame["charge_points"][i]
            if cp["vehicle_id"] is not None and cp["vehicle_id"] == prev_vehicle_id:
                assert cp["soc"] >= prev_soc - 1e-9
            prev_vehicle_id = cp["vehicle_id"]
            prev_soc = cp["soc"]


def test_at_least_one_vehicle_appears_across_the_episode():
    env = make_env(n_charge_points=5, arrival_rate=0.6)
    frames = build_playback_data(env, fcfs_policy, seed=0)
    all_ids = {
        cp["vehicle_id"]
        for frame in frames
        for cp in frame["charge_points"]
        if cp["vehicle_id"] is not None
    }
    assert len(all_ids) > 0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/viz/test_playback.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'ev_charging.viz.playback'`

- [ ] **Step 3: Implement `build_playback_data`**

```python
# src/ev_charging/viz/playback.py
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ev_charging.env.charging_env import ChargingEnv


def build_playback_data(
    env: ChargingEnv,
    policy_fn: Callable[[ChargingEnv, np.ndarray], np.ndarray],
    seed: int,
) -> list[dict]:
    obs, _ = env.reset(seed=seed)
    sim = env.simulator
    n = sim.station.n_charge_points
    budget_kw = sim.station.total_power_budget_kw
    episode_steps = sim.episode_steps

    frames: list[dict] = []
    done = False

    while not done:
        step_index = sim.current_step
        pre_step_assignments = list(sim.assignments)

        action = policy_fn(env, obs)
        obs, _, terminated, truncated, info = env.step(action)

        allocated_kw = info["allocated_kw"]
        charge_points = []
        for i in range(n):
            vehicle = pre_step_assignments[i]
            if vehicle is not None:
                charge_points.append(
                    {
                        "vehicle_id": vehicle.id,
                        "soc": vehicle.soc_current,
                        "soc_target": vehicle.soc_target,
                        "power_kw": float(allocated_kw[i]),
                    }
                )
            else:
                charge_points.append(
                    {"vehicle_id": None, "soc": None, "soc_target": None, "power_kw": 0.0}
                )

        frames.append(
            {
                "step": step_index,
                "hour_fraction": step_index / episode_steps,
                "total_power_kw": float(sum(allocated_kw)),
                "budget_kw": budget_kw,
                "charge_points": charge_points,
            }
        )
        done = terminated or truncated

    return frames
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/viz/test_playback.py -v`
Expected: PASS (4 passed)

- [ ] **Step 5: Run the full suite to confirm no regression**

Run: `uv run pytest -v`
Expected: PASS (all tests, four more than after Task 1)

- [ ] **Step 6: Lint and commit**

Run: `uv run ruff check src/ev_charging/viz/playback.py tests/viz/test_playback.py`
Expected: no errors.

```bash
git add src/ev_charging/viz/playback.py tests/viz/test_playback.py
git commit -m "feat: add build_playback_data for per-step animated playback frames"
```

---

### Task 3: Self-contained HTML/CSS/JS playback template

**Files:**
- Create: `src/ev_charging/viz/static/playback.html`

**Interfaces:**
- Consumes: a JSON array matching the frame shape produced by `build_playback_data`
  (Task 2), injected in place of the literal marker string `__PLAYBACK_DATA__` inside the
  file's `<script>` tag.
- Produces: a static HTML file with no unresolved template markers other than
  `__PLAYBACK_DATA__`, ready to be read and `.replace()`-d by `dashboard.py` (Task 4).

No automated test for this file (per Global Constraints) — verified manually as part of
Task 4's dashboard integration check.

- [ ] **Step 1: Create the directory and write the template**

Create `src/ev_charging/viz/static/playback.html` with this exact content:

```html
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  body {
    font-family: sans-serif;
    background: #111;
    color: #eee;
    margin: 0;
    padding: 12px;
  }
  #header {
    display: flex;
    justify-content: space-between;
    margin-bottom: 12px;
    font-size: 14px;
  }
  #grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(90px, 1fr));
    gap: 8px;
    margin-bottom: 12px;
  }
  .cp {
    height: 70px;
    border-radius: 6px;
    display: flex;
    align-items: center;
    justify-content: center;
    text-align: center;
    font-size: 11px;
    border: 1px dashed #555;
    background: #222;
    color: #888;
    padding: 4px;
    box-sizing: border-box;
  }
  .cp.occupied {
    border-style: solid;
    color: #111;
    font-weight: bold;
  }
  #controls {
    display: flex;
    align-items: center;
    gap: 8px;
  }
  #progress {
    flex: 1;
  }
</style>
</head>
<body>
  <div id="header">
    <span id="hour-label">Heure : 00:00</span>
    <span id="power-label">Puissance : 0 / 0 kW</span>
  </div>
  <div id="grid"></div>
  <div id="controls">
    <button id="play-btn">Play</button>
    <select id="speed-select">
      <option value="1">x1</option>
      <option value="2">x2</option>
      <option value="4">x4</option>
    </select>
    <input type="range" id="progress" min="0" max="0" value="0">
  </div>

<script>
const FRAMES = __PLAYBACK_DATA__;

const grid = document.getElementById("grid");
const nCP = FRAMES.length > 0 ? FRAMES[0].charge_points.length : 0;
const cpEls = [];
for (let i = 0; i < nCP; i++) {
  const el = document.createElement("div");
  el.className = "cp";
  el.textContent = "vide";
  grid.appendChild(el);
  cpEls.push(el);
}

const progress = document.getElementById("progress");
progress.max = String(Math.max(0, FRAMES.length - 1));

const hourLabel = document.getElementById("hour-label");
const powerLabel = document.getElementById("power-label");
const playBtn = document.getElementById("play-btn");
const speedSelect = document.getElementById("speed-select");

let currentFrame = 0;
let playing = false;
let timer = null;
const BASE_INTERVAL_MS = 400;

function socColor(soc) {
  const r = Math.round(255 * (1 - soc));
  const g = Math.round(180 * soc + 40);
  return `rgb(${r}, ${g}, 60)`;
}

function renderFrame(index) {
  const frame = FRAMES[index];
  if (!frame) return;

  const totalMinutes = Math.round(frame.hour_fraction * 24 * 60);
  const hours = Math.floor(totalMinutes / 60);
  const minutes = totalMinutes % 60;
  hourLabel.textContent =
    "Heure : " + String(hours).padStart(2, "0") + ":" + String(minutes).padStart(2, "0");
  powerLabel.textContent =
    "Puissance : " + frame.total_power_kw.toFixed(1) + " / " + frame.budget_kw.toFixed(0) + " kW";

  frame.charge_points.forEach((cp, i) => {
    const el = cpEls[i];
    if (cp.vehicle_id === null) {
      el.className = "cp";
      el.style.background = "";
      el.style.color = "";
      el.textContent = "vide";
    } else {
      el.className = "cp occupied";
      el.style.background = socColor(cp.soc);
      el.textContent = "VE " + cp.vehicle_id + " — SoC " + Math.round(cp.soc * 100) + "%";
    }
  });

  progress.value = String(index);
}

function stepForward() {
  currentFrame += 1;
  if (currentFrame >= FRAMES.length) {
    currentFrame = FRAMES.length - 1;
    pause();
    return;
  }
  renderFrame(currentFrame);
}

function play() {
  if (playing) return;
  playing = true;
  playBtn.textContent = "Pause";
  const speed = parseInt(speedSelect.value, 10);
  timer = setInterval(stepForward, BASE_INTERVAL_MS / speed);
}

function pause() {
  playing = false;
  playBtn.textContent = "Play";
  if (timer) clearInterval(timer);
  timer = null;
}

playBtn.addEventListener("click", () => {
  if (playing) {
    pause();
  } else {
    play();
  }
});

speedSelect.addEventListener("change", () => {
  if (playing) {
    pause();
    play();
  }
});

progress.addEventListener("input", () => {
  pause();
  currentFrame = parseInt(progress.value, 10);
  renderFrame(currentFrame);
});

renderFrame(0);
</script>
</body>
</html>
```

- [ ] **Step 2: Verify the file is well-formed HTML with the expected marker**

Run: `grep -c "__PLAYBACK_DATA__" src/ev_charging/viz/static/playback.html`
Expected: `1` (exactly one occurrence of the marker, inside the `<script>` tag)

- [ ] **Step 3: Commit**

```bash
git add src/ev_charging/viz/static/playback.html
git commit -m "feat: add self-contained HTML/CSS/JS animated playback template"
```

---

### Task 4: Wire the animated playback view into the dashboard

**Files:**
- Modify: `src/ev_charging/viz/dashboard.py`

**Interfaces:**
- Consumes: `build_playback_data` (`viz/playback.py`, Task 2), the template file at
  `src/ev_charging/viz/static/playback.html` (Task 3), `make_default_env`
  (`agent/train_ppo.py`), the existing `BASELINE_STRATEGIES` dict and `ppo_policy_factory`
  already in this file.
- Produces: `main()` now renders two tabs — "Vue métriques" (existing behavior, unchanged)
  and "Vue animée" (new).

No automated test for this file (per Global Constraints, same as the rest of the
dashboard) — verified by the manual steps below, which exercise the same headless
proxy verification used for the original dashboard (no browser tool available here).

- [ ] **Step 1: Modify `dashboard.py`**

Replace the full contents of `src/ev_charging/viz/dashboard.py` with:

```python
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
```

- [ ] **Step 2: Lint**

Run: `uv run ruff check src/ev_charging/viz/dashboard.py`
Expected: no errors.

- [ ] **Step 3: Run the full test suite to confirm no regression**

Run: `uv run pytest -v`
Expected: PASS (all tests — this task doesn't add new automated tests since
`dashboard.py` has none per the existing project convention)

- [ ] **Step 4: Headless-verify the dashboard still launches correctly**

Launch the app headless in the background:
```bash
uv run streamlit run src/ev_charging/viz/dashboard.py --server.headless true --server.port 8503 &
```
Give it a few seconds to start, then check it responds:
```bash
curl -s -o /dev/null -w "%{http_code}" http://localhost:8503
```
Expected: `200`

Stop the background process afterward (find its PID via `netstat -ano | grep 8503` on
Windows, or `pkill` if available, and terminate it) — do not leave it running.

- [ ] **Step 5: Manual verification (requires a real browser — do this yourself, not via
  an automated agent)**

Run: `uv run streamlit run src/ev_charging/viz/dashboard.py`

In the browser: select a strategy, set a seed, click "Rejouer l'épisode". Confirm:
- "Vue métriques" tab still shows the JSON metrics and SoC curve exactly as before.
- "Vue animée" tab shows a grid of charge points; clicking "Play" animates SoC-colored
  boxes appearing/filling/disappearing over the episode; "Pause" stops it; the speed
  selector (x1/x2/x4) changes playback speed; dragging the progress slider jumps to that
  step.

Stop the server (Ctrl+C) once confirmed.

- [ ] **Step 6: Commit**

```bash
git add src/ev_charging/viz/dashboard.py
git commit -m "feat: add animated playback tab to the Streamlit dashboard"
```
