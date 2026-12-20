"""Median time per control step (observation in, command out) of MPPI and Auto-Tuning MPPI (Python and C).

Runs the simulation without a window, one controller after another, single-threaded as in run.py, and times
``controller.step``. The first 200 steps (JIT compilation) are skipped. Auto-Tuning MPPI steps are split into
learning and frozen memory.

    python -m race.controllers.c.timing [atmppi_seconds] [mppi_seconds]
"""

import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1 "
                                   "inter_op_parallelism_threads=1")
for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

from race.config import SETTINGS_FILE, load_settings  # noqa: E402
from race.simulation import Simulation  # noqa: E402

SKIP = 200


def timed_run(controller: str, rollouts: int, duration: float, implementation: str = "python", threads: int = 1) -> dict:
    cfg = load_settings(SETTINGS_FILE)
    cfg.controller = controller
    cfg.simulation.render = False
    cfg.simulation.duration = duration
    getattr(cfg, controller).rollouts = rollouts
    getattr(cfg, controller).implementation = implementation
    getattr(cfg, controller).threads = threads
    if implementation == "c":
        getattr(cfg, controller).noise = "c"  # sampling noise drawn in C for both C controllers
    sim = Simulation(cfg)
    ctl = sim.controller
    times, frozen = [], []
    step = ctl.step

    def timed(obs):
        t0 = time.perf_counter()
        out = step(obs)
        times.append(time.perf_counter() - t0)
        frozen.append(bool(getattr(ctl, "frozen", False)))
        return out

    ctl.step = timed
    result = sim.run()
    t, f = np.array(times[SKIP:]) * 1e3, np.array(frozen[SKIP:])
    laps = result["laps"]
    return {"controller": controller, "implementation": implementation, "threads": threads, "rollouts": rollouts,
            "median_ms": float(np.median(t)), "learning_ms": float(np.median(t[~f])) if (~f).any() else None,
            "frozen_ms": float(np.median(t[f])) if f.any() else None, "frozen_steps": int(f.sum()),
            "laps": [l["lap_time"] for l in laps], "frozen_laps": [l["lap_time"] for l in laps if l["frozen"]],
            "crashes": len(result["crashes"])}


def main():
    at_s = float(sys.argv[1]) if len(sys.argv) > 1 else 600.0
    mp_s = float(sys.argv[2]) if len(sys.argv) > 2 else 120.0
    runs = [timed_run("atmppi", 50, at_s, "python"), timed_run("atmppi", 50, at_s, "c", 1), timed_run("atmppi", 50, at_s, "c", 4)]
    for k in (50, 128, 512, 2048):
        runs += [timed_run("mppi", k, mp_s, "python"), timed_run("mppi", k, mp_s, "c", 1), timed_run("mppi", k, mp_s, "c", 4)]
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "timing_results.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(runs, f, indent=1)
    print("\nController                                        Median time per step")
    for r in runs:
        impl = "Python" if r["implementation"] == "python" else f"C, {r['threads']} thread{'s' if r['threads'] > 1 else ''}"
        if r["controller"] == "atmppi":
            name = f"ATMPPI ({impl}), {r['rollouts']} rollouts"
            print(f"{name + ', learning':50s}{r['learning_ms']:8.2f} ms")
            if r["frozen_ms"] is not None:
                print(f"{name + ', frozen memory':50s}{r['frozen_ms']:8.2f} ms")
        else:
            print(f"{'MPPI (' + impl + '), ' + str(r['rollouts']) + ' rollouts':50s}{r['median_ms']:8.2f} ms")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
