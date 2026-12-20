"""Lockstep check of the C controller against the Python one.

The Python controller drives. At every control step the C controller gets the same observation and the same
torch RNG state, and its command, mean prediction and memory are compared with the Python controller's.
Lap ends, crashes and restarts are passed to both.

    python -m race.controllers.c.check [duration_s] [resync] [mppi]

Free-running (default), the two controllers keep their own warm start and memory, so float rounding (C libm vs
XLA) is amplified over the steps by the MPPI feedback. With ``resync``, the C controller is given the Python
controller's continuous state (memory values, warm start, delay queue, driven commands) before every step, so
each step is compared from the same state and every discrete decision (memory flags, window updates, recovery,
stall, freeze) must agree.
"""

import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1 "
                                   "inter_op_parallelism_threads=1")

import ctypes  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from race.config import SETTINGS_FILE, load_settings  # noqa: E402
from race.controllers.c import AutoTuningMPPIC  # noqa: E402
from race.simulation import Simulation  # noqa: E402


class Lockstep:
    def __init__(self, py, c, resync=False):
        self.py, self.c, self.resync = py, c, resync
        P = ctypes.c_void_p
        c._lib.atm_test_sync.argtypes = [P, P, P, ctypes.c_int, P, ctypes.c_int, ctypes.c_int, ctypes.c_int64,
                                         ctypes.c_int64, P, ctypes.c_int, P]
        c._lib.atm_test_flags.argtypes = [P, P]
        self.flag_mismatch = []
        self.diffs = []  # per step: command, mean prediction, memory table, actions, flags differ
        self.first_flip = None

    def __getattr__(self, name):
        return getattr(self.py, name)

    @property
    def frozen(self):
        return self.py.frozen

    def reset(self):
        self.py.reset(); self.c.reset()

    def on_crash(self):
        self.py.on_crash(); self.c.on_crash()

    def report_lap_time(self, lap):
        self.py.report_lap_time(lap); self.c.report_lap_time(lap)

    def render_layers(self):
        return self.py.render_layers()

    def _sync(self):
        from race.controllers.c import _ptr
        py, c = self.py, self.c
        for name in ("waypoints", "_wp_actions", "_wp_pending", "_wp_action_known", "_wp_vehicle_state_set"):
            getattr(c, name).copy_(getattr(py, name))
        abuf = np.ascontiguousarray(py.action_buffer.numpy(), dtype=np.float32)
        seed = abuf if py._mean_state_seed is None else np.ascontiguousarray(py._mean_state_seed.numpy(), dtype=np.float32)
        issued = np.ascontiguousarray(py._issued_actions().numpy()[py.delay_steps - len(py._issued):], dtype=np.float32)
        dr = py._driven
        if dr is None:
            acts, cross, args = np.zeros((1, 2), np.float32), np.zeros(py._waypoints_n, np.float32), (0, 0, 0, 0)
        else:
            acts = np.ascontiguousarray(torch.stack(dr["actions"]).numpy(), dtype=np.float32)
            cross = np.ascontiguousarray(dr["cross"].numpy(), dtype=np.float32)
            args = (1, dr["step"], dr["first"], len(dr["actions"]))
        c._lib.atm_test_sync(c._ctl, _ptr(abuf), _ptr(seed), int(py._mean_state_seed is not None), _ptr(issued),
                             len(py._issued), args[0], args[1], args[2], _ptr(acts), args[3], _ptr(cross))
        self._keep = (abuf, seed, issued, acts, cross)

    def step(self, obs):
        if self.resync:
            self._sync()
        rng = torch.get_rng_state()
        out_py = self.py.step(obs)
        rng_after = torch.get_rng_state()
        torch.set_rng_state(rng)
        out_c = self.c.step(obs)
        same_rng = torch.equal(torch.get_rng_state(), rng_after)
        py, c = self.py, self.c
        cmd = max(abs(out_py[0] - out_c[0]), abs(out_py[1] - out_c[1]))
        mean = 0.0
        if py.mean_states is not None and c.mean_states is not None:
            mean = float((py.mean_states - c.mean_states).abs().max())
        table = float((py.waypoints - c.waypoints).abs().max())
        acts = float((py._wp_actions - c._wp_actions).abs().max())
        flags = int((py._wp_action_known != c._wp_action_known).sum() + (py._wp_vehicle_state_set != c._wp_vehicle_state_set).sum())
        f = np.zeros(9, dtype=np.int32)
        from race.controllers.c import _ptr
        c._lib.atm_test_flags(c._ctl, _ptr(f))
        mine = [-1 if py._car_waypoint is None else py._car_waypoint, py.recover_mode, py.off_track, py._stall_phase,
                py.frozen, py._seen_on_track]
        if [int(v) for v in mine] != [int(v) for v in f[:6]]:
            self.flag_mismatch.append((len(self.diffs), mine, f[:6].tolist()))
        self.diffs.append((cmd, mean, table, acts, flags, int(not same_rng), int(py.frozen != c.frozen)))
        if self.first_flip is None and (cmd > 1e-3 or flags or not same_rng):
            self.first_flip = len(self.diffs)
        return out_py


class LockstepMPPI:
    """MPPI: the Python controller drives; the C one (JAX noise) gets the same observation, waypoints and key."""

    def __init__(self, py, c, resync):
        self.py, self.c, self.resync, self.diffs = py, c, resync, []

    def __getattr__(self, name):
        return getattr(self.py, name)

    def reset(self):
        self.py.reset(); self.c.reset()

    def step(self, obs):
        from race.controllers.c import _ptr
        if self.resync:
            self._keep = (np.ascontiguousarray(self.py.last_Q_sq, dtype=np.float32),
                          np.ascontiguousarray(self.py.sent_controls, dtype=np.float32))
            self.c._lib.mppi_test_sync(self.c._ctl, _ptr(self._keep[0]), _ptr(self._keep[1]))
        key = self.py.key
        out_py = self.py.step(obs)
        self.c.key = key
        out_c = self.c.step(obs)
        self.diffs.append(max(abs(out_py[0] - out_c[0]), abs(out_py[1] - out_c[1])))
        return out_py


def main_mppi(duration, resync):
    cfg = load_settings(SETTINGS_FILE)
    cfg.controller = "mppi"
    cfg.simulation.render = False
    cfg.simulation.duration = duration
    sim = Simulation(cfg)
    from race.controllers.c import MPPIC
    cfg.mppi.noise = "jax"
    c = MPPIC(cfg.mppi, cfg.simulation, sim.car, sim.track)
    lock = LockstepMPPI(sim.controller, c, resync)
    sim.controller = lock
    sim.run()
    d = np.array(lock.diffs)
    print(f"\nMPPI, {cfg.mppi.rollouts} rollouts, {len(d)} control steps in lockstep ({'resync' if resync else 'free-running'})")
    print(f"  command max |Python - C| {d.max():.3g}, median {np.median(d):.3g}, steps > 1e-3: {int((d > 1e-3).sum())}")


def main():
    duration = float(sys.argv[1]) if len(sys.argv) > 1 else 120.0
    resync = "resync" in sys.argv[2:]
    if "mppi" in sys.argv[2:]:
        return main_mppi(duration, resync)
    cfg = load_settings(SETTINGS_FILE)
    cfg.controller = "atmppi"
    cfg.atmppi.implementation = "python"
    cfg.simulation.render = False
    cfg.simulation.duration = duration
    sim = Simulation(cfg)
    c = AutoTuningMPPIC(cfg.atmppi, cfg.simulation, sim.car, sim.track)
    lock = Lockstep(sim.controller, c, resync)
    sim.controller = lock
    sim.run()
    d = np.array(lock.diffs)
    names = ("command", "mean prediction", "memory table", "stored actions")
    print(f"\n{len(d)} control steps in lockstep")
    for i, name in enumerate(names):
        print(f"  {name:16s} max |Python - C| {d[:, i].max():.3g}, median {np.median(d[:, i]):.3g}, "
              f"steps > 1e-4: {int((d[:, i] > 1e-4).sum())}")
    print(f"  memory flags differing: {int((d[:, 4] > 0).sum())} steps; RNG out of step: {int(d[:, 5].sum())} steps; "
          f"frozen differs: {int(d[:, 6].sum())} steps")
    print(f"  first step with a command difference > 1e-3 or a flag/RNG difference: {lock.first_flip}")
    print(f"  steps where car waypoint / recovery / off-track / stall phase / frozen / seen-on-track differ: "
          f"{len(lock.flag_mismatch)}")
    for m in lock.flag_mismatch[:5]:
        print("    step", m[0], "Python", m[1], "C", m[2])


if __name__ == "__main__":
    main()
