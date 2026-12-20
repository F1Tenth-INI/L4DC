"""The controllers in C: Auto-Tuning MPPI (``atmppi.c``, ``atmppi.implementation: c``) and the MPPI baseline
(``mppi.c``, ``mppi.implementation: c``). Both compile into one library, with gcc on first use.

Auto-Tuning MPPI:

Same algorithm and parameters as ``race/controllers/atmppi.py``: the setup (memory table, wall distance map,
free-space path field) is built by the Python class, and the C code runs every control step and the lap-level
updates on the same arrays. The sampling noise is drawn here with ``torch.randn`` in the same order as the Python
controller, so both see the same random numbers. The library is compiled with gcc on first use.
"""

from __future__ import annotations

import ctypes
import os
import subprocess

import numpy as np
import torch

from race.controllers.atmppi import (
    ACTION_DENORM, AutoTuningMPPI, MAX_TRANSLATIONAL_CONTROL,
)
from race.controllers.mppi import COST_WEIGHTS, INTERMEDIATE_STEPS, LOOK_AHEAD_WAYPOINTS, MPPI, NOISE_STD
from race.state import STATE_DIM

_DIR = os.path.dirname(os.path.abspath(__file__))
_SRCS = [os.path.join(_DIR, f) for f in ("atmppi.c", "mppi.c", "vecmath.h")]
_LIB = os.path.join(_DIR, "libcontrollers.so")
CFLAGS = ["-O3", "-march=native", "-ffp-contract=fast", "-fno-math-errno", "-fno-trapping-math", "-fopenmp", "-fPIC", "-shared"]


def _load() -> ctypes.CDLL:
    stamp = _LIB + ".flags"
    flags = " ".join(CFLAGS)
    stale = (not os.path.exists(_LIB) or os.path.getmtime(_LIB) < max(os.path.getmtime(f) for f in _SRCS)
             or not os.path.exists(stamp) or open(stamp).read() != flags)
    if stale:
        subprocess.run(["gcc", *CFLAGS, "-o", _LIB, *[f for f in _SRCS if f.endswith(".c")], "-lm"], check=True)
        with open(stamp, "w") as f:
            f.write(flags)
    lib = ctypes.CDLL(_LIB)
    P = ctypes.c_void_p
    lib.atm_create.restype = P
    lib.atm_create.argtypes = [P] * 20
    for name in ("atm_free", "atm_reset", "atm_on_crash"):
        getattr(lib, name).argtypes = [P]
    lib.atm_step_begin.argtypes = [P, P]
    lib.atm_step_begin.restype = ctypes.c_int
    lib.atm_step_end.argtypes = [P, P, P, P]
    lib.atm_report_lap.argtypes = [P, ctypes.c_double, P]
    lib.atm_frozen.argtypes = [P]
    lib.atm_frozen.restype = ctypes.c_int
    lib.atm_controls.argtypes = [P, P]
    lib.mppi_create.restype = P
    lib.mppi_create.argtypes = [P] * 5
    for name in ("mppi_free", "mppi_reset"):
        getattr(lib, name).argtypes = [P]
    lib.mppi_step.argtypes = [P, P, P, P, P]
    for name in ("mppi_display", "mppi_optimal"):
        getattr(lib, name).argtypes = [P]
        getattr(lib, name).restype = P
    lib.mppi_test_sync.argtypes = [P, P, P]
    return lib


def _ptr(a: np.ndarray):
    assert a.flags["C_CONTIGUOUS"], "arrays passed to C must be contiguous"
    return a.ctypes.data_as(ctypes.c_void_p)


class AutoTuningMPPIC(AutoTuningMPPI):
    def __init__(self, cfg, sim_cfg, car, track):
        self._ctl = None
        super().__init__(cfg, sim_cfg, car, track)
        self._lib = _load()
        p, n, h, d = self.p, self._waypoints_n, self.horizon, self.delay_steps
        if d > 16 or h > 64:
            raise ValueError("the C controller supports up to 16 delay steps and a horizon of 64")
        brake, accel = self._translational_limits()
        ints = np.array([n, h, d, int(p.rollouts), int(p.window_samples), max(1, int(p.window_size)),
                         max(1, int(p.window_downstream)), int(p.window_lag), int(p.rollback_behind),
                         int(p.rollback_ahead), int(p.laps_without_improvement),
                         self.walls.map_width, self.walls.map_height, int(getattr(p, "threads", 1)),
                         int(getattr(p, "scalar_math", False)), int(sim_cfg.seed), int(getattr(p, "reflect", False))],
                        dtype=np.int32)
        self.noise_source = str(getattr(p, "noise", "torch"))
        self.noise_fn = None  # optional: standard noise of another distribution, (count, horizon) -> (count, horizon, 2)
        dbl = np.array([
            self.dt, float(p.noise_correlation), float(p.temperature), float(p.noise_std[0]), float(p.noise_std[1]),
            float(p.window_noise_scale), float(p.cost_position), float(p.cost_heading), float(p.cost_speed_shortfall),
            float(p.cost_overspeed), float(p.cost_drift), float(p.cost_arrival), float(p.cost_reverse),
            float(p.seed_speed_gain), float(p.matched_horizon_share), float(p.collision_margin),
            float(p.window_error_tolerance), float(p.window_error_cost), float(p.window_wall_clearance),
            float(p.window_wall_clearance_min), float(p.corridor_width), float(p.heading_limit),
            float(self.car.brake_multiplier), brake, accel, float(np.float32(ACTION_DENORM[0])),
            float(np.float32(ACTION_DENORM[1])),
        ], dtype=np.float64)
        w = self.walls
        walls = np.array([*w._corner_x.tolist(), *w._corner_y.tolist(), w.resolution, w.origin_x, w.origin_y,
                          w.origin_cos, w.origin_sin], dtype=np.float64)
        # Every array the C code reads or writes; the memory arrays are numpy views of the controller's tensors.
        self._keep = keep = {
            "ints": ints, "dbl": dbl, "cp": np.ascontiguousarray(self.car_params, dtype=np.float32), "walls": walls,
            "wall": w.wall_distance.numpy(), "tlen": w.track_length.contiguous().numpy(),
            "tlab": w.track_label.to(torch.int64).contiguous().numpy(),
            "tdir": w.track_direction.contiguous().numpy(),
            "wp": self.waypoints.numpy(), "act": self._wp_actions.numpy(),
            "known": self._wp_action_known.numpy(), "pend": self._wp_pending.numpy(),
            "vss": self._wp_vehicle_state_set.numpy(), "off_count": self._wp_off_track_count.numpy(),
            "off_marked": self._wp_off_track_marked.numpy(),
            "anchor": self._wp_anchor_xy.contiguous().numpy(), "tangent": self._wp_tangent.contiguous().numpy(),
            "ortho": self._wp_ortho.contiguous().numpy(),
            "mean": np.zeros((h + 1, STATE_DIM), dtype=np.float32), "mean_valid": np.zeros(1, dtype=np.int32),
        }
        order = ("ints", "dbl", "cp", "walls", "wall", "tlen", "tlab", "tdir", "wp", "act", "known", "pend", "vss",
                 "off_count", "off_marked", "anchor", "tangent", "ortho", "mean", "mean_valid")
        self._ctl = self._lib.atm_create(*[_ptr(keep[k]) for k in order])
        self._command = np.zeros(4, dtype=np.float32)
        self._command_ptr = _ptr(self._command)
        self._eps = torch.empty(int(p.rollouts), h, 2)
        self._eps_w = torch.empty(max(int(p.window_samples), 1), h, 2)
        self._eps_ptr = _ptr(self._eps.numpy())
        self._eps_w_ptr = _ptr(self._eps_w.numpy())
        self._info = np.zeros(6, dtype=np.float64)
        self._controls = np.zeros(4, dtype=np.float64)
        self._state32 = np.zeros(STATE_DIM, dtype=np.float32)
        self._state_ptr = _ptr(self._state32)
        self.reset()

    def __del__(self):
        if getattr(self, "_ctl", None):
            self._lib.atm_free(self._ctl)
            self._ctl = None

    @property
    def frozen(self) -> bool:
        ctl = getattr(self, "_ctl", None)
        return bool(self._lib.atm_frozen(ctl)) if ctl else False

    @frozen.setter
    def frozen(self, value) -> None:  # set by the Python base class before the C state exists
        pass

    def reset(self) -> None:
        if getattr(self, "_ctl", None) is None:
            return super().reset()
        self._lib.atm_reset(self._ctl)
        self.angular_control = self.translational_control = 0.0
        self.episode_timesteps = 0

    def step(self, state: np.ndarray) -> tuple[float, float]:
        s = self._state32
        s[:] = state
        window = self._lib.atm_step_begin(self._ctl, self._state_ptr)
        # Noise in the order of the Python controller: driving samples, then window candidates.
        cmd = self._command
        if self.noise_fn is not None:  # another sampling distribution: noise_fn(count, horizon) -> (count, horizon, 2)
            self._eps.copy_(torch.as_tensor(self.noise_fn(self._eps.shape[0], self.horizon)))
            if window:
                self._eps_w.copy_(torch.as_tensor(self.noise_fn(self._eps_w.shape[0], self.horizon)))
            self._lib.atm_step_end(self._ctl, self._eps_ptr, self._eps_w_ptr, self._command_ptr)
        elif self.noise_source == "c":
            self._lib.atm_step_end(self._ctl, None, None, self._command_ptr)
        else:
            torch.randn(self._eps.shape, out=self._eps)
            if window:
                torch.randn(self._eps_w.shape, out=self._eps_w)
            self._lib.atm_step_end(self._ctl, self._eps_ptr, self._eps_w_ptr, self._command_ptr)
        self.angular_control = float(cmd[0])
        self.translational_control = float(cmd[1])
        self.total_timesteps, self.episode_timesteps = int(cmd[2]), int(cmd[3])
        return self.angular_control, self.translational_control

    def on_crash(self) -> None:
        self._lib.atm_on_crash(self._ctl)
        self.angular_control = self.translational_control = 0.0

    def report_lap_time(self, lap_time: float) -> None:
        info = self._info
        self._lib.atm_report_lap(self._ctl, float(lap_time), _ptr(info))
        patience = int(self.p.laps_without_improvement)
        if info[4] == 1:
            print(f"[atmppi] No lap faster than {info[5]:.3f} s for {patience} laps: memory restored to that lap's and frozen")
        elif info[4] == 2:
            print(f"[atmppi] No lap faster than {info[5]:.3f} s for {patience} laps: memory reset to that lap's")
        print(f"[atmppi] {int(info[0])}/{int(info[1])} window updates accepted, "
              f"{int(info[2])}/{self._waypoints_n} waypoints stored, mean stored speed {info[3]:.2f} m/s")

    @property
    def mean_states(self):
        keep = getattr(self, "_keep", None)
        if keep is None or not keep["mean_valid"][0]:
            return None
        return torch.from_numpy(keep["mean"].copy())

    @mean_states.setter
    def mean_states(self, value) -> None:
        pass


class MPPIC(MPPI):
    """The MPPI baseline with ``mppi_step`` in C. ``mppi.noise``: ``c`` (drawn in C, default) or ``jax`` (the JAX
    normals of the Python controller, for the equivalence check)."""

    def __init__(self, cfg, sim_cfg, car, track):
        super().__init__(cfg, sim_cfg, car, track)
        self._lib = _load()
        self.noise_source = str(getattr(cfg, "noise", "c"))
        self.display_rollouts = 20
        wm = self.wall_map
        grid = np.ascontiguousarray(np.asarray(wm["distance"]), dtype=np.float32)
        lim = np.asarray(self.control_limits)
        corners = np.asarray(wm["corners"], dtype=np.float32)
        flt = np.array([self.dt / INTERMEDIATE_STEPS, NOISE_STD[0], NOISE_STD[1], lim[0, 0], lim[0, 1], lim[1, 0], lim[1, 1],
                        *np.asarray(wm["origin"]).tolist(), *np.asarray(wm["rotation"]).tolist(), float(wm["resolution"]),
                        *corners.reshape(-1).tolist()], dtype=np.float32)
        ints = np.array([self.batch_size, self.horizon, self.delay_steps, INTERMEDIATE_STEPS, int(getattr(cfg, "threads", 1)),
                         grid.shape[1], grid.shape[0], self.display_rollouts, int(sim_cfg.seed)], dtype=np.int32)
        weights = np.array([COST_WEIGHTS[k] for k in _WEIGHT_ORDER], dtype=np.float32)
        self._keep = {"ints": ints, "flt": flt, "cp": np.ascontiguousarray(np.asarray(self.car_params), dtype=np.float32),
                      "w": weights, "grid": grid}
        self._ctl = self._lib.mppi_create(*[_ptr(self._keep[k]) for k in ("ints", "flt", "cp", "w", "grid")])
        self._command = np.zeros(2, dtype=np.float32)
        self._display = np.ctypeslib.as_array(
            ctypes.cast(self._lib.mppi_display(self._ctl), ctypes.POINTER(ctypes.c_float)),
            shape=(self.display_rollouts, self.horizon, STATE_DIM))
        self._optimal = np.ctypeslib.as_array(
            ctypes.cast(self._lib.mppi_optimal(self._ctl), ctypes.POINTER(ctypes.c_float)), shape=(self.horizon, STATE_DIM))
        self._state32 = np.zeros(STATE_DIM, dtype=np.float32)

    def __del__(self):
        if getattr(self, "_ctl", None):
            self._lib.mppi_free(self._ctl)
            self._ctl = None

    def reset(self) -> None:
        super().reset()
        if getattr(self, "_ctl", None):
            self._lib.mppi_reset(self._ctl)

    def step(self, state: np.ndarray) -> tuple[float, float]:
        s = self._state32
        s[:] = np.asarray(state, dtype=np.float32).reshape(-1)
        wps = np.ascontiguousarray(self.track.next_waypoints(LOOK_AHEAD_WAYPOINTS), dtype=np.float32)
        noise = None
        if self.noise_source == "jax":
            noise = np.ascontiguousarray(_jax_noise(self, self.batch_size, self.horizon))
        self._lib.mppi_step(self._ctl, _ptr(s), _ptr(wps), None if noise is None else _ptr(noise), _ptr(self._command))
        self.rollouts, self.optimal_trajectory = self._display, self._optimal
        return float(self._command[0]), float(self._command[1])


_WEIGHT_ORDER = ("lateral", "heading", "speed", "speed_factor", "progress", "border", "border_margin", "wall",
                 "wall_margin", "crash", "crash_margin", "angular_control", "translational_control",
                 "angular_smoothness", "translational_smoothness", "terminal_lateral", "terminal_heading",
                 "terminal_speed", "terminal_speed_factor", "terminal_heading_bound", "terminal_max_heading",
                 "temperature")


def _jax_noise(ctl, batch, horizon):
    """The standard normals mppi_step draws, from the same key sequence as the Python controller."""
    import jax
    import jax.numpy as jnp
    ctl.key, subkey = jax.random.split(ctl.key)
    k1, k2 = jax.random.split(subkey)
    return np.asarray(jnp.stack([jax.random.normal(k1, (batch, horizon)), jax.random.normal(k2, (batch, horizon))], -1),
                      dtype=np.float32)
