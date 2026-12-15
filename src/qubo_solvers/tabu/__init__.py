"""Diversification-driven tabu search (D2TS; Glover, Lu, Hao 2010, 4OR 8, 239-253), stopped by a number of moves (C++
core, OpenMP over runs).

Minimises x.Q.x + h.x over x in {0, 1}^n. Algorithm (native/tabu/tabu.hpp): every move flips the non-tabu variable with
the smallest flip gain (uphill if none is downhill; ties uniformly at random), or a tabu one whose flip beats the best
state of the round (aspiration); a flipped variable is tabu for the next `tenure` moves (plus
rand(1..tenure_random), if given). A round
ends after `stall_limit` moves that did not improve its best state, which then may enter a memory of the `elite_size`
best states. The next round starts from a random state of that memory with `perturb` variables flipped, preferring those
on which the memory disagrees and those flipped seldom. A run's result is the best state it found, not its last.

The length of a run is its number of moves, never a time, and nothing in a run depends on that number: the run of
N moves is the first N moves of every longer run with the same seed. So one call with `checkpoints` gives the best
energy so far after every checkpoint's number of moves, and equals separate calls of those lengths.

Reproducibility: run r draws from its own PCG32 stream seeded by (seed, run_start + r) as in the annealer, so a run
is bitwise the same whatever num_runs, run_start, threads and matrix storage (dense 'full' or 'csr', chosen as
annealer.select_matrix_storage unless given).

Incremental energies drift for non-integer coefficients, so a new incumbent must be lower by more than
stats['tolerance'] = 1e-10 (float64; 1e-4 for float32) times the largest possible flip gain. Reported energies are
recomputed from scratch.
"""
from __future__ import annotations

import math
import operator
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy import sparse

from qubo_solvers.annealer import select_matrix_storage
from qubo_solvers.interface import normal_form, scored

from qubo_solvers import _native

build_info = _native.build_info


class TabuResult(NamedTuple):
    states: np.ndarray          # (num_runs, n) uint8: each run's incumbent (zeros for skipped runs)
    energies: np.ndarray        # (num_runs,) float64: its energy (NaN for skipped runs)
    trace: np.ndarray | None    # (len(checkpoints), num_runs) float64: incumbent energy after that many moves
    stats: dict


def default_settings(n: int) -> dict:
    """D2TS's Table 1 (cutoff 20 n, n/4 variables flipped, 8 elite states, score weight 0.3, rank exponent 1.2) with the
    tenure min(20, n/4) of Palubeckis 2006 (Informatica 17(2), after Beasley 1998). D2TS's own, n/100 + rand(1..10) (tenure
    n // 100, tenure_random 10), was set on n >= 2,500 and is shorter at small n."""
    return {"tenure": min(20, n // 4), "tenure_random": 0, "stall_limit": 20 * n, "perturb": max(1, n // 4), "elite_size": 8,
            "frequency_weight": 0.3, "rank_exponent": 1.2}


def _integer(name, value, low, high=None):
    try:
        value = operator.index(value)
    except TypeError:
        raise ValueError(f"{name} must be an integer, got {value!r}") from None
    if value < low or (high is not None and value > high):
        bounds = f"[{low}, {high}]" if high is not None else f">= {low}"
        raise ValueError(f"{name} must be in {bounds}, got {value}")
    return value


def tabu_search(Q, h=None, *, num_runs, num_moves, seed=0, run_start=0, threads=1, precision="float64", checkpoints=None,
                trace_path=None, time_limit=math.inf, initial_states=None, matrix_storage=None, **settings) -> TabuResult:
    """num_runs runs of num_moves moves each (0: the result is the start state).

    settings: any of default_settings(n), which gives the others. checkpoints: strictly increasing move counts in
    [0, num_moves]; the trace holds the incumbent's energy after that many moves, in RAM or, with trace_path, in a new
    memory-mapped .npy file (an existing file is refused). time_limit: seconds from the start of this call;
    checked before each run and every max(1, 1024 // n) moves; past it the run in progress ends with its incumbent
    and runs not started are skipped (NaN energy, zero state, 0 moves). Not with checkpoints. initial_states:
    (num_runs, n) 0/1 start states in place of the random ones (each run's stream still draws its start state, so
    later draws do not shift). matrix_storage: None (select_matrix_storage), 'full' or 'csr'.

    stats: moves_done and restarts per run (int64), runs_stopped, runs_skipped, the settings used, setup_seconds
    (normal form and native matrix build), init_seconds (the runs' start states and gains, summed over runs),
    moves_seconds (wall time of the native runs, initializations included), workers, tolerance, build_info.
    """
    setup_start = time.perf_counter()
    num_runs = _integer("num_runs", num_runs, 1)
    num_moves = _integer("num_moves", num_moves, 0, 2**63 - 1)
    seed = _integer("seed", seed, 0, 2**64 - 1)
    run_start = _integer("run_start", run_start, 0)
    if run_start + num_runs > 2**63:
        raise ValueError("run ids must fit 63 bits")
    threads = _integer("threads", threads, 1, 2**31 - 1)
    if threads > 1 and "OpenMP=" not in build_info():
        raise ValueError("this build is serial: threads must be 1")
    if precision not in ("float32", "float64"):
        raise ValueError(f"precision must be 'float32' or 'float64', got {precision!r}")
    if matrix_storage not in (None, "full", "csr"):
        raise ValueError(f"matrix_storage must be None, 'full' or 'csr', got {matrix_storage!r}")
    if math.isnan(time_limit):
        raise ValueError("time_limit must not be NaN")

    S, b = normal_form(Q, h)
    n = len(b)
    if n == 0:
        raise ValueError("the QUBO has no variables")
    if not (np.isfinite(b).all() and np.isfinite(S.data if sparse.issparse(S) else S).all()):
        raise ValueError("coefficients must be finite")
    if unknown := set(settings) - set(default_settings(n)):
        raise ValueError(f"unknown settings {sorted(unknown)}")
    settings = {**default_settings(n), **settings}
    for name, low, high in (("tenure", 0, n - 1), ("tenure_random", 0, 2**31), ("stall_limit", 1, None), ("perturb", 1, n),
                            ("elite_size", 1, 2**31)):
        settings[name] = _integer(name, settings[name], low, high)
    for name in ("frequency_weight", "rank_exponent"):
        settings[name] = float(settings[name])
        if not (settings[name] >= 0 and math.isfinite(settings[name])):
            raise ValueError(f"{name} must be finite and >= 0, got {settings[name]}")

    if checkpoints is not None:
        checkpoints = np.asarray(checkpoints)
        if checkpoints.ndim != 1 or not np.issubdtype(checkpoints.dtype, np.integer):
            raise ValueError("checkpoints must be a 1-D sequence of integers")
        if checkpoints.size and (checkpoints[0] < 0 or checkpoints[-1] > num_moves or np.any(np.diff(checkpoints) <= 0)):
            raise ValueError("checkpoints must be strictly increasing and in [0, num_moves]")
        checkpoints = np.ascontiguousarray(checkpoints, dtype=np.uint64)
        if not math.isinf(time_limit):
            raise ValueError("time_limit needs no checkpoints")
    elif trace_path is not None:
        raise ValueError("trace_path needs checkpoints")

    if initial_states is not None:
        initial_states = np.asarray(initial_states)
        if initial_states.shape != (num_runs, n) or not np.isin(initial_states, (0, 1)).all():
            raise ValueError(f"initial_states must be 0/1 of shape {(num_runs, n)}")
        initial_states = np.ascontiguousarray(initial_states, dtype=np.uint8)

    pairs = S.nnz if sparse.issparse(S) else int(np.count_nonzero(S))
    storage = matrix_storage or select_matrix_storage(n, pairs / (n * (n - 1)) if n > 1 else 0.0)
    if storage == "full":
        native_input = np.ascontiguousarray(S.toarray() if sparse.issparse(S) else S, dtype=np.float64)
    else:
        C = S if sparse.issparse(S) else sparse.csr_array(S)
        native_input = (np.asarray(C.indptr, dtype=np.int64), np.asarray(C.indices, dtype=np.int64),
                        np.ascontiguousarray(C.data, dtype=np.float64))

    trace = None
    if checkpoints is not None:
        shape = (len(checkpoints), num_runs)
        if trace_path is not None:
            trace_path = Path(trace_path)
            if trace_path.exists():
                raise FileExistsError(f"refusing to overwrite {trace_path}")
            trace = np.lib.format.open_memmap(trace_path, mode="w+", dtype=np.float64, shape=shape)
        else:
            trace = np.empty(shape, dtype=np.float64)
    states = np.empty((num_runs, n), dtype=np.uint8)
    energies = np.empty(num_runs, dtype=np.float64)
    moves_done = np.empty(num_runs, dtype=np.uint64)
    restarts = np.empty(num_runs, dtype=np.uint64)
    options = dict(num_runs=num_runs, num_moves=num_moves, seed=seed, run_start=run_start, threads=threads,
                   time_limit=float(time_limit), **settings)
    python_setup = time.perf_counter() - setup_start
    options["time_limit"] = max(0.0, options["time_limit"] - python_setup)  # the native clock starts after the set-up
    native = _native.tabu_search(storage, native_input, np.ascontiguousarray(b, dtype=np.float64), precision, options,
                       initial_states, checkpoints, trace, states, energies, moves_done, restarts)
    if isinstance(trace, np.memmap):
        trace.flush()
    stats = {
        "moves_done": moves_done.astype(np.int64), "restarts": restarts.astype(np.int64),
        "runs_stopped": native["runs_stopped"], "runs_skipped": native["runs_skipped"],
        **settings, "matrix_storage": storage, "precision": precision,
        "setup_seconds": python_setup + native["build_seconds"], "init_seconds": native["initialization_seconds"],
        "moves_seconds": native["wall_seconds"], "workers": native["workers"],
        "working_memory_bytes": native["working_memory_bytes"], "tolerance": native["tolerance"],
        "build_info": build_info(),
    }
    return TabuResult(states, energies, trace, stats)


class TabuSearch:
    """tabu_search as a qubo_solvers Solver: num_runs runs of num_moves moves; the incumbents of the runs that
    started are reported. settings as tabu_search. Not D-Wave's tabu (dimod_adapter.Tabu), which
    stops on a time."""
    name = "d2ts"

    def __init__(self, num_runs=32, num_moves=10_000, threads=1, precision="float64", time_limit=math.inf,
                 matrix_storage=None, **settings):
        self.num_runs, self.num_moves, self.threads = num_runs, num_moves, threads
        self.precision, self.time_limit, self.matrix_storage = precision, time_limit, matrix_storage
        self.settings = settings

    def solve(self, Q, h=None, *, seed=0):
        result = tabu_search(Q, h, num_runs=self.num_runs, num_moves=self.num_moves, seed=seed, threads=self.threads,
                             precision=self.precision, time_limit=self.time_limit,
                             matrix_storage=self.matrix_storage, **self.settings)
        done = ~np.isnan(result.energies)
        return scored(Q, h, result.states[done], result.stats)
