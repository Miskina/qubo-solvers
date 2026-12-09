"""CPU QUBO SA. Public energies follow x.T @ Q @ x + h @ x."""

import math
import operator
from typing import NamedTuple

import numpy as np

from qubo_solvers.interface import normal_form, scored
from qubo_solvers.schedules import initial_temperature

from . import _core

PCG_COMMIT = "bc39cd76ac3d541e618606bcc6e1e5ba5e5e6aa3"
build_info = _core.build_info

# Layout split from the CSR vs full crossover (experiments/sa_cpp_timing/LEDGER.md, B10).
DENSE_MIN_N = 2048
DENSE_MIN_DENSITY = 0.95


def _coefficients(a):
    a = np.asarray(a)
    assert not np.iscomplexobj(a), "Complex coefficients are unsupported"
    if a.dtype not in (np.dtype("float32"), np.dtype("float64")):
        a = a.astype(np.float64)
    assert np.isfinite(a).all(), "Coefficients must be finite"
    return np.ascontiguousarray(a)


def _options(
    num_runs, num_sweeps, master_seed, run_start, T_start, T_end, threads, state_storage,
    time_limit=math.inf,
):
    num_runs, num_sweeps, master_seed, run_start, threads = map(
        operator.index, (num_runs, num_sweeps, master_seed, run_start, threads)
    )
    assert num_runs > 0 and num_sweeps > 0, "Positive run and sweep counts required"
    assert 0 <= master_seed < 2**64, "master_seed must fit uint64"
    assert (
        0 <= run_start < 2**63 and run_start + num_runs <= 2**63
    ), "Run IDs must fit 63 bits"
    assert (
        np.isfinite(T_start) and np.isfinite(T_end) and 0 < T_end <= T_start
    ), "Require finite 0 < T_end <= T_start"
    assert 1 <= threads <= 2**31 - 1, "Invalid thread count"
    assert threads == 1 or "OpenMP=" in build_info(), "Serial build requires threads=1"
    assert state_storage in ("packed", "byte"), "state_storage must be packed or byte"
    assert not math.isnan(time_limit), "time_limit must not be NaN"
    return dict(
        time_limit=float(time_limit),
        num_runs=num_runs,
        num_sweeps=num_sweeps,
        seed=master_seed,
        run_start=run_start,
        t_start=float(T_start),
        t_end=float(T_end),
        threads=threads,
        packed=state_storage == "packed",
    )


def _validate(precision, n, initial, options):
    assert precision in ("float32", "float64"), "precision must be float32 or float64"
    assert 0 < n <= 2**32 - 1, "Require positive variable count fitting uint32"
    assert initial is None or initial.shape == (
        options["num_runs"],
        n,
    ), "Invalid initial-state shape"


def _converted_finite(coefficients, precision):
    # Check representability before entering the always-asserting native boundary.
    limit = np.finfo(precision).max
    assert np.all(
        np.abs(coefficients) <= limit
    ), "Coefficient conversion would overflow"


class AnnealResult(NamedTuple):
    states: np.ndarray
    final_energies: np.ndarray
    energies: np.ndarray | None
    stats: dict
    states_at: dict | None = None   # record_states_at: sweep -> [num_runs, n] states after that sweep (0: initial)


def _initial(states):
    if states is None:
        return None
    states = np.asarray(states)
    assert (
        states.ndim == 2 and np.isin(states, [0, 1]).all()
    ), "Initial states must be binary"
    return np.ascontiguousarray(states, dtype=np.uint8)


def _run(
    kind,
    input_data,
    bias,
    precision,
    options,
    initial,
    record,
    energy_trace,
    trace_path,
    record_states_at=None,
):
    num_runs, num_sweeps = options["num_runs"], options["num_sweeps"]
    num_variables = len(bias)
    limited = not math.isinf(options["time_limit"])
    assert not (limited and (record or energy_trace is not None or trace_path is not None)), (
        "time_limit needs no trace"
    )
    assert (
        energy_trace is None or trace_path is None
    ), "Choose energy_trace or trace_path"
    if trace_path is not None:
        from pathlib import Path

        trace_path = Path(trace_path)
        assert not trace_path.exists(), "Refusing to overwrite an existing trace"
        trace = np.lib.format.open_memmap(
            trace_path,
            mode="w+",
            dtype=np.float64,
            shape=(num_sweeps + 1, num_runs),
        )
    elif energy_trace is not None:
        trace = np.asanyarray(energy_trace)
        assert (
            trace.shape == (num_sweeps + 1, num_runs) and trace.dtype == np.float64
        ), "Invalid energy trace buffer"
        assert (
            trace.flags.c_contiguous and trace.flags.writeable
        ), "Trace buffer must be writable and C-contiguous"
    else:
        trace = (
            np.empty((num_sweeps + 1, num_runs), dtype=np.float64) if record else None
        )
    states = np.empty((num_runs, num_variables), dtype=np.uint8)
    final = trace[-1] if trace is not None else np.empty(num_runs, dtype=np.float64)
    slots = snapshots = sweeps = None
    if record_states_at is not None:
        assert not limited, "time_limit needs no recorded states"
        sweeps = np.unique(np.asarray(record_states_at, dtype=np.int64))
        assert sweeps.size and sweeps[0] >= 0 and sweeps[-1] <= num_sweeps, "record_states_at must lie in 0..num_sweeps"
        slots = np.full(num_sweeps + 1, -1, dtype=np.int64)
        slots[sweeps] = np.arange(sweeps.size)
        snapshots = np.empty((sweeps.size, num_runs, num_variables), dtype=np.uint8)
    stats = _core.run(
        kind,
        input_data,
        bias,
        precision,
        options,
        initial,
        trace,
        states,
        final,
        *(() if snapshots is None else (slots, snapshots)),
    )
    if isinstance(trace, np.memmap):
        trace.flush()
    if limited and "sweeps_done" not in stats:
        raise RuntimeError("the installed qubo_solvers.annealer._core has no time_limit; rebuild qubo-solvers")
    states_at = None if snapshots is None else {int(t): snapshots[i] for i, t in enumerate(sweeps)}
    return AnnealResult(states, final, trace, stats, states_at)


def anneal(
    Q,
    h,
    *,
    num_runs=32,
    num_sweeps=1000,
    master_seed=0,
    T_start=10.0,
    T_end=1e-8,
    threads=1,
    precision="float32",
    state_storage="packed",
    matrix_storage="triangle",
    initial_states=None,
    record=False,
    energy_trace=None,
    trace_path=None,
    run_start=0,
    time_limit=math.inf,
    record_states_at=None,
):
    """Run SA to completion. Native code holds one scratch state per worker.

    Output arrays belong to Python. record=True returns initial and per-sweep
    energies in RAM. trace_path writes a new disk-backed .npy trace instead;
    energy_trace accepts a caller-owned writable array or memory map. Final
    energies share the last trace row. Final binary states are always returned;
    bit history is not retained, except at the sweeps in record_states_at
    (0 = the initial states, num_sweeps = the final ones): result.states_at
    maps each such sweep to the [num_runs, n] states after it. Not with
    time_limit.
    time_limit (seconds from the start of the native call; infinite: none,
    checked either way): a worker checks it before each run and every
    max(1, 1024 / n) sweeps; past it, the run in progress ends at its current
    (still hot) state and runs not started are skipped with NaN final energies
    (stats sweeps_done, runs_stopped, runs_skipped). Not with a trace.
    C++ exceptions are disabled. Public inputs use assertions; native invariant
    failures abort. Do not disable Python assertions with -O.
    """
    from scipy.sparse import issparse

    h = _coefficients(h)
    assert h.ndim == 1, "h must be one-dimensional"
    initial = _initial(initial_states)
    options = _options(
        num_runs,
        num_sweeps,
        master_seed,
        run_start,
        T_start,
        T_end,
        threads,
        state_storage,
        time_limit,
    )
    _validate(precision, len(h), initial, options)
    if issparse(Q):
        assert (
            matrix_storage == "triangle"
        ), "matrix_storage applies only to dense inputs"
        Q = Q.tocsr(copy=True)
        assert Q.shape == (len(h), len(h)), "Q must be square and match h"
        Q.sum_duplicates()
        Q.sort_indices()
        Q.data = _coefficients(Q.data)
        assert (Q - Q.T).nnz == 0, "Q must be symmetric"
        _converted_finite(2 * Q.data.astype(np.float64), precision)
        _converted_finite(
            h.astype(np.float64) + Q.diagonal().astype(np.float64), precision
        )
        input_data = (
            np.asarray(Q.indptr, dtype=np.int64),
            np.asarray(Q.indices, dtype=np.int64),
            Q.data,
        )
        kind = "csr"
    else:
        assert matrix_storage in ("triangle", "full"), "Invalid dense storage"
        Q = _coefficients(Q)
        assert Q.shape == (len(h), len(h)), "Q must be square and match h"
        for i in range(len(h)):
            assert np.array_equal(Q[i, :i], Q[:i, i]), "Q must be symmetric"
            _converted_finite(2 * Q[i, :i].astype(np.float64), precision)
        _converted_finite(
            h.astype(np.float64) + Q.diagonal().astype(np.float64), precision
        )
        input_data, kind = Q, "dense_full" if matrix_storage == "full" else "dense"
    return _run(
        kind,
        input_data,
        h,
        precision,
        options,
        initial,
        record,
        energy_trace,
        trace_path,
        record_states_at,
        )


def anneal_triangle(
    pair_coefficients,
    biases,
    *,
    num_runs=32,
    num_sweeps=1000,
    master_seed=0,
    T_start=10.0,
    T_end=1e-8,
    threads=1,
    precision="float32",
    state_storage="packed",
    initial_states=None,
    record=False,
    energy_trace=None,
    trace_path=None,
    run_start=0,
    time_limit=math.inf,
    record_states_at=None,
):
    """Run with strict lower pair coefficients c=2Q and biases h+diag(Q)."""
    options = _options(
        num_runs,
        num_sweeps,
        master_seed,
        run_start,
        T_start,
        T_end,
        threads,
        state_storage,
        time_limit,
    )
    c, b = _coefficients(pair_coefficients), _coefficients(biases)
    assert (
        b.ndim == 1 and c.ndim == 1 and len(c) == len(b) * (len(b) - 1) // 2
    ), "Invalid triangle shape"
    initial = _initial(initial_states)
    _validate(precision, len(b), initial, options)
    _converted_finite(c, precision)
    _converted_finite(b, precision)
    return _run(
        "triangle",
        c,
        b,
        precision,
        options,
        initial,
        record,
        energy_trace,
        trace_path,
        record_states_at,
        )


def select_matrix_storage(n, density):
    """'full' for large, nearly complete instances, otherwise 'csr'."""
    return "full" if n >= DENSE_MIN_N and density >= DENSE_MIN_DENSITY else "csr"


def anneal_auto(Q, h, **options):
    """anneal() with the layout from select_matrix_storage and byte states.

    density counts off-diagonal nonzeros of Q over n(n-1). stats records the
    chosen matrix_storage.
    """
    from scipy.sparse import csr_matrix, issparse

    assert not {"matrix_storage", "state_storage"} & options.keys(), (
        "anneal_auto chooses matrix_storage and state_storage"
    )
    n = Q.shape[0]
    if issparse(Q):
        off_diagonal = Q.count_nonzero() - np.count_nonzero(Q.diagonal())
    else:
        Q = np.asarray(Q)
        off_diagonal = np.count_nonzero(Q) - np.count_nonzero(np.diagonal(Q))
    density = off_diagonal / (n * (n - 1)) if n > 1 else 0.0
    storage = select_matrix_storage(n, density)
    if storage == "full":
        Q = Q.toarray() if issparse(Q) else Q
        result = anneal(Q, h, matrix_storage="full", state_storage="byte", **options)
    else:
        result = anneal(csr_matrix(Q), h, state_storage="byte", **options)
    result.stats["matrix_storage"] = storage
    result.stats["density"] = density
    return result


class SA:
    """The annealer as a qubo_solvers Solver: anneal_auto on the normal form of (Q, h) (so Q need not be
    symmetric), geometric cooling T_start -> T_end over num_sweeps. T_start None is
    schedules.initial_temperature(Q, h), at least T_end. Runs skipped by time_limit are not reported."""
    name = "sa"

    def __init__(self, num_runs=32, num_sweeps=1000, T_start=None, T_end=1e-8, threads=1, precision="float32",
                 time_limit=math.inf):
        self.num_runs, self.num_sweeps, self.T_start, self.T_end = num_runs, num_sweeps, T_start, T_end
        self.threads, self.precision, self.time_limit = threads, precision, time_limit

    def solve(self, Q, h=None, *, seed=0):
        S, b = normal_form(Q, h)
        T_start = max(initial_temperature(S, b), self.T_end) if self.T_start is None else self.T_start
        result = anneal_auto(S, b, num_runs=self.num_runs, num_sweeps=self.num_sweeps, master_seed=seed,
                             T_start=T_start, T_end=self.T_end, threads=self.threads, precision=self.precision,
                             time_limit=self.time_limit)
        done = ~np.isnan(result.final_energies)
        info = {**result.stats, "T_start": T_start, "T_end": self.T_end}
        return scored(Q, h, result.states[done], info)
