"""Bitwise snapshots of the native solvers' outputs, to refactor the C++ against.

Every case runs a solver on small fixed instances and compares states, energies, traces and per-run counters with
tests/data/regression.npz, bit for bit. The instances have integer coefficients, so every energy and gain is exact
and the snapshot does not depend on summation order or vectorization. The annealer's acceptance test calls exp():
its snapshot is of this platform's libm, so regenerate it on a platform where only those cases differ.

Regenerate (only when a change of results is intended, and say so in the commit):
    python tests/test_regression.py --update
"""
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy import sparse

from qubo_solvers.annealer import SA, anneal, anneal_auto, anneal_triangle
from qubo_solvers.tabu import TabuSearch, tabu_search

DATA = Path(__file__).resolve().parent / "data" / "regression.npz"


def instance(n, density, seed):
    """Symmetric integer Q in [-5, 5] (diagonal included) and integer h in [-5, 5]."""
    rng = np.random.default_rng(seed)
    Q = np.triu(rng.integers(-5, 6, (n, n)) * (rng.random((n, n)) < density)).astype(float)
    return Q + np.triu(Q, 1).T, rng.integers(-5, 6, n).astype(float)


INSTANCES = {"dense": instance(24, 1.0, 1), "sparse": instance(40, 0.15, 2)}


def triangle(Q, h):
    """anneal_triangle's input: strict lower pair coefficients 2 Q_ij, row by row, and biases h + diag(Q)."""
    rows, cols = np.tril_indices(len(h), -1)
    return 2 * Q[rows, cols], h + np.diag(Q)


def annealer_cases():
    for name, (Q, h) in INSTANCES.items():
        for storage in ("triangle", "full", "csr"):
            matrix = sparse.csr_array(Q) if storage == "csr" else Q
            for state in ("packed", "byte"):
                for precision in ("float32", "float64"):
                    key = f"anneal/{name}/{storage}/{state}/{precision}"
                    layout = {} if storage == "csr" else {"matrix_storage": storage}  # sparse input is CSR
                    yield key, lambda m=matrix, layout=layout, st=state, p=precision, h=h: anneal(
                        m, h, num_runs=5, num_sweeps=40, master_seed=7, T_start=4.0, T_end=0.05, threads=2,
                        precision=p, state_storage=st, record=True, **layout)
        start = anneal(Q, h, num_runs=4, num_sweeps=1, master_seed=9, record=True).states
        yield f"anneal/{name}/initial-run_start", lambda Q=Q, h=h, start=start: anneal(
            Q, h, num_runs=4, num_sweeps=30, master_seed=3, T_start=2.0, T_end=0.1, run_start=11,
            initial_states=start, precision="float64", record=True)
        yield f"anneal_triangle/{name}", lambda Q=Q, h=h: anneal_triangle(
            *triangle(Q, h), num_runs=3, num_sweeps=30, master_seed=5, T_start=3.0, T_end=0.1, record=True)
        yield f"anneal_auto/{name}", lambda Q=Q, h=h: anneal_auto(
            sparse.csr_array(Q), h, num_runs=3, num_sweeps=30, master_seed=5, T_start=3.0, T_end=0.1)
        yield f"SA/{name}", lambda Q=Q, h=h: SA(num_runs=4, num_sweeps=50).solve(Q, h, seed=2)


def tabu_cases():
    for name, (Q, h) in INSTANCES.items():
        for storage in ("full", "csr"):
            for precision in ("float32", "float64"):
                key = f"tabu/{name}/{storage}/{precision}"
                yield key, lambda Q=Q, h=h, s=storage, p=precision: tabu_search(
                    Q, h, num_runs=5, num_moves=600, seed=7, threads=2, stall_limit=40, precision=p,
                    matrix_storage=s, checkpoints=[0, 1, 5, 100, 599, 600])
        start = tabu_search(Q, h, num_runs=4, num_moves=0, seed=9).states
        yield f"tabu/{name}/settings-initial-run_start", lambda Q=Q, h=h, start=start: tabu_search(
            Q, h, num_runs=4, num_moves=500, seed=3, run_start=11, tenure=3, stall_limit=25, perturb=5,
            initial_states=start ^ 1)
        yield f"TabuSearch/{name}", lambda Q=Q, h=h: TabuSearch(num_runs=4, num_moves=300).solve(Q, h, seed=2)


# Fields compared, by result type. Timings and memory sizes are not.
COUNTERS = ("sweeps_done", "runs_stopped", "runs_skipped", "moves_done", "restarts", "workers")
ARRAYS = ("states", "final_energies", "energies", "trace")


def outputs(result):
    """The deterministic fields of an AnnealResult, TabuResult or Solution, as named arrays."""
    fields = {}
    for name in ARRAYS:
        value = getattr(result, name, None)
        if value is not None:
            fields[name] = np.asarray(value)
    stats = getattr(result, "stats", None) or getattr(result, "info", {})
    for name in COUNTERS:
        if name in stats:
            fields["stats." + name] = np.asarray(stats[name])
    return fields


def snapshot():
    data = {f"input/{name}/{part}": array for name, pair in INSTANCES.items() for part, array in zip("Qh", pair)}
    for key, run in [*annealer_cases(), *tabu_cases()]:
        for field, array in outputs(run()).items():
            data[f"{key}:{field}"] = array
    return data


class RegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not DATA.exists():
            raise unittest.SkipTest(f"no snapshot at {DATA}: python tests/test_regression.py --update")
        with np.load(DATA) as stored:
            cls.stored = dict(stored)

    def test_inputs(self):
        """The instances are rebuilt from numpy's generator: a change there would change every case."""
        for name, (Q, h) in INSTANCES.items():
            np.testing.assert_array_equal(Q, self.stored[f"input/{name}/Q"])
            np.testing.assert_array_equal(h, self.stored[f"input/{name}/h"])

    def check(self, cases):
        for key, run in cases:
            with self.subTest(key):
                got = outputs(run())
                expected = {k.split(":", 1)[1]: v for k, v in self.stored.items() if k.startswith(key + ":")}
                self.assertTrue(expected, f"{key} is not in the snapshot")
                self.assertEqual(sorted(got), sorted(expected))
                for field, array in expected.items():
                    np.testing.assert_array_equal(got[field], array, err_msg=f"{key}:{field}")
                    self.assertEqual(got[field].dtype, array.dtype, f"{key}:{field}")

    def test_annealer(self):
        self.check(annealer_cases())

    def test_tabu(self):
        self.check(tabu_cases())


if __name__ == "__main__":
    if sys.argv[1:] == ["--update"]:
        DATA.parent.mkdir(exist_ok=True)
        data = snapshot()
        np.savez_compressed(DATA, **data)
        print(f"wrote {len(data)} arrays to {DATA} ({DATA.stat().st_size} bytes)")
    else:
        unittest.main()
