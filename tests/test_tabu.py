"""The tabu search (qubo_solvers.tabu). The gains, the tabu rule and the elite memory need the internals and are checked in
tests/native/test_tabu.cpp."""
import itertools
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy import sparse

from qubo_solvers.interface import Solver, normal_form, qubo_energy
from qubo_solvers.tabu import TabuSearch, default_settings, tabu_search


def dense_instance(n, seed):
    """Non-symmetric Gaussian Q with a diagonal, and h: non-integer coefficients."""
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, n)), rng.normal(size=n)


def sparse_instance(n, seed, density=0.3):
    """Symmetric sparse integer Q in [-5, 5] with a diagonal, and integer h."""
    rng = np.random.default_rng(seed)
    upper = sparse.random(n, n, density=density, random_state=seed,
                          data_rvs=lambda k: rng.integers(-5, 6, k).astype(float))
    return sparse.csr_array(sparse.triu(upper) + sparse.triu(upper, 1).T), rng.integers(-5, 6, n).astype(float)


def optimum(Q, h):
    X = np.array(list(itertools.product([0, 1], repeat=len(h))))
    return float(qubo_energy(Q, h, X).min())


def same(test, a, b):
    """Bitwise equal results."""
    np.testing.assert_array_equal(a.states, b.states)
    np.testing.assert_array_equal(a.energies, b.energies)
    for key in ("moves_done", "restarts"):
        np.testing.assert_array_equal(a.stats[key], b.stats[key])


class BruteForceTests(unittest.TestCase):
    """Spec test 1: with N = 2^n moves every run finds the enumerated optimum, and E* = qubo_energy(x*)."""

    def test_small_instances(self):
        for n, seed in ((6, 0), (10, 1), (12, 2), (14, 3)):
            for Q, h in (dense_instance(n, seed), sparse_instance(n, seed)):
                result = tabu_search(Q, h, num_runs=8, num_moves=2 ** n, seed=seed)
                np.testing.assert_allclose(result.energies, optimum(Q, h), rtol=0, atol=1e-9)
                np.testing.assert_allclose(result.energies, qubo_energy(Q, h, result.states), rtol=0, atol=1e-9)

    def test_float32(self):
        Q, h = dense_instance(10, 4)
        result = tabu_search(Q, h, num_runs=8, num_moves=1024, precision="float32")
        np.testing.assert_allclose(result.energies, optimum(Q, h), atol=1e-4)


class PrefixTests(unittest.TestCase):
    """Spec test 3: the N1-move call equals checkpoint N1 of an N2-move call, bitwise, per run."""

    def test_prefix(self):
        checkpoints = [0, 1, 2, 7, 50, 333, 1000, 2047, 4000]
        for Q, h in (dense_instance(40, 5), sparse_instance(60, 6)):
            long = tabu_search(Q, h, num_runs=6, num_moves=4000, seed=3, checkpoints=checkpoints,
                               stall_limit=60)  # restarts inside the prefixes
            self.assertTrue(np.all(long.stats["restarts"] > 5))
            np.testing.assert_array_equal(long.trace[-1], long.energies)
            for k, moves in enumerate(checkpoints):
                short = tabu_search(Q, h, num_runs=6, num_moves=moves, seed=3, stall_limit=60)
                np.testing.assert_array_equal(short.energies, long.trace[k])
                np.testing.assert_allclose(qubo_energy(Q, h, short.states), short.energies, rtol=0, atol=1e-9)
            self.assertTrue(np.all(np.diff(long.trace, axis=0) <= 0))     # the incumbent never gets worse

    def test_trace_path(self):
        Q, h = dense_instance(20, 7)
        ram = tabu_search(Q, h, num_runs=3, num_moves=500, checkpoints=[0, 10, 500])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trace.npy"
            disk = tabu_search(Q, h, num_runs=3, num_moves=500, checkpoints=[0, 10, 500], trace_path=path)
            self.assertIsInstance(disk.trace, np.memmap)
            np.testing.assert_array_equal(np.load(path), ram.trace)
            with self.assertRaises(FileExistsError):
                tabu_search(Q, h, num_runs=3, num_moves=500, checkpoints=[0, 10, 500], trace_path=path)


class ReproducibilityTests(unittest.TestCase):
    """Spec test 4: the same runs across threads, run_start splits, dense and CSR storage."""

    def test_threads_splits_storage(self):
        for Q, h in (dense_instance(50, 8), sparse_instance(80, 9)):
            options = dict(num_runs=10, num_moves=3000, seed=11, stall_limit=100)
            base = tabu_search(Q, h, threads=1, matrix_storage="csr", **options)
            for threads in (2, 8):
                same(self, base, tabu_search(Q, h, threads=threads, matrix_storage="csr", **options))
            for precision in ("float64", "float32"):
                same(self, tabu_search(Q, h, matrix_storage="csr", precision=precision, **options),
                     tabu_search(Q, h, matrix_storage="full", precision=precision, **options))
            first = tabu_search(Q, h, **{**options, "num_runs": 4})
            rest = tabu_search(Q, h, run_start=4, **{**options, "num_runs": 6})
            np.testing.assert_array_equal(np.vstack([first.states, rest.states]), base.states)
            np.testing.assert_array_equal(np.concatenate([first.energies, rest.energies]), base.energies)
            starts = [tabu_search(Q, h, **{**options, "num_moves": 0, "seed": seed}).states for seed in (11, 12)]
            self.assertFalse(np.array_equal(*starts))                    # the seed matters

    def test_initial_states_keep_the_stream(self):
        """Runs started from the states the random start would draw are the random-start runs."""
        Q, h = dense_instance(30, 10)
        start = tabu_search(Q, h, num_runs=5, num_moves=0, seed=4)
        self.assertTrue(np.all(start.stats["moves_done"] == 0))
        np.testing.assert_allclose(start.energies, qubo_energy(Q, h, start.states), rtol=0, atol=1e-9)
        same(self, tabu_search(Q, h, num_runs=5, num_moves=800, seed=4),
             tabu_search(Q, h, num_runs=5, num_moves=800, seed=4, initial_states=start.states))
        zeros = tabu_search(Q, h, num_runs=5, num_moves=0, initial_states=np.zeros((5, 30), dtype=np.uint8))
        self.assertFalse(zeros.states.any())


class TimeLimitTests(unittest.TestCase):
    """Spec test 5: a short limit stops runs; a stopped run is the call of its moves_done moves."""

    def test_time_limit(self):
        Q, h = dense_instance(300, 11)
        result = tabu_search(Q, h, num_runs=6, num_moves=10 ** 9, seed=2, time_limit=0.1)
        stats = result.stats
        self.assertEqual(stats["runs_stopped"] + stats["runs_skipped"], 6)
        self.assertGreaterEqual(stats["runs_stopped"], 1)
        skipped = np.isnan(result.energies)
        self.assertEqual(int(skipped.sum()), stats["runs_skipped"])
        self.assertTrue(np.all(stats["moves_done"][skipped] == 0) and not result.states[skipped].any())
        for run in np.flatnonzero(~skipped):
            moves = int(stats["moves_done"][run])
            self.assertTrue(0 < moves < 10 ** 9)
            again = tabu_search(Q, h, num_runs=1, num_moves=moves, seed=2, run_start=int(run))
            np.testing.assert_array_equal(again.states[0], result.states[run])
            self.assertEqual(again.energies[0], result.energies[run])
        none = tabu_search(Q, h, num_runs=6, num_moves=10, time_limit=1e-6)     # the Python set-up counts: nothing starts
        self.assertEqual(none.stats["runs_skipped"], 6)
        solution = TabuSearch(num_runs=6, num_moves=10 ** 9, time_limit=0.1).solve(Q, h)
        self.assertGreaterEqual(len(solution.energies), 1)
        self.assertLessEqual(len(solution.energies), 6)


class SettingsTests(unittest.TestCase):
    """Spec test 6: tenure 0 without restarts settles into a descent-then-cycle; invalid arguments raise."""

    def test_defaults(self):
        fixed = {"tenure_random": 0, "elite_size": 8, "frequency_weight": 0.3, "rank_exponent": 1.2}
        self.assertEqual(default_settings(200), {"tenure": 20, "stall_limit": 4000, "perturb": 50, **fixed})
        self.assertEqual(default_settings(1), {"tenure": 0, "stall_limit": 20, "perturb": 1, **fixed})
        Q, h = dense_instance(40, 12)
        stats = tabu_search(Q, h, num_runs=1, num_moves=1).stats
        self.assertEqual({k: stats[k] for k in default_settings(40)}, default_settings(40))
        one = tabu_search(np.array([[-1.0]]), None, num_runs=2, num_moves=5)
        np.testing.assert_array_equal(one.energies, [-1.0, -1.0])

    def test_descent_then_cycle(self):
        Q, h = dense_instance(40, 13)
        S, b = normal_form(Q, h)
        for seed in range(4):
            result = tabu_search(Q, h, num_runs=3, num_moves=2000, seed=seed, tenure=0, tenure_random=0, stall_limit=10 ** 12)
            self.assertTrue(np.all(result.stats["restarts"] == 0))
            for x in result.states.astype(float):
                gains = (1 - 2 * x) * (b + 2 * S @ x)
                self.assertTrue(np.all(gains >= -1e-9))                 # the incumbent is a one-flip local minimum
            same(self, result, tabu_search(Q, h, num_runs=3, num_moves=2000, seed=seed, tenure=0, tenure_random=0, stall_limit=10 ** 12))

    def test_invalid_arguments(self):
        Q, h = dense_instance(10, 14)
        base = dict(num_runs=2, num_moves=10)
        for bad in (dict(tenure=10), dict(tenure=-1), dict(perturb=0), dict(perturb=11), dict(stall_limit=0),
                    dict(elite_size=0), dict(tenure_random=-1), dict(frequency_weight=-1), dict(rank_exponent=math.nan), dict(alpha=1),
                    dict(num_runs=0), dict(num_moves=-1), dict(threads=0), dict(precision="float16"),
                    dict(matrix_storage="triangle"), dict(checkpoints=[5, 3]), dict(checkpoints=[0, 11]),
                    dict(checkpoints=[0, 10], time_limit=1.0), dict(trace_path="x.npy"), dict(time_limit=math.nan),
                    dict(initial_states=np.zeros((3, 10))), dict(initial_states=np.full((2, 10), 2)),
                    dict(seed=-1), dict(num_moves=1.5)):
            with self.subTest(**{k: str(v) for k, v in bad.items()}), self.assertRaises(ValueError):
                tabu_search(Q, h, **{**base, **bad})
        with self.assertRaises(ValueError):
            tabu_search(np.array([[np.inf]]), None, **base)


class SmallInstanceTests(unittest.TestCase):
    def test_every_size(self):
        """n up to 14, where tenure + rand(1..10) can reach n: the optimum, and no move without a free variable."""
        for n in range(1, 15):
            Q, h = dense_instance(n, 100 + n)
            result = tabu_search(Q, h, num_runs=8, num_moves=3000, seed=n)
            np.testing.assert_allclose(result.energies, optimum(Q, h), rtol=0, atol=1e-9)
            paper = tabu_search(Q, h, num_runs=8, num_moves=3000, seed=n, tenure=0, tenure_random=10)
            np.testing.assert_allclose(paper.energies, optimum(Q, h), rtol=0, atol=1e-9)


class SolverTests(unittest.TestCase):
    def test_solver(self):
        rng = np.random.default_rng(3)
        n = 12
        Q, h = rng.normal(size=(n, n)), rng.normal(size=n)
        Q[rng.random((n, n)) < 0.4] = 0
        solver = TabuSearch(num_runs=16, num_moves=2000)
        self.assertIsInstance(solver, Solver)
        self.assertEqual(solver.name, "d2ts")
        for q in (Q, sparse.csr_array(Q)):
            solution = solver.solve(q, h, seed=1)
            self.assertEqual((solution.states.shape, solution.states.dtype), ((16, n), np.uint8))
            np.testing.assert_allclose(solution.energies, qubo_energy(Q, h, solution.states))
            self.assertAlmostEqual(solution.best()[0], optimum(Q, h))
            np.testing.assert_array_equal(solver.solve(q, h, seed=1).states, solution.states)
        self.assertEqual(solution.info["tenure"], default_settings(n)["tenure"])


if __name__ == "__main__":
    unittest.main()
