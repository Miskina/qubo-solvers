import math
import unittest
import numpy as np
from scipy.sparse import csr_array
from qubo_solvers.annealer import anneal, anneal_triangle, build_info

MASK = (1 << 64) - 1


class PCG:
    def __init__(self, master, run):
        z = (master + 0x9E3779B97F4A7C15 * (run + 1)) & MASK
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        z ^= z >> 31
        self.state, self.inc = 0, (run << 1) | 1
        self.next()
        self.state = (self.state + z) & MASK
        self.next()

    def next(self):
        old = self.state
        self.state = (old * 6364136223846793005 + self.inc) & MASK
        x = (((old >> 18) ^ old) >> 27) & 0xFFFFFFFF
        rot = old >> 59
        return ((x >> rot) | (x << ((-rot) & 31))) & 0xFFFFFFFF

    def bounded(self, n):
        threshold = ((1 << 32) - n) % n
        while True:
            r = self.next()
            if r >= threshold:
                return r % n


def reference(Q, h, run, sweeps, seed=0, start=10.0, end=1e-8):
    """Independent direct-energy reference: recompute flip costs each proposal."""
    rng = PCG(seed, run)
    x = np.array([rng.next() & 1 for _ in h], dtype=np.uint8)
    energy = lambda state: float(state @ Q @ state + h @ state)
    out = [energy(x)]
    temp, factor = start, math.exp((math.log(end) - math.log(start)) / sweeps)
    states = [x.copy()]
    for _ in range(sweeps):
        offset = rng.bounded(len(h))
        for k in range(len(h)):
            i = (offset + k) % len(h)
            y = x.copy()
            y[i] ^= 1
            delta = energy(y) - energy(x)
            u = (rng.next() + 1) / 4294967297.0
            if delta <= 0 or math.log(u) < -delta / temp:
                x = y
        temp *= factor
        out.append(energy(x))
        states.append(x.copy())
    return np.array(out), states


class AnnealerTests(unittest.TestCase):
    def graph(self, n=17):
        rng = np.random.default_rng(23)
        A = rng.integers(-4, 5, size=(n, n)).astype(float)
        Q = np.tril(A, -1)
        Q += Q.T
        np.fill_diagonal(Q, rng.integers(-3, 4, size=n))
        return Q, rng.integers(-4, 5, size=n).astype(float)

    def test_direct_reference_every_sweep(self):
        Q, h = self.graph(9)
        refs = [reference(Q, h, r, 40, seed=8) for r in range(12, 16)]
        for precision in ("float32", "float64"):
            result = anneal(Q, h, num_runs=4, num_sweeps=40,
                            precision=precision, master_seed=8, run_start=12,
                            record=True)
            np.testing.assert_array_equal(result.energies, np.stack([r[0] for r in refs], axis=1))
            np.testing.assert_array_equal(result.states, [r[1][-1] for r in refs])

    def test_storage_threads_and_batch_splitting(self):
        Q, h = self.graph(65)
        threads = 2 if "OpenMP=" in build_info() else 1
        options = dict(num_runs=7, num_sweeps=50, master_seed=0,
                       run_start=31, record=True)
        for precision in ("float32", "float64"):
            expected = anneal(Q, h, precision=precision, **options)
            for state in ("packed", "byte"):
                for matrix in ("triangle", "full"):
                    actual = anneal(Q, h, precision=precision, state_storage=state,
                                    matrix_storage=matrix, threads=threads, **options)
                    np.testing.assert_array_equal(expected.energies, actual.energies)
                    np.testing.assert_array_equal(expected.states, actual.states)
            pieces = [anneal(Q, h, precision=precision,
                             **{**options, 'num_runs': count, 'run_start': start})
                      for count, start in [(3, 31), (4, 34)]]
            np.testing.assert_array_equal(expected.energies,
                                          np.concatenate([r.energies for r in pieces], axis=1))

    def test_csr_triangle_diagonal_and_final_energy(self):
        Q, h = self.graph()
        options = dict(num_runs=8, num_sweeps=25, record=True)
        dense = anneal(Q, h, **options)
        csr = anneal(csr_array(Q), h, **options)
        triangle = anneal_triangle(2 * Q[np.tril_indices(len(h), -1)],
                                  h + Q.diagonal(), **options)
        np.testing.assert_array_equal(dense.energies, csr.energies)
        np.testing.assert_array_equal(dense.energies, triangle.energies)
        for state, energy in zip(dense.states, dense.final_energies):
            self.assertEqual(energy, state @ Q @ state + h @ state)

    def test_invalid_inputs(self):
        Q, h = self.graph()
        if "OpenMP=" not in build_info():
            with self.assertRaisesRegex(AssertionError, "Serial build requires"):
                anneal(Q, h, threads=2)
        for kwargs in ({'num_runs': 0}, {'num_sweeps': 0},
                       {'precision': 'float16'}, {'T_end': 0}):
            with self.assertRaises(AssertionError):
                anneal(Q, h, **kwargs)



class TimeLimitTests(unittest.TestCase):
    """time_limit: infinite changes nothing; passed before the start skips every run (NaN energies); a limit inside the call
    leaves each run finished (equal to the unlimited result), cut short (at most one per worker) or skipped (NaN)."""

    def problem(self, n, seed=0):
        rng = np.random.default_rng(seed)
        upper = np.triu(rng.normal(size=(n, n)) * (rng.random((n, n)) < 0.1), 1)
        return csr_array(upper + upper.T), rng.normal(size=n)

    def test_infinite_and_passed(self):
        Q, h = self.problem(60)
        kw = dict(num_runs=32, num_sweeps=200, threads=2, master_seed=4)
        base = anneal(Q, h, **kw)
        inf = anneal(Q, h, time_limit=math.inf, **kw)
        np.testing.assert_array_equal(inf.final_energies, base.final_energies)
        np.testing.assert_array_equal(inf.states, base.states)
        self.assertEqual((inf.stats['sweeps_done'], inf.stats['runs_stopped'], inf.stats['runs_skipped']), (32 * 200, 0, 0))
        none = anneal(Q, h, time_limit=0.0, **kw)
        self.assertTrue(np.isnan(none.final_energies).all())
        self.assertEqual((none.stats['sweeps_done'], none.stats['runs_skipped']), (0, 32))
        with self.assertRaises(AssertionError):
            anneal(Q, h, time_limit=1.0, record=True, **kw)

    def test_partial(self):
        Q, h = self.problem(400, 1)
        for threads in (1, 4):
            kw = dict(num_runs=64, num_sweeps=400, threads=threads, master_seed=9, state_storage='byte')
            base = anneal(Q, h, **kw)
            cut = anneal(Q, h, time_limit=0.4 * base.stats['wall_seconds'], **kw)
            st = cut.stats
            skipped = np.isnan(cut.final_energies)
            same = cut.final_energies == base.final_energies
            changed = ~skipped & ~same
            self.assertEqual(int(skipped.sum()), st['runs_skipped'])
            self.assertGreater(st['runs_skipped'], 0)
            self.assertLessEqual(st['runs_stopped'], threads)
            self.assertLessEqual(int(changed.sum()), st['runs_stopped'])     # a stopped run may still end at the same energy
            self.assertEqual(st['sweeps_done'] % 1, 0)
            self.assertLess(st['sweeps_done'], 64 * 400)
            self.assertGreaterEqual(st['sweeps_done'], int((~skipped).sum() - st['runs_stopped']) * 400)


class RecordStatesTests(unittest.TestCase):
    """record_states_at: the states after chosen sweeps, recorded by the per-sweep callback."""

    def test_recorded_states(self):
        rng = np.random.default_rng(3)
        n = 14
        U = np.triu(rng.normal(size=(n, n)), 1)
        Q, h = U + U.T, rng.normal(size=n)

        def energy(Z):
            Z = Z.astype(float)
            return np.einsum("ri,ij,rj->r", Z, Q, Z) + Z @ h

        for storage in ("packed", "byte"):
            for Qin in (Q, csr_array(Q)):
                for threads in (1, 4):
                    kw = dict(num_runs=40, num_sweeps=60, master_seed=11, T_start=4.0, T_end=0.02,
                              threads=threads, state_storage=storage, record=True)
                    r = anneal(Qin, h, record_states_at=[60, 0, 30, 45, 45], **kw)
                    base = anneal(Qin, h, **kw)
                    self.assertEqual(sorted(r.states_at), [0, 30, 45, 60])
                    np.testing.assert_array_equal(r.states_at[60], r.states)        # the last sweep: final states
                    for t, Z in r.states_at.items():                               # energies: the trace's rows
                        np.testing.assert_allclose(energy(Z), r.energies[t], atol=1e-4)
                    np.testing.assert_array_equal(r.states, base.states)           # recording changes nothing
                    self.assertIsNone(base.states_at)

    def test_invalid(self):
        Q, h = np.zeros((3, 3)), np.ones(3)
        with self.assertRaises(AssertionError):
            anneal(Q, h, num_sweeps=10, record_states_at=[11])
        with self.assertRaises(AssertionError):
            anneal(Q, h, num_sweeps=10, record_states_at=[5], time_limit=1.0)


if __name__ == '__main__':
    unittest.main()
