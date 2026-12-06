import itertools
import unittest

import numpy as np
from scipy import sparse

from qubo_solvers.interface import Solver, normal_form, qubo_energy, scored

try:
    import dimod
except ImportError:
    dimod = None
else:
    from qubo_solvers.dimod_adapter import (
        DimodSolver,
        Exact,
        HybridSolver,
        Neal,
        QbsolvTabu,
        Random,
        SteepestDescent,
        Tabu,
        TreeDecomposition,
        as_sampler,
        to_bqm,
    )


def all_states(n):
    return np.array(list(itertools.product([0, 1], repeat=n)), dtype=np.uint8)


def instance(n, seed, density=1.0):
    """A non-symmetric Q with a diagonal, and h."""
    rng = np.random.default_rng(seed)
    Q = rng.normal(size=(n, n)) * (rng.random((n, n)) < density)
    return Q, rng.normal(size=n)


class BruteForce:
    name = 'brute-force'

    def solve(self, Q, h=None, *, seed=0):
        X = all_states(Q.shape[0])
        return scored(Q, h, X[np.argsort(qubo_energy(Q, h, X), kind='stable')[:4]], {'seed': seed})


class Annealer:
    name = 'annealer'

    def solve(self, Q, h=None, *, seed=0):
        from qubo_solvers.annealer import anneal

        S, b = normal_form(Q, h)
        S = S.toarray() if sparse.issparse(S) else S
        return scored(Q, h, anneal(S, b, num_runs=16, num_sweeps=200, master_seed=seed).states)


@unittest.skipIf(dimod is None, 'dimod is not installed (the dwave extra)')
class DimodAdapterTests(unittest.TestCase):
    def check(self, sol, Q, h, rows=None):
        n = Q.shape[0]
        self.assertEqual(sol.states.ndim, 2)
        self.assertEqual(sol.states.shape[1], n)
        if rows is not None:
            self.assertEqual(len(sol.states), rows)
        self.assertEqual(sol.states.dtype, np.uint8)
        self.assertTrue(np.isin(sol.states, [0, 1]).all())
        np.testing.assert_allclose(sol.energies, qubo_energy(Q, h, sol.states))

    def test_to_bqm_energies(self):
        Q, h = instance(7, 0)
        X = all_states(7)
        for q in (Q, sparse.csr_array(Q), sparse.coo_array(Q)):
            bqm = to_bqm(q, h)
            self.assertIs(bqm.vartype, dimod.BINARY)
            self.assertEqual(list(bqm.variables), list(range(7)))
            np.testing.assert_allclose(bqm.energies((X, range(7))), qubo_energy(Q, h, X))
        np.testing.assert_allclose(to_bqm(Q).energies((X, range(7))), qubo_energy(Q, None, X))

    def test_to_bqm_keeps_isolated_variables(self):
        Q = np.zeros((5, 5))
        Q[0, 3] = 2.0
        Q[4, 4] = -1.0
        for q in (Q, sparse.csr_array(Q)):
            bqm = to_bqm(q)
            self.assertEqual(list(bqm.variables), list(range(5)))
            self.assertEqual(bqm.num_interactions, 1)
            X = all_states(5)
            np.testing.assert_allclose(bqm.energies((X, range(5))), qubo_energy(Q, None, X))

    def test_samplers_return_valid_solutions(self):
        Q, h = instance(12, 1)
        minimum = qubo_energy(Q, h, all_states(12)).min()
        tabu = Tabu(num_reads=4, timeout=50).solve(Q, h, seed=3)
        self.check(tabu, Q, h, rows=4)
        self.assertAlmostEqual(tabu.best()[0], minimum)
        self.assertEqual(tabu.info['sampler'], 'TabuSampler')
        self.check(SteepestDescent(num_reads=5).solve(Q, h, seed=3), Q, h, rows=5)
        self.check(Neal(num_reads=6, num_sweeps=50).solve(sparse.csr_array(Q), h, seed=3), Q, h, rows=6)
        self.check(Random(num_reads=7).solve(Q, h, seed=3), Q, h, rows=7)
        tree = TreeDecomposition(num_reads=2).solve(Q, h)
        self.check(tree, Q, h, rows=2)
        self.assertAlmostEqual(tree.best()[0], minimum)
        exact = Exact(keep=5).solve(Q, h)
        self.check(exact, Q, h, rows=5)
        self.assertAlmostEqual(exact.energies[0], minimum)
        self.assertTrue(np.all(np.diff(exact.energies) >= 0))
        for solver in (Tabu(), SteepestDescent(), Neal(), Random(), TreeDecomposition(), Exact()):
            self.assertIsInstance(solver, Solver)

    def test_seed(self):
        Q, h = instance(40, 2)
        # Ended by its restarts, not by the timeout, tabu repeats under a seed.
        tabu = Tabu(num_reads=3, num_restarts=2, timeout=60_000)
        np.testing.assert_array_equal(tabu.solve(Q, h, seed=5).states, tabu.solve(Q, h, seed=5).states)
        descent = SteepestDescent(num_reads=8)
        np.testing.assert_array_equal(descent.solve(Q, h, seed=5).states, descent.solve(Q, h, seed=5).states)
        self.assertFalse(np.array_equal(descent.solve(Q, h, seed=5).states, descent.solve(Q, h, seed=6).states))
        for solver in (Tabu(num_reads=1, timeout=5), Neal(num_reads=1, num_sweeps=5), descent, Random(num_reads=1)):
            self.check(solver.solve(Q, h, seed=2**64 - 1), Q, h)  # 64-bit seeds as for the other solvers
        # A seed fixed in the parameters wins over the solve seed.
        fixed = SteepestDescent(num_reads=8, seed=5)
        np.testing.assert_array_equal(fixed.solve(Q, h, seed=6).states, descent.solve(Q, h, seed=5).states)

    def test_aggregated_sampleset_gives_one_row_per_read(self):
        class Aggregating(dimod.Sampler):
            parameters = {}
            properties = {}

            def sample(self, bqm, **kwargs):
                return dimod.SampleSet.from_samples_bqm(
                    [{2: 1, 0: 0, 1: 1}], bqm, num_occurrences=[3], info={'note': 'x'})

        Q, h = instance(3, 4)
        sol = DimodSolver(Aggregating()).solve(Q, h)
        self.check(sol, Q, h, rows=3)
        np.testing.assert_array_equal(sol.states, [[0, 1, 1]] * 3)
        self.assertEqual(sol.info, {'sampler': 'Aggregating', 'note': 'x'})

    def test_hybrid_workflow_runs_offline(self):
        import hybrid

        Q, h = instance(12, 5)
        minimum = qubo_energy(Q, h, all_states(12)).min()
        solver = QbsolvTabu(max_iter=3, convergence=2, max_subproblem_size=6, timeout=20)
        self.assertIsInstance(solver, Solver)
        for q in (Q, sparse.csr_array(Q)):
            sol = solver.solve(q, h, seed=1)
            self.check(sol, Q, h)
            self.assertAlmostEqual(sol.best()[0], minimum)
        # A runnable given directly, starting from several seeded states.
        sol = HybridSolver(hybrid.SteepestDescentProblemSampler(), num_reads=4).solve(Q, h, seed=2)
        self.check(sol, Q, h, rows=4)
        # A parallel workflow ends in several states; all their samples are reported.
        branches = hybrid.Parallel(hybrid.TabuProblemSampler(timeout=20), hybrid.SteepestDescentProblemSampler())
        self.check(HybridSolver(branches, num_reads=2).solve(Q, h), Q, h, rows=4)

    def test_as_sampler(self):
        rng = np.random.default_rng(6)
        labels = [f'v{i}' for i in rng.permutation(8)]
        spin = dimod.BinaryQuadraticModel(
            {v: rng.normal() for v in labels},
            {(u, v): rng.normal() for u, v in itertools.combinations(labels, 2) if rng.random() < 0.6},
            1.75, dimod.SPIN)
        exact = dimod.ExactSolver().sample(spin)
        for bqm in (spin, spin.change_vartype(dimod.BINARY, inplace=False)):
            for solver, dense in ((BruteForce(), None), (BruteForce(), False), (Annealer(), True)):
                sampler = as_sampler(solver, dense)
                self.assertIsInstance(sampler, dimod.Sampler)
                sampleset = sampler.sample(bqm, seed=1)
                self.assertIs(sampleset.vartype, bqm.vartype)
                self.assertEqual(set(sampleset.variables), set(labels))
                np.testing.assert_allclose(sampleset.record.energy, bqm.energies(sampleset))
                self.assertAlmostEqual(sampleset.first.energy, exact.first.energy)
        self.assertEqual(as_sampler(BruteForce()).sample(spin, seed=9).info, {'seed': 9})
        # The derived dimod entry points work too.
        ising = as_sampler(BruteForce()).sample_ising({'a': 1.0, 'b': -0.5}, {('a', 'b'): 2.0})
        self.assertEqual(ising.first.sample, {'a': -1, 'b': 1})
        self.assertAlmostEqual(ising.first.energy, -3.5)

    def test_solver_inside_hybrid(self):
        import hybrid

        Q, h = instance(10, 7)
        bqm = to_bqm(Q, h)
        sampleset = as_sampler(Annealer()).sample(bqm, seed=0)
        state = hybrid.SteepestDescentProblemSampler().run(hybrid.State.from_samples(sampleset, bqm)).result()
        self.assertAlmostEqual(state.samples.first.energy, qubo_energy(Q, h, all_states(10)).min())


if __name__ == '__main__':
    unittest.main()
