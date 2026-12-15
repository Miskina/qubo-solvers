import itertools
import unittest

import numpy as np
from scipy.sparse import csr_array

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from qubo_solvers.interface import Solver, normal_form
    from qubo_solvers.pt import PT, initial_temperature, pt_qubo_sweep
    from qubo_solvers.torch_util import quadratic_energy


def problem(n, seed, density=1.0):
    """A QUBO that is neither symmetric nor zero on the diagonal."""
    rng = np.random.default_rng(seed)
    Q = rng.normal(size=(n, n)) * (rng.random((n, n)) < density)
    return Q, rng.normal(size=n)


def brute_force(Q, h):
    X = np.array(list(itertools.product([0, 1], repeat=len(h))), dtype=np.float64)
    return float((np.einsum('ri,ij,rj->r', X, Q, X) + X @ h).min())


@unittest.skipIf(torch is None, 'torch is not installed')
class ParallelTemperingTests(unittest.TestCase):
    def test_finds_the_minimum_of_a_small_qubo(self):
        Q, h = problem(10, 1)
        solver = PT(num_runs=16, num_sweeps=205)
        self.assertIsInstance(solver, Solver)
        solution = solver.solve(Q, h, seed=3)
        self.assertEqual(solution.states.shape, (16, 10))
        self.assertEqual(solution.states.dtype, np.uint8)
        self.assertTrue(np.isin(solution.states, [0, 1]).all())
        energy, state = solution.best()
        self.assertAlmostEqual(energy, brute_force(Q, h), places=9)
        self.assertAlmostEqual(energy, float(state @ Q @ state + h @ state), places=9)

    def test_energies_are_those_of_the_given_qubo(self):
        # Hot and short, so the states are not minima: the scoring alone is under test.
        Q, h = problem(12, 2)
        solution = PT(num_runs=8, num_replicas=3, num_sweeps=4, swap_interval=2, T_min=5.0).solve(Q, h)
        X = solution.states.astype(np.float64)
        np.testing.assert_allclose(solution.energies, np.einsum('ri,ij,rj->r', X, Q, X) + X @ h, atol=1e-12)
        no_field = PT(num_runs=2, num_sweeps=3).solve(Q)  # h=None: zeros
        X = no_field.states.astype(np.float64)
        np.testing.assert_allclose(no_field.energies, np.einsum('ri,ij,rj->r', X, Q, X), atol=1e-12)

    def test_dense_and_sparse_inputs(self):
        Q, h = problem(10, 4, density=0.4)
        minimum = brute_force(Q, h)
        for q in (Q, csr_array(Q)):
            solution = PT(num_runs=16, num_sweeps=205).solve(q, h, seed=1)
            self.assertEqual(solution.states.shape, (16, 10))
            self.assertTrue((solution.energies >= minimum - 1e-9).all())
            self.assertAlmostEqual(solution.best()[0], minimum, places=9)
            self.assertEqual(len(solution.info['temperatures']), 8)
            self.assertAlmostEqual(solution.info['temperatures'][-1], 0.01)
            S, b = normal_form(q, h)
            self.assertAlmostEqual(solution.info['T_max'], initial_temperature(S, b))
            self.assertAlmostEqual(solution.info['temperatures'][0], solution.info['T_max'])

    def test_seed_reproduces_the_run(self):
        Q, h = problem(10, 5)
        solver = PT(num_runs=8, num_sweeps=20, swap_interval=5, T_min=0.5)
        for q in (Q, csr_array(Q)):
            first, again, other = solver.solve(q, h, seed=7), solver.solve(q, h, seed=7), solver.solve(q, h, seed=8)
            np.testing.assert_array_equal(first.states, again.states)
            np.testing.assert_array_equal(first.energies, again.energies)
            self.assertFalse(np.array_equal(first.states, other.states))

    def test_generator_leaves_the_global_rng_alone(self):
        S, b = normal_form(*problem(8, 6))
        Qt, ht = torch.as_tensor(S), torch.as_tensor(b)
        torch.manual_seed(0)
        expected = torch.rand(3)
        torch.manual_seed(0)
        pt_qubo_sweep(Qt, ht, num_samples=4, num_sweeps=6, swap_interval=2,
                      generator=torch.Generator().manual_seed(1))
        np.testing.assert_array_equal(torch.rand(3).numpy(), expected.numpy())

    def test_incremental_bookkeeping(self):
        """The energies and flip costs carried through sweeps and swaps equal a recomputation."""
        import qubo_solvers.pt as pt

        Q, h = problem(9, 7, density=0.6)
        S, b = normal_form(Q, h)
        num_samples, num_replicas = 4, 5
        cold = slice(-num_samples, None)
        for sparse in (False, True):
            Qt = torch.as_tensor(S, dtype=torch.float64)
            Qt, ht = (Qt.to_sparse_csr() if sparse else Qt), torch.as_tensor(b).reshape(-1, 1)
            seen = []
            swap = pt._swap_replicas

            def consistent(x, delta_e, E):
                np.testing.assert_allclose(E.numpy(), quadratic_energy(x, Qt, ht).numpy(), atol=1e-9)
                np.testing.assert_allclose(delta_e.numpy(), ((1 - 2 * x) * (2 * Qt @ x + ht)).numpy(), atol=1e-9)

            def checked_swap(x, delta_e, E, schedule, generator=None):
                consistent(x, delta_e, E)  # after the sweeps since the last round, every chain
                swap(x, delta_e, E, schedule, generator)
                consistent(x, delta_e, E)
                seen.append(E.clone())

            trace = []
            pt._swap_replicas = checked_swap
            try:
                x = pt_qubo_sweep(
                    Qt, ht.ravel(), num_samples=num_samples, T_min=0.3, T_max=20.0, num_replicas=num_replicas,
                    num_sweeps=12, swap_interval=3, sparse=sparse, generator=torch.Generator().manual_seed(2),
                    log_energy=lambda x, Q, h: trace.append(quadratic_energy(x, Q, h).clone()),
                )
            finally:
                pt._swap_replicas = swap
            self.assertEqual(len(seen), 4)
            self.assertEqual(len(trace), 13)
            self.assertEqual(tuple(x.shape), (9, num_samples))
            self.assertTrue(((x == 0) | (x == 1)).all())
            # The last exchange round is the last thing the run does: its cold energies are the readout's.
            np.testing.assert_allclose(seen[-1][cold].numpy(), quadratic_energy(x, Qt, ht).numpy(), atol=1e-9)
            np.testing.assert_allclose(trace[-1].numpy(), quadratic_energy(x, Qt, ht).numpy(), atol=1e-12)
            states = x.T.numpy()
            np.testing.assert_allclose(
                quadratic_energy(x, Qt, ht).numpy(),
                np.einsum('ri,ij,rj->r', states, Q, states) + states @ h, atol=1e-9,
            )

    def test_exchange_moves_the_lower_energy_to_the_colder_replica(self):
        """Certain cases of the exchange rule: a colder replica with the higher energy always swaps;
        with the lower energy and a large gap it (almost surely) keeps its state."""
        from qubo_solvers import pt
        temps = torch.tensor([4.0, 1.0], dtype=torch.float64)          # replica 0 hot, replica 1 cold
        schedule = pt._build_swap_schedule(temps, 2, 1, torch.device('cpu'))
        for hot, cold, swapped in ((-5.0, 3.0, True), (3.0, -500.0, False)):
            x = torch.tensor([[0.0, 1.0], [0.0, 1.0]], dtype=torch.float64)   # column 0: hot state, column 1: cold state
            delta_e = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float64)
            E = torch.tensor([hot, cold], dtype=torch.float64)
            pt._swap_replicas(x, delta_e, E, schedule, torch.Generator().manual_seed(0))
            self.assertEqual(E.tolist(), [cold, hot] if swapped else [hot, cold])
            self.assertEqual(x[0].tolist(), [1.0, 0.0] if swapped else [0.0, 1.0])
            self.assertEqual(delta_e[0].tolist(), [2.0, 1.0] if swapped else [1.0, 2.0])


if __name__ == '__main__':
    unittest.main()
