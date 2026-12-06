import itertools
import unittest

import numpy as np
from scipy import sparse

from qubo_solvers import schedules
from qubo_solvers.interface import ising_to_qubo, normal_form, qubo_energy, qubo_to_ising, scored, spins_to_bits


def instance(n=6, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, n)), rng.normal(size=n), np.array(list(itertools.product([0, 1], repeat=n)))


class InterfaceTests(unittest.TestCase):
    def test_energy_and_conversions(self):
        Q, h, X = instance()
        E = np.array([x @ Q @ x + h @ x for x in X])
        S = 2 * X - 1
        for q in (Q, sparse.csr_array(Q)):
            np.testing.assert_allclose(qubo_energy(q, h, X), E)
            N, b = normal_form(q, h)
            self.assertEqual(sparse.issparse(N), sparse.issparse(q))
            self.assertEqual(abs(N - N.T).max(), 0)
            self.assertTrue(np.all(N.diagonal() == 0))
            np.testing.assert_allclose(qubo_energy(N, b, X), E)
            J, f, const = qubo_to_ising(q, h)
            np.testing.assert_allclose(np.einsum('ri,ri->r', S, (J @ S.T).T) + S @ f + const, E, atol=1e-12)
            # the same (Q, h) read as an Ising problem with a diagonal
            Q2, h2, const2 = ising_to_qubo(q, h)
            np.testing.assert_allclose(qubo_energy(Q2, h2, X) + const2, np.einsum('ri,ri->r', S, (q @ S.T).T) + S @ h, atol=1e-12)
        np.testing.assert_allclose(qubo_energy(Q, None, X), E - X @ h)
        np.testing.assert_allclose(qubo_energy(Q, h, X[5]), E[5:6])

    def test_solution(self):
        Q, h, X = instance()
        solution = scored(Q, h, X[[3, 9, 60]].astype(float))
        self.assertEqual(solution.states.dtype, np.uint8)
        energy, state = solution.best()
        self.assertEqual(energy, solution.energies.min())
        self.assertAlmostEqual(energy, float(state @ Q @ state + h @ state))
        np.testing.assert_array_equal(spins_to_bits([-1, 0, 1]), [0, 1, 1])
        with self.assertRaises(ValueError):
            qubo_energy(Q, h[:-1], X)

    def test_schedules(self):
        Q, h, X = instance()
        E = qubo_energy(Q, h, X)
        flips = [abs(E[i] - E[i ^ (1 << k)]) for i in range(len(X)) for k in range(Q.shape[0])]
        for q in (Q, sparse.csr_array(Q)):
            scales = schedules.energy_scales(q, h)
            self.assertGreaterEqual(scales['max_flip'] * (1 + 1e-12), max(flips))
            self.assertFalse(scales['energy_step_exact'])
            self.assertGreater(schedules.initial_temperature(q, h), 0)
        integer = np.array([[2, 4], [0, -6]])
        scales = schedules.energy_scales(integer, [8, 0])
        self.assertEqual((scales['energy_step'], scales['energy_step_exact'], scales['min_coefficient']), (2.0, True, 4.0))
        hot, cold = schedules.beta_range(integer, [8, 0], cold='gap', eps=1e-3)
        self.assertAlmostEqual(cold, np.log(1e3) / 2)
        self.assertAlmostEqual(hot, np.log(2) / 14)   # |2 + 8| + |4| for variable 0
        np.testing.assert_allclose(schedules.shaped(1, 100, 3), [1, 10, 100])


if __name__ == '__main__':
    unittest.main()
