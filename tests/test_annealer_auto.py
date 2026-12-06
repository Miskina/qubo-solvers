import unittest

import numpy as np
from scipy.sparse import csr_matrix

from qubo_solvers.annealer import (
    DENSE_MIN_DENSITY,
    DENSE_MIN_N,
    anneal,
    anneal_auto,
    select_matrix_storage,
)


def symmetric(n, density, seed=0):
    rng = np.random.default_rng(seed)
    upper = np.triu(rng.choice([-1.0, 1.0], size=(n, n)) * (rng.random((n, n)) < density), 1)
    return upper + upper.T, rng.integers(-2, 3, n).astype(np.float64)


class AutoLayoutTest(unittest.TestCase):
    def test_selection_boundaries(self):
        self.assertEqual(select_matrix_storage(DENSE_MIN_N, DENSE_MIN_DENSITY), "full")
        self.assertEqual(select_matrix_storage(DENSE_MIN_N - 1, 1.0), "csr")
        self.assertEqual(select_matrix_storage(DENSE_MIN_N, np.nextafter(DENSE_MIN_DENSITY, 0)), "csr")

    def test_matches_selected_layout(self):
        options = dict(num_runs=4, num_sweeps=3, master_seed=5, threads=2)
        for n, density, storage in ((64, 1.0, "csr"), (DENSE_MIN_N, 1.0, "full"), (DENSE_MIN_N, 0.5, "csr")):
            Q, h = symmetric(n, density)
            np.fill_diagonal(Q, 1.0)  # diagonal entries must not count towards density
            for given in (Q, csr_matrix(Q)):
                result = anneal_auto(given, h, **options)
                self.assertEqual(result.stats["matrix_storage"], storage)
                if storage == "full":
                    expected = anneal(Q, h, matrix_storage="full", state_storage="byte", **options)
                else:
                    expected = anneal(csr_matrix(Q), h, state_storage="byte", **options)
                np.testing.assert_array_equal(result.states, expected.states)
                np.testing.assert_array_equal(result.final_energies, expected.final_energies)

    def test_rejects_layout_overrides(self):
        Q, h = symmetric(8, 1.0)
        with self.assertRaises(AssertionError):
            anneal_auto(Q, h, state_storage="packed")


if __name__ == "__main__":
    unittest.main()
