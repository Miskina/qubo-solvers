"""Every packaged Solver on small instances: protocol, scoring, optimum, reproducibility."""
import itertools
import time
import unittest

import numpy as np
from scipy import sparse

from qubo_solvers.annealer import SA
from qubo_solvers.interface import Solver, qubo_energy

try:
    import torch
except ImportError:
    torch = None


def instance(n=12, seed=3):
    """A non-symmetric QUBO with a diagonal, 40 % zeros, and its exact minimum."""
    rng = np.random.default_rng(seed)
    Q, h = rng.normal(size=(n, n)), rng.normal(size=n)
    Q[rng.random((n, n)) < 0.4] = 0
    X = np.array(list(itertools.product([0, 1], repeat=n)))
    return Q, h, float(qubo_energy(Q, h, X).min())


class SolverChecks:
    def check(self, solver, rows, optimal=True):
        Q, h, best = instance()
        self.assertIsInstance(solver, Solver)
        for q in (Q, sparse.csr_array(Q)):
            solution = solver.solve(q, h, seed=1)
            self.assertEqual(solution.states.shape, (rows, len(h)))
            self.assertEqual(solution.states.dtype, np.uint8)
            self.assertTrue(np.isin(solution.states, [0, 1]).all())
            np.testing.assert_allclose(solution.energies, qubo_energy(Q, h, solution.states))
            if optimal:
                self.assertAlmostEqual(solution.best()[0], best)
            np.testing.assert_array_equal(solver.solve(q, h, seed=1).states, solution.states)
        return solution


class AnnealerSolverTests(SolverChecks, unittest.TestCase):
    def test_sa(self):
        solution = self.check(SA(num_runs=16, num_sweeps=200), 16)
        self.assertGreater(solution.info['T_start'], 0)
        Q, h, _ = instance()
        other = SA(num_runs=16, num_sweeps=1).solve(Q, h, seed=2)
        self.assertFalse(np.array_equal(other.states, SA(num_runs=16, num_sweeps=1).solve(Q, h, seed=3).states))
        self.assertEqual(SA(T_start=5.0).solve(Q, seed=0).info['T_start'], 5.0)   # h is optional


@unittest.skipIf(torch is None, 'torch not installed (extra "torch")')
class TorchSolverTests(SolverChecks, unittest.TestCase):
    def test_sb(self):
        from qubo_solvers.sb import SB
        for solver in (SB(num_runs=16, num_steps=400), SB('discrete', num_runs=16, num_steps=400),
                       SB(heat=0.5, num_runs=16, num_steps=400)):
            self.check(solver, 16)
        self.assertEqual([SB().name, SB('discrete').name, SB(heat=0.5).name], ['bsb', 'dsb', 'hbsb'])
        with self.assertRaises(ValueError):
            SB('quantum')

    def test_sb_time_limit(self):
        from qubo_solvers.sb import SB
        Q, h, _ = instance()
        start = time.perf_counter()
        solution = SB(num_runs=4, num_steps=10**8, time_limit=0.2).solve(Q, h)
        self.assertLess(time.perf_counter() - start, 5)
        self.assertLess(solution.info['steps'], 10**8)
        self.assertEqual(solution.states.shape, (4, len(h)))

    def test_sb_functions(self):
        """The four run functions agree with each other where they must and never touch the caller's tensors."""
        from qubo_solvers import sb
        rng = np.random.default_rng(0)
        J, f = torch.tensor(rng.normal(size=(9, 9))), torch.tensor(rng.normal(size=9))   # any real J
        pump = sb.schedule_from_array(np.linspace(0, 1, 50))
        c0 = float(sb.calculate_c0(J, f))
        p0 = torch.rand((9, 5), dtype=torch.float64) * 0.2 - 0.1
        for variant in ('ballistic', 'discrete'):
            before = J.clone()
            s_dense, x_dense = sb.run_simulated_bifurcation(J, f, 50, 5, pump, c0, variant=variant, verbose=False, p0=p0)
            s_sparse, x_sparse = sb.run_simulated_bifurcation(J.to_sparse_csr(), f, 50, 5, pump, c0, variant=variant,
                                                              verbose=False, p0=p0)
            torch.testing.assert_close(x_dense, x_sparse)
            self.assertTrue(torch.equal(J, before))
            self.assertTrue(torch.isin(s_dense, torch.tensor([-1.0, 1.0], dtype=s_dense.dtype)).all())
        conditional, _ = sb.run_simulated_bifurcation(J, f, 50, 5, pump, c0, readout=sb.sign_readout, verbose=False, p0=p0)
        from qubo_solvers.readouts import conditional_readout
        rounded, x = sb.run_simulated_bifurcation(J, f, 50, 5, pump, c0, readout=conditional_readout, verbose=False, p0=p0)
        self.assertEqual(rounded.shape, conditional.shape)

    def test_mfa(self):
        from qubo_solvers.mfa import MFA
        solution = self.check(MFA(num_runs=16, num_steps=300), 16)
        self.assertLess(solution.info['beta_start'], solution.info['beta_end'])
        Q, h, _ = instance()
        self.assertEqual(MFA(num_steps=5, beta_start=0.1, beta_end=2.0).solve(Q, h).info['beta_end'], 2.0)

    def test_sbqa(self):
        from qubo_solvers.sbqa import SBQA
        solution = self.check(SBQA(replicas=8, num_steps=300, num_runs=2), 16)
        self.assertEqual(len(solution.info['beta_alpha']), 2)
        Q, h, _ = instance()
        fixed = SBQA(replicas=4, num_steps=20, beta=1.0, alpha=0.75).solve(Q, h).info['beta_alpha']
        self.assertEqual(fixed, [(1.0, 0.75)])

    def test_ising_helper_matches_interface(self):
        from qubo_solvers.interface import qubo_to_ising
        from qubo_solvers.mfa import ising_from_qubo
        Q, h, _ = instance()
        J, f, const = ising_from_qubo(Q + np.diag(h))
        J2, f2, const2 = qubo_to_ising(Q, h)
        np.testing.assert_allclose(J.numpy(), J2)
        np.testing.assert_allclose(f.numpy(), f2)
        self.assertAlmostEqual(const, const2)


@unittest.skipUnless(torch is not None and torch.cuda.is_available(), 'no CUDA device')
class CudaSolverTests(SolverChecks, unittest.TestCase):
    """The torch solvers with device='cuda': same checks as on the CPU."""

    def test_torch_solvers_on_cuda(self):
        from qubo_solvers.mfa import MFA
        from qubo_solvers.pt import PT
        from qubo_solvers.sb import SB
        from qubo_solvers.sbqa import SBQA
        for solver in (SB(num_runs=16, num_steps=400, device='cuda'), SB('discrete', num_runs=16, num_steps=400, device='cuda'),
                       MFA(num_runs=16, num_steps=300, device='cuda'),
                       SBQA(replicas=8, num_steps=300, num_runs=2, device='cuda')):
            self.check(solver, 16)
        # a few sweeps only: PT's per-variable loop is slow on a GPU
        self.check(PT(num_runs=4, num_replicas=4, num_sweeps=5, swap_interval=2, device='cuda'), 4, optimal=False)


if __name__ == '__main__':
    unittest.main()
