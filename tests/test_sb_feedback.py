"""SB with per-spin feedback and swarm coupling (qubo_solvers.sb_feedback): the reduction checks (GbSB at A = 0
against sb.py's bSB, GgSB without swarm against sb.py's dSB, AHC at xi = 0 against the best-so-far control and that
against sb.py's dSB, CAC at rho = 0 with constant xi against AHC), the tracked energies against the readout,
determinism, sparse input, and the Solver classes."""
import itertools
import unittest

import numpy as np
from scipy import sparse

from qubo_solvers.interface import Solver, qubo_energy, qubo_to_ising

try:
    import torch
except ImportError:
    torch = None

N, R, STEPS = 20, 8, 300


def random_problem(n, seed, scale=3):
    """An integer QUBO as Ising tensors (float64): (Q, J, h, const, c0)."""
    from qubo_solvers import sb
    rng = np.random.default_rng(seed)
    Q = np.triu(rng.integers(-scale, scale + 1, (n, n)).astype(float))
    J, h, const = qubo_to_ising(Q)
    J, h = torch.tensor(J), torch.tensor(h)
    return Q, J, h, const, float(sb.calculate_c0(J, h))


def momenta(seed, n=N):
    return torch.rand((n, R), generator=torch.Generator().manual_seed(seed), dtype=torch.float64) * 0.2 - 0.1


def sb_run(J, h, c0, variant, dt, a, p0, steps=STEPS):
    from qubo_solvers import sb
    return sb.run_simulated_bifurcation(J, h, steps, R, a, c0, variant=variant, delta_t=dt, verbose=False, p0=p0)


def generator(seed):
    return torch.Generator().manual_seed(seed)


@unittest.skipIf(torch is None, 'torch not installed (extra "torch")')
class FeedbackTests(unittest.TestCase):
    def setUp(self):
        from qubo_solvers import sb, sb_feedback
        self.sb, self.F = sb, sb_feedback

    def test_gbsb_a0_is_bsb(self):
        """A = 0: P after the update of step m is 1 - (m + 1)/M, i.e. sb.py's bSB with alpha(m) = (m + 1)/M."""
        _, J, h, _, c0 = random_problem(N, 1)
        s, x = sb_run(J, h, c0, 'ballistic', 0.5, self.sb.schedule_from_array(np.arange(1, STEPS + 1) / STEPS), momenta(4))
        run = self.F.run_gbsb(J, h, STEPS, R, c0, 0.5, 0.0, p0=momenta(4))
        torch.testing.assert_close(run.s, x, atol=1e-9, rtol=0)
        self.assertTrue(torch.equal(run.spins, s))
        torch.testing.assert_close(run.info['P'], torch.zeros_like(x), atol=1e-12, rtol=0)   # the A = 0 pump ends at 0

    def test_gbsb_feedback_slows_committed_spins(self):
        """A > 0: the pump of a spin held at a wall stays above the A = 0 pump (and in [0, 1])."""
        _, J, h, _, c0 = random_problem(N, 2)
        P0 = self.F.run_gbsb(J, h, STEPS, R, c0, 0.5, 0.0, p0=momenta(1)).info['P']
        P = self.F.run_gbsb(J, h, STEPS, R, c0, 0.5, 0.3, p0=momenta(1)).info['P']
        self.assertTrue(bool(torch.all(P >= P0 - 1e-12) and torch.all(P <= 1) and torch.all(P >= 0)))
        self.assertGreater(float(P.max()), 1e-3)                            # P(t_M) = A s^2 P(t_{M-1}) > 0

    def test_paper_constants(self):
        """c lambda_max(-K) = 1; a symmetric spectrum gives dt = 1.25."""
        _, J, _, _, _ = random_problem(N, 3)
        c, dt = self.F.paper_constants(J)
        ev = np.linalg.eigvalsh(-self.sb.symmetric_coupling(J).numpy())
        self.assertAlmostEqual(c * ev[-1], 1.0)
        self.assertAlmostEqual(dt, 1.25 * np.sqrt(2 / (1 - ev[0] / ev[-1])))
        pair = torch.tensor([[0.0, 1.0], [0.0, 0.0]], dtype=torch.float64)   # K = [[0, 1], [1, 0]]: eigenvalues -1, 1
        self.assertAlmostEqual(self.F.paper_constants(pair)[1], 1.25)
        self.assertAlmostEqual(self.F.paper_constants(J.to_sparse_csr())[0], c)

    def test_twin_divergence(self):
        """delta(0) = 1e-6 by construction; with no steps it is exactly that; twins are deterministic."""
        _, J, h, _, c0 = random_problem(N, 5)
        d0 = self.F.twin_divergence(J, h, 0, R, c0, 0.5, 0.2, generator=generator(2))
        torch.testing.assert_close(d0, torch.full_like(d0, 1e-6), rtol=1e-9, atol=0)
        d1 = self.F.twin_divergence(J, h, STEPS, R, c0, 0.5, 0.2, generator=generator(2))
        d2 = self.F.twin_divergence(J, h, STEPS, R, c0, 0.5, 0.2, generator=generator(2))
        self.assertTrue(torch.equal(d1, d2))
        self.assertTrue(bool(torch.all((d1 >= 0) & (d1 <= 1.0))))

    def test_no_swarm_is_dsb(self):
        _, J, h, _, c0 = random_problem(N, 6)
        s, x = sb_run(J, h, c0, 'discrete', 0.5, self.sb.schedule_from_array(np.linspace(0, 1, STEPS)), momenta(3))
        for mode in ('intent', 'code'):
            run = self.F.run_dsb(J, h, STEPS, R, c0, 0.5, p0=momenta(3), swarm={'lam': 0.0, 'b': 0.33, 'a': 0.0, 'mode': mode},
                                 generator=generator(0))
            torch.testing.assert_close(run.s, x, atol=1e-9, rtol=0)
            self.assertTrue(torch.equal(run.spins, s))
        with self.assertRaises(ValueError):
            self.F.run_dsb(J, h, 1, R, c0, swarm={'lam': 1.0, 'b': 0.1, 'a': 0.0, 'mode': 'paper'})

    def test_swarm_changes_the_run_and_g_is_best_so_far(self):
        _, J, h, _, c0 = random_problem(N, 7)
        swarm = {'lam': 1.0, 'b': 0.33, 'a': 0.01, 'mode': 'intent'}
        plain = self.F.run_dsb(J, h, STEPS, R, c0, 0.5, p0=momenta(3), best=True)
        guided = self.F.run_dsb(J, h, STEPS, R, c0, 0.5, p0=momenta(3), swarm=swarm, generator=generator(3))
        self.assertFalse(torch.allclose(guided.s, plain.s))
        seen = []
        self.F.run_dsb(J, h, STEPS, R, c0, 0.5, p0=momenta(3), swarm=swarm, generator=generator(3),
                       callback=lambda m, s, sigma, H: seen.append(float(H.min())))
        self.assertAlmostEqual(guided.info['g_energy'], min(seen[:-1]))     # g: best over steps 0..M-1, all trajectories

    def test_ahc_xi0_is_best_control_whose_final_state_is_dsb(self):
        _, J, h, _, c0 = random_problem(N, 8)
        _, x = sb_run(J, h, c0, 'discrete', 0.5, self.sb.schedule_from_array(np.linspace(0, 1, STEPS)), momenta(5))
        ctrl = self.F.run_dsb(J, h, STEPS, R, c0, 0.5, p0=momenta(5), best=True)
        ahc = self.F.run_dsb(J, h, STEPS, R, c0, 0.5, p0=momenta(5), best=True, target=0.7, xi=0.0)
        for field in ('s', 'spins', 'energies'):
            self.assertTrue(torch.equal(getattr(ahc, field), getattr(ctrl, field)), field)
        torch.testing.assert_close(ctrl.s, x, atol=1e-9, rtol=0)
        final = self.F.quadratic_energy(self.F.readout(x), J, h)
        self.assertTrue(bool(torch.all(ctrl.energies <= final + 1e-9)))     # best-so-far includes the final state

    def test_ahc_feedback_acts_and_stays_clipped(self):
        _, J, h, _, c0 = random_problem(N, 9)
        e = self.F.run_dsb(J, h, STEPS, R, c0, 0.5, p0=momenta(1), best=True, target=0.5, xi=0.5).info['e']
        self.assertTrue(bool(torch.all((e >= self.F.E_MIN) & (e <= self.F.E_MAX))))
        self.assertGreater(float((e - 1).abs().max()), 0.1)

    def test_cac_rho0_constant_xi_is_ahc(self):
        _, J, h, _, c0 = random_problem(N, 10)
        ahc = self.F.run_dsb(J, h, STEPS, R, c0, 0.5, p0=momenta(2), best=True, target=0.7, xi=0.1)
        for sigma_a in (1, -1):
            cac = self.F.run_dsb(J, h, STEPS, R, c0, 0.5, p0=momenta(2), best=True, target=0.7, xi=0.1, rho=0.0,
                                 delta=10.0, sigma_a=sigma_a, gamma=None)
            self.assertTrue(torch.equal(cac.s, ahc.s) and torch.equal(cac.energies, ahc.energies))

    def test_cac_signs_differ_and_ramp_resets(self):
        _, J, h, _, c0 = random_problem(N, 11)
        runs = [self.F.run_dsb(J, h, STEPS, R, c0, 0.5, p0=momenta(4), best=True, target=0.7, rho=0.3, delta=10.0,
                               sigma_a=sign, gamma=2 * 0.5 / (20 * 0.5), tau=20) for sign in (1, -1)]
        self.assertFalse(torch.equal(runs[0].s, runs[1].s))
        self.assertGreater(runs[0].info['resets'], 0)

    def test_tracked_energies_are_readout_energies(self):
        Q, J, h, const, c0 = random_problem(N, 12)
        steps = []

        def callback(m, s, sigma, H):
            self.assertTrue(torch.equal(sigma, self.F.readout(s)))
            torch.testing.assert_close(H, self.F.quadratic_energy(sigma, J, h), atol=1e-9, rtol=0)
            steps.append(m)

        for options in ({}, {'target': 0.7, 'xi': 0.1}, {'swarm': {'lam': 1.0, 'b': 0.05, 'a': 0.01, 'mode': 'code'}}):
            steps.clear()
            run = self.F.run_dsb(J, h, STEPS, R, c0, 0.5, p0=momenta(1), best=True, callback=callback,
                                 generator=generator(1), **options)
            self.assertEqual(steps, list(range(STEPS + 1)))                 # steps 0..M-1 and the final state
            np.testing.assert_allclose(run.energies.numpy() + const, qubo_energy(Q, None, ((1 + run.spins) / 2).T.numpy()),
                                       atol=1e-9)

    def test_sparse_input_gives_the_same_run(self):
        _, J, h, _, c0 = random_problem(N, 13)
        sparse_J = J.to_sparse_csr()
        for run in (lambda M: self.F.run_gbsb(M, h, STEPS, R, c0, 0.5, 0.3, p0=momenta(1)),
                    lambda M: self.F.run_dsb(M, h, STEPS, R, c0, 0.5, p0=momenta(1), best=True, target=0.5, xi=0.1),
                    lambda M: self.F.run_dsb(M, h, STEPS, R, c0, 0.5, p0=momenta(1), generator=generator(2),
                                             swarm={'lam': 1.0, 'b': 0.05, 'a': 0.01})):
            dense, csr = run(J), run(sparse_J)
            torch.testing.assert_close(csr.s, dense.s, atol=1e-9, rtol=0)
            torch.testing.assert_close(csr.energies, dense.energies, atol=1e-9, rtol=0)

    def test_same_generator_same_run(self):
        _, J, h, _, c0 = random_problem(15, 14)
        swarm = {'lam': 1.0, 'b': 0.33, 'a': 0.01}
        # 20 steps: before the trajectories settle at corners, where different seeds can end in the same state
        runs = [self.F.run_dsb(J, h, 20, 4, c0, 0.5, swarm=swarm, generator=generator(seed)).s for seed in (3, 3, 4)]
        self.assertTrue(torch.equal(runs[0], runs[1]))
        self.assertFalse(torch.equal(runs[0], runs[2]))
        before = torch.rand(1, generator=torch.manual_seed(0))
        self.F.run_gbsb(J, h, 5, 4, c0, 0.5, 0.2, generator=generator(1))
        torch.manual_seed(0)
        self.F.run_dsb(J, h, 5, 4, c0, 0.5, swarm=swarm, generator=generator(1))
        self.assertTrue(torch.equal(torch.rand(1), before))                 # the global generator is left alone


@unittest.skipIf(torch is None, 'torch not installed (extra "torch")')
class FeedbackSolverTests(unittest.TestCase):
    def test_solvers(self):
        from qubo_solvers import AHC, CAC, GbSB, GgSB
        rng = np.random.default_rng(3)
        n = 12
        Q, h = rng.normal(size=(n, n)), rng.normal(size=n)
        Q[rng.random((n, n)) < 0.4] = 0
        best = qubo_energy(Q, h, np.array(list(itertools.product([0, 1], repeat=n)))).min()
        devices = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])
        solvers = [(make, device) for device in devices
                   for make in (GbSB, lambda **kw: GbSB(paper=True, **kw), GgSB, lambda **kw: GgSB(mode='code', **kw), AHC, CAC)]
        names = set()
        for make, device in solvers:
            solver = make(num_runs=16, num_steps=300, device=device)
            names.add(solver.name)
            self.assertIsInstance(solver, Solver)
            for q in (Q, sparse.csr_array(Q)):
                solution = solver.solve(q, h, seed=1)
                self.assertEqual((solution.states.shape, solution.states.dtype), ((16, n), np.uint8))
                np.testing.assert_allclose(solution.energies, qubo_energy(Q, h, solution.states))
                self.assertAlmostEqual(solution.best()[0], best, msg=solver.name)
                np.testing.assert_array_equal(solver.solve(q, h, seed=1).states, solution.states)
        self.assertEqual(names, {'gbsb', 'gbsb-paper', 'ggsb', 'ggsb-code', 'ahc', 'cac'})
        self.assertEqual((GbSB().A, GbSB(paper=True).A, GgSB().swarm['lam'], GgSB(mode='code').swarm['lam']), (1.0, 0.8, 1.0, 0.1))
        with self.assertRaises(ValueError):
            GgSB(mode='paper')


if __name__ == '__main__':
    unittest.main()
