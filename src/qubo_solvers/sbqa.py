"""Simulated bifurcation quantum annealing (SBQA; Pawłowski et al., arXiv:2604.01050; literature/2026-sbqa.md).

R replicas of a discrete-SB trajectory coupled along the replica index by the Suzuki-Trotter coupling of simulated
quantum annealing. Written in the conventions of sb.py: E(s) = s.J.s + h.s, coupling K = J + J^T (zero diagonal),
force -c0 (K f(x) + h) (the paper's +c0 (J f(q) + h) with J_paper = -K, h_paper = -h), a0 = 1, pump a(t) = t/T,
wall at |x| >= 1 (x = sign x, p = 0), sign readout of every replica. Per step, for replicas k = 1..R on a ring:

    p_k += dt * ( -(1 - a(t))/R * x_k - c0/R * (K f_t(x_k) + h) + Jperp(t) * (x_{k-1} + x_{k+1}) )
    x_k += dt / R * p_k
    Jperp(t) = -(1 / 2 beta) ln tanh(beta Gamma(t) / R),  Gamma(t) = Gamma0 ((1 - t/T)^alpha + 1e-5)
    f_t(x) = 0 if |x| <= 0.7 t/T else sign(x)          (ternary f of quantized SB)

The paper leaves the time step, the integrator, Gamma0 and the replica boundary unstated; here: symplectic Euler
(momentum first, as sb.py and the companion paper), a ring, Gamma0 an argument, and dt an argument (dt / R is the
step of each replica's SB part, so dt = R * dt_dSB matches sb.py's discrete SB step).

`SBQA` wraps run_sbqa as a qubo_solvers Solver (QUBO in, 0/1 states out).
"""
from __future__ import annotations

import math

import numpy as np
import torch

from qubo_solvers.interface import qubo_to_ising, scored, spins_to_bits
from qubo_solvers.readouts import sign_readout
from qubo_solvers.sb import calculate_c0
from qubo_solvers.torch_util import as_tensor, symmetric_coupling


def jperp(t: float, beta: float, gamma0: float, alpha: float, R: int) -> float:
    gamma = gamma0 * ((1.0 - t) ** alpha + 1e-5)
    return -0.5 / beta * math.log(math.tanh(beta * gamma / R))


def run_sbqa(J, h, num_steps: int, replicas: int, c0: float, beta: float, alpha: float, gamma0: float,
             delta_t: float, generator: torch.Generator | None = None, coupling: str = 'ternary'):
    """One repetition: `replicas` coupled trajectories. Returns spins (n, R) in {-1, 1} and positions.

    coupling='ternary' is the paper's f; coupling='linear' (f(x) = x, a ballistic-SB base) is our extension."""
    K = symmetric_coupling(J)
    n, R = K.shape[1], replicas
    h = h.reshape(n, 1).to(device=K.device, dtype=K.dtype)
    p = torch.rand((n, R), generator=generator, device=K.device, dtype=K.dtype) * 0.2 - 0.1
    x = torch.zeros((n, R), device=K.device, dtype=K.dtype)
    for step in range(num_steps):
        t = step / max(num_steps - 1, 1)
        delta = 0.7 * t
        if coupling == 'linear':
            f = x
        else:
            f = torch.where(torch.abs(x) > delta, torch.sign(x), torch.zeros_like(x))
        neighbours = torch.roll(x, 1, dims=1) + torch.roll(x, -1, dims=1)
        p += delta_t * (-(1 - t) / R * x - c0 / R * torch.addmm(h, K, f)
                        + jperp(t, beta, gamma0, alpha, R) * neighbours)
        x += delta_t / R * p
        mask = torch.abs(x) >= 1
        x = torch.where(mask, torch.sign(x), x)
        p[mask] = 0.0
    return sign_readout(x), x


class SBQA:
    """SBQA as a qubo_solvers Solver: num_runs repetitions of `replicas` coupled trajectories; every replica of
    every repetition is reported (num_runs * replicas states, a replica at x = 0 read as +1). Defaults follow
    formal_models experiments/sb-baselines: gamma0 = 10 * replicas, dt = replicas * 0.5, and beta, alpha left
    None are drawn per repetition from U(0.5, 1.5) and U(0.5, 1.0). Dense only (Q is densified)."""
    name = "sbqa"

    def __init__(self, replicas=16, num_steps=1000, num_runs=1, beta=None, alpha=None, gamma0=None, dt=None,
                 coupling="ternary", device="cpu", dtype=torch.float32):
        self.replicas, self.num_steps, self.num_runs, self.beta, self.alpha = replicas, num_steps, num_runs, beta, alpha
        self.gamma0 = 10.0 * replicas if gamma0 is None else gamma0
        self.dt = 0.5 * replicas if dt is None else dt
        self.coupling, self.device, self.dtype = coupling, device, dtype

    def solve(self, Q, h=None, *, seed=0):
        J, f, _ = qubo_to_ising(Q, h)
        J = as_tensor(J.toarray() if hasattr(J, "toarray") else J, self.device, self.dtype)
        f = as_tensor(f, self.device, self.dtype)
        c0 = float(calculate_c0(J, f))
        states, drawn = [], []
        for run in range(self.num_runs):
            rng = np.random.default_rng([seed, run])
            beta, alpha = rng.uniform(0.5, 1.5), rng.uniform(0.5, 1.0)  # both drawn, so fixing one keeps the other
            beta, alpha = beta if self.beta is None else self.beta, alpha if self.alpha is None else self.alpha
            generator = torch.Generator(device=self.device).manual_seed(int(rng.integers(2**63)))
            s, _ = run_sbqa(J, f, self.num_steps, self.replicas, c0, beta, alpha, self.gamma0, self.dt,
                            generator=generator, coupling=self.coupling)
            states.append(spins_to_bits(s.T.cpu().numpy()))
            drawn.append((float(beta), float(alpha)))
        info = {"steps": self.num_steps, "c0": c0, "dt": self.dt, "gamma0": self.gamma0, "beta_alpha": drawn,
                "work": self.num_runs * self.replicas * self.num_steps * J.shape[0]}
        return scored(Q, h, np.concatenate(states), info)
