"""Simulated bifurcation with per-spin feedback and swarm coupling (PyTorch, dense or sparse, CPU or GPU).

SB as sb.py: minimize E(s) = s.J.s + h.s, K = J + J^T with zero diagonal (sb.symmetric_coupling), momentum p and
position s as the columns of (n, trajectories) matrices, symplectic Euler (momentum, then position) with step dt,
inelastic wall (|s| >= 1 -> s = sign s, p = 0), start s = 0 and p ~ U(-0.1, 0.1), c0 = sb.calculate_c0. The force is

    F = -(1 - alpha(m)) s - c0 (h + K f(s)),   f(s) = s (bSB) or sign(s) (dSB).

Both papers below call their method "GSB"; here GbSB (generalized bSB) and GgSB (globally guided SB), as in
literature/README.md.

- `run_gbsb` (GbSB, Goto-Hidaka-Tatsumura 2026, eq. 7; literature/2025-edge-of-chaos-sb.md): bSB with a per-spin pump
  P (n x R), P = 1 at the start; at step m = 0, ..., M - 1 first P <- P - (1 - A s^2) P / (M - m), then -P s replaces
  -(1 - alpha) s. A = 0 is bSB with alpha(m) = (m + 1) / M. `paper_constants` gives the paper's c = 1/lambda_max(-K)
  and dt (eq. A4), `paper_start` its start. Readout: final sign. `twin_divergence`: delta(t_M) of the paper's Sec. IV.
- `run_dsb` (dSB base) with options:
  * coupling scale e (n x R), e = 1 at the start, on the whole injected term: F = -(1 - alpha) s - c0 e (h + K sign s)
    (AHC, Leleu et al. 2019, literature/2019-amplitude-heterogeneity-correction.md; `target` = a). After the step
    e <- clip(e exp(-xi dt (s^2 - a)), 0.01, 100), with s and a those at the start of the step (the exact step of
    de/dt = -xi e (s^2 - a) at fixed s).
  * CAC (Leleu et al. 2021, literature/2021-chaotic-amplitude-control.md): a(m) = alpha - sigma_a rho tanh(delta dH),
    dH = c0 (H_opt - H(m)) <= 0 per trajectory; xi per trajectory ramped by gamma dt per step and reset to 0 (together
    with the window) after tau steps without an improvement of H_opt; an improvement restarts the window but does not
    reset xi (the paper's rule). gamma=None keeps xi constant.
  * swarm (GgSB, Xiao et al. 2026, from the demo code GSB.py at 5d30bc3; literature/2026-globally-guided-sb.md): per
    step and trajectory, after the energies of sign(s_r) are known, g is updated; u_r = lam (1 - t)/(1 + |g - s_r|)
    (g - s_r) with t = m / M; u_r <- -u_r if cos(u_r, p_r) < -b (cosine with eps 1e-8, so cos = 0 for a zero vector:
    no flip); m_r <- (0.9 - 0.4 t) m_r + (0.1 + 0.4 t) u_r; p += dt (F + m_r); position step; then each coordinate with
    probability 0.1 + 0.45 (1 + cos(pi m / M)) is shifted, before the wall (the code's order).
    mode 'intent': g = the position of the best sign(s_r) found so far over all trajectories, shift +-a (random sign).
    mode 'code': as GSB.py behaves: g is replaced by the position of the current step's best trajectory whenever its
    energy is below the step-0 best (the code never updates its reference), shift -a.
  * best-so-far readout (`best=True`): per trajectory the lowest-energy sign(s) over steps 0..M (the energies of
    steps 0..M-1 reuse K sign(s) of the force; the final state costs one extra product).

Energies are Ising energies H(sigma) = sigma.J.sigma + h.sigma of sigma = sign(s) with sign(0) = +1 (sb.py's force
uses sign(0) = 0, so where s_i = 0 exactly the energy adds K (sigma - sign s)). The run functions return a `Run`.

Randomness comes from `generator` (a torch.Generator on J's device; None: torch's global one): the start momenta
unless p0 is given, then the swarm's perturbations.

`GbSB`, `GgSB`, `AHC` and `CAC` wrap the functions as qubo_solvers Solvers (QUBO in, 0/1 states out). Their default
settings are those chosen by the pilot of formal_models experiments/sb-baselines (revision 3) on its 36 tiny
instances; the papers tune them per instance. With the swarm the trajectories of a run are coupled, so they are not
independent samples.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch

from qubo_solvers.interface import qubo_to_ising, scored, spins_to_bits
from qubo_solvers.readouts import sign_readout as readout
from qubo_solvers.sb import as_tensor, calculate_c0, symmetric_coupling

E_MIN, E_MAX = 0.01, 100.0      # clip of the coupling scale e
TWIN_EPS = 2e-6                  # twin-trajectory offset of the GbSB Sec. IV diagnostic
COS_EPS = 1e-8                   # torch.cosine_similarity's eps


@dataclass
class Run:
    spins: torch.Tensor          # readout (n, R) in {-1, 1}
    energies: torch.Tensor       # Ising energy of each readout column (R,)
    s: torch.Tensor              # final positions (n, R)
    info: dict = field(default_factory=dict)


def ising_energy(J, h, sigma):
    """H = sigma.J.sigma + h.sigma per column (sb.eval_ising_energy for spins)."""
    return torch.sum(sigma * (J @ sigma), dim=0) + torch.sum(h.reshape(-1, 1) * sigma, dim=0)


def linear_pump(steps):
    """alpha(m) = m / (steps - 1), sb.schedule_from_array(np.linspace(0, 1, steps))."""
    a = np.linspace(0, 1, steps)
    return lambda m: float(a[min(m, steps - 1)])


def _trace(J):
    if J.layout == torch.strided:
        return float(torch.trace(J))
    C = J.to_sparse_coo().coalesce()
    i = C.indices()
    return float(C.values()[i[0] == i[1]].sum())


def _prepare(J, h):
    K = symmetric_coupling(J)
    n = K.shape[0]
    return K, h.to(device=K.device, dtype=K.dtype).reshape(n, 1), n


def _start(value, shape, K):
    return torch.as_tensor(value).to(device=K.device, dtype=K.dtype).reshape(shape).clone()


def _momenta(shape, K, generator):
    return torch.rand(shape, generator=generator, device=K.device, dtype=K.dtype) * 0.2 - 0.1


def _energy_from_field(K, hh, trJ, s, sgn, Ksgn):
    """(sigma, H(sigma)) of the readout sigma of s, from K sign(s) already computed."""
    sigma = readout(s)
    d = sigma - sgn
    Ks = Ksgn + K @ d if bool(d.any()) else Ksgn
    return sigma, 0.5 * torch.sum(sigma * Ks, dim=0) + torch.sum(hh * sigma, dim=0) + trJ


def _wall(s, p):
    mask = torch.abs(s) >= 1
    s = torch.where(mask, torch.sign(s), s)
    p[mask] = 0.0
    return s


# ---------------------------------------------------------------------------------------------------------- GbSB

def paper_constants(J):
    """(c, dt) of GbSB's App. A in sb.py's convention (paper J = -K, no field): c = 1/lambda_max(-K),
    dt = 1.25 sqrt(2 / (1 - lambda_min(-K) / lambda_max(-K))) (eq. A4). Dense eigenvalues in float64: O(n^3)."""
    K = symmetric_coupling(J)
    K = K if K.layout == torch.strided else K.to_dense()
    ev = torch.linalg.eigvalsh(-K.double())
    lmin, lmax = float(ev[0]), float(ev[-1])
    return 1.0 / lmax, 1.25 * math.sqrt(2.0 / (1.0 - lmin / lmax))


def paper_start(n, trajectories, generator=None, device="cpu", dtype=torch.float32):
    """GbSB's start (s0, p0): s ~ U(-0.1, 0.1), p = 0."""
    shape = (n, trajectories)
    s0 = torch.rand(shape, generator=generator, device=device, dtype=dtype) * 0.2 - 0.1
    return s0, torch.zeros(shape, device=device, dtype=dtype)


def run_gbsb(J, h, steps, trajectories, c, dt, A, p0=None, s0=None, generator=None):
    """GbSB (module docstring). Start s0 (default 0) and p0 (default U(-0.1, 0.1) from `generator`); the paper's start
    is `paper_start`. Readout: final sign. info['P'] = the final pump."""
    K, hh, n = _prepare(J, h)
    shape = (n, trajectories)
    p = _momenta(shape, K, generator) if p0 is None else _start(p0, shape, K)
    s = torch.zeros(shape, device=K.device, dtype=K.dtype) if s0 is None else _start(s0, shape, K)
    P = torch.ones(shape, device=K.device, dtype=K.dtype)
    c = float(c)
    for m in range(steps):
        P = P - (1 - A * s * s) * P / (steps - m)
        p += dt * (-P * s - c * (hh + K @ s))
        s = s + dt * p
        s = _wall(s, p)
    sigma = readout(s)
    return Run(sigma, ising_energy(J, hh, sigma), s, {"P": P})


def twin_divergence(J, h, steps, trajectories, c, dt, A, p0=None, s0=None, generator=None, base=None):
    """delta(t_M) per trajectory (GbSB Sec. IV): a twin run whose start positions differ by +-2e-6 (independent random
    sign per coordinate), same momenta; delta = sqrt(sum (s1 - s2)^2 / (4 n)). `base` is the unperturbed Run if
    already computed (same start; then pass its p0 and s0). Use float64: the offset is below float32's resolution of
    the positions."""
    K, _, n = _prepare(J, h)
    shape = (n, trajectories)
    p0 = _momenta(shape, K, generator) if p0 is None else _start(p0, shape, K)
    s0 = torch.zeros(shape, device=K.device, dtype=K.dtype) if s0 is None else _start(s0, shape, K)
    if base is None:
        base = run_gbsb(J, h, steps, trajectories, c, dt, A, p0, s0)
    signs = torch.randint(0, 2, shape, generator=generator, device=K.device).to(K.dtype) * 2 - 1
    twin = run_gbsb(J, h, steps, trajectories, c, dt, A, p0, s0 + signs * TWIN_EPS)
    return torch.sqrt(torch.sum((base.s - twin.s) ** 2, dim=0) / (4 * n))


# ----------------------------------------------------------------------------------------------- dSB with options

def run_dsb(J, h, steps, trajectories, c0, dt=0.5, a_schedule=None, p0=None, best=False,
            target=None, xi=0.0, rho=0.0, delta=1.0, sigma_a=1, gamma=None, tau=None,
            swarm=None, callback=None, generator=None):
    """dSB with the options of the module docstring.

    target: AHC/CAC target a (alpha of CAC); None = no coupling scale (plain dSB). xi: the constant rate (gamma None)
    or ignored when gamma is given (CAC ramp, xi starts at 0). rho, delta, sigma_a: CAC's energy-driven target
    (rho = 0: a = target). tau: steps without improvement before xi is reset (CAC). swarm: None or
    dict(lam=, b=, a=, mode='intent' | 'code') (GgSB). best: best-so-far readout. a_schedule: alpha(m), default
    `linear_pump(steps)`. callback(m, s, sigma, H) after the energy of step m is known (H of sigma = readout of the
    positions at the start of step m; m = steps for the final state when energies are tracked)."""
    K, hh, n = _prepare(J, h)
    trJ = _trace(J)
    shape = (n, trajectories)
    device, dtype = K.device, K.dtype
    a_schedule = linear_pump(steps) if a_schedule is None else a_schedule
    p = _momenta(shape, K, generator) if p0 is None else _start(p0, shape, K)
    s = torch.zeros(shape, device=device, dtype=dtype)
    c0 = float(c0)
    feedback = target is not None
    cac = feedback and (rho != 0 or gamma is not None)
    track = best or cac or swarm is not None or callback is not None
    if feedback:
        e = torch.ones(shape, device=device, dtype=dtype)
        rate = (torch.zeros(trajectories, device=device, dtype=dtype) if gamma is not None
                else torch.full((trajectories,), float(xi), device=device, dtype=dtype))
        since = torch.zeros(trajectories, dtype=torch.int64, device=device)   # step of the last improvement or reset
    if track:
        H_opt = torch.full((trajectories,), math.inf, device=device, dtype=dtype)
        best_sigma = torch.ones(shape, device=device, dtype=dtype)
        improvements = 0
    if swarm is not None:
        lam, b, shift, mode = float(swarm["lam"]), float(swarm["b"]), float(swarm["a"]), swarm.get("mode", "intent")
        if mode not in ("intent", "code"):
            raise ValueError(f"unknown swarm mode {mode!r}")
        mem = torch.zeros(shape, device=device, dtype=dtype)
        g, g_ref = None, math.inf
    resets = 0
    for m in range(steps):
        alpha = a_schedule(m)
        sgn = torch.sign(s)
        Ksgn = K @ sgn
        if track:
            sigma, H = _energy_from_field(K, hh, trJ, s, sgn, Ksgn)
            better = H < H_opt
            if bool(better.any()):
                H_opt = torch.where(better, H, H_opt)
                best_sigma[:, better] = sigma[:, better]
                improvements += int(better.sum())
            if callback is not None:
                callback(m, s, sigma, H)
        if feedback:
            a = target
            if cac:
                a = target - sigma_a * rho * torch.tanh(delta * c0 * (H_opt - H))
                if gamma is not None:
                    since = torch.where(better, m, since)
                    stale = (m - since) >= tau
                    if bool(stale.any()):
                        rate = torch.where(stale, 0.0, rate)
                        since = torch.where(stale, m, since)
                        resets += int(stale.sum())
            F = -(1 - alpha) * s - c0 * e * (hh + Ksgn)
        else:
            F = -(1 - alpha) * s - c0 * (hh + Ksgn)
        if swarm is not None:
            t = m / steps
            r = int(torch.argmin(H))
            if mode == "intent":
                if g is None or float(H[r]) < g_ref:
                    g, g_ref = s[:, r:r + 1].clone(), float(H[r])
            else:
                if g is None:
                    g, g_ref = s[:, r:r + 1].clone(), float(H[r])   # GSB.py's initialize(): never updated afterwards
                elif float(H[r]) < g_ref:
                    g = s[:, r:r + 1].clone()
            diff = g - s
            u = lam * (1 - t) / (1 + torch.linalg.norm(diff, dim=0)) * diff
            cos = torch.sum(u * p, dim=0) / (torch.clamp(torch.linalg.norm(u, dim=0), min=COS_EPS)
                                             * torch.clamp(torch.linalg.norm(p, dim=0), min=COS_EPS))
            u = torch.where(cos < -b, -u, u)
            am = 0.9 - 0.4 * t
            mem = am * mem + (1 - am) * u
            p += dt * (F + mem)
        else:
            p += dt * F
        s_old = s
        s = s + dt * p
        if swarm is not None:
            hit = torch.rand(shape, generator=generator, device=device, dtype=dtype) \
                < 0.1 + 0.45 * (1 + math.cos(math.pi * m / steps))
            if mode == "intent":
                sign = torch.randint(0, 2, shape, generator=generator, device=device).to(dtype) * 2 - 1
                s = torch.where(hit, s + sign * shift, s)
            else:
                s = torch.where(hit, s - shift, s)
        s = _wall(s, p)
        if feedback:
            e = torch.clip(e * torch.exp(-rate * dt * (s_old * s_old - a)), E_MIN, E_MAX)
            if gamma is not None:
                rate = rate + gamma * dt
    info = {}
    if track:
        sgn = torch.sign(s)
        sigma, H = _energy_from_field(K, hh, trJ, s, sgn, K @ sgn)   # the final state: one extra product
        better = H < H_opt
        H_opt = torch.where(better, H, H_opt)
        best_sigma[:, better] = sigma[:, better]
        if callback is not None:
            callback(steps, s, sigma, H)
        info.update(best_energy=H_opt.clone(), final_energy=H.clone(), improvements=improvements)
    if feedback:
        info.update(e=e, resets=resets)
    if swarm is not None:
        info.update(g_energy=float(g_ref))
    if best:
        return Run(best_sigma, H_opt, s, info)
    sigma = readout(s)
    return Run(sigma, ising_energy(J, hh, sigma), s, info)


# ------------------------------------------------------------------------------------------------------- solvers

class _FeedbackSolver:
    """Common part of the Solvers: settings, the Ising problem as tensors, the seeded generator, the result."""

    def __init__(self, num_runs, num_steps, dt, device, dtype):
        self.num_runs, self.num_steps, self.dt, self.device, self.dtype = num_runs, num_steps, dt, device, dtype

    def _problem(self, Q, h, seed):
        J, f, _ = qubo_to_ising(Q, h)
        J, f = as_tensor(J, self.device, self.dtype), as_tensor(f, self.device, self.dtype)
        return J, f, torch.Generator(device=self.device).manual_seed(seed)

    def _solution(self, Q, h, run, passes, **info):
        info.update(steps=self.num_steps, work=self.num_runs * passes * Q.shape[0])
        return scored(Q, h, spins_to_bits(run.spins.T.cpu().numpy()), info)


class GbSB(_FeedbackSolver):
    """Generalized bSB (per-spin pumps with feedback A in [0, 1]) as a qubo_solvers Solver. paper=False: sb.py's
    conventions (c0 = calculate_c0, dt, start s = 0 with random momenta); paper=True: the paper's (c = 1/lambda_max,
    dt from eq. A4, start at random positions with zero momenta; needs the eigenvalues of the dense coupling matrix).
    A None is the pilot's choice, 1.0 and 0.8; the paper's own optima on its instances are around 0.2."""

    def __init__(self, A=None, num_runs=32, num_steps=1000, dt=0.5, paper=False, device="cpu", dtype=torch.float32):
        super().__init__(num_runs, num_steps, dt, device, dtype)
        self.A, self.paper = (0.8 if paper else 1.0) if A is None else A, paper
        self.name = "gbsb-paper" if paper else "gbsb"

    def solve(self, Q, h=None, *, seed=0):
        J, f, generator = self._problem(Q, h, seed)
        if self.paper:
            c, dt = paper_constants(J)
            s0, p0 = paper_start(J.shape[0], self.num_runs, generator, self.device, self.dtype)
        else:
            c, dt, s0, p0 = float(calculate_c0(J, f)), self.dt, None, None
        run = run_gbsb(J, f, self.num_steps, self.num_runs, c, dt, self.A, p0=p0, s0=s0, generator=generator)
        return self._solution(Q, h, run, self.num_steps, c=c, dt=dt, A=self.A)


class GgSB(_FeedbackSolver):
    """Globally guided SB on the dSB base as a qubo_solvers Solver: the num_runs trajectories are one swarm, pulled
    towards a shared best point (strength lam, flip threshold b) and perturbed by shifts of size a. mode 'intent': the
    stated method; 'code': as the authors' demo code behaves (module docstring). lam None is the pilot's choice, 1.0
    and 0.1."""

    def __init__(self, lam=None, b=0.05, a=0.01, mode="intent", num_runs=32, num_steps=1000, dt=0.5, device="cpu",
                 dtype=torch.float32):
        if mode not in ("intent", "code"):
            raise ValueError(f"unknown swarm mode {mode!r}")
        super().__init__(num_runs, num_steps, dt, device, dtype)
        self.swarm = {"lam": (1.0 if mode == "intent" else 0.1) if lam is None else lam, "b": b, "a": a, "mode": mode}
        self.name = "ggsb" if mode == "intent" else "ggsb-code"

    def solve(self, Q, h=None, *, seed=0):
        J, f, generator = self._problem(Q, h, seed)
        c0 = float(calculate_c0(J, f))
        run = run_dsb(J, f, self.num_steps, self.num_runs, c0, self.dt, swarm=self.swarm, generator=generator)
        return self._solution(Q, h, run, self.num_steps + 2, c0=c0, dt=self.dt, g_energy=run.info["g_energy"],
                              **self.swarm)


class AHC(_FeedbackSolver):
    """dSB with amplitude heterogeneity correction as a qubo_solvers Solver: a coupling scale per spin, driven
    towards s^2 = target at rate xi; best-so-far readout of every trajectory."""
    name = "ahc"

    def __init__(self, target=0.5, xi=0.1, num_runs=32, num_steps=1000, dt=0.5, device="cpu", dtype=torch.float32):
        super().__init__(num_runs, num_steps, dt, device, dtype)
        self.target, self.xi = target, xi

    def solve(self, Q, h=None, *, seed=0):
        J, f, generator = self._problem(Q, h, seed)
        c0 = float(calculate_c0(J, f))
        run = run_dsb(J, f, self.num_steps, self.num_runs, c0, self.dt, best=True, target=self.target, xi=self.xi,
                      generator=generator)
        return self._solution(Q, h, run, self.num_steps + 2, c0=c0, dt=self.dt, target=self.target, xi=self.xi)


class CAC(_FeedbackSolver):
    """dSB with chaotic amplitude control as a qubo_solvers Solver: AHC with the energy-driven target
    a = target - sigma_a rho tanh(delta dH) and a rate ramped at gamma = 2 xi / (tau dt), reset after tau steps
    without an improvement; best-so-far readout of every trajectory."""
    name = "cac"

    def __init__(self, target=0.5, xi=0.1, sigma_a=1, rho=0.1, delta=1.0, tau=200, num_runs=32, num_steps=1000,
                 dt=0.5, device="cpu", dtype=torch.float32):
        super().__init__(num_runs, num_steps, dt, device, dtype)
        self.target, self.xi, self.sigma_a, self.rho, self.delta, self.tau = target, xi, sigma_a, rho, delta, tau

    def solve(self, Q, h=None, *, seed=0):
        J, f, generator = self._problem(Q, h, seed)
        c0 = float(calculate_c0(J, f))
        gamma = 2 * self.xi / (self.tau * self.dt)
        run = run_dsb(J, f, self.num_steps, self.num_runs, c0, self.dt, best=True, target=self.target, rho=self.rho,
                      delta=self.delta, sigma_a=self.sigma_a, gamma=gamma, tau=self.tau, generator=generator)
        return self._solution(Q, h, run, self.num_steps + 2, c0=c0, dt=self.dt, target=self.target, gamma=gamma,
                              resets=run.info["resets"])
