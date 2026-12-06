"""Simulated bifurcation (ballistic and discrete, dense and sparse) in PyTorch.

Minimizes eval_ising_energy, E(s) = s.J.s + h.s, for any real J. The force is
-c0 (K x + h) with K = J + J^T and its diagonal set to 0 (symmetric_coupling), the gradient of E
up to the constant diagonal; calculate_c0 uses the same K. Relative to the bSB/dSB steps of
formal_models prose/algorithms/02-simulated-bifurcation.md (asm:sb-ising-convention: J^SB = -K, h^SB = -h):
a_0 = 1, a(k) = a_schedule(k) instead of the linear schedule, and the wall fires at |x| >= 1
instead of > 1. Each run evolves num_samples trajectories as the columns of an
(n, num_samples) matrix.

heat > 0 gives heated SB (HbSB/HdSB; T. Kanao and H. Goto, Commun. Phys. 5, 153 (2022), Methods eqs. 16-22;
formal_models literature/simulated-bifurcation/2022-heated-sb.md): after the wall, p += delta_t * heat * p_old with p_old the momentum at the start of
the step (anti-damping, so particles stopped at a wall move again). The paper's values are heat = 0.5 (HbSB) and
0.06 (HdSB). heat = 0 (default) is the unchanged plain SB.

deadline (time.perf_counter() seconds; inf: none, the clock is read every step either way): the loop stops before the
first step it reaches past it; GPU steps already queued still complete (the caller syncs). info, if given, then gets
the steps done and the host stop time.

`SB` wraps these functions as a qubo_solvers Solver (QUBO in, 0/1 states out).
"""
import math
import time
import numpy as np
import torch
import tqdm
from math import sqrt

from scipy import sparse

from qubo_solvers.interface import qubo_to_ising, scored, spins_to_bits
from qubo_solvers.readouts import sign_readout
from qubo_solvers.schedules import linear_pump, schedule_from_array, schedule_from_array_bounded  # noqa: F401 (re-exported)


def DO_NOTHING(*args, **kwargs):
    """Default of the callback arguments (log_energy, sync)."""


def _stopped(info, step):
    if info is not None:
        info.update(steps=step, t_stop=time.perf_counter())


def symmetric_coupling(J):
    """K = J + J^T with the diagonal set to 0 (dense, or sparse COO/CSR -> CSR)."""
    if J.is_sparse or J.layout == torch.sparse_csr:
        K = (J.to_sparse_coo() + J.to_sparse_coo().t()).coalesce()
        i = K.indices()
        off = i[0] != i[1]
        return torch.sparse_coo_tensor(i[:, off], K.values()[off], K.shape, is_coalesced=True,
                                       check_invariants=False).to_sparse_csr()
    K = J + J.T
    return K - torch.diag(torch.diagonal(K))


def get_sol_from_x_torch(x):
    return torch.sign(x).cpu().numpy()


def eval_ising_energy(s, J, h):
    s = torch.sign(s)
    return torch.sum(s * (J @ s), axis=0) + torch.sum(h * s, axis=0)


def run_ballistic_simulated_bifurcation_sparse(
    J,  # Expecting a torch.sparse_coo_tensor or CSR
    h,
    num_steps,
    num_samples,  # Note: if running parallel samples, x should be a matrix
    a_schedule,
    c0,
    delta_t=0.1,
    heat=0.0,  # heated SB (Kanao-Goto 2022): p += delta_t * heat * p_old after the wall; 0 = plain SB
    verbose=True,
    log_energy=None,
    p0=None,
    sync=DO_NOTHING,  # called as sync(step) after every step, e.g. a periodic torch.cuda.synchronize
    deadline=math.inf,
    info=None,
):
    # Ensure J is on the correct device and in a format optimized for multiplication
    # CSR (Compressed Sparse Row) is generally faster for matrix-vector products (@)
    n_vars = J.size(1)
    K = symmetric_coupling(J)
    if K.layout == torch.strided:
        K = K.to_sparse_csr()
    K.requires_grad_(False)
    device = K.device
    h = h.to(device=device, dtype=K.dtype).reshape(n_vars, 1).requires_grad_(False)
    shape = (n_vars, num_samples)

    p = torch.rand(shape, device=device, requires_grad=False, dtype=K.dtype) * 0.2 - 0.1 if p0 is None else torch.as_tensor(p0).to(device=device, dtype=K.dtype).clone()
    s = torch.zeros(shape, device=device, requires_grad=False, dtype=K.dtype)

    log_energy = log_energy or DO_NOTHING
    step_range = (
        tqdm.trange(num_steps, desc="Sparse Simulated Bifurcation")
        if verbose
        else range(num_steps)
    )

    log_energy(s, J, h)
    for step in step_range:
        if time.perf_counter() >= deadline:
            _stopped(info, step)
            break
        alpha = a_schedule(step)
        p_prev = p.clone() if heat else None

        grad_x = torch.sparse.addmm(h, K, s)
        p += delta_t * (-(1 - alpha) * s - c0 * grad_x)
        s += delta_t * p

        mask = torch.abs(s) >= 1
        s = torch.where(mask, torch.sign(s), s)
        p[mask] = 0.0
        if heat:
            p += delta_t * heat * p_prev
        log_energy(s, J, h)
        sync(step)

    return torch.sign(s), s


def run_discrete_simulated_bifurcation_sparse(
    J,  # Expecting a torch.sparse_coo_tensor or CSR
    h,
    num_steps,
    num_samples,  # Note: if running parallel samples, x should be a matrix
    a_schedule,
    c0,
    delta_t=0.1,
    heat=0.0,  # heated SB (Kanao-Goto 2022): p += delta_t * heat * p_old after the wall; 0 = plain SB
    verbose=True,
    log_energy=None,
    p0=None,
    sync=DO_NOTHING,  # called as sync(step) after every step, e.g. a periodic torch.cuda.synchronize
    deadline=math.inf,
    info=None,
):
    # Ensure J is on the correct device and in a format optimized for multiplication
    # CSR (Compressed Sparse Row) is generally faster for matrix-vector products (@)
    K = symmetric_coupling(J)
    if K.layout == torch.strided:
        K = K.to_sparse_csr()
    K.requires_grad_(False)
    device = K.device
    # p and x initialization (handling potential multi-sample dimensions)
    # Shape: (N,) or (N, num_samples)
    n_vars = K.size(1)
    shape = (n_vars, num_samples)
    h = h.to(device=device, dtype=K.dtype).reshape(n_vars, 1).requires_grad_(False)

    p = torch.rand(shape, device=device, requires_grad=False, dtype=K.dtype) * 0.2 - 0.1 if p0 is None else torch.as_tensor(p0).to(device=device, dtype=K.dtype).clone()
    s = torch.zeros(shape, device=device, requires_grad=False, dtype=K.dtype)

    log_energy = log_energy or DO_NOTHING
    step_range = (
        tqdm.trange(num_steps, desc="Sparse Simulated Bifurcation")
        if verbose
        else range(num_steps)
    )

    log_energy(s, J, h)
    for step in step_range:
        if time.perf_counter() >= deadline:
            _stopped(info, step)
            break
        alpha = a_schedule(step)
        p_prev = p.clone() if heat else None

        grad_x = torch.sparse.addmm(h, K, torch.sign(s))
        p += delta_t * (-(1 - alpha) * s - c0 * grad_x)
        s += delta_t * p

        mask = torch.abs(s) >= 1
        s = torch.where(mask, torch.sign(s), s)
        p[mask] = 0.0
        if heat:
            p += delta_t * heat * p_prev
        log_energy(s, J, h)
        sync(step)

    return torch.sign(s), s


def run_ballistic_simulated_bifurcation(
    J,
    h,
    num_steps,
    num_samples,
    a_schedule,
    c0,
    delta_t=0.1,
    heat=0.0,  # heated SB (Kanao-Goto 2022): p += delta_t * heat * p_old after the wall; 0 = plain SB
    verbose=True,
    log_energy=None,
    p0=None,
    sync=DO_NOTHING,  # called as sync(step) after every step, e.g. a periodic torch.cuda.synchronize
    deadline=math.inf,
    info=None,
):
    K = symmetric_coupling(J).requires_grad_(False)
    device = K.device
    shape = (K.shape[1], num_samples)
    h = h.reshape(K.shape[1], 1).to(device=device, dtype=K.dtype).requires_grad_(False)
    p = torch.rand(shape, device=device, requires_grad=False, dtype=K.dtype) * 0.2 - 0.1 if p0 is None else torch.as_tensor(p0).to(device=device, dtype=K.dtype).clone()
    s = torch.zeros(shape, device=device, requires_grad=False, dtype=K.dtype)

    log_energy = log_energy or DO_NOTHING
    step_range = (
        tqdm.trange(num_steps, desc="Simulated Bifurcation step")
        if verbose
        else range(num_steps)
    )
    log_energy(s, J, h)
    for step in step_range:
        if time.perf_counter() >= deadline:
            _stopped(info, step)
            break
        alpha = a_schedule(step)
        p_prev = p.clone() if heat else None
        edge_grad = torch.addmm(h, K, s)
        p += delta_t * (-(1 - alpha) * s - c0 * edge_grad)
        s += delta_t * p
        mask = torch.abs(s) >= 1
        s = torch.where(mask, torch.sign(s), s)
        p[mask] = 0.0
        if heat:
            p += delta_t * heat * p_prev
        log_energy(s, J, h)
        sync(step)
    return get_sol_from_x_torch(s), s


def run_discrete_simulated_bifurcation(
    J,
    h,
    num_steps,
    num_samples,
    a_schedule,
    c0,
    delta_t=0.1,
    heat=0.0,  # heated SB (Kanao-Goto 2022): p += delta_t * heat * p_old after the wall; 0 = plain SB
    verbose=True,
    log_energy=None,
    p0=None,
    sync=DO_NOTHING,  # called as sync(step) after every step, e.g. a periodic torch.cuda.synchronize
    deadline=math.inf,
    info=None,
):
    K = symmetric_coupling(J).requires_grad_(False)
    device = K.device
    shape = (K.shape[1], num_samples)
    h = h.reshape(K.shape[1], 1).to(device=device, dtype=K.dtype).requires_grad_(False)
    p = torch.rand(shape, device=device, requires_grad=False, dtype=K.dtype) * 0.2 - 0.1 if p0 is None else torch.as_tensor(p0).to(device=device, dtype=K.dtype).clone()
    s = torch.zeros(shape, device=device, requires_grad=False, dtype=K.dtype)

    log_energy = log_energy or DO_NOTHING
    step_range = (
        tqdm.trange(num_steps, desc="Simulated Bifurcation step")
        if verbose
        else range(num_steps)
    )
    log_energy(s, J, h)
    for step in step_range:
        if time.perf_counter() >= deadline:
            _stopped(info, step)
            break
        alpha = a_schedule(step)
        p_prev = p.clone() if heat else None
        edge_grad = torch.addmm(h, K, torch.sign(s))
        p += delta_t * (-(1 - alpha) * s - c0 * edge_grad)
        s += delta_t * p
        mask = torch.abs(s) >= 1
        s = torch.where(mask, torch.sign(s), s)
        p[mask] = 0.0
        if heat:
            p += delta_t * heat * p_prev
        log_energy(s, J, h)
        sync(step)
    return get_sol_from_x_torch(s), s


def run_simulated_bifurcation(J, h, num_steps, num_samples, a_schedule, c0, variant='ballistic',
                              readout=sign_readout, **kwargs):
    """bSB or dSB (variant 'ballistic' or 'discrete'), dense or sparse after the layout of J, with
    `readout(x, J, h)` (readouts.py; the default is the sign readout) applied to the final positions
    of all num_samples runs. Other keyword arguments go to the run function. Returns the spins
    (an (n, num_samples) tensor in {-1, 1}) and the final positions."""
    sparse = J.layout != torch.strided
    run = {('ballistic', False): run_ballistic_simulated_bifurcation,
           ('discrete', False): run_discrete_simulated_bifurcation,
           ('ballistic', True): run_ballistic_simulated_bifurcation_sparse,
           ('discrete', True): run_discrete_simulated_bifurcation_sparse}[variant, sparse]
    _, x = run(J, h, num_steps, num_samples, a_schedule, c0, **kwargs)
    return readout(x, J, h), x


def calculate_c0(J, h=None):
    """0.5 / (<K> sqrt(N)) with <K> the root mean square of the coupling K =
    symmetric_coupling(J) and the field. Known limitation: for N = 1 the normalisation N (N - 1)
    is zero, c0 = 0 and the field exerts no force; SB is not meant for one-variable problems."""
    N = J.shape[0]
    K = symmetric_coupling(J)
    K = K if K.layout == torch.strided else K.values()
    if h is None:
        h_contrib = 0
    else:
        h_contrib = torch.sum(h**2)
    J_brak = torch.sqrt((torch.sum(K**2) + h_contrib) / (N * (N - 1)))
    return 0.5 / (J_brak * sqrt(N))


def as_tensor(A, device="cpu", dtype=torch.float32):
    """numpy array or scipy sparse matrix -> torch tensor (dense, or sparse CSR) on the device."""
    if sparse.issparse(A):
        A = sparse.csr_array(A)
        return torch.sparse_csr_tensor(
            torch.from_numpy(A.indptr.astype(np.int64)),
            torch.from_numpy(A.indices.astype(np.int64)),
            torch.from_numpy(A.data).to(dtype),
            size=A.shape,
            device=device,
        )
    return torch.as_tensor(np.asarray(A)).to(device=device, dtype=dtype)


class SB:
    """bSB or dSB (variant 'ballistic' / 'discrete') as a qubo_solvers Solver: num_runs trajectories, linear pump
    0 -> 1 over num_steps, c0 from calculate_c0, sparse matmuls when Q is scipy-sparse. dt defaults to 0.5
    (ballistic) and 1.25 (discrete), the values of formal_models experiments/instance-baselines; heat > 0 is heated
    SB. time_limit (seconds from the start of solve) stops the run early; info['steps'] counts the steps done."""

    def __init__(self, variant="ballistic", num_runs=32, num_steps=1000, dt=None, heat=0.0, readout=sign_readout,
                 time_limit=math.inf, device="cpu", dtype=torch.float32):
        if variant not in ("ballistic", "discrete"):
            raise ValueError(f"unknown variant {variant!r}")
        self.variant, self.num_runs, self.num_steps, self.heat, self.readout = variant, num_runs, num_steps, heat, readout
        self.dt = dt if dt is not None else {"ballistic": 0.5, "discrete": 1.25}[variant]
        self.time_limit, self.device, self.dtype = time_limit, device, dtype
        self.name = ("h" if heat else "") + {"ballistic": "bsb", "discrete": "dsb"}[variant]

    def solve(self, Q, h=None, *, seed=0):
        deadline = time.perf_counter() + self.time_limit
        J, f, _ = qubo_to_ising(Q, h)
        J, f = as_tensor(J, self.device, self.dtype), as_tensor(f, self.device, self.dtype)
        generator = torch.Generator(device=self.device).manual_seed(seed)
        p0 = torch.rand((J.shape[0], self.num_runs), generator=generator, device=self.device, dtype=self.dtype) * 0.2 - 0.1
        c0 = float(calculate_c0(J, f))
        info = {"steps": self.num_steps, "c0": c0, "dt": self.dt}
        s, _ = run_simulated_bifurcation(
            J, f, self.num_steps, self.num_runs, schedule_from_array(linear_pump(self.num_steps)), c0,
            variant=self.variant, readout=self.readout, delta_t=self.dt, heat=self.heat, verbose=False, p0=p0,
            deadline=deadline, info=info,
        )
        info["work"] = self.num_runs * info["steps"] * J.shape[0]
        return scored(Q, h, spins_to_bits(s.T.cpu().numpy()), info)


def main():
    N = 50
    NUM_STEPS = 1000

    device = torch.device("cpu")
    rng = np.random.default_rng(42)
    J = 2 * rng.standard_normal(size=(N, N), dtype=np.float64)
    h = J.diagonal()
    J[np.diag_indices_from(J)] = 0
    a_schedule = schedule_from_array(np.linspace(1e-12, 1, num=NUM_STEPS))
    c0 = calculate_c0(torch.from_numpy(J), torch.from_numpy(h))
    J = (
        torch.from_numpy(J.copy())
        .to(device=device, dtype=torch.float32)
        .requires_grad_(False)
    )
    h = (
        torch.from_numpy(h.copy())
        .to(device=device, dtype=torch.float32)
        .requires_grad_(False)
    )

    def _log_energy(s, J, h):
        energy_tensor = eval_ising_energy(s, J, h).detach()
        print(",".join(map(lambda t: str(t.item()), energy_tensor)))

    x, x_f = run_ballistic_simulated_bifurcation_sparse(
        J,
        h,
        NUM_STEPS,
        10,
        a_schedule,
        c0,
        delta_t=0.1,
        verbose=True,
        log_energy=_log_energy,
    )


if __name__ == "__main__":
    main()
