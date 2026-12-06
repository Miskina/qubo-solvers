"""Mean-field annealing (MFA) in PyTorch, dense or sparse, many samples at once.

Same Ising convention and calling style as sb.py: minimize
E(s) = sum s * (J @ s) + sum h * s over s in {-1, 1}^n, for any real J (no symmetry assumed),
with num_samples trajectories as the columns of an (n, num_samples) matrix.

Spin means m_i = E[s_i] in [-1, 1] of a product distribution. The mean-field free energy
(def:spin-mean-field-free-energy, up to the constant sum_i J_ii) is
    F(m) = m.K.m / 2 + h.m - T sum_i H_b((1 + m_i) / 2),   K = J + J^T with zero diagonal,
with stationary points m_i = tanh(-beta g_i), g_i = (K m)_i + h_i, beta = 1/T
(thm:mean-field-stationarity in spins). MFA iterates this map while beta grows and reads off
sign(m).

Updates are synchronous (all sites at once, one sparse/dense matmul per iteration), mixed with
the old means by `damping`: m <- (1 - damping) m + damping tanh(-beta g). Unlike the sequential
sweeps of formal_models experiments/shared-benchmark/analysis/mean_field.py they need not decrease F; damping
< 1 suppresses the period-2 oscillation of the undamped map.

`damping` is a number or, like beta_schedule, a function of the step. Near a fixed point the
update multiplies an eigendirection of K with eigenvalue lam by (1 - d) - d beta lam, which
overshoots (|.| > 1) once d (1 + beta lam) > 2. stable_damping returns the step-size schedule
d = min(1, c / (1 + beta lam_max(K))), stable for c < 2 at every beta of the schedule.

`MFA` wraps run_mean_field_annealing as a qubo_solvers Solver (QUBO in, 0/1 states out).
"""

import numpy as np
import torch
import tqdm

from qubo_solvers.interface import qubo_to_ising, scored, spins_to_bits
from qubo_solvers.sb import DO_NOTHING, as_tensor, eval_ising_energy, symmetric_coupling
from qubo_solvers.schedules import beta_range, schedule_from_array


def ising_from_qubo(Q):
    """(J, h, const) with J symmetric and zero on the diagonal such that
    x.Q.x = s.J.s + h.s + const for x = (1 + s) / 2, for any square Q (numpy or torch).
    """
    Q = torch.as_tensor(np.asarray(Q), dtype=torch.float64)
    off = Q - torch.diag(torch.diagonal(Q))
    W = off + off.T  # w_ij: coefficient of x_i x_j, i != j
    J = W / 8
    h = torch.diagonal(Q) / 2 + W.sum(dim=1) / 4
    const = torch.diagonal(Q).sum() / 2 + W.sum() / 8
    return J, h, float(const)


def spin_readout(m):
    """sign(m) with ties at 0 sent to +1, so the result is always in {-1, 1}."""
    return torch.where(m < 0, -1.0, 1.0).to(m.dtype)


def free_energy(m, K, h, beta):
    """F(m) per sample (columns of m), with K from symmetric_coupling."""
    h = h.reshape(-1, 1)
    p = ((1 + m) / 2).clamp(1e-300, 1)
    q = ((1 - m) / 2).clamp(1e-300, 1)
    entropy = -(p * torch.log(p) + q * torch.log(q)).sum(dim=0)
    return 0.5 * (m * (K @ m)).sum(dim=0) + (h * m).sum(dim=0) - entropy / beta


def run_mean_field_annealing(
    J,  # dense, or torch.sparse_coo_tensor / CSR
    h,
    num_steps,
    num_samples,
    beta_schedule,
    damping=0.5,  # a number, or a function of the step (stable_damping)
    iterations=1,  # mean-field updates per temperature
    verbose=True,
    log_energy=None,
    m0=None,
    init_scale=0.1,
    sync=DO_NOTHING,
):
    """MFA with beta = beta_schedule(step) for step < num_steps. Starts from m0, or from means
    drawn uniformly from [-init_scale, init_scale] (at m = 0 every sample would follow the same
    path). Returns the spin readout and the final means."""
    K = symmetric_coupling(J)
    device = K.device
    n_vars = K.size(1)
    sparse = K.layout == torch.sparse_csr
    h = h.to(device=device, dtype=K.dtype).reshape(n_vars, 1)
    shape = (n_vars, num_samples)

    m = (
        (torch.rand(shape, device=device, dtype=K.dtype) * 2 - 1) * init_scale
        if m0 is None
        else torch.as_tensor(m0).to(device=device, dtype=K.dtype).clone()
    )

    log_energy = log_energy or DO_NOTHING
    damping_schedule = damping if callable(damping) else (lambda step: damping)
    step_range = (
        tqdm.trange(num_steps, desc="Mean-Field Annealing")
        if verbose
        else range(num_steps)
    )

    with torch.no_grad():
        log_energy(m, J, h)
        for step in step_range:
            beta, d = beta_schedule(step), damping_schedule(step)
            for _ in range(iterations):
                g = torch.sparse.addmm(h, K, m) if sparse else torch.addmm(h, K, m)
                m = (1 - d) * m + d * torch.tanh(-beta * g)
            log_energy(m, J, h)
            sync(step)

    return spin_readout(m), m


def geometric_betas(beta_init, beta_max, num_steps):
    return schedule_from_array(np.geomspace(beta_init, beta_max, num_steps))


def largest_eigenvalue(K, steps=50):
    """Power-iteration estimate of lam_max(K) for symmetric K (dense or sparse), shifted by the
    Gershgorin bound so that the top of the spectrum dominates. Approaches from below.
    """
    shift = (
        (K.abs() if K.layout == torch.strided else K.to_sparse_coo().abs())
        .sum(dim=1)
        .to_dense()
        .max()
    )
    v = torch.randn(
        K.size(0),
        1,
        dtype=K.dtype,
        device=K.device,
        generator=torch.Generator(device=K.device).manual_seed(0),
    )
    for _ in range(steps):
        v = K @ v + shift * v
        v = v / v.norm()
    return float((v * (K @ v)).sum())


def stable_damping(J, beta_schedule, c=1.0, steps=50):
    """Step-size schedule d(step) = min(1, c / (1 + beta(step) lam_max(K))), K = symmetric_coupling(J):
    no eigendirection overshoots near a fixed point for c < 2 (module docstring)."""
    lam = max(largest_eigenvalue(symmetric_coupling(J), steps), 0.0)
    return lambda step: min(1.0, c / (1 + beta_schedule(step) * lam))


class MFA:
    """Mean-field annealing as a qubo_solvers Solver: num_runs trajectories, beta geometric from beta_start to
    beta_end over num_steps, sign readout. A beta left None comes from schedules.beta_range(Q, h, cold, eps)
    (hot end: worst single-bit move accepted with probability 1/2; cold end by the `cold` rule). damping is a
    number or a function of the step."""
    name = "mfa"

    def __init__(self, num_runs=32, num_steps=1000, damping=0.5, iterations=1, beta_start=None, beta_end=None,
                 cold="gap", eps=1e-6, init_scale=0.1, device="cpu", dtype=torch.float32):
        self.num_runs, self.num_steps, self.damping, self.iterations = num_runs, num_steps, damping, iterations
        self.beta_start, self.beta_end, self.cold, self.eps = beta_start, beta_end, cold, eps
        self.init_scale, self.device, self.dtype = init_scale, device, dtype

    def solve(self, Q, h=None, *, seed=0):
        hot, cold = self.beta_start, self.beta_end
        if hot is None or cold is None:
            auto = beta_range(Q, h, self.cold, self.eps)
            hot, cold = auto[0] if hot is None else hot, auto[1] if cold is None else cold
        J, f, _ = qubo_to_ising(Q, h)
        J, f = as_tensor(J, self.device, self.dtype), as_tensor(f, self.device, self.dtype)
        generator = torch.Generator(device=self.device).manual_seed(seed)
        shape = (J.shape[0], self.num_runs)
        m0 = (torch.rand(shape, generator=generator, device=self.device, dtype=self.dtype) * 2 - 1) * self.init_scale
        s, _ = run_mean_field_annealing(
            J, f, self.num_steps, self.num_runs, geometric_betas(hot, cold, self.num_steps), damping=self.damping,
            iterations=self.iterations, verbose=False, m0=m0,
        )
        info = {"steps": self.num_steps, "beta_start": hot, "beta_end": cold,
                "work": self.num_runs * self.num_steps * self.iterations * J.shape[0]}
        return scored(Q, h, spins_to_bits(s.T.cpu().numpy()), info)


def main():
    N = 50
    NUM_STEPS = 300

    rng = np.random.default_rng(42)
    J = 2 * rng.standard_normal(size=(N, N))
    h = J.diagonal().copy()
    J[np.diag_indices_from(J)] = 0
    J = torch.from_numpy(J).to(torch.float32)
    h = torch.from_numpy(h).to(torch.float32)

    s, m = run_mean_field_annealing(
        J.to_sparse_csr(),
        h,
        NUM_STEPS,
        10,
        geometric_betas(0.01, 5.0, NUM_STEPS),
        iterations=4,
        verbose=True,
    )
    print(",".join(str(e.item()) for e in eval_ising_energy(s, J, h.reshape(-1, 1))))


if __name__ == "__main__":
    main()
