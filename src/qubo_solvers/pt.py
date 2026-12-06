"""Parallel tempering (replica exchange Metropolis) for QUBO in PyTorch, dense or sparse.

Convention of the functions: x in {0, 1}^n, E(x) = x.Q.x + h.x with Q **symmetric with zero
diagonal** (the flip cost used is (1 - 2 x_i) (2 (Q x)_i + h_i); fold a diagonal into h, as
interface.normal_form does). Q and h are torch tensors on one device, Q dense or sparse CSR.

`num_samples` independent ladders of `num_replicas` replicas run at once as the
num_replicas * num_samples columns of an (n, chains) matrix, grouped by temperature (replica r
is the columns r * num_samples .. (r + 1) * num_samples - 1). The temperatures are geometric from
T_max (replica 0, hottest) to T_min (last replica, coldest). A sweep visits the variables in the
order 0..n-1 with Metropolis acceptance at the chain's temperature, every chain drawing its own
random number. After every `swap_interval` sweeps the neighbouring replicas of each ladder attempt
an exchange of their states, first the pairs (0, 1), (2, 3), ..., then (1, 2), (3, 4), ...; the
pair (r, r + 1) exchanges when log u < (E_{r+1} - E_r) (1 / T_{r+1} - 1 / T_r), u uniform on
[0, 1): always when the colder replica has the higher energy (the Metropolis rule for the product
of the replicas' Boltzmann laws). The implementation this was ported from
(tripartite_matching parallel_tempering_torch.py) had the energy difference with the opposite
sign, which moves the worse state to the colder replica; that is corrected here.

The readout is the final state of the coldest replica of each ladder, an (n, num_samples) tensor
(no best-so-far state is kept). `log_energy(x, Q, h)` is called with those states before the first
sweep and after every sweep.

`PT` wraps pt_qubo_sweep behind the common interface (interface.Solver) for any QUBO.
"""
import math

import numpy as np
import torch
from scipy import sparse as sp

from qubo_solvers.interface import normal_form, scored
from qubo_solvers.schedules import initial_temperature


def DO_NOTHING(*args, **kwargs):
    pass


def compute_energy_qubo(x, Q, h):
    return torch.sum(x * (Q @ x), dim=0) + torch.sum(h * x, dim=0)


def pt_qubo_sweep(
    Q,
    h,
    num_samples=32,
    T_min=0.01,
    T_max=10.0,
    num_replicas=8,
    num_sweeps=100000,
    swap_interval=100,
    sparse=False,
    log_energy=DO_NOTHING,
    generator=None,
):
    """generator: a torch.Generator on Q's device for the initial states and every acceptance
    draw (None: torch's global generator)."""
    if sparse:
        return _pt_qubo_sweep_sparse(
            Q.to_sparse_csr(), h, num_samples, T_min, T_max,
            num_replicas, num_sweeps, swap_interval, log_energy, generator,
        )
    return _pt_qubo_sweep_dense(
        Q, h, num_samples, T_min, T_max,
        num_replicas, num_sweeps, swap_interval, log_energy, generator,
    )


def _initial_states(n, total_chains, Q, generator):
    """Uniform on {0, 1}, one column per chain."""
    return torch.randint(
        0, 2, (n, total_chains), generator=generator, device=Q.device,
    ).to(Q.dtype)


def _build_swap_schedule(temps, num_replicas, num_samples, device):
    """Precompute column index tensors and inv-T-diff for the two parity passes."""
    base = torch.arange(num_samples, device=device)
    schedule = []
    for parity in (0, 1):
        r_vals = torch.arange(parity, num_replicas - 1, 2, device=device)
        hot_cols  = (r_vals[:, None] * num_samples + base[None, :]).flatten()
        cold_cols = ((r_vals[:, None] + 1) * num_samples + base[None, :]).flatten()
        inv_T_diff = (1.0 / temps[r_vals + 1] - 1.0 / temps[r_vals]).repeat_interleave(num_samples)
        schedule.append((hot_cols, cold_cols, inv_T_diff))
    return schedule


def _swap_replicas(x, delta_e, E, swap_schedule, generator=None):
    """Apply one round of even-odd replica exchanges in place."""
    for hot_cols, cold_cols, inv_T_diff in swap_schedule:
        log_accept = (E[cold_cols] - E[hot_cols]) * inv_T_diff
        rand = torch.rand(
            log_accept.shape, generator=generator, dtype=log_accept.dtype, device=log_accept.device
        )
        swap_mask = (log_accept >= 0) | (torch.log(rand) < log_accept)

        for tensor in (x, delta_e):
            col_hot = tensor[:, hot_cols].clone()
            tensor[:, hot_cols]  = torch.where(swap_mask.unsqueeze(0), tensor[:, cold_cols], col_hot)
            tensor[:, cold_cols] = torch.where(swap_mask.unsqueeze(0), col_hot, tensor[:, cold_cols])

        E_hot = E[hot_cols].clone()
        E[hot_cols]  = torch.where(swap_mask, E[cold_cols], E_hot)
        E[cold_cols] = torch.where(swap_mask, E_hot, E[cold_cols])


def _pt_qubo_sweep_dense(
    Q, h, num_samples, T_min, T_max, num_replicas, num_sweeps, swap_interval, log_energy,
    generator=None,
):
    n = Q.shape[0]
    h = h.reshape(n, 1)
    total_chains = num_replicas * num_samples

    x = _initial_states(n, total_chains, Q, generator)

    log_temps = torch.linspace(math.log(T_max), math.log(T_min), num_replicas,
                               device=Q.device, dtype=Q.dtype)
    temps = torch.exp(log_temps)
    T_vec = temps.repeat_interleave(num_samples)

    swap_schedule = _build_swap_schedule(temps, num_replicas, num_samples, Q.device)

    delta_e = (1 - 2 * x) * (2 * Q @ x + h)
    E = compute_energy_qubo(x, Q, h)

    log_energy(x[:, -num_samples:], Q, h)

    for sweep in range(num_sweeps):
        for i in range(n):
            s = 1 - 2 * x
            log_rand = torch.log(
                torch.rand(total_chains, generator=generator, dtype=delta_e.dtype, device=delta_e.device)
            )
            mask = (delta_e[i] <= 0) | (log_rand < -delta_e[i] / T_vec)
            E[mask] += delta_e[i, mask]
            delta_e[:, mask] += 2 * Q[i, :][:, None] * s[:, mask] * s[i, mask][None, :]
            delta_e[i, mask] *= -1
            x[i, mask] = 1 - x[i, mask]

        if (sweep + 1) % swap_interval == 0:
            _swap_replicas(x, delta_e, E, swap_schedule, generator)

        log_energy(x[:, -num_samples:], Q, h)

    return x[:, -num_samples:]


def _pt_qubo_sweep_sparse(
    Q, h, num_samples, T_min, T_max, num_replicas, num_sweeps, swap_interval, log_energy,
    generator=None,
):
    """Q must be a sparse CSR tensor.

    Uses the CSR structure directly so the delta_e update only touches
    the O(degree(i)) non-zero neighbours of the flipped variable instead
    of all n rows.
    """
    n = Q.shape[0]
    h = h.reshape(n, 1)
    total_chains = num_replicas * num_samples

    x = _initial_states(n, total_chains, Q, generator)

    log_temps = torch.linspace(math.log(T_max), math.log(T_min), num_replicas,
                               device=Q.device, dtype=Q.dtype)
    temps = torch.exp(log_temps)
    T_vec = temps.repeat_interleave(num_samples)

    swap_schedule = _build_swap_schedule(temps, num_replicas, num_samples, Q.device)

    delta_e = (1 - 2 * x) * (2 * Q @ x + h)
    E = compute_energy_qubo(x, Q, h)

    # Precompute row offsets as Python ints to avoid repeated GPU→CPU sync in the loop
    crow = Q.crow_indices().tolist()

    log_energy(x[:, -num_samples:], Q, h)

    for sweep in range(num_sweeps):
        for i in range(n):
            s = 1 - 2 * x
            log_rand = torch.log(
                torch.rand(total_chains, generator=generator, dtype=delta_e.dtype, device=delta_e.device)
            )
            mask = (delta_e[i] <= 0) | (log_rand < -delta_e[i] / T_vec)
            E[mask] += delta_e[i, mask]

            # Only update delta_e for the non-zero neighbours of variable i
            nz_j = Q.col_indices()[crow[i]:crow[i + 1]]   # (degree,)
            nz_v = Q.values()[crow[i]:crow[i + 1]]        # (degree,)
            row_update = 2 * nz_v[:, None] * s[nz_j, :] * s[i, :][None, :]  # (degree, total_chains)
            row_update.masked_fill_(~mask, 0.0)
            delta_e.scatter_add_(0, nz_j[:, None].expand_as(row_update), row_update)

            delta_e[i, mask] *= -1
            x[i, mask] = 1 - x[i, mask]

        if (sweep + 1) % swap_interval == 0:
            _swap_replicas(x, delta_e, E, swap_schedule, generator)

        log_energy(x[:, -num_samples:], Q, h)

    return x[:, -num_samples:]


class PT:
    """Parallel tempering: `num_runs` independent ladders of `num_replicas` replicas between T_min
    and T_max, `num_sweeps` sweeps with an exchange round every `swap_interval` sweeps; the states
    are the coldest replicas at the end. T_max=None: initial_temperature of the instance (at least
    T_min). T_min is an absolute temperature, so it has to suit the instance's coefficients. A
    scipy.sparse Q runs the sparse path, any other Q the dense one."""
    name = 'pt'

    def __init__(self, num_runs=32, num_replicas=8, num_sweeps=1000, swap_interval=10,
                 T_min=0.01, T_max=None, device='cpu', dtype=torch.float32):
        if min(num_runs, num_replicas, num_sweeps, swap_interval) <= 0:
            raise ValueError('num_runs, num_replicas, num_sweeps and swap_interval must be positive')
        if not T_min > 0 or (T_max is not None and T_max < T_min):
            raise ValueError('require 0 < T_min <= T_max')
        self.num_runs, self.num_replicas = num_runs, num_replicas
        self.num_sweeps, self.swap_interval = num_sweeps, swap_interval
        self.T_min, self.T_max = T_min, T_max
        self.device, self.dtype = device, dtype

    def solve(self, Q, h=None, *, seed=0):
        S, b = normal_form(Q, h)
        n = S.shape[0]
        T_max = max(initial_temperature(S, b), self.T_min) if self.T_max is None else self.T_max
        device = torch.device(self.device)
        sparse = sp.issparse(S)
        if sparse:
            Qt = torch.sparse_csr_tensor(
                torch.as_tensor(S.indptr, dtype=torch.int64), torch.as_tensor(S.indices, dtype=torch.int64),
                torch.as_tensor(S.data, dtype=self.dtype), size=S.shape, device=device,
            )
        else:
            Qt = torch.as_tensor(S, dtype=self.dtype, device=device)
        ht = torch.as_tensor(b, dtype=self.dtype, device=device)
        generator = torch.Generator(device=device).manual_seed(seed)
        with torch.no_grad():
            x = pt_qubo_sweep(
                Qt, ht, num_samples=self.num_runs, T_min=self.T_min, T_max=T_max,
                num_replicas=self.num_replicas, num_sweeps=self.num_sweeps,
                swap_interval=self.swap_interval, sparse=sparse, generator=generator,
            )
        temperatures = np.exp(np.linspace(math.log(T_max), math.log(self.T_min), self.num_replicas))
        return scored(Q, h, x.T.cpu().numpy(), {
            'T_min': self.T_min, 'T_max': T_max, 'temperatures': temperatures.tolist(),
            'sweeps': self.num_sweeps, 'swap_rounds': self.num_sweeps // self.swap_interval,
            'work': self.num_runs * self.num_replicas * self.num_sweeps * n,
        })
