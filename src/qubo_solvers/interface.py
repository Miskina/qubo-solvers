"""Common interface of the QUBO solvers.

Convention: minimise E(x) = x.Q.x + h.x over x in {0, 1}^n. Q is any square matrix (numpy or
scipy.sparse; neither symmetry nor a zero diagonal is required) and h a vector (None: zeros).

The algorithms are plain functions in their own modules, each with its native arguments and
convention (annealer.anneal, sb.run_simulated_bifurcation, ...). A `Solver` wraps one of them
with its settings: `solve(Q, h, seed=...)` is one complete call and returns a `Solution`, whose
energies are always recomputed here (qubo_energy, float64) so every solver is scored the same way.

Helpers for the wrappers: normal_form (symmetric, zero-diagonal Q with the diagonal folded into
the linear term), qubo_to_ising / ising_to_qubo (x = (1 + s) / 2) and spins_to_bits.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np
from scipy import sparse


@dataclass
class Solution:
    """States a solver reports (rows: 0/1 assignments, uint8) and their energies x.Q.x + h.x.
    `info` holds whatever else the solver reports (settings it derived, work counters, timings)."""
    states: np.ndarray
    energies: np.ndarray
    info: dict = field(default_factory=dict)

    def best(self) -> tuple[float, np.ndarray]:
        i = int(np.argmin(self.energies))
        return float(self.energies[i]), self.states[i]


@runtime_checkable
class Solver(Protocol):
    name: str

    def solve(self, Q, h=None, *, seed: int = 0) -> Solution:
        ...


def _linear(Q, h) -> np.ndarray:
    n = Q.shape[0]
    if Q.ndim != 2 or Q.shape != (n, n):
        raise ValueError(f'Q must be square, got shape {Q.shape}')
    h = np.zeros(n) if h is None else np.asarray(h, dtype=np.float64).ravel()
    if h.shape != (n,):
        raise ValueError(f'h has {h.size} entries for {n} variables')
    return h


def qubo_energy(Q, h, states) -> np.ndarray:
    """x.Q.x + h.x in float64 for every row x of `states` ((runs, n) or one state)."""
    Q = Q if sparse.issparse(Q) else np.asarray(Q, dtype=np.float64)
    h = _linear(Q, h)
    X = np.asarray(states, dtype=np.float64).reshape(-1, Q.shape[0])
    return np.einsum('ri,ri->r', X, (Q @ X.T).T) + X @ h


def scored(Q, h, states, info: dict | None = None) -> Solution:
    """Solution with the energies computed by qubo_energy (the common scoring)."""
    states = np.asarray(states).reshape(-1, Q.shape[0]).astype(np.uint8)
    return Solution(states, qubo_energy(Q, h, states), info or {})


def normal_form(Q, h=None):
    """(S, b) with S symmetric with zero diagonal and x.S.x + b.x = x.Q.x + h.x on {0, 1}^n
    (S = (Q + Q^T) / 2 off the diagonal, b = h + diag Q, since x_i^2 = x_i). Float64; S is CSR
    when Q is sparse, else a dense array. The inputs are not modified."""
    if sparse.issparse(Q):
        Q = sparse.csr_array(Q, dtype=np.float64)
        b = _linear(Q, h) + Q.diagonal()
        S = ((Q + Q.T) / 2).tocsr()
        S.setdiag(0)
        S.eliminate_zeros()
        S.sort_indices()
        return S, b
    Q = np.asarray(Q, dtype=np.float64)
    b = _linear(Q, h) + np.diagonal(Q)
    S = (Q + Q.T) / 2
    np.fill_diagonal(S, 0.0)
    return S, b


def qubo_to_ising(Q, h=None):
    """(J, f, const) with J symmetric with zero diagonal such that
    x.Q.x + h.x = s.J.s + f.s + const for x = (1 + s) / 2. J is CSR when Q is sparse."""
    S, b = normal_form(Q, h)
    rows = np.asarray(S.sum(axis=1)).ravel()
    return S / 4, (rows + b) / 2, float(rows.sum() / 4 + b.sum() / 2)


def ising_to_qubo(J, f=None):
    """(Q, h, const) with Q symmetric with zero diagonal such that
    s.J.s + f.s = x.Q.x + h.x + const for s = 2x - 1, for any square J. Q is CSR when J is sparse."""
    trace = float(J.diagonal().sum())
    S, f = normal_form(J, f)
    f = f - J.diagonal()  # normal_form folds the diagonal as for bits; for spins it is the constant `trace`
    rows = np.asarray(S.sum(axis=1)).ravel()
    return 4 * S, 2 * f - 4 * rows, float(rows.sum() + trace - f.sum())


def spins_to_bits(s) -> np.ndarray:
    """x = (1 + s) / 2 as uint8, with s = 0 read as +1 (a sign readout can return 0)."""
    return (np.asarray(s) >= 0).astype(np.uint8)
