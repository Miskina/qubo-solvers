"""Annealing schedules shared by the solvers (SA, SB, MFA, PT). Numpy only.

A schedule is a function of the step; the solvers call it once per step (schedule_from_array turns
an array into one). Inverse-temperature schedules are built in two parts:

- the **range** [beta_hot, beta_cold], from the energy scales of the instance (energy_scales):
  beta_hot = ln 2 / max flip cost, so the worst single-bit move is accepted with probability 1/2;
  beta_cold by one of the COLD rules:
  - 'coefficient': ln 100 / smallest nonzero coefficient, so a move of that size is accepted with
    probability 1/100;
  - 'gap': ln(1/eps) / energy step, so every uphill move is accepted with probability <= eps.
    The energy step is a lower bound on every nonzero energy difference: the gcd of the
    coefficients for an integer QUBO (every difference is an integer combination of them); for
    other QUBOs the gcd of the coefficients on the grid of GRID_DECIMALS decimals (10^-3), which is
    exact when every coefficient lies on that grid and otherwise holds for the instance rounded to
    it (`energy_step_exact`). This is the frozen end for optimization; colder steps only repeat
    greedy passes.
- the **shape** between them (SHAPES): geometric in beta (= geometric in T), linear in beta, or
  linear in T.

The coefficients of x.Q.x + h.x are the pair coefficients Q_ij + Q_ji (i < j) and the linear
coefficients Q_ii + h_i. initial_temperature is the simpler hot-end rule of the SA benchmarks.
The SB pump a(k) and the MFA step sizes (mfa.stable_damping) are schedules of the same kind.
"""
from __future__ import annotations

import math
from functools import reduce

import numpy as np
from scipy import sparse

from qubo_solvers.interface import normal_form

COLD = ('coefficient', 'gap')
GRID_DECIMALS = 3          # non-integer QUBOs: coefficients are read on the grid 10^-GRID_DECIMALS
SHAPES = ('geometric', 'linear-beta', 'linear-T')


def schedule_from_array(array):
    return lambda i: array[i]


def schedule_from_array_bounded(array):
    arr_len = len(array)
    return lambda i: array[min(i, arr_len - 1)]


def grid_step(values: np.ndarray, decimals: int = GRID_DECIMALS) -> tuple[float, bool]:
    """(step, exact) for nonzero values read on the grid 10^-decimals: step is the gcd of their
    integer multiples of the grid spacing, times the spacing, so every signed sum of the rounded
    values is a multiple of it; exact says whether every value lies on the grid (rounding changed
    nothing). Values below half a grid spacing round to 0 and are left out; if every value does,
    the grid is too coarse for the instance and the smallest value is returned (not exact)."""
    scaled = np.abs(np.asarray(values, dtype=float)) * 10 ** decimals
    multiples = np.round(scaled)
    exact = bool(np.all(np.abs(scaled - multiples) <= 1e-9 * np.maximum(1.0, scaled)))
    kept = multiples[multiples != 0].astype(np.int64)
    if not kept.size:
        return float(np.abs(values).min()), False
    return reduce(math.gcd, kept.tolist()) / 10 ** decimals, exact


def energy_scales(Q, h=None, decimals: int = GRID_DECIMALS) -> dict:
    """max_flip: an upper bound on any single-bit energy change (|Q_ii + h_i| + sum_j |Q_ij + Q_ji|);
    min_coefficient: the smallest nonzero coefficient; energy_step: a lower bound on every nonzero
    energy difference: the gcd of integer coefficients, else the gcd on the grid of `decimals`
    decimals (grid_step); energy_step_exact: False when non-integer coefficients do not lie on that
    grid, in which case the bound holds for the instance rounded to it. Q dense or scipy sparse."""
    S, b = normal_form(Q, h)
    pairs = 2 * (sparse.triu(S, 1).data if sparse.issparse(S) else S[np.triu_indices_from(S, 1)])
    reach = np.abs(b) + 2 * np.asarray(abs(S).sum(axis=1)).ravel()
    nonzero = np.abs(np.concatenate([pairs[pairs != 0], b[b != 0]]))
    if not nonzero.size:
        raise ValueError('the QUBO has no nonzero coefficient')
    if np.all(nonzero == np.round(nonzero)):
        step, exact = float(reduce(math.gcd, nonzero.astype(np.int64).tolist())), True
    else:
        step, exact = grid_step(nonzero, decimals)
    return {'max_flip': float(reach.max()), 'min_coefficient': float(nonzero.min()), 'energy_step': step,
            'energy_step_exact': exact}


def beta_range(Q, h=None, cold: str = 'coefficient', eps: float = 1e-6) -> tuple[float, float]:
    """(beta_hot, beta_cold) for the instance; see the module docstring for the COLD rules."""
    scales = energy_scales(Q, h)
    hot = math.log(2) / scales['max_flip']
    if cold == 'coefficient':
        return hot, math.log(100) / scales['min_coefficient']
    if cold == 'gap':
        return hot, math.log(1 / eps) / scales['energy_step']
    raise ValueError(f'unknown cold rule {cold!r}; expected one of {COLD}')


def shaped(hot: float, cold: float, steps: int, shape: str = 'geometric') -> np.ndarray:
    """steps inverse temperatures from hot to cold (both included) in the given shape."""
    if shape == 'geometric':
        return np.geomspace(hot, cold, steps)
    if shape == 'linear-beta':
        return np.linspace(hot, cold, steps)
    if shape == 'linear-T':
        return 1 / np.linspace(1 / hot, 1 / cold, steps)
    raise ValueError(f'unknown shape {shape!r}; expected one of {SHAPES}')


def betas(Q, h=None, steps: int = 1000, shape: str = 'geometric', cold: str = 'coefficient',
          eps: float = 1e-6) -> np.ndarray:
    """Inverse temperatures for the instance."""
    return shaped(*beta_range(Q, h, cold, eps), steps, shape)


def initial_temperature(Q, h=None) -> float:
    """max(max_i sum_j |S_ij|, max_i |b_i|) / ln 2 on the normal form (S, b) of the instance: the
    T_start rule of the SA benchmarks (tripartite_matching benchmark_sa.initial_temp_abs_csr)."""
    S, b = normal_form(Q, h)
    rows = np.asarray(abs(S).sum(axis=1)).ravel()
    return max(float(rows.max(initial=0.0)), float(np.abs(b).max(initial=0.0))) / math.log(2)


def linear_pump(steps: int) -> np.ndarray:
    """The SB pump a(k), linear from 0 to 1."""
    return np.linspace(0, 1, steps)
