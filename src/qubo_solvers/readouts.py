"""Readouts: turn final continuous states into spin assignments, for SB (and other mean-field style
solvers whose state is a matrix of spin means).

A readout is a function readout(x, J, h) -> s with x an (n, R) tensor (one column per run), J, h the
Ising instance in the convention of sb.py (minimize s.J.s + h.s, any J, dense or
sparse) and s an (n, R) tensor in {-1, 1}. Pass one to sb.run_simulated_bifurcation. The labels
(def:, thm:, asm:) refer to the formal_models prose.

- sign_readout: s_i = sign(x_i), sign(0) = +1 (def:sb-readout).
- conditional_readout: one sweep of zero-temperature single-spin updates from the clamped state, in
  the fixed order 1..n, ties to +1 (def:sb-readout-conditional). The expected energy of the product
  law with means m is affine in each m_i, so no update increases it and the result is never worse
  than the expected energy at the final positions (thm:sb-readout-conditional-bound). In the
  mixture reading of parallel runs it is the per-branch rounding that keeps that guarantee.
"""
import torch


def _symmetric_dense(J):
    """K = J + J^T with zero diagonal, dense (asm:sb-ising-convention: J^SB = -K)."""
    J = J.to_dense() if J.layout != torch.strided else J
    K = J + J.T
    return K - torch.diag(torch.diagonal(K))


def sign_readout(x, J=None, h=None):
    """sign(x) with ties at 0 sent to +1."""
    return torch.where(x < 0, -1.0, 1.0).to(x.dtype)


def conditional_readout(x, J, h):
    """def:sb-readout-conditional for every column of x: m = clamp(x, -1, 1); for i = 1..n,
    m_i <- sign(-(K m)_i - h_i) with sign(0) = +1, using the already rounded m_1..m_{i-1}."""
    K = _symmetric_dense(J).to(device=x.device, dtype=x.dtype)
    h = h.to(device=x.device, dtype=x.dtype).reshape(-1)
    m = x.clamp(-1, 1).clone()
    for i in range(m.size(0)):
        force = -(K[i] @ m) - h[i]                     # sum_j J^SB_ij m_j + h^SB_i
        m[i] = torch.where(force >= 0, 1.0, -1.0).to(m.dtype)
    return m


def expected_energy(m, J, h):
    """E_{q_m}[s.J.s + h.s] per column for the product law with spin means m (|m_i| <= 1)."""
    J = J.to_dense() if J.layout != torch.strided else J
    J = J.to(device=m.device, dtype=m.dtype)
    off = J - torch.diag(torch.diagonal(J))
    h = h.to(device=m.device, dtype=m.dtype).reshape(-1, 1)
    return (m * (off @ m)).sum(dim=0) + torch.diagonal(J).sum() + (h * m).sum(dim=0)
