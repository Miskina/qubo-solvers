"""Helpers shared by the PyTorch solvers (sb, sb_feedback, sbqa, mfa, pt, readouts). The torch-free ones (normal_form,
qubo_to_ising, qubo_energy, ...) are in interface.py, since torch is an optional dependency.

Matrices are dense or sparse (COO / CSR) tensors; a batch of states is an (n, runs) matrix, one column per run.
"""
import numpy as np
import torch
from scipy import sparse


def do_nothing(*args, **kwargs):
    """Default of the callback arguments (log_energy, sync)."""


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


def quadratic_energy(z, A, b):
    """z.A.z + b.z for every column z: the QUBO energy of bits, or the Ising energy of spins."""
    return torch.sum(z * (A @ z), dim=0) + torch.sum(b.reshape(-1, 1) * z, dim=0)
