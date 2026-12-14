"""QUBO / Ising solvers behind one interface: minimise x.Q.x + h.x over x in {0, 1}^n.

Each solver module holds the algorithm as plain functions with their native arguments, plus a
Solver class (interface.py) that wraps them: `SA(num_sweeps=2000).solve(Q, h, seed=1)` returns a
Solution (states, energies, info). The Solver classes are importable from here; their modules
(and so torch, dimod, ...) are loaded on first use.

| Solver | Module | Needs |
|---|---|---|
| SA | annealer (C++ simulated annealing) | - |
| TabuSearch | tabu (C++ one-flip tabu search, stopped by a number of moves) | - |
| SB, MFA, SBQA, PT | sb, mfa, sbqa, pt | extra `torch` |
| GbSB, GgSB, AHC, CAC | sb_feedback (SB with per-spin feedback or swarm coupling) | extra `torch` |
| Tabu, SteepestDescent, Neal, Random, TreeDecomposition, Exact, DimodSolver, HybridSolver, QbsolvTabu | dimod_adapter | extra `dwave` |
"""
from importlib import import_module

from qubo_solvers.interface import Solution, Solver, qubo_energy

__all__ = ["Solution", "Solver", "qubo_energy"]

_SOLVERS = {
    "SA": "annealer", "TabuSearch": "tabu", "SB": "sb", "MFA": "mfa", "SBQA": "sbqa", "PT": "pt",
    **dict.fromkeys(("GbSB", "GgSB", "AHC", "CAC"), "sb_feedback"),
    **dict.fromkeys(("Tabu", "SteepestDescent", "Neal", "Random", "TreeDecomposition", "Exact", "DimodSolver",
                     "HybridSolver", "QbsolvTabu", "as_sampler"), "dimod_adapter"),
}


def __getattr__(name):
    if name in _SOLVERS:
        return getattr(import_module(f"qubo_solvers.{_SOLVERS[name]}"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted({*globals(), *_SOLVERS})
