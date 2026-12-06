"""dimod, dwave-samplers and dwave-hybrid behind the common interface (needs the `dwave` extra).

Both directions:

- `DimodSolver(sampler, **params)` makes any dimod.Sampler a Solver: the QUBO becomes a
  BinaryQuadraticModel (to_bqm), every read becomes one row of the Solution. Ready-made: Tabu,
  SteepestDescent, Neal (D-Wave's simulated annealing), Random, TreeDecomposition and Exact.
  `HybridSolver(workflow)` does the same for a dwave-hybrid workflow; `QbsolvTabu` is one that
  runs without a QPU.
- `as_sampler(solver)` makes any Solver a dimod.Sampler, for use inside dimod or dwave-hybrid code.

Seeds: the solve seed is passed to samplers that take one, reduced modulo 2^32 - 1 (the D-Wave
samplers accept less than the 64 bits of the other solvers). TabuSampler stops on its `timeout`
(milliseconds per read, default 20) or `num_restarts`, so a seeded run is only reproducible when
the restarts end it; dwave-hybrid's tabu components take no seed at all, so for HybridSolver the
seed fixes the initial states only.
"""
from __future__ import annotations

import dimod
import numpy as np
from dwave import samplers
from scipy import sparse

from qubo_solvers.interface import Solution, Solver, normal_form, scored


def to_bqm(Q, h=None) -> dimod.BinaryQuadraticModel:
    """The binary BQM with energy x.Q.x + h.x: variables 0..n-1 (all of them, also isolated ones),
    one interaction 2 S_ij per pair i < j with S_ij != 0, (S, b) = normal_form(Q, h)."""
    S, b = normal_form(Q, h)
    if sparse.issparse(S):
        upper = sparse.triu(S, k=1).tocoo()
        row, col, data = upper.row, upper.col, upper.data
    else:
        row, col = np.triu_indices(len(b), k=1)
        data = S[row, col]
        keep = data != 0
        row, col, data = row[keep], col[keep], data[keep]
    return dimod.BinaryQuadraticModel.from_numpy_vectors(b, (row, col, 2 * data), 0.0, dimod.BINARY)


def _solution(Q, h, sampleset: dimod.SampleSet, info: dict) -> Solution:
    """One row per read (num_occurrences expanded), columns in the variable order 0..n-1."""
    if sampleset.vartype is not dimod.BINARY:
        sampleset = sampleset.change_vartype(dimod.BINARY, inplace=False)
    record = sampleset.record
    states = record.sample[:, np.argsort(np.asarray(list(sampleset.variables)))]
    return scored(Q, h, np.repeat(states, record.num_occurrences, axis=0), {**info, **sampleset.info})


class DimodSolver:
    """A dimod.Sampler as a Solver. `params` go to sampler.sample (num_reads, timeout, ...); the
    solve seed (modulo 2^32 - 1) is added when the sampler takes a seed and params fixes none."""

    def __init__(self, sampler: dimod.Sampler, name: str | None = None, **params):
        self.sampler, self.params = sampler, params
        self.name = name or type(sampler).__name__

    def solve(self, Q, h=None, *, seed: int = 0) -> Solution:
        params = dict(self.params)
        if 'seed' in self.sampler.parameters:
            params.setdefault('seed', seed % (2**32 - 1))
        sampleset = self.sampler.sample(to_bqm(Q, h), **params)
        return _solution(Q, h, sampleset, {'sampler': type(self.sampler).__name__})


class Tabu(DimodSolver):
    """dwave.samplers.TabuSampler (num_reads, tenure, timeout [ms per read], num_restarts, ...)."""

    def __init__(self, **params):
        super().__init__(samplers.TabuSampler(), 'tabu', **params)


class SteepestDescent(DimodSolver):
    """dwave.samplers.SteepestDescentSolver: greedy descent from num_reads random states."""

    def __init__(self, **params):
        super().__init__(samplers.SteepestDescentSolver(), 'steepest-descent', **params)


class Neal(DimodSolver):
    """dwave.samplers.SimulatedAnnealingSampler (num_reads, num_sweeps, beta_range, ...)."""

    def __init__(self, **params):
        super().__init__(samplers.SimulatedAnnealingSampler(), 'neal', **params)


class Random(DimodSolver):
    """dwave.samplers.RandomSampler: uniform random states (num_reads or time_limit), a floor."""

    def __init__(self, **params):
        super().__init__(samplers.RandomSampler(), 'random', **params)


class TreeDecomposition(DimodSolver):
    """dwave.samplers.TreeDecompositionSolver: the num_reads lowest states, exact; the cost is
    exponential in the treewidth of the interaction graph. Takes no seed."""

    def __init__(self, **params):
        super().__init__(samplers.TreeDecompositionSolver(), 'tree-decomposition', **params)


class Exact(DimodSolver):
    """dimod.ExactSolver: enumerates all 2^n states and reports the `keep` lowest, lowest first."""

    def __init__(self, keep: int = 8):
        super().__init__(dimod.ExactSolver(), 'exact')
        self.keep = keep

    def solve(self, Q, h=None, *, seed: int = 0) -> Solution:
        sol = super().solve(Q, h, seed=seed)
        lowest = np.argsort(sol.energies, kind='stable')[:self.keep]
        return Solution(sol.states[lowest], sol.energies[lowest], {**sol.info, 'exact': True})


class HybridSolver:
    """A dwave-hybrid workflow as a Solver. `workflow` is a hybrid.Runnable or, since most
    runnables keep state between runs, a function without arguments that builds one for every
    solve. It starts from `num_reads` uniformly random states drawn with the solve seed and
    reports the samples of the final state (of every final state for a parallel workflow)."""

    def __init__(self, workflow, name: str = 'hybrid', num_reads: int = 1):
        self.workflow, self.name, self.num_reads = workflow, name, num_reads

    def solve(self, Q, h=None, *, seed: int = 0) -> Solution:
        import hybrid

        bqm = to_bqm(Q, h)
        workflow = self.workflow if isinstance(self.workflow, hybrid.Runnable) else self.workflow()
        initial = np.random.default_rng(seed).integers(0, 2, (self.num_reads, bqm.num_variables), dtype=np.int8)
        final = workflow.run(hybrid.State.from_problem(bqm, samples=initial)).result()
        samplesets = [s.samples for s in final] if isinstance(final, hybrid.States) else [final.samples]
        return _solution(Q, h, dimod.concatenate(samplesets), {'workflow': repr(workflow)})


def QbsolvTabu(max_iter: int = 10, convergence: int = 3, max_subproblem_size: int = 30, timeout: int = 100,
               num_reads: int = 1) -> HybridSolver:
    """hybrid.SimplifiedQbsolv with tabu search in place of the QPU, so it runs offline: per
    iteration a tabu search on the whole problem races tabu on the subproblem of the
    `max_subproblem_size` variables with the highest flip-energy impact; the better result is
    kept, until `max_iter` iterations or `convergence` without improvement. timeout: milliseconds
    of each subproblem search."""
    def workflow():
        import hybrid

        subproblem = (hybrid.EnergyImpactDecomposer(size=max_subproblem_size, rolling=True, rolling_history=0.15)
                      | hybrid.TabuSubproblemSampler(timeout=timeout) | hybrid.SplatComposer())
        return hybrid.Loop(hybrid.Race(hybrid.InterruptableTabuSampler(), subproblem) | hybrid.ArgMin()
                           | hybrid.TrackMin(output=True), max_iter=max_iter, convergence=convergence)

    return HybridSolver(workflow, 'qbsolv-tabu', num_reads)


class SolverSampler(dimod.Sampler):
    """The dimod.Sampler of as_sampler."""
    parameters = {'seed': []}

    def __init__(self, solver: Solver, dense: bool | None = None):
        self.solver, self.dense = solver, dense

    @property
    def properties(self) -> dict:
        return {'solver': self.solver.name}

    def sample(self, bqm: dimod.BinaryQuadraticModel, *, seed: int = 0, **kwargs) -> dimod.SampleSet:
        binary = bqm.change_vartype(dimod.BINARY, inplace=False)
        linear, (row, col, data), offset, labels = binary.to_numpy_vectors(sort_labels=False, return_labels=True)
        n = len(linear)
        Q = sparse.csr_array((data, (row, col)), shape=(n, n))
        if self.dense if self.dense is not None else 4 * len(data) >= n * (n - 1):
            Q = Q.toarray()
        sol = self.solver.solve(Q, linear, seed=seed)
        states = sol.states.astype(np.int8)
        if bqm.vartype is dimod.SPIN:
            states = 2 * states - 1
        return dimod.SampleSet.from_samples((states, labels), energy=sol.energies + offset, vartype=bqm.vartype,
                                            info=dict(sol.info), sort_labels=False)


def as_sampler(solver: Solver, dense: bool | None = None) -> SolverSampler:
    """A dimod.Sampler that solves with `solver`: sample(bqm, seed=0) takes any BQM (spin or
    binary, any labels), and returns the solver's states in the BQM's vartype and labels, with
    its energies (offset included). The solver gets Q as a dense array or CSR after `dense`;
    None: dense when at least half of the variable pairs interact."""
    return SolverSampler(solver, dense)
