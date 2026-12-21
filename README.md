# qubo-solvers

QUBO / Ising solvers behind one interface: minimise `x.Q.x + h.x` over `x ∈ {0,1}ⁿ`
(`Q` any square numpy array or scipy sparse matrix, `h` optional).

```python
from qubo_solvers import SA, SB, Tabu

solution = SA(num_runs=64, num_sweeps=2000, threads=8).solve(Q, h, seed=1)
energy, state = solution.best()          # solution.states, .energies, .info
for solver in (SA(), SB("discrete", device="cuda"), Tabu(num_reads=8)):
    print(solver.name, solver.solve(Q, h).best()[0])
```

Every solver module holds the algorithm as plain functions with their native arguments
(`annealer.anneal`, `sb.run_simulated_bifurcation`, ...) and a `Solver` class that wraps them.
Energies in a `Solution` are always recomputed in float64 by `interface.qubo_energy`.

| Solver | Module | Algorithm | Needs |
|---|---|---|---|
| `SA` | `annealer` | C++ simulated annealing (OpenMP over runs) | – |
| `TabuSearch` | `tabu` | C++ diversification-driven tabu search (D²TS; Glover, Lü, Hao 2010; tenure of Palubeckis 2006), stopped by a number of moves; reproducible, and a run of N moves is the prefix of every longer one (OpenMP over runs) | – |
| `SB` | `sb` | ballistic / discrete simulated bifurcation, heated SB | `torch` extra |
| `MFA` | `mfa` | mean-field annealing | `torch` extra |
| `GbSB` | `sb_feedback` | generalized bSB: a pump per spin with feedback (Goto et al. 2026) | `torch` extra |
| `GgSB` | `sb_feedback` | globally guided SB: trajectories pulled to a shared best point (Xiao et al. 2026) | `torch` extra |
| `AHC`, `CAC` | `sb_feedback` | dSB with amplitude heterogeneity correction / chaotic amplitude control | `torch` extra |
| `SBQA` | `sbqa` | simulated bifurcation quantum annealing | `torch` extra |
| `PT` | `pt` | parallel tempering | `torch` extra |
| `Tabu`, `SteepestDescent`, `Neal`, `Random`, `TreeDecomposition`, `Exact` | `dimod_adapter` | dwave-samplers / dimod (`Tabu` stops on a time) | `dwave` extra |
| `DimodSolver(sampler)`, `HybridSolver(workflow)`, `QbsolvTabu` | `dimod_adapter` | any dimod sampler / dwave-hybrid workflow | `dwave` extra |

`dimod_adapter.as_sampler(solver)` goes the other way: any `Solver` as a `dimod.Sampler`.
`interface` also has `normal_form`, `qubo_to_ising`, `ising_to_qubo`; `schedules` the temperature rules.
`torch_util` has what the PyTorch solvers share (tensor conversion, symmetric coupling, energies).

## Using it from another project

```toml
dependencies = ["qubo-solvers[torch,dwave]"]      # extras as needed

[tool.uv.sources]
qubo-solvers = { path = "../qubo-solvers", editable = true }   # or { git = "..." }
```

Installing builds the C++ extension (scikit-build-core): a C++20 compiler and OpenMP are required;
CMake and Ninja are fetched if missing. The `torch` extra pins no index, so the depending project
selects its torch build (CPU, CUDA, ROCm) with its own `tool.uv.sources`.

## Layout

```
pyproject.toml            one distribution, built by scikit-build-core
CMakeLists.txt            builds the native extension, the C++ tests and the native benchmark
CMakePresets.json         release, debug, sanitizer, serial, native-experiments
src/qubo_solvers/         the Python package (interface, schedules, one module or folder per solver)
  _native*.so             the one C++ extension (built): a function per native solver
  annealer/, tabu/        the native solvers' Python side
  native/                 the C++ sources, not shipped in the wheel; the include root
    *.hpp, matrices/      shared: matrices, states, gain updates, runs.hpp (run options, seeding),
                          python.hpp (buffers, options, dispatch), module.cpp (the extension), vendor/pcg
    annealer/, tabu/      each solver's core and its Python binding
tests/                    Python tests (unittest); test_native.py runs the C++ tests
  native/                 C++ tests
benchmarks/               C++ benchmark of the annealer
literature/               notes on the papers behind the SB variants
```

## Development

```sh
uv sync --all-extras                                              # builds everything, installs torch + dwave
uv run --all-extras python -m unittest discover -s tests          # Python and C++ tests
```

The editable install builds the extension, the C++ tests and `benchmark_native` into
`build/<wheel tag>/`. `uv sync` / `uv run` rebuild when the C++ sources, `CMakeLists.txt` or
`pyproject.toml` change (`tool.uv.cache-keys`); Python sources are live. Every rebuild is a full
one (about 30 s). For a tight C++ loop, and for the sanitizer, serial and native-arch variants, use
the presets, which build incrementally into `build/<preset>/`:

```sh
cmake --preset release && cmake --build build/release && ctest --test-dir build/release
```

The annealer's CMake options (`QS_*` in `CMakeLists.txt`) are also read from environment
variables of the same name, and `uv sync` rebuilds when one of them changes:

```sh
QS_PREFETCH_LOCALITY=LOW QS_NATIVE_ARCH=ON uv sync --all-extras
```

`qubo_solvers.annealer.build_info()` reports what was built. With plain CMake they are `-D` options.

## Licence

MIT, see `LICENSE`.
