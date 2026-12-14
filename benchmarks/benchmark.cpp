#include <sys/resource.h>
#include <sys/stat.h>

#include <cerrno>
#include <charconv>
#include <concepts>
#include <energy.hpp>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mapped_trace.hpp>
#include <memory>
#include <problem.hpp>
#include <annealer/solver.hpp>
#include <string>

using namespace qs;
using namespace qs::annealer;
using namespace qs::experiment;
#ifndef QS_EXPERIMENT_FLAGS
#define QS_EXPERIMENT_FLAGS "unknown"
#endif
struct Config
{
    std::string out;
    std::string input_file;
    std::string precision    = "float32";
    std::string state        = "packed";
    std::string layout       = "triangle";
    std::string mode         = "baseline";
    std::string traversal    = "visitor";
    std::string multiply_add = "separate";
    size_t      n            = 1024;
    size_t      runs         = 8;
    size_t      sweeps       = 10;
    size_t      repeat       = 0;
    uint64_t    seed         = 2049;
    uint64_t    master       = 7;
    int         threads      = 1;
    double      density      = 1;
    double      t_start      = 10;
    double      t_end        = 1e-8;
    bool        fractional   = false;
    bool        trace        = false;
    bool        timings_only = false;
};

size_t integer(const std::string& s)
{
    size_t     value = 0;
    const auto r     = std::from_chars(s.data(), s.data() + s.size(), value);
    QS_ASSERT(r.ec == std::errc() && r.ptr == s.data() + s.size(),
                    "Invalid integer");
    return value;
}

Config parse(int argc, char** argv)
{
    Config c;
    bool   mode_supplied   = false;
    bool   policy_supplied = false;
    for (int i = 1; i < argc; ++i)
    {
        const std::string key(argv[i]);
        if (key == "--timings-only")
        {
            c.timings_only = true;
            continue;
        }
        if (key == "--fractional")
        {
            c.fractional = true;
            continue;
        }
        if (key == "--trace")
        {
            c.trace = true;
            continue;
        }
        if (key == "--help")
        {
            std::cout << "benchmark_native --out-dir NEW_DIR [--n 1024] "
                         "[--layout triangle|full|blocked32|blocked64|csr] "
                         "[--mode baseline|exact|relaxed] "
                         "[--traversal visitor|row-access] "
                         "[--multiply-add separate|fused] "
                         "[--num-runs 8] [--sweeps 10] [--repeat 0] "
                         "[--precision float32|float64] [--state packed|byte] "
                         "[--threads 1] "
                         "[--seed 2049] [--master-seed 7] [--density 1] "
                         "[--fractional] [--trace] [--timings-only] "
                         "[--input-file FLOAT32_BIASES_AND_PAIRS] "
                         "[--t-start 10] [--t-end 1e-8]\n";
            std::exit(0);
        }
        QS_ASSERT(i + 1 < argc, "Missing option value");
        const std::string value(argv[++i]);
        if (key == "--out-dir")
        {
            c.out = value;
        }
        else if (key == "--input-file")
        {
            c.input_file = value;
        }
        else if (key == "--t-start" || key == "--t-end")
        {
            double     temperature;
            const auto r = std::from_chars(
                value.data(), value.data() + value.size(), temperature);
            QS_ASSERT(
                r.ec == std::errc() && r.ptr == value.data() + value.size(),
                "Invalid temperature");
            if (key == "--t-start")
            {
                c.t_start = temperature;
            }
            else
            {
                c.t_end = temperature;
            }
        }
        else if (key == "--precision")
        {
            c.precision = value;
        }
        else if (key == "--state")
        {
            c.state = value;
        }
        else if (key == "--layout")
        {
            c.layout = value;
        }
        else if (key == "--mode")
        {
            c.mode        = value;
            mode_supplied = true;
        }
        else if (key == "--traversal")
        {
            c.traversal     = value;
            policy_supplied = true;
        }
        else if (key == "--multiply-add")
        {
            c.multiply_add  = value;
            policy_supplied = true;
        }
        else if (key == "--num-runs")
        {
            c.runs = integer(value);
        }
        else if (key == "--sweeps")
        {
            c.sweeps = integer(value);
        }
        else if (key == "--repeat")
        {
            c.repeat = integer(value);
        }
        else if (key == "--n")
        {
            c.n = integer(value);
        }
        else if (key == "--seed")
        {
            c.seed = integer(value);
        }
        else if (key == "--master-seed")
        {
            c.master = integer(value);
        }
        else if (key == "--threads")
        {
            const size_t threads = integer(value);
            QS_ASSERT(threads <= INT32_MAX, "Thread count overflow");
            c.threads = int(threads);
        }
        else if (key == "--density")
        {
            const auto r = std::from_chars(
                value.data(), value.data() + value.size(), c.density);
            QS_ASSERT(
                r.ec == std::errc() && r.ptr == value.data() + value.size(),
                "Invalid density");
        }
        else
        {
            QS_ASSERT(false, "Unknown option");
        }
    }
    QS_ASSERT(
        !(mode_supplied && policy_supplied),
        "Choose either a benchmark mode shortcut or separate policy options");
    if (policy_supplied)
    {
        c.mode = c.traversal + "_" + c.multiply_add;
    }
    else if (c.mode == "exact")
    {
        c.traversal = "row-access";
    }
    else if (c.mode == "relaxed")
    {
        c.traversal    = "row-access";
        c.multiply_add = "fused";
    }
    else
    {
        QS_ASSERT(c.mode == "baseline",
                        "Invalid benchmark mode shortcut");
    }
    QS_ASSERT(c.traversal == "visitor" || c.traversal == "row-access",
                    "Invalid traversal policy");
    QS_ASSERT(c.multiply_add == "separate" || c.multiply_add == "fused",
                    "Invalid multiply-add policy");

    QS_ASSERT(!(c.timings_only && c.trace),
                    "Timing-only benchmarks must not record traces");
    QS_ASSERT(!c.out.empty() && c.runs > 0 && c.runs <= UINT32_MAX &&
                        c.sweeps > 0 && c.threads > 0 && c.density >= 0 &&
                        c.density <= 1,
                    "Invalid benchmark configuration");
    QS_ASSERT(c.precision == "float32" || c.precision == "float64",
                    "Invalid precision");
    QS_ASSERT(c.state == "packed" || c.state == "byte", "Invalid state");
    QS_ASSERT(c.n > 0 && c.n <= UINT32_MAX, "Invalid worker size");
    return c;
}

std::string prefix(const Config& c)
{
    return c.out + "/n" + std::to_string(c.n) + "_" + c.layout + "_" + c.mode +
           "_r" + std::to_string(c.repeat);
}

uint64_t hash_bytes(const void* data, size_t bytes)
{
    uint64_t    hash = UINT64_C(14695981039346656037);
    const auto* p    = static_cast<const unsigned char*>(data);
    for (size_t i = 0; i < bytes; ++i)
    {
        hash = (hash ^ p[i]) * UINT64_C(1099511628211);
    }
    return hash;
}

const char* trial_header =
    "n,layout,mode,precision,state,repeat,runs,sweeps,threads,"
    "setup_seconds,kernel_wall_seconds,initialization_seconds,"
    "call_seconds,flush_seconds,matrix_bytes,working_memory_bytes,peak_rss_"
    "bytes,"
    "energy_hash,state_hash,traversal,field_accumulation,multiply_add,"
    "effective_access,effective_accumulation\n";

template <std::floating_point Real>
Problem<Real> fixed_problem(const Config& c)
{
    Problem<float> p;
    if (c.input_file.empty())
    {
        p = generate<float>(c.n, c.seed, c.fractional, c.density);
    }
    else
    {
        p.biases.resize(c.n);
        p.pairs.resize(triangle_size(c.n));
        std::ifstream input(c.input_file, std::ios::binary);
        QS_ASSERT(input.good(), "Cannot open benchmark input");
        input.read(reinterpret_cast<char*>(p.biases.data()),
                   std::streamsize(p.biases.size() * sizeof(float)));
        input.read(reinterpret_cast<char*>(p.pairs.data()),
                   std::streamsize(p.pairs.size() * sizeof(float)));
        QS_ASSERT(
            input.good() && input.peek() == std::char_traits<char>::eof(),
            "Invalid benchmark input size");
    }
    if constexpr (std::same_as<Real, float>)
    {
        return p;
    }
    else
    {
        return {std::vector<Real>(p.biases.begin(), p.biases.end()),
                std::vector<Real>(p.pairs.begin(), p.pairs.end())};
    }
}

template <AnnealingPolicy Policy, State StateType, QuboMatrix Matrix>
void measure(const Config& c, const Matrix& matrix, double setup_seconds)
{
    Options options;
    options.num_runs   = c.runs;
    options.num_sweeps = c.sweeps;
    options.seed       = c.master;
    options.threads    = c.threads;
    options.t_start    = c.t_start;
    options.t_end      = c.t_end;
    std::vector<double>  energies(c.runs);
    std::vector<uint8_t> bits(checked_product(c.runs, c.n));
    const auto final_only = [&](size_t run, const StateType& state) noexcept
    {
        energies[run] = compute_energy(matrix, state);
    };
    // Warmup: same numerical path, no disk writes or retained bit output.
    anneal<Matrix, StateType, Policy>(matrix, options, NO_OP, final_only);
    std::unique_ptr<MappedTrace> mapping;
    if (c.trace)
    {
        mapping = std::make_unique<MappedTrace>(prefix(c) + ".npy",
                                                c.sweeps + 1, c.runs);
    }
    double*    trace  = mapping ? mapping->data() : nullptr;
    const auto finish = [&](size_t run, const StateType& state) noexcept
    {
        energies[run] = trace ? trace[c.sweeps * c.runs + run]
                              : compute_energy(matrix, state);
        for (size_t i = 0; i < c.n; ++i)
        {
            bits[run * c.n + i] = state.get(i);
        }
    };
    const auto call_start = std::chrono::steady_clock::now();
    RunStats   stats;
    if (trace)
    {
        const auto log =
            [&](size_t run, size_t step, const StateType& state) noexcept
        {
            trace[step * c.runs + run] = compute_energy(matrix, state);
        };
        stats = anneal<Matrix, StateType, Policy>(matrix, options, log, finish);
    }
    else
    {
        stats =
            anneal<Matrix, StateType, Policy>(matrix, options, NO_OP, finish);
    }
    const double call_seconds = elapsed(call_start);
    const auto   flush_start  = std::chrono::steady_clock::now();
    if (mapping)
    {
        mapping->flush();
    }
    const double  flush_seconds = mapping ? elapsed(flush_start) : 0;
    struct rusage usage;
    QS_ASSERT(getrusage(RUSAGE_SELF, &usage) == 0,
                    "Cannot read peak RSS");
    if (!c.timings_only)
    {
        std::ofstream samples(prefix(c) + ".samples");
        samples << std::setprecision(17);
        for (double energy : energies)
        {
            samples << energy << '\n';
        }
        samples.flush();
        QS_ASSERT(samples.good(), "Cannot save samples");
        std::ofstream states_file(prefix(c) + ".states", std::ios::binary);
        states_file.write(reinterpret_cast<const char*>(bits.data()),
                          std::streamsize(bits.size()));
        states_file.flush();
        QS_ASSERT(states_file.good(), "Cannot save final binary states");
    }
    std::ofstream trial(prefix(c) + ".csv");
    trial << trial_header << std::setprecision(17) << c.n << ',' << c.layout
          << ',' << c.mode << ',' << c.precision << ',' << c.state << ','
          << c.repeat << ',' << c.runs << ',' << c.sweeps << ',' << c.threads
          << ',' << setup_seconds << ',' << stats.wall_seconds << ','
          << stats.initialization_seconds << ',' << call_seconds << ','
          << flush_seconds << ',' << matrix.memory_bytes() << ','
          << stats.working_memory_bytes << ',' << size_t(usage.ru_maxrss) * 1024
          << ','
          << hash_bytes(energies.data(), energies.size() * sizeof(double))
          << ',' << hash_bytes(bits.data(), bits.size()) << ',' << c.traversal
          << ',' << "reassociated" << ',' << c.multiply_add << ','
          << (Policy::traversal == Traversal::visitor ? "visitor"
              : SegmentedMatrix<Matrix>               ? "row-access"
              : IndexedRowMatrix<Matrix>              ? "indexed"
              : TriangularRowMatrix<Matrix>           ? "triangular"
                                                      : "visitor")
          << ',' << "reassociated" << '\n';
    trial.flush();
    QS_ASSERT(trial.good(), "Cannot save timing trial");
}

template <std::floating_point Real, State StateType, AnnealingPolicy Policy>
void run_case(const Config& c)
{
    const auto problem = fixed_problem<Real>(c);
    const auto start   = std::chrono::steady_clock::now();
    if (c.layout == "triangle")
    {
        TriangleMatrix<Real> matrix(problem.biases, problem.pairs);
        measure<Policy, StateType>(c, matrix, elapsed(start));
    }
    else if (c.layout == "full")
    {
        const auto matrix = full_matrix(problem);
        measure<Policy, StateType>(c, matrix, elapsed(start));
    }
    else if (c.layout == "blocked32" || c.layout == "blocked64")
    {
        BlockedMatrix<Real> matrix(problem.biases, problem.pairs,
                                   c.layout == "blocked32" ? 32 : 64);
        measure<Policy, StateType>(c, matrix, elapsed(start));
    }
    else
    {
        QS_ASSERT(c.layout == "csr", "Invalid layout");
        const auto matrix = csr_matrix(problem);
        measure<Policy, StateType>(c, matrix, elapsed(start));
    }
}

template <std::floating_point Real, State StateType, Traversal Access>
void select_arithmetic(const Config& c)
{
    if (c.multiply_add == "fused")
    {
        run_case<Real, StateType, KernelPolicy<Access, MultiplyAdd::fused>>(c);
    }
    else
    {
        run_case<Real, StateType, KernelPolicy<Access, MultiplyAdd::separate>>(
            c);
    }
}

template <std::floating_point Real, State StateType>
void select_policy(const Config& c)
{
    if (c.traversal == "visitor")
    {
        select_arithmetic<Real, StateType, Traversal::visitor>(c);
    }
    else
    {
        select_arithmetic<Real, StateType, Traversal::row_access>(c);
    }
}

template <std::floating_point Real>
void select_state(const Config& c)
{
    if (c.state == "packed")
    {
        select_policy<Real, PackedState>(c);
    }
    else
    {
        select_policy<Real, ByteState>(c);
    }
}

int main(int argc, char** argv)
{
    if (argc == 2 && std::string_view(argv[1]) == "--build-info")
    {
        std::cout << "build=" << build_info()
                  << "\nflags=" << QS_EXPERIMENT_FLAGS << '\n';
        return 0;
    }
    const Config c = parse(argc, argv);
    QS_ASSERT(mkdir(c.out.c_str(), 0755) == 0 || errno == EEXIST,
                    "Cannot create output directory");
    for (const auto* suffix :
         {".csv", ".samples", ".npy", ".states", "_states.npy"})
    {
        QS_ASSERT(!std::ifstream(prefix(c) + suffix).good(),
                        "Trial output already exists");
    }
    if (c.precision == "float32")
    {
        select_state<float>(c);
    }
    else
    {
        select_state<double>(c);
    }
}
