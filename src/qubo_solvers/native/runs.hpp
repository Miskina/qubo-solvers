#pragma once
// What the solvers' independent runs share: options, statistics, seeding and validation.
//
// Every solver makes num_runs runs, OpenMP over runs (static schedule): a thread finishes a run before its next one.
// Run r is run id run_start + r, seeded from (seed, run id) alone, so a run is the same whatever num_runs, run_start
// and threads.
#include <chrono>
#include <cmath>
#include <core.hpp>
#include <cstdint>
#include <limits>
#include <matrices/core.hpp>
#include <state.hpp>

namespace qs
{
struct RunOptions
{
    size_t   num_runs  = 32;
    uint64_t seed      = 0;
    uint64_t run_start = 0;
    int      threads   = 1;
    // Seconds from the start of the solver call; infinite: none (checked either way). A thread checks it before each
    // run and every max(1, 1024 / n) steps: past it, the run in progress ends where it is and runs not started are
    // skipped (no result).
    double time_limit = std::numeric_limits<double>::infinity();
};

struct RunStats
{
    size_t   working_memory_bytes   = 0;  // the matrix and every worker's scratch
    double   wall_seconds           = 0;  // the whole parallel region
    double   initialization_seconds = 0;  // summed over runs: initialize()
    int      workers                = 0;
    uint64_t steps_done             = 0;  // summed over runs
    uint64_t runs_stopped           = 0;  // cut short by the time limit
    uint64_t runs_skipped           = 0;  // not started because of the time limit
};

// Seeds a run's stream and draws its start state: one draw per variable, also when `initial` replaces the random
// bits, so the draws that follow are the same either way.
template <State StateType>
void start_run(pcg32_random_t& rng, StateType& state, size_t num_variables, uint64_t master_seed, uint64_t run_id,
               const uint8_t* initial)
{
    pcg32_srandom_r(&rng, child_seed(master_seed, run_id), run_id);
    state.clear();
    for (size_t i = 0; i < num_variables; ++i)
    {
        const bool random_bit = (pcg32_random_r(&rng) & 1) != 0;
        if (initial ? initial[i] != 0 : random_bit)
        {
            state.toggle(i);
        }
    }
}

// Writes the bits of `state` to out[0..num_variables).
template <State StateType>
void store_bits(const StateType& state, size_t num_variables, uint8_t* out) noexcept
{
    for (size_t i = 0; i < num_variables; ++i)
    {
        out[i] = state.get(i);
    }
}

inline void validate_runs(const RunOptions& options, size_t num_variables)
{
    QS_ASSERT(num_variables > 0 && num_variables <= UINT32_MAX && options.num_runs > 0, "Invalid dimensions");
    QS_ASSERT(options.run_start < (UINT64_C(1) << 63) && options.num_runs <= (UINT64_C(1) << 63) - options.run_start,
              "Run ID overflow");
    QS_ASSERT(options.threads > 0, "Invalid thread count");
    QS_ASSERT(!std::isnan(options.time_limit), "Invalid time limit");
#ifndef _OPENMP
    QS_ASSERT(options.threads == 1, "Serial build requires one thread");
#endif
}

template <QuboMatrix Matrix>
void validate_matrix(const Matrix& matrix)
{
    for (size_t i = 0; i < matrix.num_variables(); ++i)
    {
        QS_ASSERT(std::isfinite(matrix.bias(i)), "Nonfinite bias");
        matrix.lower_neighbors(i, [](size_t, auto c) { QS_ASSERT(std::isfinite(c), "Nonfinite coupling"); });
    }
}
}  // namespace qs
