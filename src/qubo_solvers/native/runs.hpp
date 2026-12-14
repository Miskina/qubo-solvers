#pragma once
// The independent runs every solver makes: options, seeding, validation and the parallel driver.
//
// A solver is a Worker, the scratch state of one run, reused for the runs a thread owns:
//   initialize(master_seed, run_id, initial)  start a run (initial: n start bits, or null for random ones)
//   step()                                     one unit of work (a sweep, a move)
//   memory_bytes()                             the worker's scratch memory
// run_all() runs num_runs runs of num_steps steps, OpenMP over runs (static schedule). Run r is run id
// run_start + r, seeded from (seed, run id) alone, so a run is the same whatever num_runs, run_start and threads.
#include <algorithm>
#include <callbacks.hpp>
#include <chrono>
#include <cmath>
#include <concepts>
#include <core.hpp>
#include <cstdint>
#include <limits>
#include <matrices/core.hpp>
#include <state.hpp>
#include <type_traits>

namespace qs
{
struct RunOptions
{
    size_t   num_runs  = 32;
    uint64_t seed      = 0;
    uint64_t run_start = 0;
    int      threads   = 1;
    // Seconds from the start of run_all(); infinite: none (checked either way). A thread checks it before each run
    // and every max(1, 1024 / n) steps: past it, the run in progress ends where it is (on_finish is still called)
    // and runs not started are skipped (no callbacks).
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

template <class Worker>
concept RunWorker = requires(Worker& worker, const Worker& view, uint64_t id, const uint8_t* initial) {
    worker.initialize(id, id, initial);
    worker.step();
    { view.memory_bytes() } -> std::convertible_to<size_t>;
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

// Called after initialize() (step 0) and after every step, with the worker.
template <class Callback, class Worker>
concept StepCallback = CallbackFor<Callback, size_t, uint64_t, Worker&>;

// Called once per run that started, with its final worker.
template <class Callback, class Worker>
concept RunCallback = CallbackFor<Callback, size_t, Worker&>;

// Runs options.num_runs runs of num_steps steps; make_worker() builds a thread's worker. CAREFUL: the callbacks run
// on the thread that owns the run. They MUST support concurrent calls for distinct runs and MUST NOT keep a
// reference to the worker. shared_bytes (the matrix) is added to working_memory_bytes.
template <class MakeWorker, class Worker = std::invoke_result_t<MakeWorker&>, class OnStep = NoOp,
          class OnFinish = NoOp>
    requires RunWorker<Worker> && StepCallback<OnStep, Worker> && RunCallback<OnFinish, Worker>
RunStats run_all(const RunOptions& options, uint64_t num_steps, size_t num_variables, size_t shared_bytes,
                 MakeWorker make_worker, OnStep on_step = NO_OP, OnFinish on_finish = NO_OP,
                 const uint8_t* initial = nullptr)
{
    validate_runs(options, num_variables);
    [[maybe_unused]] const int requested_workers = int(std::min<size_t>(options.threads, options.num_runs));
    const size_t check_every   = std::max<size_t>(1, 1024 / num_variables);
    size_t       scratch_bytes = 0;
    int          workers       = 0;
    double       init_seconds  = 0;
    uint64_t     steps_done    = 0;
    uint64_t     runs_stopped  = 0;
    uint64_t     runs_skipped  = 0;
    const auto   wall_start    = std::chrono::steady_clock::now();
#pragma omp parallel num_threads(requested_workers) \
    reduction(+ : scratch_bytes, workers, init_seconds, steps_done, runs_stopped, runs_skipped)
    {
        Worker worker = make_worker();
        scratch_bytes += worker.memory_bytes();
        workers += 1;
#pragma omp for schedule(static)
        for (size_t run = 0; run < options.num_runs; ++run)
        {
            if (elapsed(wall_start) >= options.time_limit)
            {
                runs_skipped += 1;
                continue;
            }
            const auto start = std::chrono::steady_clock::now();
            worker.initialize(options.seed, options.run_start + run,
                              initial ? initial + run * num_variables : nullptr);
            init_seconds += elapsed(start);
            on_step(run, uint64_t(0), worker);
            uint64_t step = 0;
            for (; step < num_steps; ++step)
            {
                if (step % check_every == 0 && elapsed(wall_start) >= options.time_limit)
                {
                    break;
                }
                worker.step();
                on_step(run, step + 1, worker);
            }
            steps_done += step;
            runs_stopped += step < num_steps;
            on_finish(run, worker);
        }
    }
    return {shared_bytes + scratch_bytes, elapsed(wall_start), init_seconds, workers, steps_done, runs_stopped,
            runs_skipped};
}
}  // namespace qs
