#pragma once
#include <algorithm>
#include <callbacks.hpp>
#include <chrono>
#include <core.hpp>
#include <matrices/core.hpp>
#include <state.hpp>
#include <updates.hpp>

namespace annealer
{

template <QuboMatrix Matrix, State StateType,
          AnnealingPolicy Policy = KernelPolicy<>>
class Trajectory
{
    using Real = typename Matrix::real_type;

   public:
    explicit Trajectory(const Matrix& matrix)
        : m_matrix(matrix),
          m_state(matrix.num_variables()),
          m_delta(matrix.num_variables())
    {
    }

    void initialize(uint64_t master_seed, uint64_t run_id,
                    const uint8_t* initial)
    {
        m_state.clear();
        pcg32_srandom_r(&m_rng, child_seed(master_seed, run_id), run_id);
        for (size_t i = 0; i < m_matrix.num_variables(); ++i)
        {
            const bool random_bit = (pcg32_random_r(&m_rng) & 1) != 0;
            if (initial ? initial[i] != 0 : random_bit)
            {
                m_state.toggle(i);
            }
        }
        for (size_t i = 0; i < m_matrix.num_variables(); ++i)
        {
            const Real value = local_field<Policy>(m_matrix, i, m_state);
            m_delta[i]       = Real(m_state.spin(i)) * value;
        }
    }

    void sweep(double temperature)
    {
        const size_t num_variables = m_matrix.num_variables();
        const size_t start =
            pcg32_boundedrand_r(&m_rng, uint32_t(num_variables));
        for (size_t offset = 0; offset < num_variables; ++offset)
        {
            const size_t i = (start + offset) % num_variables;
            const double u = random_uniform(m_rng);
            if (!(m_delta[i] <= 0 ||
                  std::log(u) < -double(m_delta[i]) / temperature))
            {
                continue;
            }

            const auto spin = m_state.spin(i);
            update_deltas<Policy>(m_matrix, i, spin, m_state,
                                  std::span<Real>(m_delta));
            m_delta[i] = -m_delta[i];
            m_state.toggle(i);
        }
    }

    const StateType& state() const noexcept
    {
        return m_state;
    }

    size_t memory_bytes() const noexcept
    {
        return sizeof(*this) + m_state.memory_bytes() +
               m_delta.capacity() * sizeof(Real);
    }

   private:
    const Matrix&     m_matrix;
    StateType         m_state;
    std::vector<Real> m_delta;
    pcg32_random_t    m_rng{};
};

inline double elapsed(std::chrono::steady_clock::time_point start) noexcept
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                         start)
        .count();
}

namespace detail
{
template <QuboMatrix Matrix>
void validate_inputs(const Matrix& matrix, const Options& options)
{
    const size_t num_variables = matrix.num_variables();
    QS_ASSERT(num_variables > 0 && num_variables <= UINT32_MAX &&
                        options.num_runs > 0 && options.num_sweeps > 0,
                    "Invalid dimensions");
    QS_ASSERT(
        options.run_start < (UINT64_C(1) << 63) &&
            options.num_runs <= (UINT64_C(1) << 63) - options.run_start,
        "Run ID overflow");
    QS_ASSERT(std::isfinite(options.t_start) &&
                        std::isfinite(options.t_end) && options.t_end > 0 &&
                        options.t_start >= options.t_end,
                    "Invalid schedule");
    QS_ASSERT(options.threads > 0, "Invalid thread count");
    QS_ASSERT(!std::isnan(options.time_limit), "Invalid time limit");

#ifndef _OPENMP
    QS_ASSERT(options.threads == 1, "Serial build requires one thread");
#endif

    for (size_t i = 0; i < num_variables; ++i)
    {
        QS_ASSERT(std::isfinite(matrix.bias(i)), "Nonfinite bias");
        matrix.lower_neighbors(i,
                               [](size_t, auto c)
                               {
                                   QS_ASSERT(std::isfinite(c),
                                                   "Nonfinite coupling");
                               });
    }
}
}  // namespace detail

// CAREFUL: Hooks run on the worker that owns the trajectory. They MUST support
// concurrent calls for distinct runs and MUST NOT retain the scratch state.
template <QuboMatrix Matrix, State StateType = ByteState,
          AnnealingPolicy           Policy   = KernelPolicy<>,
          SampleCallback<StateType> OnSample = NoOp,
          FinishCallback<StateType> OnFinish = NoOp>
RunStats anneal(const Matrix& matrix, Options options,
                OnSample on_sample = NO_OP, OnFinish on_finish = NO_OP,
                const uint8_t* initial = nullptr)
{
    detail::validate_inputs(matrix, options);
    const size_t num_variables = matrix.num_variables();
    const double factor =
        std::exp((std::log(options.t_end) - std::log(options.t_start)) /
                 double(options.num_sweeps));
    [[maybe_unused]] const int requested_workers =
        int(std::min<size_t>(options.threads, options.num_runs));
    size_t     scratch_bytes = 0;
    int        workers       = 0;
    double     init_seconds  = 0;
    uint64_t   sweeps_done   = 0;
    uint64_t   runs_stopped  = 0;
    uint64_t   runs_skipped  = 0;
    const size_t check_every =
        std::max<size_t>(1, 1024 / std::max<size_t>(1, num_variables));
    const auto wall_start    = std::chrono::steady_clock::now();
#pragma omp parallel num_threads(requested_workers)                    \
    reduction(+ : scratch_bytes, workers, init_seconds, sweeps_done,  \
                  runs_stopped, runs_skipped)
    {
        Trajectory<Matrix, StateType, Policy> trajectory(matrix);
        scratch_bytes += trajectory.memory_bytes();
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
            trajectory.initialize(
                options.seed, options.run_start + run,
                initial ? initial + run * num_variables : nullptr);
            init_seconds += elapsed(start);
            on_sample(run, 0, trajectory.state());
            double temperature = options.t_start;
            size_t step        = 0;
            for (; step < options.num_sweeps; ++step)
            {
                if (step % check_every == 0 &&
                    elapsed(wall_start) >= options.time_limit)
                {
                    break;
                }
                trajectory.sweep(temperature);
                temperature *= factor;
                on_sample(run, step + 1, trajectory.state());
            }
            sweeps_done += step;
            runs_stopped += step < options.num_sweeps;
            on_finish(run, trajectory.state());
        }
    }
    return {matrix.memory_bytes() + scratch_bytes, elapsed(wall_start),
            init_seconds, workers, sweeps_done, runs_stopped, runs_skipped};
}
}  // namespace annealer
