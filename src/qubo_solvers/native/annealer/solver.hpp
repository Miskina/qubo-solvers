#pragma once
#include <algorithm>
#include <callbacks.hpp>
#include <chrono>
#include <core.hpp>
#include <limits>
#include <matrices/core.hpp>
#include <runs.hpp>
#include <state.hpp>
#include <updates.hpp>

namespace qs::annealer
{
// The run options (runs.hpp) and the geometric schedule: sweep k (from 0) runs at t_start * factor^k, factor =
// (t_end / t_start)^(1 / num_sweeps), by repeated multiplication.
struct Options : RunOptions
{
    size_t num_sweeps = 1000;
    double t_start    = 10;
    double t_end      = 1e-8;
};

template <QuboMatrix Matrix, State StateType,
          AnnealingPolicy Policy = KernelPolicy<>>
class Trajectory
{
    using Real = typename Matrix::real_type;

   public:
    // The state of one run: every step() is one sweep at the current temperature, which is then multiplied by `factor`.
    Trajectory(const Matrix& matrix, double t_start, double factor)
        : m_matrix(matrix),
          m_state(matrix.num_variables()),
          m_delta(matrix.num_variables()),
          m_t_start(t_start),
          m_factor(factor),
          m_temperature(t_start)
    {
    }

    void initialize(uint64_t master_seed, uint64_t run_id,
                    const uint8_t* initial)
    {
        start_run(m_rng, m_state, m_matrix.num_variables(), master_seed, run_id,
                  initial);
        m_temperature = m_t_start;
        for (size_t i = 0; i < m_matrix.num_variables(); ++i)
        {
            const Real value = local_field<Policy>(m_matrix, i, m_state);
            m_delta[i]       = Real(m_state.spin(i)) * value;
        }
    }

    void step()
    {
        sweep(m_temperature);
        m_temperature *= m_factor;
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

    const Matrix&     m_matrix;
    StateType         m_state;
    std::vector<Real> m_delta;
    pcg32_random_t    m_rng{};
    double            m_t_start;
    double            m_factor;
    double            m_temperature;
};

namespace detail
{
template <QuboMatrix Matrix>
void validate_inputs(const Matrix& matrix, const Options& options)
{
    QS_ASSERT(options.num_sweeps > 0, "Invalid dimensions");
    QS_ASSERT(std::isfinite(options.t_start) && std::isfinite(options.t_end) &&
                  options.t_end > 0 && options.t_start >= options.t_end,
              "Invalid schedule");
    validate_matrix(matrix);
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
    const size_t n = matrix.num_variables();
    validate_runs(options, n);
    detail::validate_inputs(matrix, options);
    const double factor = std::exp(
        (std::log(options.t_end) - std::log(options.t_start)) /
        double(options.num_sweeps));
    [[maybe_unused]] const int threads = int(std::min<size_t>(options.threads, options.num_runs));
    const size_t check_every   = std::max<size_t>(1, 1024 / n);
    size_t       scratch_bytes = 0;
    int          workers       = 0;
    double       init_seconds  = 0;
    uint64_t     sweeps_done   = 0;
    uint64_t     runs_stopped  = 0;
    uint64_t     runs_skipped  = 0;
    const auto   wall_start    = std::chrono::steady_clock::now();
    const auto   expired       = [&] { return elapsed(wall_start) >= options.time_limit; };
#pragma omp parallel num_threads(threads) \
    reduction(+ : scratch_bytes, workers, init_seconds, sweeps_done, runs_stopped, runs_skipped)
    {
        Trajectory<Matrix, StateType, Policy> trajectory(matrix, options.t_start, factor);
        scratch_bytes += trajectory.memory_bytes();
        workers += 1;
#pragma omp for schedule(static)
        for (size_t run = 0; run < options.num_runs; ++run)
        {
            if (expired())
            {
                runs_skipped += 1;
                continue;
            }
            const auto start = std::chrono::steady_clock::now();
            trajectory.initialize(options.seed, options.run_start + run, initial ? initial + run * n : nullptr);
            init_seconds += elapsed(start);
            on_sample(run, size_t(0), trajectory.state());
            size_t sweep = 0;
            for (; sweep < options.num_sweeps && !(sweep % check_every == 0 && expired()); ++sweep)
            {
                trajectory.step();
                on_sample(run, sweep + 1, trajectory.state());
            }
            sweeps_done += sweep;
            runs_stopped += sweep < options.num_sweeps;
            on_finish(run, trajectory.state());
        }
    }
    return {matrix.memory_bytes() + scratch_bytes, elapsed(wall_start), init_seconds, workers, sweeps_done,
            runs_stopped, runs_skipped};
}
}  // namespace qs::annealer
