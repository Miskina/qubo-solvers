#pragma once
// One-flip tabu search with restarts, stopped by a number of moves (TABU_SOLVER_SPEC.md, section 2).
//
// Objective E(x) = sum_i b_i x_i + sum_{i<j} c_ij x_i x_j over x in {0,1}^n, in the annealer's matrix layouts (pair
// coefficients c_ij = 2 S_ij of the symmetric zero-diagonal normal form). The flip gain of i is
// delta_i = (1 - 2 x_i) (b_i + sum_j c_ij x_j), the change of E when i flips.
//
// A move: among the variables that are not tabu, plus the tabu ones whose flip would beat the incumbent
// (aspiration), flip one with the smallest gain (uphill if every gain is positive), ties uniformly at random;
// the flipped variable is tabu for the next `tenure` moves. After `stall_limit` moves without a new incumbent the
// run restarts from the incumbent with `perturb` distinct variables flipped (uniformly), gains and energy recomputed
// from scratch, the tabu list cleared; a restart is not a move. A run's result is its incumbent.
//
// Nothing depends on the total number of moves, so the run of N moves is the first N moves of every longer run with
// the same seed. Randomness: one PCG32 stream per run, seeded as the annealer's (child_seed(master, run id), run
// id), used in this order: the start state (n draws, also when an initial state replaces it), tie breaks, restart
// perturbations. The summation order is the same for every layout, so dense and CSR storage of one matrix give
// bitwise the same run.
//
// Incremental energies drift for non-integer coefficients, so "beats the incumbent" means "is lower by more than a
// tolerance": `tolerance` = relative_tolerance<Real> * the largest possible |gain| (improvement_scale). Integer
// coefficients in float64 are exact far beyond that tolerance.
#include <algorithm>
#include <callbacks.hpp>
#include <chrono>
#include <cmath>
#include <concepts>
#include <core.hpp>
#include <cstdint>
#include <energy.hpp>
#include <kernel_policy.hpp>
#include <limits>
#include <matrices/core.hpp>
#include <runs.hpp>
#include <span>
#include <state.hpp>
#include <type_traits>
#include <updates.hpp>
#include <vector>

namespace qs::tabu
{
// Neighbour visitors in ascending order for every layout: the same arithmetic, so the same run, dense or CSR.
using Policy = KernelPolicy<>;

struct Settings
{
    size_t   tenure      = 0;  // moves a flipped variable stays tabu
    uint64_t stall_limit = 1;  // moves without a new incumbent before a restart
    size_t   perturb     = 1;  // variables flipped at a restart
};

template <std::floating_point Real>
constexpr double relative_tolerance = std::is_same_v<Real, float> ? 1e-4 : 1e-10;

// max_i |b_i| + sum_j |c_ij|: a bound on every |gain|.
template <QuboMatrix Matrix>
double improvement_scale(const Matrix& matrix)
{
    double scale = 0;
    for (size_t i = 0; i < matrix.num_variables(); ++i)
    {
        double row = std::abs(double(matrix.bias(i)));
        matrix.neighbors(i, [&](size_t, auto c) { row += std::abs(double(c)); });
        scale = std::max(scale, row);
    }
    return scale;
}

// The margin by which a flip must beat the incumbent to count as an improvement.
template <QuboMatrix Matrix>
double tolerance(const Matrix& matrix)
{
    return relative_tolerance<typename Matrix::real_type> * improvement_scale(matrix);
}

struct Move
{
    size_t variable   = 0;
    bool   aspiration = false;  // the variable was tabu (its flip beats the incumbent)
    bool   improved   = false;  // a new incumbent
    bool   restarted  = false;  // the move ended the stall: a restart followed it
};

// The state of one run, reinitialized for every run a thread owns. step() is one move.
template <QuboMatrix Matrix>
class Search
{
    using Real = typename Matrix::real_type;

   public:
    Search(const Matrix& matrix, Settings settings, double tolerance)
        : m_matrix(matrix),
          m_settings(settings),
          m_tolerance(tolerance),
          m_state(matrix.num_variables()),
          m_best(matrix.num_variables()),
          m_delta(matrix.num_variables()),
          m_tabu_until(matrix.num_variables(), -1),
          m_order(matrix.num_variables())
    {
        m_ties.reserve(matrix.num_variables());
    }

    void initialize(uint64_t master_seed, uint64_t run_id, const uint8_t* initial)
    {
        start_run(m_rng, m_state, size(), master_seed, run_id, initial);
        recompute();
        std::fill(m_tabu_until.begin(), m_tabu_until.end(), -1);
        m_best        = m_state;
        m_best_energy = m_energy;
        m_best_dirty  = true;
        m_moves = m_restarts = m_stall = 0;
    }

    // One move; the record is for inspection (the tests), the search ignores it.
    Move step()
    {
        const auto   index  = int64_t(m_moves);
        const double target = m_best_energy - m_tolerance;
        Real         lowest = std::numeric_limits<Real>::infinity();
        m_ties.clear();
        for (size_t i = 0; i < size(); ++i)
        {
            const Real gain = m_delta[i];
            if (m_tabu_until[i] >= index && !(m_energy + double(gain) < target))
            {
                continue;
            }
            if (gain < lowest)
            {
                lowest = gain;
                m_ties.clear();
                m_ties.push_back(i);
            }
            else if (gain == lowest)
            {
                m_ties.push_back(i);
            }
        }
        QS_ASSERT(!m_ties.empty(), "No admissible move (tenure must be below n)");
        const size_t i =
            m_ties.size() == 1 ? m_ties[0] : m_ties[pcg32_boundedrand_r(&m_rng, uint32_t(m_ties.size()))];
        Move result;
        result.variable   = i;
        result.aspiration = m_tabu_until[i] >= index;
        flip(i);
        m_tabu_until[i] = index + int64_t(m_settings.tenure);
        ++m_moves;
        if (m_energy < target)
        {
            m_best        = m_state;
            m_best_energy = m_energy;
            m_best_dirty  = true;
            m_stall       = 0;
            result.improved = true;
        }
        else if (++m_stall >= m_settings.stall_limit)
        {
            restart();
            result.restarted = true;
        }
#ifndef NDEBUG
        if (m_moves % 1024 == 0)
        {
            const double exact = compute_energy(m_matrix, m_state);
            QS_ASSERT(std::abs(m_energy - exact) <= 1e4 * m_tolerance + 1e-9 * (1 + std::abs(exact)),
                      "Incremental energy drifted");
        }
#endif
        return result;
    }

    // E of the incumbent, recomputed from scratch (cached until the incumbent changes).
    double best_energy() noexcept
    {
        if (m_best_dirty)
        {
            m_best_exact = compute_energy(m_matrix, m_best);
            m_best_dirty = false;
        }
        return m_best_exact;
    }

    const ByteState& best_state() const noexcept { return m_best; }
    const ByteState& state() const noexcept { return m_state; }
    std::span<const Real> gains() const noexcept { return m_delta; }
    double energy() const noexcept { return m_energy; }
    uint64_t moves() const noexcept { return m_moves; }
    uint64_t restarts() const noexcept { return m_restarts; }
    size_t size() const noexcept { return m_matrix.num_variables(); }

    size_t memory_bytes() const noexcept
    {
        return sizeof(*this) + m_state.memory_bytes() + m_best.memory_bytes() + m_delta.capacity() * sizeof(Real) +
               m_tabu_until.capacity() * sizeof(int64_t) +
               (m_ties.capacity() + m_order.capacity()) * sizeof(size_t);
    }

   private:
    void recompute() noexcept
    {
        for (size_t i = 0; i < size(); ++i)
        {
            m_delta[i] = Real(m_state.spin(i)) * local_field<Policy>(m_matrix, i, m_state);
        }
        m_energy = compute_energy(m_matrix, m_state);
    }

    void flip(size_t i) noexcept
    {
        m_energy += double(m_delta[i]);
        update_deltas<Policy>(m_matrix, i, m_state.spin(i), m_state, std::span<Real>(m_delta));
        m_delta[i] = -m_delta[i];
        m_state.toggle(i);
    }

    void restart() noexcept
    {
        m_state = m_best;
        for (size_t k = 0; k < size(); ++k)
        {
            m_order[k] = k;
        }
        for (size_t k = 0; k < m_settings.perturb; ++k)  // partial Fisher-Yates: perturb distinct variables
        {
            const size_t r = k + pcg32_boundedrand_r(&m_rng, uint32_t(size() - k));
            std::swap(m_order[k], m_order[r]);
            m_state.toggle(m_order[k]);
        }
        recompute();
        std::fill(m_tabu_until.begin(), m_tabu_until.end(), -1);
        m_best_energy = best_energy();  // drop the drift of the incumbent's energy
        m_stall       = 0;
        ++m_restarts;
    }

    const Matrix&        m_matrix;
    Settings             m_settings;
    double               m_tolerance;
    ByteState            m_state;
    ByteState            m_best;
    std::vector<Real>    m_delta;
    std::vector<int64_t> m_tabu_until;  // tabu while the move index is at most this
    std::vector<size_t>  m_ties;
    std::vector<size_t>  m_order;
    pcg32_random_t       m_rng{};
    double               m_energy      = 0;
    double               m_best_energy = 0;  // incremental (drifts until the next restart)
    double               m_best_exact  = 0;
    bool                 m_best_dirty  = true;
    uint64_t             m_moves       = 0;
    uint64_t             m_restarts    = 0;
    uint64_t             m_stall       = 0;
};

struct Options : RunOptions
{
    uint64_t num_moves = 1000;
    Settings settings;
};

template <QuboMatrix Matrix>
void validate(const Matrix& matrix, const Options& options)
{
    const size_t n = matrix.num_variables();
    QS_ASSERT(options.settings.tenure < n, "tenure must be below n");
    QS_ASSERT(options.settings.stall_limit > 0, "stall_limit must be positive");
    QS_ASSERT(options.settings.perturb > 0 && options.settings.perturb <= n, "perturb must be in [1, n]");
    validate_matrix(matrix);
}

// Runs num_runs searches of num_moves moves. on_move(run, moves, search) after the start and
// every move; on_finish(run, search) once per run that started: its incumbent, moves() (below num_moves when the
// time limit stopped it) and restarts(). Both MUST support concurrent calls for distinct runs.
template <QuboMatrix Matrix, class OnMove = NoOp, class OnFinish = NoOp>
    requires CallbackFor<OnMove, size_t, uint64_t, Search<Matrix>&> && CallbackFor<OnFinish, size_t, Search<Matrix>&>
RunStats search(const Matrix& matrix, const Options& options, OnMove on_move = NO_OP, OnFinish on_finish = NO_OP,
                const uint8_t* initial = nullptr)
{
    const size_t n = matrix.num_variables();
    validate_runs(options, n);
    validate(matrix, options);
    const double margin = tolerance(matrix);
    [[maybe_unused]] const int threads = int(std::min<size_t>(options.threads, options.num_runs));
    const uint64_t check_every   = std::max<size_t>(1, 1024 / n);
    size_t         scratch_bytes = 0;
    int            workers       = 0;
    double         init_seconds  = 0;
    uint64_t       moves_done    = 0;
    uint64_t       runs_stopped  = 0;
    uint64_t       runs_skipped  = 0;
    const auto     wall_start    = std::chrono::steady_clock::now();
    const auto     expired       = [&] { return elapsed(wall_start) >= options.time_limit; };
#pragma omp parallel num_threads(threads) \
    reduction(+ : scratch_bytes, workers, init_seconds, moves_done, runs_stopped, runs_skipped)
    {
        Search<Matrix> search(matrix, options.settings, margin);
        scratch_bytes += search.memory_bytes();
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
            search.initialize(options.seed, options.run_start + run, initial ? initial + run * n : nullptr);
            init_seconds += elapsed(start);
            on_move(run, uint64_t(0), search);
            while (search.moves() < options.num_moves && !(search.moves() % check_every == 0 && expired()))
            {
                search.step();
                on_move(run, search.moves(), search);
            }
            moves_done += search.moves();
            runs_stopped += search.moves() < options.num_moves;
            on_finish(run, search);
        }
    }
    return {matrix.memory_bytes() + scratch_bytes, elapsed(wall_start), init_seconds, workers, moves_done,
            runs_stopped, runs_skipped};
}
}  // namespace qs::tabu
