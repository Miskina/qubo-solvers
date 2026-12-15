#pragma once
// Diversification-driven tabu search, D2TS (Glover, Lu, Hao 2010, "Diversification-driven tabu search for unconstrained
// binary quadratic problems", 4OR 8, 239-253), stopped by a number of moves.
//
// Objective E(x) = sum_i b_i x_i + sum_{i<j} c_ij x_i x_j over x in {0,1}^n, minimised, in the annealer's matrix layouts
// (pair coefficients c_ij = 2 S_ij of the symmetric zero-diagonal normal form). The flip gain of i is
// delta_i = (1 - 2 x_i) (b_i + sum_j c_ij x_j), the change of E when i flips.
//
// A run alternates two phases:
//   tabu search (section 2.2)   every move flips, among the variables that are not tabu, plus the tabu ones whose flip
//                               would beat the round's best state (aspiration), one with the smallest gain (uphill if
//                               every gain is positive), ties uniformly at random. The flipped variable is tabu for the
//                               next `tenure` + rand(1..tenure_random) moves (tenure_random 0: no random part). The round ends after `stall_limit` moves
//                               that did not improve its best state.
//   diversification (2.3)       the round's best state enters the elite memory if it is new and the memory holds fewer
//                               than `elite_size` states, or if it beats the worst one, which it replaces. The next round
//                               starts from a uniformly drawn elite state with `perturb` distinct variables flipped. With
//                               the variables ranked by e_i (r - e_i) / r^2 + frequency_weight (1 - f_i / max f), highest
//                               first (e_i: elite states with x_i = 1, r: elite states, f_i: flips of i in this run's
//                               moves), rank j is drawn with probability proportional to j^-rank_exponent. Not a move.
// A run's result is the best state of all its rounds.
//
// Where the paper leaves a detail open: "the current best solution" of the aspiration and of the cutoff is the round's
// (Algorithm 1 starts a new TabuSearch(S0)); the tabu list is empty at the start of a round; equal scores are ranked in
// random order; selected variables are flipped (the text also says "assigned a value 0 or 1"); the tenure is at most
// n - 1, so that some variable is always free (only n <= 10 is affected).
//
// Nothing depends on the total number of moves, so the run of N moves is the first N moves of every longer run with
// the same seed. Randomness: one PCG32 stream per run, seeded as the annealer's (child_seed(master, run id), run
// id), used in this order: the start state (n draws, also when an initial state replaces it), per move the tie break and
// the tenure, per restart the elite state, the order of equal scores and the ranks. The summation order is the same for every layout, so dense and CSR storage of one matrix give
// bitwise the same run.
//
// Incremental energies drift for non-integer coefficients, so "improves" and "beats" mean "is lower by more than a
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
    size_t   tenure           = 0;    // moves a flipped variable stays tabu: this plus rand(1..tenure_random)
    size_t   tenure_random    = 0;    // 0: no random part
    uint64_t stall_limit      = 1;    // moves without an improvement that end a round
    size_t   perturb          = 1;    // variables flipped at a restart
    size_t   elite_size       = 8;    // states in the elite memory
    double   frequency_weight = 0.3;  // weight of seldom flipped variables in the score
    double   rank_exponent    = 1.2;  // how strongly high scores are preferred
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
    size_t tenure     = 0;      // moves it stays tabu
    bool   aspiration = false;  // the variable was tabu (its flip beats the round's best state)
    bool   improved   = false;  // a new best state of the round
    bool   restarted  = false;  // the move ended the round
};

// The state of one run, reinitialized for every run a thread owns. step() is one move.
template <QuboMatrix Matrix>
class Search
{
    using Real = typename Matrix::real_type;

    struct Elite
    {
        ByteState state;
        double    energy;
    };

   public:
    Search(const Matrix& matrix, Settings settings, double tolerance)
        : m_matrix(matrix),
          m_settings(settings),
          m_tolerance(tolerance),
          m_state(matrix.num_variables()),
          m_round_best(matrix.num_variables()),
          m_best(matrix.num_variables()),
          m_delta(matrix.num_variables()),
          m_tabu_until(matrix.num_variables(), -1),
          m_flips(matrix.num_variables()),
          m_order(matrix.num_variables()),
          m_score(matrix.num_variables()),
          m_rank_weight(matrix.num_variables())
    {
        m_ties.reserve(matrix.num_variables());
        m_elite.reserve(settings.elite_size);
        double sum = 0;
        for (size_t j = 0; j < size(); ++j)
        {
            sum += std::pow(double(j + 1), -settings.rank_exponent);
            m_rank_weight[j] = sum;
        }
    }

    void initialize(uint64_t master_seed, uint64_t run_id, const uint8_t* initial)
    {
        start_run(m_rng, m_state, size(), master_seed, run_id, initial);
        std::fill(m_flips.begin(), m_flips.end(), 0);
        m_elite.clear();
        m_moves = m_restarts = 0;
        start_round();
        m_best        = m_state;
        m_best_energy = m_energy;
    }

    // One move; the record is for inspection (the tests), the search ignores it.
    Move step()
    {
        const auto   index  = int64_t(m_moves);
        const double target = m_round_energy - m_tolerance;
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
        Move result;
        result.variable   = m_ties.size() == 1 ? m_ties[0] : m_ties[draw(m_ties.size())];
        result.aspiration = m_tabu_until[result.variable] >= index;
        result.tenure     = m_settings.tenure + (m_settings.tenure_random ? 1 + draw(m_settings.tenure_random) : 0);
        result.tenure     = std::min(result.tenure, size() - 1);
        flip(result.variable);
        ++m_flips[result.variable];
        m_tabu_until[result.variable] = index + int64_t(result.tenure);
        ++m_moves;
        if (m_energy < target)
        {
            m_round_best    = m_state;
            m_round_energy  = m_energy;
            m_round_dirty   = true;
            m_stall         = 0;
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

    // E of the run's best state, computed from scratch.
    double best_energy() noexcept
    {
        take_round_best();
        return m_best_energy;
    }

    const ByteState& best_state() noexcept
    {
        take_round_best();
        return m_best;
    }

    const ByteState& state() const noexcept { return m_state; }
    std::span<const Real> gains() const noexcept { return m_delta; }
    double energy() const noexcept { return m_energy; }
    double round_energy() const noexcept { return m_round_energy; }
    const std::vector<Elite>& elite() const noexcept { return m_elite; }
    std::span<const uint64_t> flips() const noexcept { return m_flips; }
    uint64_t moves() const noexcept { return m_moves; }
    uint64_t restarts() const noexcept { return m_restarts; }
    size_t size() const noexcept { return m_matrix.num_variables(); }

    size_t memory_bytes() const noexcept
    {
        return sizeof(*this) + (3 + m_settings.elite_size) * m_state.memory_bytes() + m_delta.capacity() * sizeof(Real) +
               (m_tabu_until.capacity() + m_flips.capacity()) * sizeof(int64_t) +
               (m_ties.capacity() + m_order.capacity()) * sizeof(size_t) +
               (m_score.capacity() + m_rank_weight.capacity()) * sizeof(double);
    }

   private:
    size_t draw(size_t count) noexcept { return pcg32_boundedrand_r(&m_rng, uint32_t(count)); }

    // Gains and energy of m_state from scratch, an empty tabu list, m_state as the round's best state.
    void start_round() noexcept
    {
        for (size_t i = 0; i < size(); ++i)
        {
            m_delta[i] = Real(m_state.spin(i)) * local_field<Policy>(m_matrix, i, m_state);
        }
        m_energy = compute_energy(m_matrix, m_state);
        std::fill(m_tabu_until.begin(), m_tabu_until.end(), -1);
        m_round_best   = m_state;
        m_round_energy = m_energy;
        m_round_dirty  = true;
        m_stall        = 0;
    }

    void flip(size_t i) noexcept
    {
        m_energy += double(m_delta[i]);
        update_deltas<Policy>(m_matrix, i, m_state.spin(i), m_state, std::span<Real>(m_delta));
        m_delta[i] = -m_delta[i];
        m_state.toggle(i);
    }

    // The run's best state, up to date with the round's. Exact energies without a tolerance: within a round they only
    // fall, so when this is called does not matter.
    void take_round_best() noexcept
    {
        if (!m_round_dirty)
        {
            return;
        }
        m_round_exact = compute_energy(m_matrix, m_round_best);
        m_round_dirty = false;
        if (m_round_exact < m_best_energy)
        {
            m_best        = m_round_best;
            m_best_energy = m_round_exact;
        }
    }

    void restart()
    {
        take_round_best();
        remember();
        m_state = m_elite[draw(m_elite.size())].state;
        perturb();
        start_round();
        ++m_restarts;
    }

    // The round's best state into the elite memory (Algorithm 1, lines 7-11 and 19-23).
    void remember()
    {
        for (const Elite& e : m_elite)
        {
            if (e.state == m_round_best)
            {
                return;
            }
        }
        if (m_elite.size() < m_settings.elite_size)
        {
            m_elite.push_back({m_round_best, m_round_exact});
            return;
        }
        const auto worst = std::max_element(m_elite.begin(), m_elite.end(),
                                            [](const Elite& a, const Elite& b) { return a.energy < b.energy; });
        if (m_round_exact < worst->energy - m_tolerance)
        {
            *worst = {m_round_best, m_round_exact};
        }
    }

    // Flips `perturb` distinct variables of m_state, drawn by the rank of their score (equations 3 and 4).
    void perturb()
    {
        const double r         = double(m_elite.size());
        const double max_flips = double(*std::max_element(m_flips.begin(), m_flips.end()));
        for (size_t i = 0; i < size(); ++i)
        {
            double ones = 0;
            for (const Elite& e : m_elite)
            {
                ones += e.state.get(i);
            }
            m_score[i] = ones * (r - ones) / (r * r) + m_settings.frequency_weight * (1 - double(m_flips[i]) / max_flips);
            m_order[i] = i;
        }
        for (size_t k = size() - 1; k > 0; --k)  // shuffled first: equal scores in random order
        {
            std::swap(m_order[k], m_order[draw(k + 1)]);
        }
        std::stable_sort(m_order.begin(), m_order.end(), [&](size_t a, size_t b) { return m_score[a] > m_score[b]; });
        for (size_t flipped = 0; flipped < m_settings.perturb;)
        {
            const double u    = random_uniform(m_rng) * m_rank_weight.back();
            const size_t rank = size_t(std::lower_bound(m_rank_weight.begin(), m_rank_weight.end(), u) - m_rank_weight.begin());
            size_t&      i    = m_order[std::min(rank, size() - 1)];
            if (i != taken)  // drawn before: draw again
            {
                m_state.toggle(i);
                i = taken;
                ++flipped;
            }
        }
    }

    static constexpr size_t taken = std::numeric_limits<size_t>::max();

    const Matrix&         m_matrix;
    Settings              m_settings;
    double                m_tolerance;
    ByteState             m_state;
    ByteState             m_round_best;
    ByteState             m_best;
    std::vector<Real>     m_delta;
    std::vector<int64_t>  m_tabu_until;  // tabu while the move index is at most this
    std::vector<uint64_t> m_flips;       // moves that flipped the variable, in the run
    std::vector<Elite>    m_elite;
    std::vector<size_t>   m_ties;
    std::vector<size_t>   m_order;
    std::vector<double>   m_score;
    std::vector<double>   m_rank_weight;  // cumulative j^-rank_exponent
    pcg32_random_t        m_rng{};
    double                m_energy       = 0;  // incremental: drifts until the next round
    double                m_round_energy = 0;  // incremental
    double                m_round_exact  = 0;  // of m_round_best, unless m_round_dirty
    double                m_best_energy  = 0;  // exact
    bool                  m_round_dirty  = true;
    uint64_t              m_moves        = 0;
    uint64_t              m_restarts     = 0;
    uint64_t              m_stall        = 0;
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
    QS_ASSERT(options.settings.elite_size > 0, "elite_size must be positive");
    validate_matrix(matrix);
}

// Runs num_runs searches of num_moves moves. on_move(run, moves, search) after the start and
// every move; on_finish(run, search) once per run that started: its best state, moves() (below num_moves when the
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
