#include <energy.hpp>
#include <iostream>
#include <matrices/triangle.hpp>
#include <annealer/solver.hpp>
using namespace qs;
using namespace qs::annealer;
static_assert(build_info().starts_with("C++20;"));
template <class T>
concept MatrixScalar = requires { typename TriangleMatrix<T>; };
static_assert(MatrixScalar<float>);
static_assert(MatrixScalar<double>);
static_assert(!MatrixScalar<int>);
static_assert(QuboMatrix<TriangleMatrix<float>>);
static_assert(TriangularRowMatrix<TriangleMatrix<double>>);
static_assert(!SegmentedMatrix<TriangleMatrix<float>>);
static_assert(!QuboMatrix<int>);
static_assert(State<PackedState>);
static_assert(State<ByteState>);
static_assert(!State<int>);
static_assert(SampleCallback<NoOp, PackedState>);
static_assert(FinishCallback<NoOp, PackedState>);
static_assert(!CallbackFor<int, size_t, double>);
static_assert(!CallbackFor<decltype([](size_t, size_t, double) {}), size_t,
                           size_t, double>);

// Lower-neighbor traversal is used by validation and energy evaluation, but
// not by the incremental sweep. Count it to detect hidden energy work.
class CountingMatrix : public TriangleMatrix<double>
{
   public:
    using TriangleMatrix<double>::TriangleMatrix;

    template <class Visitor>
    void lower_neighbors(size_t i, Visitor visitor) const
    {
        ++m_lower_visits;
        TriangleMatrix<double>::lower_neighbors(i, visitor);
    }

    size_t lower_visits() const noexcept
    {
        return m_lower_visits;
    }

   private:
    mutable size_t m_lower_visits = 0;
};

int main()
{
    pcg32_random_t rng;
    pcg32_srandom_r(&rng, 42, 54);
    for (uint32_t expected : {0xa15c02b7U, 0x7b47f409U, 0xba1d3330U,
                              0x83d2f293U, 0xbfa4784bU, 0xcbed606eU})
    {
        QS_ASSERT(pcg32_random_r(&rng) == expected, "PCG mismatch");
    }
    for (size_t num_variables : {1, 2, 63, 64, 65})
    {
        std::vector<double> coefficients(triangle_size(num_variables));
        for (size_t i = 0; i < coefficients.size(); ++i)
        {
            coefficients[i] = int(i % 9) - 4;
        }
        TriangleMatrix<double> matrix(std::vector<double>(num_variables, -1),
                                      std::move(coefficients));
        Options                options;
        options.num_runs   = 3;
        options.num_sweeps = 30;
        std::vector<double>  trace1(31 * 3);
        std::vector<double>  trace2(31 * 3);
        std::vector<double>  final1(3);
        std::vector<double>  final2(3);
        std::vector<uint8_t> states1(3 * num_variables);
        std::vector<uint8_t> states2(3 * num_variables);
        auto                 energy_sink = [&](std::vector<double>& trace)
        {
            return [&trace, &matrix, num_runs = options.num_runs](
                       size_t run, size_t step, const auto& state) noexcept
            {
                trace[step * num_runs + run] = compute_energy(matrix, state);
            };
        };
        auto final_sink =
            [&](std::vector<double>& final, std::vector<uint8_t>& states)
        {
            return [&final, &states, &matrix, num_variables](
                       size_t run, const auto& state) noexcept
            {
                final[run] = compute_energy(matrix, state);
                for (size_t i = 0; i < num_variables; ++i)
                {
                    states[run * num_variables + i] = state.get(i);
                }
            };
        };
        anneal<TriangleMatrix<double>, PackedState>(
            matrix, options, energy_sink(trace1), final_sink(final1, states1));
        anneal<TriangleMatrix<double>, ByteState>(
            matrix, options, energy_sink(trace2), final_sink(final2, states2));
        QS_ASSERT(trace1 == trace2 && states1 == states2,
                        "Storage changed trajectories");
        anneal(matrix, options, NO_OP, final_sink(final2, states2));
        QS_ASSERT(final1 == final2 && states1 == states2,
                        "Tracing changed final outputs");
        // Both hooks are optional; a no-output run must also compile and run.
        anneal(matrix, options);
        // A trace-only consumer does not need a final-output callback.
        anneal(matrix, options, energy_sink(trace2));
        QS_ASSERT(trace1 == trace2, "Trace-only callback mismatch");
#ifdef _OPENMP
        options.threads = 2;
        anneal(matrix, options, energy_sink(trace2),
               final_sink(final2, states2));
        QS_ASSERT(trace1 == trace2 && states1 == states2,
                        "Threads changed trajectories");
#endif
    }
    CountingMatrix counted({-1, -2, -3}, {2, 4, 6});
    Options        options;
    options.num_runs   = 2;
    options.num_sweeps = 4;
    anneal(counted, options);
    QS_ASSERT(counted.lower_visits() == counted.num_variables(),
                    "NO_OP run performed hidden energy evaluations");
    size_t     samples      = 0;
    size_t     finished     = 0;
    const auto sample_state = [&](size_t, size_t, const auto& state) noexcept
    {
        (void)state.get(0);
        ++samples;
    };
    const auto finish_state = [&](size_t, const auto& state) noexcept
    {
        (void)state.get(0);
        ++finished;
    };
    anneal(counted, options, sample_state, finish_state);
    QS_ASSERT(samples == options.num_runs * (options.num_sweeps + 1) &&
                        finished == options.num_runs,
                    "State callback event count mismatch");
    QS_ASSERT(counted.lower_visits() == 2 * counted.num_variables(),
                    "State-only callbacks caused hidden energy evaluation");
    TriangleMatrix<double> byte_matrix({-1, -2, -3}, {2, 4, 6});
    std::vector<uint8_t>   initial_states(options.num_runs * 3, 1);
    const auto             original_initial = initial_states;
    std::vector<uint8_t>   final_states(options.num_runs * 3);
    auto                   check_initial =
        [&](size_t run, size_t step, const ByteState& state) noexcept
    {
        if (step == 0)
        {
            for (size_t i = 0; i < 3; ++i)
            {
                QS_ASSERT(state.get(i) == initial_states[run * 3 + i],
                                "Initial state was not copied into scratch");
            }
        }
    };
    auto save_final = [&](size_t run, const ByteState& state) noexcept
    {
        for (size_t i = 0; i < 3; ++i)
        {
            final_states[run * 3 + i] = state.get(i);
        }
    };
    anneal<TriangleMatrix<double>, ByteState>(
        byte_matrix, options, check_initial, save_final, initial_states.data());
    QS_ASSERT(initial_states == original_initial,
                    "Annealing mutated the input states");
    std::cout << "Native PCG, typed state/matrix, and function tests passed\n";
}
