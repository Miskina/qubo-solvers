#include <concepts>
#include <iostream>
#ifdef __linux__
#include <fstream>
#include <mapped_trace.hpp>
#endif

#include <energy.hpp>
#include <problem.hpp>
#include <annealer/solver.hpp>
using namespace qs;
using namespace qs::annealer;
using namespace qs::experiment;
static_assert(QuboMatrix<CSRMatrix<float>>);
static_assert(SegmentedMatrix<DenseMatrix<float>>);
static_assert(SegmentedMatrix<BlockedMatrix<double>>);
static_assert(!SegmentedMatrix<CSRMatrix<double>>);
static_assert(IndexedRowMatrix<CSRMatrix<double>>);

static_assert(DeltaUpdater<UpdatePolicy<MultiplyAdd::separate>, float>);
static_assert(DeltaUpdater<UpdatePolicy<MultiplyAdd::fused>, double>);
static_assert(AnnealingPolicy<KernelPolicy<>>);
static_assert(!AnnealingPolicy<UpdatePolicy<MultiplyAdd::separate>>);
static_assert(!AnnealingPolicy<int>);
static_assert(
    std::same_as<KernelPolicy<>::access_type, qs::detail::NeighborAccess>);
static_assert(std::same_as<KernelPolicy<Traversal::row_access>::access_type,
                           qs::detail::SegmentedAccess>);

struct ThrowingUpdater
{
    template <std::floating_point Real>
    static Real apply_update(Real, Real, int);
};

struct RuntimeTraversalPolicy : KernelPolicy<>
{
    static inline Traversal traversal = Traversal::visitor;
};

static_assert(!DeltaUpdater<ThrowingUpdater, double>);
static_assert(!AnnealingPolicy<RuntimeTraversalPolicy>);
static_assert(!AnnealingPolicy<KernelPolicy<static_cast<Traversal>(99)>>);

// Both optional capabilities are present: segmented access must win.
class HybridMatrix : public TriangleMatrix<double>
{
   public:
    enum class Access
    {
        neighbor,
        triangular,
        segmented
    };

    HybridMatrix() : TriangleMatrix<double>({0, 0, 0}, {1, 2, 3})
    {
    }

    template <class F>
    void neighbors(size_t i, F&& visit) const
    {
        m_access = Access::neighbor;
        TriangleMatrix<double>::neighbors(i, visit);
    }

    std::span<const double> lower_row(size_t i) const noexcept
    {
        m_access = Access::triangular;
        return TriangleMatrix<double>::lower_row(i);
    }

    template <class F>
    void row_segments(size_t i, F&& visit) const
    {
        m_access = Access::segmented;
        TriangleMatrix<double>::neighbors(i,
                                          [&](size_t j, double c)
                                          {
                                              visit(&c, 1, j, 1);
                                          });
    }

    Access access() const noexcept
    {
        return m_access;
    }

   private:
    mutable Access m_access = Access::neighbor;
};

static_assert(TriangularRowMatrix<HybridMatrix>);
static_assert(SegmentedMatrix<HybridMatrix>);

void check_access_priority()
{
    HybridMatrix matrix;
    ByteState    state(3);
    state.toggle(0);
    state.toggle(2);
    auto check_mode = [&]<AnnealingPolicy Policy>()
    {
        std::vector<double> delta(3, 0);
        update_deltas<Policy>(matrix, 1, 1, state, std::span<double>(delta));
        QS_ASSERT(delta == std::vector<double>({-1, 0, -3}),
                        "Hybrid update arithmetic mismatch");
        QS_ASSERT(
            matrix.access() == (Policy::traversal == Traversal::visitor
                                    ? HybridMatrix::Access::neighbor
                                    : HybridMatrix::Access::segmented),
            "Hybrid update access priority mismatch");
        const double field = local_field<Policy>(matrix, 1, state);
        QS_ASSERT(field == 4, "Hybrid local field mismatch");
        QS_ASSERT(
            matrix.access() == (Policy::traversal == Traversal::visitor
                                    ? HybridMatrix::Access::neighbor
                                    : HybridMatrix::Access::segmented),
            "Hybrid local field access priority mismatch");
    };
    check_mode.template operator()<KernelPolicy<>>();
    check_mode.template
    operator()<KernelPolicy<Traversal::visitor, MultiplyAdd::fused>>();
    check_mode.template operator()<KernelPolicy<Traversal::row_access>>();
    check_mode.template
    operator()<KernelPolicy<Traversal::row_access, MultiplyAdd::fused>>();
}

template <std::floating_point Real, State StateType>
void check_reassociated_fields()
{
    const Real large =
        std::ldexp(Real(1), std::numeric_limits<Real>::digits + 2);
    StateType state(3);
    state.toggle(0);
    state.toggle(1);
    Problem<Real> problem{
        {0,     0, -large},
        {0, large,      1}
    };
    auto verify = [&](const auto& matrix)
    {
        const Real baseline = local_field<KernelPolicy<>>(matrix, 2, state);
        const Real exact =
            local_field<KernelPolicy<Traversal::row_access>>(matrix, 2, state);
        QS_ASSERT(baseline == Real(0) && exact == baseline,
                        "Field unexpectedly retained bias-first accumulation");
    };
    verify(TriangleMatrix<Real>(problem.biases, problem.pairs));
    verify(full_matrix(problem));
    verify(BlockedMatrix<Real>(problem.biases, problem.pairs, 32));
    verify(BlockedMatrix<Real>(problem.biases, problem.pairs, 64));
    verify(csr_matrix(problem));

    Problem<Real> zero_problem{
        {0, 0, -Real(0)},
        {0, 0,        0}
    };
    auto verify_zero = [&](const auto& matrix)
    {
        const Real baseline = local_field<KernelPolicy<>>(matrix, 2, state);
        const Real exact =
            local_field<KernelPolicy<Traversal::row_access>>(matrix, 2, state);
        QS_ASSERT(baseline == Real(0) && exact == Real(0),
                        "Zero coefficients changed the mathematical field");
    };
    verify_zero(TriangleMatrix<Real>(zero_problem.biases, zero_problem.pairs));
    verify_zero(full_matrix(zero_problem));
    verify_zero(
        BlockedMatrix<Real>(zero_problem.biases, zero_problem.pairs, 32));
    verify_zero(
        BlockedMatrix<Real>(zero_problem.biases, zero_problem.pairs, 64));
    verify_zero(csr_matrix(zero_problem));
}

template <std::floating_point Real, State StateType>
void check(size_t n, bool fractional, double density)
{
    const auto           problem = generate<Real>(n, 419, fractional, density);
    TriangleMatrix<Real> reference(problem.biases, problem.pairs);
    Options              options;
    options.num_runs   = 3;
    options.num_sweeps = 17;
    options.run_start  = 9;
    std::vector<double>  expected(18 * 3);
    std::vector<double>  trace(18 * 3);
    std::vector<uint8_t> expected_bits(n * 3);
    std::vector<uint8_t> bits(n * 3);
    auto                 baseline_energy =
        [&](size_t run, size_t step, const StateType& state) noexcept
    {
        expected[step * options.num_runs + run] =
            compute_energy(reference, state);
    };
    auto baseline_bits = [&](size_t run, const StateType& state) noexcept
    {
        for (size_t i = 0; i < n; ++i)
        {
            expected_bits[run * n + i] = state.get(i);
        }
    };
    anneal<decltype(reference), StateType>(reference, options, baseline_energy,
                                           baseline_bits);
    auto verify = [&]<AnnealingPolicy Policy>(const auto& matrix)
    {
        auto energy =
            [&](size_t run, size_t step, const StateType& state) noexcept
        {
            trace[step * options.num_runs + run] =
                compute_energy(matrix, state);
        };
        auto finish = [&](size_t run, const StateType& state) noexcept
        {
            for (size_t i = 0; i < n; ++i)
            {
                bits[run * n + i] = state.get(i);
            }
        };
        using Matrix = std::remove_cvref_t<decltype(matrix)>;
        anneal<Matrix, StateType, Policy>(matrix, options, energy, finish);
        if (!fractional)
        {
            QS_ASSERT(trace == expected && bits == expected_bits,
                            "Exactly representable update mismatch");
        }
        const auto unsplit_trace = trace;
        const auto unsplit_bits  = bits;
        for (size_t offset : {size_t(0), size_t(1)})
        {
            Options part = options;
            part.run_start += offset;
            part.num_runs = offset == 0 ? 1 : 2;
            auto part_energy =
                [&](size_t run, size_t step, const StateType& state) noexcept
            {
                trace[step * options.num_runs + offset + run] =
                    compute_energy(matrix, state);
            };
            auto part_finish = [&](size_t run, const StateType& state) noexcept
            {
                for (size_t i = 0; i < n; ++i)
                {
                    bits[(offset + run) * n + i] = state.get(i);
                }
            };
            anneal<Matrix, StateType, Policy>(matrix, part, part_energy,
                                              part_finish);
        }
        QS_ASSERT(trace == unsplit_trace && bits == unsplit_bits,
                        "Batch splitting changed variant");
        for (size_t run = 0; run < options.num_runs; ++run)
        {
            double direct = 0;
            for (size_t i = 0; i < n; ++i)
            {
                if (bits[run * n + i])
                {
                    direct += double(problem.biases[i]);
                }
            }
            for (size_t i = 1; i < n; ++i)
            {
                for (size_t j = 0; j < i; ++j)
                {
                    if (bits[run * n + i] && bits[run * n + j])
                    {
                        direct += double(problem.pairs[i * (i - 1) / 2 + j]);
                    }
                }
            }
            QS_ASSERT(
                direct == trace[options.num_sweeps * options.num_runs + run],
                "Incorrect final objective");
        }
#ifdef _OPENMP
        const auto one_thread_trace = trace;
        const auto one_thread_bits  = bits;
        options.threads             = 2;
        anneal<Matrix, StateType, Policy>(matrix, options, energy, finish);
        QS_ASSERT(trace == one_thread_trace && bits == one_thread_bits,
                        "Thread count changed variant");
        options.threads = 1;
#endif
    };
    auto check_matrix = [&](const auto& matrix)
    {
        verify.template operator()<KernelPolicy<>>(matrix);
        verify.template
        operator()<KernelPolicy<Traversal::visitor, MultiplyAdd::fused>>(
            matrix);
        verify.template operator()<KernelPolicy<Traversal::row_access>>(matrix);
        verify.template
        operator()<KernelPolicy<Traversal::row_access, MultiplyAdd::fused>>(
            matrix);
    };
    check_matrix(reference);
    check_matrix(full_matrix(problem));
    check_matrix(BlockedMatrix<Real>(problem.biases, problem.pairs, 32));
    check_matrix(BlockedMatrix<Real>(problem.biases, problem.pairs, 64));
    check_matrix(csr_matrix(problem));
}

template <std::floating_point Real>
void check_update_policies()
{
    // Unequal operands catch swapped FMA arguments as well as missing stores.
    constexpr Real delta       = Real(3);
    constexpr Real coefficient = Real(2);
    for (int direction : {-1, 1})
    {
        const Real expected = delta + coefficient * Real(direction);
        QS_ASSERT(UpdatePolicy<MultiplyAdd::separate>::apply_update(
                            delta, coefficient, direction) == expected,
                        "Separate update policy changed arithmetic");
        QS_ASSERT(UpdatePolicy<MultiplyAdd::fused>::apply_update(
                            delta, coefficient, direction) == expected,
                        "Fused update policy uses incorrect operands");
    }
}

void check_zero_diagonal_and_indexed_entries()
{
    DenseMatrix<double> dense({1, 2}, {99, 3, 3, 99});
    size_t              segments = 0;
    dense.row_segments(
        0,
        [&](const double* values, size_t count, size_t first, size_t stride)
        {
            ++segments;
            QS_ASSERT(
                count == 2 && first == 0 && stride == 1 && values[0] == 0,
                "Full dense must expose one row with a zero diagonal");
        });
    QS_ASSERT(segments == 1, "Full dense row was split");
    ByteState state(2);
    state.toggle(0);
    QS_ASSERT(
        local_field<KernelPolicy<Traversal::row_access>>(dense, 0, state) == 1,
        "Dense diagonal leaked into local field");
    CSRMatrix<double>   csr({-0.0, 0}, {0, 0}, {0, 1, 2}, {1, 0});
    std::vector<double> delta{-0.0, -0.0};
    update_deltas<KernelPolicy<Traversal::row_access>>(
        csr, 0, 1, state, std::span<double>(delta));
    QS_ASSERT(std::signbit(delta[1]),
                    "Zero CSR entry changed delta sign");
    QS_ASSERT(
        local_field<KernelPolicy<Traversal::row_access>>(csr, 0, state) == 0,
        "Zero CSR entry changed the field");
}

int main()
{
    check_access_priority();
    check_update_policies<float>();
    check_update_policies<double>();
    check_zero_diagonal_and_indexed_entries();
    check_reassociated_fields<float, ByteState>();
    check_reassociated_fields<float, PackedState>();
    check_reassociated_fields<double, ByteState>();
    check_reassociated_fields<double, PackedState>();
    for (size_t n : {1, 2, 31, 32, 33, 63, 64, 65, 127})
    {
        for (bool fractional : {false, true})
        {
            for (double density : {0., .1, 1.})
            {
                check<float, PackedState>(n, fractional, density);
                check<float, ByteState>(n, fractional, density);
                check<double, PackedState>(n, fractional, density);
                check<double, ByteState>(n, fractional, density);
            }
        }
    }
#ifdef __linux__
    char folder[] = "/tmp/annealer-mapping-XXXXXX";
    QS_ASSERT(mkdtemp(folder), "Cannot create mapping test folder");
    const std::string path = std::string(folder) + "/trace.npy";
    {
        const auto            problem = generate<float>(3, 12);
        TriangleMatrix<float> matrix(problem.biases, problem.pairs);
        Options               options;
        options.num_runs   = 2;
        options.num_sweeps = 4;
        std::vector<double> reference(10);
        auto record = [&](size_t run, size_t step, const auto& state) noexcept
        {
            reference[step * 2 + run] = compute_energy(matrix, state);
        };
        anneal(matrix, options, record);
        MappedTrace mapping(path, 5, 2);
        auto log_disk = [&](size_t run, size_t step, const auto& state) noexcept
        {
            mapping.data()[step * 2 + run] = compute_energy(matrix, state);
        };
        anneal<TriangleMatrix<float>, PackedState,
               KernelPolicy<Traversal::row_access>>(matrix, options, log_disk);
        mapping.flush();
        std::ifstream input(path, std::ios::binary);
        unsigned char prefix[10];
        input.read(reinterpret_cast<char*>(prefix), 10);
        QS_ASSERT(input.good() && prefix[0] == 0x93 && prefix[1] == 'N' &&
                            prefix[6] == 1 && prefix[7] == 0,
                        "Invalid NPY prefix");
        const size_t length = size_t(prefix[8]) + size_t(prefix[9]) * 256;
        std::string  header(length, ' ');
        input.read(header.data(), length);
        QS_ASSERT(header.find("'<f8'") != std::string::npos &&
                            header.find("(5, 2)") != std::string::npos &&
                            header.find("False") != std::string::npos,
                        "Invalid NPY metadata");
        std::vector<double> loaded(10);
        input.read(reinterpret_cast<char*>(loaded.data()),
                   loaded.size() * sizeof(double));
        QS_ASSERT(input.good() && loaded == reference,
                        "Persisted NPY trace does not match RAM trace");
    }
    QS_ASSERT(unlink(path.c_str()) == 0 && rmdir(folder) == 0,
                    "Cannot remove mapping test artifacts");
#endif
    std::cout << "Exact SIMD/layout, relaxed objective, state and thread "
                 "checks passed\n";
}
