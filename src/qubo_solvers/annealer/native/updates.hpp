#pragma once
#include <cmath>
#include <concepts>
#include <kernel_policy.hpp>
#include <matrices/core.hpp>
#include <span>
#include <state.hpp>

namespace annealer
{

template <typename Updater, std::floating_point Real, State StateType>
    requires DeltaUpdater<Updater, Real>
void update_segment(const Real* coefficients, size_t count, size_t first,
                    size_t stride, int8_t spin, const StateType& state,
                    std::span<Real> delta) noexcept
{
#pragma omp simd
    for (size_t k = 0; k < count; ++k)
    {
        const Real c = coefficients[k * stride];
        if (c == Real(0))
        {
            continue;
        }
        const size_t j = first + k;
        delta[j] = Updater::apply_update(delta[j], c, spin * state.spin(j));
    }
}

namespace detail
{
template <typename Updater, QuboMatrix Matrix, State StateType>
    requires DeltaUpdater<Updater, typename Matrix::real_type>
void update_deltas_impl(const Matrix& matrix, size_t i, int8_t spin,
                        const StateType&                      state,
                        std::span<typename Matrix::real_type> delta,
                        NeighborAccess) noexcept
{
    using Real = typename Matrix::real_type;
    matrix.neighbors(i,
                     [&](size_t j, Real c)
                     {
                         delta[j] = Updater::apply_update(delta[j], c,
                                                          spin * state.spin(j));
                     });
}

template <typename Updater, TriangularRowMatrix Matrix, State StateType>
    requires DeltaUpdater<Updater, typename Matrix::real_type>
void update_deltas_impl(const Matrix& matrix, size_t i, int8_t spin,
                        const StateType&                      state,
                        std::span<typename Matrix::real_type> delta,
                        TriangularAccess) noexcept
{
    using Real       = typename Matrix::real_type;
    const auto lower = matrix.lower_row(i);
    update_segment<Updater>(lower.data(), lower.size(), 0, 1, spin, state,
                            delta);
    for (size_t j = i + 1; j < matrix.num_variables(); ++j)
    {
        const Real c = matrix.upper_coefficient(i, j);
        if (c == Real(0))
        {
            continue;
        }
        delta[j] = Updater::apply_update(delta[j], c, spin * state.spin(j));
    }
}

template <typename Updater, IndexedRowMatrix Matrix, State StateType>
    requires DeltaUpdater<Updater, typename Matrix::real_type>
void update_deltas_impl(const Matrix& matrix, size_t i, int8_t spin,
                        const StateType&                      state,
                        std::span<typename Matrix::real_type> delta,
                        IndexedAccess) noexcept
{
    using Real     = typename Matrix::real_type;
    const auto row = matrix.indexed_row(i);
#pragma omp simd
    for (size_t k = 0; k < row.values.size(); ++k)
    {
        const Real c = row.values[k];
        if (c != Real(0))
        {
            const size_t j = row.columns[k];
            delta[j] = Updater::apply_update(delta[j], c, spin * state.spin(j));
        }
    }
}

template <typename Updater, SegmentedMatrix Matrix, State StateType>
    requires DeltaUpdater<Updater, typename Matrix::real_type>
void update_deltas_impl(const Matrix& matrix, size_t i, int8_t spin,
                        const StateType&                      state,
                        std::span<typename Matrix::real_type> delta,
                        SegmentedAccess) noexcept
{
    using Real = typename Matrix::real_type;
    matrix.row_segments(
        i,
        [&](const Real* values, size_t count, size_t first, size_t stride)
        {
            update_segment<Updater>(values, count, first, stride, spin, state,
                                    delta);
        });
}

template <std::floating_point Real, State StateType>
Real reduced_field(const Real* values, size_t count, size_t first,
                   size_t stride, const StateType& state) noexcept
{
    Real sum = 0;
#pragma omp simd reduction(+ : sum)
    for (size_t k = 0; k < count; ++k)
    {
        if (state.get(first + k))
        {
            sum += values[k * stride];
        }
    }
    return sum;
}

template <QuboMatrix Matrix, State StateType>
auto local_field_impl(const Matrix& matrix, size_t i, const StateType& state,
                      NeighborAccess) noexcept
{
    using Real = typename Matrix::real_type;
    Real value = 0;
    matrix.neighbors(i,
                     [&](size_t j, Real c)
                     {
                         if (c != Real(0) && state.get(j))
                         {
                             value += c;
                         }
                     });
    return value + matrix.bias(i);
}

template <TriangularRowMatrix Matrix, State StateType>
auto local_field_impl(const Matrix& matrix, size_t i, const StateType& state,
                      TriangularAccess) noexcept
{
    using Real       = typename Matrix::real_type;
    Real       value = matrix.bias(i);
    const auto lower = matrix.lower_row(i);
    value += reduced_field(lower.data(), lower.size(), 0, 1, state);
    for (size_t j = i + 1; j < matrix.num_variables(); ++j)
    {
        if (state.get(j))
        {
            const Real coefficient = matrix.upper_coefficient(i, j);
            value += coefficient;
        }
    }
    return value;
}

template <IndexedRowMatrix Matrix, State StateType>
auto local_field_impl(const Matrix& matrix, size_t i, const StateType& state,
                      IndexedAccess) noexcept
{
    using Real     = typename Matrix::real_type;
    const auto row = matrix.indexed_row(i);
    Real       sum = 0;
#pragma omp simd reduction(+ : sum)
    for (size_t k = 0; k < row.values.size(); ++k)
    {
        sum += state.get(row.columns[k]) ? row.values[k] : Real(0);
    }
    return matrix.bias(i) + sum;
}

template <SegmentedMatrix Matrix, State StateType>
auto local_field_impl(const Matrix& matrix, size_t i, const StateType& state,
                      SegmentedAccess) noexcept
{
    using Real = typename Matrix::real_type;
    Real value = matrix.bias(i);
    matrix.row_segments(
        i,
        [&](const Real* values, size_t count, size_t first, size_t stride)
        {
            value += reduced_field(values, count, first, stride, state);
        });
    return value;
}
}  // namespace detail

template <AnnealingPolicy Policy, QuboMatrix Matrix, State StateType>
void update_deltas(const Matrix& matrix, size_t i, int8_t spin,
                   const StateType&                      state,
                   std::span<typename Matrix::real_type> delta) noexcept
{
    detail::update_deltas_impl<Policy>(matrix, i, spin, state, delta,
                                       typename Policy::access_type{});
}

template <AnnealingPolicy Policy, QuboMatrix Matrix, State StateType>
auto local_field(const Matrix& matrix, size_t i,
                 const StateType& state) noexcept
{
    return detail::local_field_impl(matrix, i, state,
                                    typename Policy::access_type{});
}
}  // namespace annealer
