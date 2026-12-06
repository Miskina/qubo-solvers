#pragma once
#include <assertions.hpp>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>

namespace annealer
{
// Matrices store pair coefficients c_ij=2Q_ij and effective biases separately.
// Visitors enumerate nonzero off-diagonal neighbors in ascending variable
// order; lower_neighbors visits only j<i. All layouts use this objective
// convention.
// Callables the layouts invoke: visit(j, c) per neighbor, and
// visit(values, count, first, stride) per contiguous row segment. Lambdas,
// functors and function pointers all qualify.
template <class F, class Real>
concept NeighborVisitor =
    std::floating_point<Real> && std::invocable<F&, size_t, Real>;

template <class F, class Real>
concept SegmentedVisitor =
    std::floating_point<Real> &&
    std::invocable<F&, const Real*, size_t, size_t, size_t>;

namespace detail
{
// Class-type stand-ins for layout-specific visitors.
template <class Real>
struct NeighborVisitorArchetype
{
    void operator()(size_t, Real) const noexcept
    {
    }
};

template <class Real>
struct SegmentedVisitorArchetype
{
    void operator()(const Real*, size_t, size_t, size_t) const noexcept
    {
    }
};
}  // namespace detail

template <class T>
concept QuboMatrix =
    requires(const T& matrix, size_t i,
             detail::NeighborVisitorArchetype<typename T::real_type> visit) {
        typename T::real_type;
        requires std::floating_point<typename T::real_type>;
        { matrix.num_variables() } noexcept -> std::same_as<size_t>;
        { matrix.bias(i) } noexcept -> std::same_as<typename T::real_type>;
        { matrix.memory_bytes() } noexcept -> std::same_as<size_t>;
        { matrix.neighbors(i, visit) } -> std::same_as<void>;
        { matrix.lower_neighbors(i, visit) } -> std::same_as<void>;
    };

// Optional row access used by optimized helpers, without tying them to a
// layout. Segments enumerate entries in ascending variable order,
// including zero coefficients. Diagonal entries, if visited, must be zero.
// Elements within each segment are also ordered; exact accumulation relies on
// this matching the neighbor visitor order.
template <class T>
concept SegmentedMatrix =
    QuboMatrix<T> &&
    requires(const T& matrix, size_t i,
             detail::SegmentedVisitorArchetype<typename T::real_type> visit) {
        { matrix.row_segments(i, visit) } -> std::same_as<void>;
    };

using column_index_t = std::uint32_t;
using row_offset_t   = std::uint32_t;

// An indexed row has sorted, unique, off-diagonal columns.
// Unique destinations are required for independent SIMD delta updates (no
// duplicate scatter writes).
template <std::floating_point Real>
struct IndexedRow
{
    std::span<const Real>           values;
    std::span<const column_index_t> columns;
};

template <class T>
concept IndexedRowMatrix =
    QuboMatrix<T> && requires(const T& matrix, size_t i) {
        {
            matrix.indexed_row(i)
        } noexcept -> std::same_as<IndexedRow<typename T::real_type>>;
    };

template <class T>
concept TriangularRowMatrix =
    QuboMatrix<T> && requires(const T& matrix, size_t i, size_t j) {
        {
            matrix.lower_row(i)
        } noexcept -> std::same_as<std::span<const typename T::real_type>>;
        {
            matrix.upper_coefficient(i, j)
        } noexcept -> std::same_as<typename T::real_type>;
    };
}  // namespace annealer
