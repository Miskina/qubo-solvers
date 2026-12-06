#pragma once

#include <cmath>
#include <concepts>
#include <type_traits>

namespace annealer
{
enum class Traversal
{
    visitor,
    row_access
};

enum class MultiplyAdd
{
    separate,
    fused
};

template <MultiplyAdd Arithmetic>
struct UpdatePolicy;

template <>
struct UpdatePolicy<MultiplyAdd::separate>
{
    template <std::floating_point Real>
    [[nodiscard]] static constexpr Real apply_update(Real delta,
                                                     Real coefficient,
                                                     int  direction) noexcept
    {
        return delta + coefficient * Real(direction);
    }
};

template <>
struct UpdatePolicy<MultiplyAdd::fused>
{
    template <std::floating_point Real>
    [[nodiscard]] static constexpr Real apply_update(Real delta,
                                                     Real coefficient,
                                                     int  direction) noexcept
    {
        return std::fma(coefficient, Real(direction), delta);
    }
};

template <class T, class Real>
concept DeltaUpdater = std::floating_point<Real> &&
                       requires(Real delta, Real coefficient, int direction) {
                           {
                               T::apply_update(delta, coefficient, direction)
                           } noexcept -> std::same_as<Real>;
                       };

namespace detail
{
// Struct tag-based priorities. Most specialized has the highest priority.
// So SegmetedAccess will resolve before its parents, but can pick the parents
// if needed. Used in updates.hpp for static dispatch.
struct NeighborAccess
{
};

struct TriangularAccess : NeighborAccess
{
};

struct IndexedAccess : TriangularAccess
{
};

struct SegmentedAccess : IndexedAccess
{
};
}  // namespace detail

template <Traversal   Access     = Traversal::visitor,
          MultiplyAdd Arithmetic = MultiplyAdd::separate>
struct KernelPolicy : UpdatePolicy<Arithmetic>
{
    static constexpr Traversal traversal = Access;
    using access_type =
        std::conditional_t<Access == Traversal::visitor, detail::NeighborAccess,
                           detail::SegmentedAccess>;
};

template <class T>
concept AnnealingPolicy =
    DeltaUpdater<T, float> && DeltaUpdater<T, double> && requires {
        typename std::integral_constant<Traversal, T::traversal>;
        requires T::traversal == Traversal::visitor ||
                         T::traversal == Traversal::row_access;
        typename T::access_type;
        requires std::same_as<
            typename T::access_type,
            std::conditional_t<T::traversal == Traversal::visitor,
                               detail::NeighborAccess,
                               detail::SegmentedAccess>>;
    };
}  // namespace annealer
