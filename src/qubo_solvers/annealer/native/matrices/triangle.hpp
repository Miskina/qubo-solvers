#pragma once
#include <matrices/core.hpp>
#include <prefetch.hpp>
#include <utility>
#include <vector>

namespace annealer
{
template <std::floating_point Real>
class TriangleMatrix
{
   public:
    using real_type = Real;

    TriangleMatrix(std::vector<Real> bias, std::vector<Real> values)
        : m_bias(std::move(bias)), m_values(std::move(values))
    {
        QS_ASSERT(
            m_values.size() == num_variables() * (num_variables() - 1) / 2,
            "Invalid triangle length");
    }

    size_t num_variables() const noexcept
    {
        return m_bias.size();
    }

    Real bias(size_t i) const noexcept
    {
        return m_bias[i];
    }

    template <NeighborVisitor<Real> F>
    void lower_neighbors(size_t i, F&& visit) const
    {
        const size_t offset = i * (i - 1) / 2;
        for (size_t j = 0; j < i; ++j)
        {
            const Real c = m_values[offset + j];
            if (c != Real(0))
            {
                visit(j, c);
            }
        }
    }

    template <NeighborVisitor<Real> F>
    void neighbors(size_t i, F&& visit) const
    {
        lower_neighbors(i, visit);
        upper_neighbors(i, visit);
    }

    // Column i below the diagonal: coefficient (j, i) sits at j(j-1)/2 + i, so
    // consecutive entries are j apart. The growing stride defeats the hardware
    // prefetcher, hence the explicit prefetch a few rows ahead.
    template <NeighborVisitor<Real> F>
    void upper_neighbors(size_t i, F&& visit) const
    {
        constexpr size_t distance = triangle_prefetch_distance;  // rows ahead
        const size_t     n        = num_variables();
        const Real*      values   = m_values.data();
        size_t           j        = i + 1;
        // Packed position of (j, i); moving to row j + 1 adds j.
        size_t     position   = (i + 1) * i / 2 + i;
        const auto visit_next = [&]
        {
            const Real c = values[position];
            if (c != Real(0))
            {
                visit(j, c);
            }
            position += j;
        };
        if constexpr (distance > 0)
        {
            // Packed position of (j + distance, i), advanced alongside position.
            size_t prefetch_position =
                position + distance * j + distance * (distance - 1) / 2;
            // Row j + distance exists in this loop, so the prefetched pointer stays in range.
            for (; j + distance < n; ++j)
            {
                prefetch_read(values + prefetch_position);
                prefetch_position += j + distance;
                visit_next();
            }
        }
        for (; j < n; ++j)
        {
            visit_next();
        }
    }

    std::span<const Real> lower_row(size_t i) const noexcept
    {
        if (i == 0)
        {
            return {};
        }
        return {m_values.data() + i * (i - 1) / 2, i};
    }

    Real upper_coefficient(size_t i, size_t j) const noexcept
    {
        return m_values[j * (j - 1) / 2 + i];
    }

    size_t memory_bytes() const noexcept
    {
        return (m_bias.capacity() + m_values.capacity()) * sizeof(Real);
    }

   private:
    std::vector<Real> m_bias;
    std::vector<Real> m_values;
};
}  // namespace annealer
