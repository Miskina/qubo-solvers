#pragma once
#include <matrices/core.hpp>
#include <utility>
#include <vector>

namespace annealer
{
template <std::floating_point Real>
class DenseMatrix
{
   public:
    using real_type = Real;

    DenseMatrix(std::vector<Real> bias, std::vector<Real> values)
        : m_bias(std::move(bias)), m_values(std::move(values))
    {
        QS_ASSERT(m_values.size() == num_variables() * num_variables(),
                        "Invalid full-matrix length");
        for (size_t i = 0; i < num_variables(); ++i)
        {
            // Effective biases already contain the diagonal contribution.
            m_values[i * num_variables() + i] = Real(0);
        }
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
        const Real* row = m_values.data() + i * num_variables();
        for (size_t j = 0; j < i; ++j)
        {
            if (row[j] != Real(0))
            {
                visit(j, row[j]);
            }
        }
    }

    template <NeighborVisitor<Real> F>
    void neighbors(size_t i, F&& visit) const
    {
        const Real* row = m_values.data() + i * num_variables();
        for (size_t j = 0; j < num_variables(); ++j)
        {
            if (row[j] != Real(0))
            {
                visit(j, row[j]);
            }
        }
    }

    template <SegmentedVisitor<Real> F>
    void row_segments(size_t i, F&& visit) const
    {
        const Real* row = m_values.data() + i * num_variables();
        visit(row, num_variables(), size_t(0), size_t(1));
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
