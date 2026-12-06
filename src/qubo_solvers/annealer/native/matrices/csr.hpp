#pragma once
#include <matrices/core.hpp>
#include <utility>
#include <vector>

namespace annealer
{
template <std::floating_point Real>
class CSRMatrix
{
   public:
    using real_type = Real;

    CSRMatrix(std::vector<Real> bias, std::vector<Real> values,
              std::vector<row_offset_t>   offsets,
              std::vector<column_index_t> columns)
        : m_bias(std::move(bias)),
          m_values(std::move(values)),
          m_offsets(std::move(offsets)),
          m_columns(std::move(columns))
    {
        QS_ASSERT(m_offsets.size() == num_variables() + 1 &&
                            m_columns.size() == m_values.size(),
                        "Invalid CSR lengths");
        QS_ASSERT(num_variables() <= size_t(UINT32_MAX) &&
                            m_values.size() <= size_t(UINT32_MAX),
                        "CSR column indices and row offsets are 32-bit");
        QS_ASSERT(
            m_offsets.front() == 0 && m_offsets.back() == m_values.size(),
            "Invalid CSR row offsets");
        for (size_t i = 0; i < num_variables(); ++i)
        {
            QS_ASSERT(m_offsets[i] <= m_offsets[i + 1] &&
                                m_offsets[i + 1] <= m_values.size(),
                            "Invalid CSR row range");
            for (size_t k = m_offsets[i]; k < m_offsets[i + 1]; ++k)
            {
                QS_ASSERT(
                    m_columns[k] < num_variables() && m_columns[k] != i &&
                        (k == m_offsets[i] || m_columns[k - 1] < m_columns[k]),
                    "CSR columns must be sorted, unique and off-diagonal");
            }
        }
    }

    IndexedRow<Real> indexed_row(size_t i) const noexcept
    {
        const size_t first = m_offsets[i];
        const size_t count = m_offsets[i + 1] - first;
        return {
            std::span<const Real>(m_values).subspan(first, count),
            std::span<const column_index_t>(m_columns).subspan(first, count)};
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
        for (size_t k = m_offsets[i]; k < m_offsets[i + 1] && m_columns[k] < i;
             ++k)
        {
            visit(m_columns[k], m_values[k]);
        }
    }

    template <NeighborVisitor<Real> F>
    void neighbors(size_t i, F&& visit) const
    {
        for (size_t k = m_offsets[i]; k < m_offsets[i + 1]; ++k)
        {
            visit(m_columns[k], m_values[k]);
        }
    }

    size_t memory_bytes() const noexcept
    {
        return (m_bias.capacity() + m_values.capacity()) * sizeof(Real) +
               m_offsets.capacity() * sizeof(row_offset_t) +
               m_columns.capacity() * sizeof(column_index_t);
    }

   private:
    std::vector<Real>           m_bias;
    std::vector<Real>           m_values;
    std::vector<row_offset_t>   m_offsets;
    std::vector<column_index_t> m_columns;
};
}  // namespace annealer
