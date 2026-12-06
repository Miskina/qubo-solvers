#pragma once
#include <algorithm>
#include <concepts>
#include <core.hpp>
#include <matrices/core.hpp>
#include <utility>
#include <vector>

namespace annealer
{
// Lower tiles occur in block-row order; diagonal tiles contain both halves.
// Padding and diagonal zeros simplify the addressing but are never visited.
template <std::floating_point Real>
class BlockedMatrix
{
   public:
    using real_type = Real;

    BlockedMatrix(std::vector<Real> bias, const std::vector<Real>& pairs,
                  size_t block_size)
        : m_bias(std::move(bias)), m_block_size(block_size)
    {
        QS_ASSERT(
            block_size > 0 && pairs.size() == triangle_size(num_variables()),
            "Invalid blocked matrix shape");

        const size_t blocks =
            num_variables() / block_size + (num_variables() % block_size != 0);

        const size_t tile_size = checked_product(block_size, block_size);
        m_offsets.resize(triangle_size(blocks + 1));

        for (size_t tile = 0; tile < m_offsets.size(); ++tile)
        {
            m_offsets[tile] = checked_product(tile, tile_size);
        }

        m_values.resize(checked_product(m_offsets.size(), tile_size), Real(0));
        for (size_t i = 1; i < num_variables(); ++i)
        {
            for (size_t j = 0; j < i; ++j)
            {
                const size_t row = i / block_size;
                const size_t col = j / block_size;
                Real*        tile =
                    m_values.data() + m_offsets[row * (row + 1) / 2 + col];
                tile[(i % block_size) * block_size + j % block_size] =
                    pairs[i * (i - 1) / 2 + j];
                if (row == col)
                {
                    tile[(j % block_size) * block_size + i % block_size] =
                        pairs[i * (i - 1) / 2 + j];
                }
            }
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

    template <SegmentedVisitor<Real> F>
    void row_segments(size_t i, F&& visit) const
    {
        const size_t row = i / m_block_size;
        for (size_t begin = 0; begin < num_variables(); begin += m_block_size)
        {
            const size_t col = begin / m_block_size;
            const size_t count =
                std::min(m_block_size, num_variables() - begin);
            const size_t tile_index = row >= col ? row * (row + 1) / 2 + col
                                                 : col * (col + 1) / 2 + row;
            const Real*  tile       = m_values.data() + m_offsets[tile_index];
            const size_t stride     = row >= col ? 1 : m_block_size;
            const Real*  values =
                tile + (row >= col ? (i % m_block_size) * m_block_size
                                   : i % m_block_size);
            if (row != col)
            {
                visit(values, count, begin, stride);
            }
            else
            {
                const size_t local = i - begin;
                visit(values, local, begin, stride);
                visit(values + local + 1, count - local - 1, i + 1, stride);
            }
        }
    }

    template <NeighborVisitor<Real> F>
    void neighbors(size_t i, F&& visit) const
    {
        row_segments(
            i,
            [&](const Real* values, size_t count, size_t first, size_t stride)
            {
                for (size_t k = 0; k < count; ++k)
                {
                    if (values[k * stride] != Real(0))
                    {
                        visit(first + k, values[k * stride]);
                    }
                }
            });
    }

    template <NeighborVisitor<Real> F>
    void lower_neighbors(size_t i, F&& visit) const
    {
        row_segments(
            i,
            [&](const Real* values, size_t count, size_t first, size_t stride)
            {
                if (first >= i)
                {
                    return;
                }
                const size_t end = std::min(count, i - first);
                for (size_t k = 0; k < end; ++k)
                {
                    if (values[k * stride] != Real(0))
                    {
                        visit(first + k, values[k * stride]);
                    }
                }
            });
    }

    size_t memory_bytes() const noexcept
    {
        return (m_bias.capacity() + m_values.capacity()) * sizeof(Real) +
               m_offsets.capacity() * sizeof(size_t);
    }

   private:
    std::vector<Real>         m_bias;
    std::vector<Real>         m_values;
    std::vector<row_offset_t> m_offsets;
    size_t                    m_block_size;
};
}  // namespace annealer
