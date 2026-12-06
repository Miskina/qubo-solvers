#pragma once
#include <concepts>
#include <core.hpp>
#include <matrices/blocked.hpp>
#include <matrices/csr.hpp>
#include <matrices/dense.hpp>
#include <matrices/triangle.hpp>

namespace annealer::experiment
{
template <std::floating_point Real>
struct Problem
{
    std::vector<Real> biases;
    std::vector<Real> pairs;
};

template <std::floating_point Real>
Problem<Real> generate(size_t n, uint64_t seed, bool fractional = false,
                       double density = 1)
{
    QS_ASSERT(n > 0 && density >= 0 && density <= 1,
                    "Invalid generator dimensions");
    pcg32_random_t rng;
    pcg32_srandom_r(&rng, child_seed(seed, n), 17);
    Problem<Real> problem{std::vector<Real>(n),
                          std::vector<Real>(triangle_size(n))};
    for (Real& bias : problem.biases)
    {
        bias = Real(int(pcg32_boundedrand_r(&rng, 5)) - 2) /
               (fractional ? Real(7) : Real(1));
    }
    for (Real& c : problem.pairs)
    {
        const int choice = int(pcg32_boundedrand_r(&rng, 8));
        c = Real(choice < 4 ? 2 * (choice - 4) : 2 * (choice - 3));
        if (fractional)
        {
            c /= Real(7);
        }
        if (random_uniform(rng) > density)
        {
            c = 0;
        }
    }
    return problem;
}

template <std::floating_point Real>
DenseMatrix<Real> full_matrix(const Problem<Real>& p)
{
    const size_t      n = p.biases.size();
    std::vector<Real> values(checked_product(n, n), 0);
    for (size_t i = 1; i < n; ++i)
    {
        for (size_t j = 0; j < i; ++j)
        {
            values[i * n + j] = values[j * n + i] =
                p.pairs[i * (i - 1) / 2 + j];
        }
    }
    return DenseMatrix<Real>(p.biases, std::move(values));
}

template <std::floating_point Real>
CSRMatrix<Real> csr_matrix(const Problem<Real>& p)
{
    const size_t        n = p.biases.size();
    std::vector<row_offset_t>   offsets{0};
    std::vector<column_index_t> columns;
    std::vector<Real>         values;
    for (size_t i = 0; i < n; ++i)
    {
        for (size_t j = 0; j < n; ++j)
        {
            if (i == j)
            {
                continue;
            }
            const size_t row = std::max(i, j);
            const size_t col = std::min(i, j);
            const Real   c   = p.pairs[row * (row - 1) / 2 + col];
            if (c == 0)
            {
                continue;
            }
            columns.push_back(column_index_t(j));
            values.push_back(c);
        }
        offsets.push_back(row_offset_t(values.size()));
    }
    return CSRMatrix<Real>(p.biases, std::move(values), std::move(offsets),
                           std::move(columns));
}
}  // namespace annealer::experiment
