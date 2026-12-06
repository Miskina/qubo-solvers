#pragma once
#include <matrices/core.hpp>
#include <state.hpp>

namespace annealer
{

template <QuboMatrix Matrix, State StateType>
double compute_energy(const Matrix& matrix, const StateType& state) noexcept
{
    double value = 0;
    for (size_t i = 0; i < matrix.num_variables(); ++i)
    {
        if (state.get(i))
        {
            value += double(matrix.bias(i));
        }
    }
    for (size_t i = 0; i < matrix.num_variables(); ++i)
    {
        if (!state.get(i))
        {
            continue;
        }
        matrix.lower_neighbors(i,
                               [&](size_t j, auto coefficient)
                               {
                                   if (state.get(j))
                                   {
                                       value += double(coefficient);
                                   }
                               });
    }
    return value;
}
}  // namespace annealer
