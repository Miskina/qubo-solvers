#pragma once
#include <pcg_basic.h>

#include <assertions.hpp>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <prefetch.hpp>
#include <string_view>

namespace qs
{

constexpr inline uint64_t child_seed(uint64_t master, uint64_t id) noexcept
{
    uint64_t z = master + UINT64_C(0x9e3779b97f4a7c15) * (id + 1);
    z          = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z          = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}

inline double random_uniform(pcg32_random_t& rng) noexcept
{
    return (double(pcg32_random_r(&rng)) + 1.0) / 4294967297.0;
}

inline size_t checked_product(size_t a, size_t b) noexcept
{
    QS_ASSERT(!b || a <= std::numeric_limits<size_t>::max() / b,
                    "Size overflow");
    return a * b;
}

inline size_t triangle_size(size_t n) noexcept
{
    return checked_product(n, n ? n - 1 : 0) / 2;
}

// Seconds since `start`: run times and the time limits.
inline double elapsed(std::chrono::steady_clock::time_point start) noexcept
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                         start)
        .count();
}

#define QS_STRINGIFY_IMPL(value) #value
#define QS_STRINGIFY(value)      QS_STRINGIFY_IMPL(value)
#ifdef QS_BUILD_TYPE
#define QS_BUILD_LABEL QS_BUILD_TYPE
#else
#define QS_BUILD_LABEL "unknown"
#endif

#define QS_PREFETCH_LABEL \
    "; prefetch_locality=" QS_STRINGIFY(                      \
        QS_PREFETCH_LOCALITY) "; triangle_prefetch_distance=" \
        QS_STRINGIFY(QS_TRIANGLE_PREFETCH_DISTANCE)

constexpr std::string_view build_info() noexcept
{
#ifdef _OPENMP
    return "C++20; exceptions=disabled; OpenMP=" QS_STRINGIFY(
        _OPENMP) "; compiler=" __VERSION__
                 "; build=" QS_BUILD_LABEL QS_PREFETCH_LABEL;
#else
    return "C++20; exceptions=disabled; serial; compiler=" __VERSION__
           "; build=" QS_BUILD_LABEL QS_PREFETCH_LABEL;
#endif
}

#undef QS_PREFETCH_LABEL

#undef QS_BUILD_LABEL
#undef QS_STRINGIFY
#undef QS_STRINGIFY_IMPL
}  // namespace qs
