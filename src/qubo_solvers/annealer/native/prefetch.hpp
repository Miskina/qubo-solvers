#pragma once
#include <cstddef>

// Software prefetch hints and their compile-time tunables. A prefetch never changes
// results: it only asks the CPU to start loading a cache line. Select settings at
// configure time, e.g.
//   cmake ... -DQS_PREFETCH_LOCALITY=LOW -DQS_TRIANGLE_PREFETCH_DISTANCE=32
// (CMake passes them as the macros below); build_info() reports the values in use.

// Access kind (second argument of __builtin_prefetch).
#define QS_PREFETCH_ACCESS_READ  0
#define QS_PREFETCH_ACCESS_WRITE 1

// Temporal locality (third argument of __builtin_prefetch): how long the line should
// stay cached. On x86 the levels map to prefetchnta / prefetcht2 / prefetcht1 /
// prefetcht0; MSVC uses the matching _MM_HINT_* constant.
#define QS_PREFETCH_LOCALITY_NONE     0  // used once; minimise cache pollution
#define QS_PREFETCH_LOCALITY_LOW      1  // keep in the outer cache level
#define QS_PREFETCH_LOCALITY_MODERATE 2  // keep in the middle levels
#define QS_PREFETCH_LOCALITY_HIGH     3  // keep in all levels (reused soon)

// Selected locality. HIGH suits the triangle column walk: the next accepted flip of
// a neighbouring variable reads the same cache lines again.
#ifndef QS_PREFETCH_LOCALITY
#define QS_PREFETCH_LOCALITY QS_PREFETCH_LOCALITY_HIGH
#endif

// Rows ahead prefetched in TriangleMatrix's strided upper (column) traversal; 0
// disables the prefetch.
#ifndef QS_TRIANGLE_PREFETCH_DISTANCE
#define QS_TRIANGLE_PREFETCH_DISTANCE 32
#endif

#if defined(_MSC_VER) && !defined(__clang__) && (defined(_M_X64) || defined(_M_IX86))
#include <xmmintrin.h>
#endif

namespace annealer
{
inline constexpr int    prefetch_locality         = QS_PREFETCH_LOCALITY;
inline constexpr size_t triangle_prefetch_distance = QS_TRIANGLE_PREFETCH_DISTANCE;

static_assert(prefetch_locality >= QS_PREFETCH_LOCALITY_NONE &&
                  prefetch_locality <= QS_PREFETCH_LOCALITY_HIGH,
              "QS_PREFETCH_LOCALITY must be 0 (NONE) .. 3 (HIGH)");

inline void prefetch_read(const void* address) noexcept
{
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(address, QS_PREFETCH_ACCESS_READ,
                       QS_PREFETCH_LOCALITY);
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    constexpr int hints[] = {_MM_HINT_NTA, _MM_HINT_T2, _MM_HINT_T1, _MM_HINT_T0};
    _mm_prefetch(static_cast<const char*>(address), hints[prefetch_locality]);
#else
    (void)address;
#endif
}
}  // namespace annealer
