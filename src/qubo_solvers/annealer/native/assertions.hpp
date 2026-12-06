#pragma once
#include <cstdio>
#include <cstdlib>

namespace annealer
{
[[noreturn]] inline void assertion_failed(const char* condition,
                                          const char* message, const char* file,
                                          int line) noexcept
{
    std::fprintf(stderr, "annealer assertion failed: %s (%s) at %s:%d\n",
                 condition, message, file, line);
    std::abort();
}
}  // namespace annealer

// Always enabled, including builds defining NDEBUG. No C++ exception machinery.
#define QS_ASSERT(condition, message)                                    \
    ((condition) ? static_cast<void>(0)                                        \
                 : ::annealer::assertion_failed(#condition, message, __FILE__, \
                                                __LINE__))
