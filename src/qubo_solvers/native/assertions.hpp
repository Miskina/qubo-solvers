#pragma once
#include <cstdio>
#include <cstdlib>

namespace qs
{
[[noreturn]] inline void assertion_failed(const char* condition,
                                          const char* message, const char* file,
                                          int line) noexcept
{
    std::fprintf(stderr, "qubo_solvers assertion failed: %s (%s) at %s:%d\n",
                 condition, message, file, line);
    std::abort();
}
}  // namespace qs

// Always enabled, including builds defining NDEBUG. No C++ exception machinery.
#define QS_ASSERT(condition, message)                                    \
    ((condition) ? static_cast<void>(0)                                        \
                 : ::qs::assertion_failed(#condition, message, __FILE__, \
                                                __LINE__))
