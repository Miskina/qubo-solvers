#pragma once
#include <concepts>
#include <cstddef>
#include <utility>

namespace annealer
{
// A variadic placeholder for any optional hook. It has no state or work.
struct NoOp
{
    template <class... Args>
#if defined(_MSC_VER)
    __forceinline
#elif defined(__GNUC__) || defined(__clang__)
    [[gnu::always_inline]] inline
#endif
        constexpr void operator()(Args&&...) const noexcept
    {
    }
};

inline constexpr NoOp NO_OP{};

template <class Callback, class... Args>
concept CallbackFor = requires(const Callback& callback, Args&&... args) {
    { callback(std::forward<Args>(args)...) } noexcept -> std::same_as<void>;
};
// Called for the initial state (step zero) and after every sweep.
template <class Callback, class StateType>
concept SampleCallback =
    CallbackFor<Callback, size_t, size_t, const StateType&>;

// Called once with the final state of each run.
template <class Callback, class StateType>
concept FinishCallback = CallbackFor<Callback, size_t, const StateType&>;
}  // namespace annealer
