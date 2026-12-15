#pragma once
#include <algorithm>
#include <assertions.hpp>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace qs
{
template <class T>
concept State = std::constructible_from<T, size_t> &&
                requires(const T& state, T& mutable_state, size_t i) {
                    { state.get(i) } noexcept -> std::same_as<bool>;
                    { state.spin(i) } noexcept -> std::same_as<int8_t>;
                    { mutable_state.toggle(i) } noexcept -> std::same_as<void>;
                    { mutable_state.clear() } noexcept -> std::same_as<void>;
                    { state.memory_bytes() } noexcept -> std::same_as<size_t>;
                };

class PackedState
{
   public:
    explicit PackedState(size_t n) : m_words((n + 63) / 64, 0)
    {
    }

    void clear() noexcept
    {
        std::fill(m_words.begin(), m_words.end(), 0);
    }

    bool get(size_t i) const noexcept
    {
        return (m_words[i / 64] >> (i % 64)) & 1;
    }

    int8_t spin(size_t i) const noexcept
    {
        return get(i) ? -1 : 1;
    }

    void toggle(size_t i) noexcept
    {
        m_words[i / 64] ^= UINT64_C(1) << (i % 64);
    }

    size_t memory_bytes() const noexcept
    {
        return m_words.capacity() * sizeof(uint64_t);
    }

   private:
    std::vector<uint64_t> m_words;
};

class ByteState
{
   public:
    explicit ByteState(size_t n) : m_values(n, 0)
    {
    }

    bool operator==(const ByteState&) const = default;

    void clear() noexcept
    {
        std::fill(m_values.begin(), m_values.end(), 0);
    }

    bool get(size_t i) const noexcept
    {
        return m_values[i] != 0;
    }

    int8_t spin(size_t i) const noexcept
    {
        return get(i) ? -1 : 1;
    }

    void toggle(size_t i) noexcept
    {
        m_values[i] ^= 1;
    }

    size_t memory_bytes() const noexcept
    {
        return m_values.capacity() * sizeof(uint8_t);
    }

   private:
    std::vector<uint8_t> m_values;
};
}  // namespace qs
