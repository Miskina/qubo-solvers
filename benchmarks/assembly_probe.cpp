// Inspection wrappers only: preserve names while compiling the actual helpers.
#include <updates.hpp>

using namespace qs;
using namespace qs::annealer;
#define UPDATE_PROBE(NAME, STATE, MODE)                                       \
    extern "C" __attribute__((noinline)) void NAME(                           \
        const float* coefficients, size_t count, size_t first, size_t stride, \
        int8_t spin, const STATE& state, float* delta, size_t n) noexcept     \
    {                                                                         \
        update_segment<UpdatePolicy<MultiplyAdd::MODE>>(                      \
            coefficients, count, first, 1, spin, state, std::span(delta, n)); \
    }
#define FIELD_PROBE(NAME, STATE)                                              \
    extern "C" __attribute__((noinline)) float NAME(                          \
        const float* coefficients, size_t count, size_t first, size_t stride, \
        const STATE& state) noexcept                                          \
    {                                                                         \
        return qs::detail::reduced_field(coefficients, count, first, 1, state);   \
    }
UPDATE_PROBE(packed_exact_update, PackedState, separate)
UPDATE_PROBE(byte_exact_update, ByteState, separate)
UPDATE_PROBE(packed_relaxed_update, PackedState, fused)
UPDATE_PROBE(byte_relaxed_update, ByteState, fused)
FIELD_PROBE(packed_reduced_field, PackedState)
FIELD_PROBE(byte_reduced_field, ByteState)

#include <matrices/csr.hpp>

extern "C" __attribute__((noinline)) float csr_byte_reassociated_field(
    const CSRMatrix<float>& matrix, size_t i, const ByteState& state) noexcept
{
    return local_field<KernelPolicy<Traversal::row_access>>(matrix, i, state);
}

extern "C" __attribute__((noinline)) void csr_byte_separate_update(
    const CSRMatrix<float>& matrix, size_t i, int8_t spin,
    const ByteState& state, float* delta, size_t n) noexcept
{
    update_deltas<KernelPolicy<Traversal::row_access>>(matrix, i, spin, state,
                                                       std::span(delta, n));
}

extern "C" __attribute__((noinline)) void csr_byte_fused_update(
    const CSRMatrix<float>& matrix, size_t i, int8_t spin,
    const ByteState& state, float* delta, size_t n) noexcept
{
    update_deltas<KernelPolicy<Traversal::row_access, MultiplyAdd::fused>>(
        matrix, i, spin, state, std::span(delta, n));
}
