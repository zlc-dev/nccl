#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace zipccl {

namespace device {
constexpr int kWarpSize = 32;
constexpr int kDreValuesPerWarp = 1024;
constexpr int kSegmentScratchBytes = 4096;
constexpr int kIndicesPerWarp = kWarpSize;  // One prefetch per worker thread.
__host__ __device__ constexpr int RingDreScratchBytes(int warps) {
    return warps * (kSegmentScratchBytes + kIndicesPerWarp * sizeof(unsigned));
}

constexpr size_t kRingFrameAlignment = 128;
struct alignas(kRingFrameAlignment) RingFrameHeader {
  unsigned elements;
  unsigned contributors;
  uint16_t base;
  uint16_t raw;  // Dense BF16 on this hop. The next hop still needs sigma and contributors.
  float sigma;
  uint32_t frameBytes;
};
static_assert(sizeof(RingFrameHeader) == kRingFrameAlignment, "Ring payload must start on a transaction boundary");

// Byte offsets in a Split821 frame. Each 1024-value segment has one packed
// offset:21/length:11 index. Both fields count bytes, including unwritten padding.
struct Layout {
    std::size_t code_mantissa;  // 8 bits: C0 and seven mantissa bits.
    std::size_t codes_2bit;     // One aligned uint2 per group: x for 0..15, y for 16..31.
    std::size_t signs;          // One sign bit per value.
    std::size_t segment_indices;
    std::size_t outliers;
    std::size_t capacity;
    std::size_t groups;  // Groups of 32 values, including the partial tail.
    std::size_t segments;
};

__host__ __device__ constexpr Layout FrameLayout(std::size_t elements) {
    Layout layout{};
    layout.groups = (elements + 31) / 32;
    layout.code_mantissa = 0;
    layout.codes_2bit = (elements + alignof(uint2) - 1) & ~(alignof(uint2) - 1);
    layout.signs = layout.codes_2bit + layout.groups * sizeof(uint2);
    layout.segments = (elements + 1023) / 1024;
    layout.segment_indices = layout.signs + layout.groups * sizeof(std::uint32_t);
    const auto end = layout.segment_indices + layout.segments * sizeof(unsigned);
    layout.outliers = (end + 15) & ~std::size_t(15);
    layout.capacity = layout.outliers + ((elements + 3) & ~std::size_t(3));
    return layout;
}

} // namespace device
} // namespace zipccl
