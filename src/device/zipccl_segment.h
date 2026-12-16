#pragma once
#include "zipccl_frame.h"
#include <cuda_bf16.h>

namespace zipccl {
namespace device {
enum class SegmentOp { Encode, Dre, Copy, ReduceEncode, CopySend };

template<SegmentOp Op>
constexpr bool EncodesOutput = Op != SegmentOp::Copy && Op != SegmentOp::CopySend;

template<SegmentOp Op>
constexpr bool DecodesInput = Op == SegmentOp::Dre || Op == SegmentOp::Copy || Op == SegmentOp::CopySend;

struct EncodedInput {
    const std::uint8_t* code_mantissa;
    const uint2* codes_2bit;
    const std::uint32_t* signs;
    const std::uint32_t* segment_indices;
    const std::uint8_t* outliers;
};

struct EncodedOutput {
    std::uint8_t* code_mantissa;
    uint2* codes_2bit;
    std::uint32_t* signs;
    std::uint32_t* segment_indices;
    std::uint8_t* outliers;
};

__device__ __forceinline__ unsigned LanePrefix(std::uint32_t mask, int lane) {
    return lane == 0 ? 0u : __popc(mask & ((1u << lane) - 1u));
}

// All 32 lanes participate. The shuffle predicate is false below offset.
__device__ __forceinline__ int WarpPrefixStep(int sum, int offset) {
    asm("{\n\t"
        ".reg .pred valid;\n\t"
        ".reg .b32 previous;\n\t"
        "shfl.sync.up.b32 previous|valid, %0, %1, 0, 0xffffffff;\n\t"
        "@valid add.s32 %0, %0, previous;\n\t"
        "}"
        : "+r"(sum)
        : "r"(offset));
    return sum;
}

__device__ __forceinline__ int WarpExclusivePrefix(int value) {
    int inclusive = value;
#pragma unroll
    for (int offset = 1; offset < kWarpSize; offset <<= 1) {
        inclusive = WarpPrefixStep(inclusive, offset);
    }
    return inclusive - value;
}

__device__ __forceinline__ std::uint32_t Uint4Word(const uint4& value, int word) {
    return word == 0 ? value.x : word == 1 ? value.y : word == 2 ? value.z : value.w;
}

__device__ inline EncodedInput MakeInput(const std::uint8_t* data, const Layout& layout) {
    return {data + layout.code_mantissa, reinterpret_cast<const uint2*>(data + layout.codes_2bit),
            reinterpret_cast<const std::uint32_t*>(data + layout.signs),
            reinterpret_cast<const std::uint32_t*>(data + layout.segment_indices),
            data + layout.outliers};
}

__device__ inline EncodedOutput MakeOutput(std::uint8_t* data, const Layout& layout) {
    return {data + layout.code_mantissa, reinterpret_cast<uint2*>(data + layout.codes_2bit),
            reinterpret_cast<std::uint32_t*>(data + layout.signs),
            reinterpret_cast<std::uint32_t*>(data + layout.segment_indices), data + layout.outliers};
}

// Each segment stores all first 16-byte C0:mantissa halves before all second
// halves. The two C2:C1 words and sign word stay together per 32 values.
__device__ __forceinline__ int ZipCCLIndex(int bit) { return (7 - (bit & 7)) * 4 + bit / 8; }

// Lane-local exponent tile: eight rows of 32 words, four exponents per word.
__device__ __forceinline__ unsigned ZipCCLScratchByte(unsigned mask) {
    const unsigned bit = __ffs(mask) - 1;
    return ((~bit & 7u) << 7) | (bit >> 3);
}

// Keep the two BF16 lanes packed, including the raw B operand.
__device__ __forceinline__ unsigned ZipCCLAddPair(unsigned a, unsigned b) {
    unsigned sum;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(sum) : "r"(a), "r"(0x3f803f80u), "r"(b));
    return sum;
}

__device__ __forceinline__ unsigned SegmentStorageBytes(unsigned literals) {
    return (literals + 3u) & ~3u;
}

__device__ __forceinline__ unsigned ZipCCLTileIndex(unsigned i) {
    return i ^ ((i >> 3) & 3);
}

__device__ __forceinline__ uint4 ZipCCLAddVector(uint4 a, uint4 b) {
    return make_uint4(ZipCCLAddPair(a.x, b.x), ZipCCLAddPair(a.y, b.y),
                      ZipCCLAddPair(a.z, b.z), ZipCCLAddPair(a.w, b.w));
}

// Coalesced raw reads, then regroup the sums into 32 consecutive values per lane.
__device__ __forceinline__ void ZipCCLRawSumTile(const uint4* a, const uint4* b, uint4* tile,
                                                uint4 (&sums)[4]) {
    const unsigned lane = threadIdx.x % 32;
#pragma unroll
    for (unsigned k = 0; k < 4; ++k) {
        const unsigned i = lane + k * 32;
        tile[ZipCCLTileIndex(i)] = ZipCCLAddVector(a[i], b[i]);
    }
    __syncwarp();
#pragma unroll
    for (unsigned k = 0; k < 4; ++k) sums[k] = tile[ZipCCLTileIndex(lane * 4 + k)];
    __syncwarp();  // The encoder reuses the upper half for exponents.
}

__device__ __forceinline__ void ZipCCLPrefetchB(const uint16_t* b, unsigned seg, unsigned char* shared) {
    const unsigned lane = threadIdx.x % 32;
    // The swizzle only uses the low five bits. Both streams stride by 512 bytes.
    b += seg * 1024 + lane * 8;
    auto* tile = reinterpret_cast<uint4*>(shared + 2048) + ZipCCLTileIndex(lane);
#pragma unroll
    for (unsigned k = 0; k < 4; ++k) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
                     "r"(unsigned(__cvta_generic_to_shared(tile + 32 * k))),
                     "l"(b + 256 * k) : "memory");
    }
}

__device__ __forceinline__ uint4 ZipCCLReadB(const unsigned char* shared, unsigned k) {
    // For k < 4, TileIndex(4*lane + k) = TileIndex(4*lane) ^ k.
    const auto* tile = reinterpret_cast<const uint4*>(shared + 2048);
    const unsigned base = ZipCCLTileIndex((threadIdx.x % 32) * 4);
    const auto* src = tile + (base ^ k);
    // The swizzle covers 32 banks per eight lanes. Two LDS.64s would each use half.
    uint4 v;
    asm volatile("ld.volatile.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "r"(unsigned(__cvta_generic_to_shared(src))) : "memory");
    return v;
}

// Each lane replaces exactly the four B vectors it consumed. After the
// transpose, each warp store covers 512 consecutive bytes of the peer FIFO.
__device__ __forceinline__ void ZipCCLSendSums(uint4* dst, unsigned char* shared, const uint4 (&sums)[4]) {
    const unsigned lane = threadIdx.x % 32;
    auto* tile = reinterpret_cast<uint4*>(shared + 2048);
#pragma unroll
    for (unsigned k = 0; k < 4; ++k) tile[ZipCCLTileIndex(lane * 4 + k)] = sums[k];
    __syncwarp();
#pragma unroll
    for (unsigned k = 0; k < 4; ++k) {
        const unsigned i = lane + k * 32;
        dst[i] = tile[ZipCCLTileIndex(i)];
    }
}

__device__ __forceinline__ void ZipCCLPrefetch(EncodedInput src, unsigned char* shared, unsigned begin,
                                               unsigned length) {
    for (unsigned i = (threadIdx.x % 32) * 4; i < length; i += 128) {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(
                         unsigned(__cvta_generic_to_shared(shared + i))),
                     "l"(src.outliers + begin + i)
                     : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ void WaitForWarpPrefetch() {
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncwarp();
}

// Replicate each byte's high bit into all eight bits of that byte.
__device__ __forceinline__ unsigned ExpandByteSignBits(unsigned flags) {
    unsigned mask;
    asm("prmt.b32 %0, %1, 0, 0xba98;" : "=r"(mask) : "r"(flags));
    return mask;
}

enum class WindowParity { Even, Odd };
enum class WindowRange { Low, Cross, High };

template<SegmentOp Op>
__device__ __forceinline__ unsigned Split821Word(EncodedInput src, unsigned base,
        const std::uint16_t* raw, std::size_t n, unsigned next, EncodedOutput dst,
        std::uint16_t* decoded, unsigned word, unsigned firstBytes, unsigned& read, unsigned char* slot) {
    const int lane = threadIdx.x % 32;
    const int i = ZipCCLIndex(lane);
    const auto idx = word * 32 + i;
    const unsigned mantissa = (word / 32) * 1024 + (word % 32) * 16 + (i & 15) + (i < 16 ? 0 : firstBytes);
    const int shift = (i & 3) * 8 + ((i / 4) & 3) * 2;
    unsigned bits = 0;
    if constexpr (DecodesInput<Op>) {
        const unsigned lo = idx < n ? src.code_mantissa[mantissa] : 0;
        const uint2 pair = src.codes_2bit[word];
        const unsigned packed = i < 16 ? pair.x : pair.y;
        const unsigned code = ((packed >> shift & 3) << 1) | (lo >> 7);
        const unsigned mask = __ballot_sync(0xffffffffu, idx < n && !code);
        if (idx < n) {
            const unsigned e = code ? base + code - 1 : src.outliers[read + LanePrefix(mask, lane)];
            bits = ((src.signs[word] >> lane & 1) << 15) | (e << 7) | (lo & 127);
        }
        read += __popc(mask);
    } else if constexpr (Op == SegmentOp::ReduceEncode) {
        if (idx < n) bits = reinterpret_cast<const uint16_t*>(src.code_mantissa)[idx];
    }
    if (idx < n) {
        if constexpr (Op == SegmentOp::Encode) bits = raw[idx];
        else bits = ZipCCLAddPair(bits, raw[idx]) & 65535u;
        if constexpr (!EncodesOutput<Op>) decoded[idx] = bits;
    }
    if constexpr (EncodesOutput<Op>) {
        const unsigned e = bits >> 7 & 255;
        const unsigned code = idx < n && e - next < 7 ? e - next + 1 : 0;
        if (idx < n) dst.code_mantissa[mantissa] = (bits & 127) | (code << 7);
        const unsigned signs = __ballot_sync(0xffffffffu, bits >> 15);
        const unsigned d = (code >> 1) << shift;
        unsigned a = i < 16 ? d : 0, b = i < 16 ? 0 : d;
        #pragma unroll
        for (int s = 16; s; s >>= 1) {
            a |= __shfl_xor_sync(0xffffffffu, a, s);
            b |= __shfl_xor_sync(0xffffffffu, b, s);
        }
        if (lane == 0) {
            dst.codes_2bit[word] = make_uint2(a, b);
            dst.signs[word] = signs;
        }
        const unsigned mask = __ballot_sync(0xffffffffu, idx < n && !code);
        if (idx < n && !code) slot[LanePrefix(mask, lane)] = e;
        return __popc(mask);
    }
    return 0;
}

__device__ __forceinline__ unsigned ReserveSegment(unsigned* counter, unsigned bytes) {
    return threadIdx.x % 32 == 31 ? atomicAdd(counter, bytes) : 0;
}

__device__ __forceinline__ uint8_t* FinishSegment(EncodedOutput dst, unsigned seg, unsigned bytes, unsigned prior) {
    if (threadIdx.x % 32 == 31) dst.segment_indices[seg] = (prior << 11) | bytes;
    return dst.outliers + __shfl_sync(0xffffffffu, prior, 31);
}

template<SegmentOp Op>
__device__ __forceinline__ void ProcessTail(EncodedInput src, unsigned base, const uint16_t* b,
        unsigned n, unsigned next, EncodedOutput dst, unsigned seg, unsigned entry,
        unsigned char* shared, unsigned* state) {
    const unsigned lane = threadIdx.x % 32;
    auto* dense = reinterpret_cast<uint16_t*>(dst.code_mantissa);
    const unsigned tail = n - seg * kDreValuesPerWarp;
    const unsigned firstBytes = (tail / 32) * 16 + min(tail % 32, 16u);
    unsigned read = entry >> 11, written = 0;
    for (unsigned w = seg * 32; w * 32 < n; ++w)
        written += Split821Word<Op>(src, base, b, n, next, dst, dense, w, firstBytes, read, shared + written);
    if constexpr (EncodesOutput<Op>) {
        const unsigned bytes = SegmentStorageBytes(written);
        const unsigned prior = ReserveSegment(state, bytes);
        auto* slot = FinishSegment(dst, seg, bytes, prior);
        __syncwarp();
        for (unsigned i = lane; i < written; i += 32) slot[i] = shared[i];
        __syncwarp();
    }
}

template<SegmentOp Op, WindowParity InputWindow, WindowRange OutputWindow>
__device__ __forceinline__ void ProcessSegment(EncodedInput src, unsigned base, const uint16_t* b,
        unsigned next, EncodedOutput dst, unsigned seg, unsigned entry,
        unsigned char* shared, unsigned* state) {
    const unsigned lane = threadIdx.x % 32;
    const unsigned begin = entry >> 11;
    constexpr unsigned msb = 0x80808080u, ones = 0x01010101u;
    const unsigned word = seg * 32 + lane;
    const unsigned bytes = entry & 2047u;
    uint4 lows[2];
    unsigned signs = 0;
    uint4 operands[4];
    if constexpr (Op == SegmentOp::Encode) {
        const auto* raw = reinterpret_cast<const uint4*>(b) + word * 4;
#pragma unroll
        for (int k = 0; k < 4; ++k) operands[k] = raw[k];
    } else if constexpr (Op == SegmentOp::ReduceEncode) {
        ZipCCLRawSumTile(reinterpret_cast<const uint4*>(src.code_mantissa) + seg * 128,
                         reinterpret_cast<const uint4*>(b) + seg * 128,
                         reinterpret_cast<uint4*>(shared), operands);
    } else {
        signs = src.signs[word];
        ZipCCLPrefetchB(b, seg, shared);
    }
    auto* scratch = reinterpret_cast<unsigned*>(shared + 1024) + lane;
    auto* scratch_bytes = reinterpret_cast<unsigned char*>(scratch);
    const unsigned origin = (base - 1) & 255;
    const unsigned origin_hi = (origin >> 1) * ones;
    const unsigned origin_lo = (origin & 1u) * msb;
    unsigned mask = 0;
    if constexpr (DecodesInput<Op>) {
        const auto* lhs = reinterpret_cast<const uint4*>(src.code_mantissa) + seg * 64 + lane;
        lows[0] = lhs[0];
        lows[1] = lhs[32];
        const uint2 packed = src.codes_2bit[word];
        ZipCCLPrefetch(src, shared, begin, bytes);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned d = ((j < 4 ? packed.x : packed.y) >> (2 * (j & 3))) & 0x03030303u;
            const unsigned lo = Uint4Word(lows[j / 4], j & 3);
            const unsigned special = ~(d + 0x7f7f7f7fu) & msb;
            mask |= (special & ~lo) >> j;
            constexpr bool odd_origin = InputWindow == WindowParity::Even;
            const unsigned carry = (lo >> 7) & (odd_origin ? ones : 0u);
            const unsigned normal = ((origin_hi + d + carry) & ~msb) | origin_lo;
            scratch[j * 32] = normal;
        }
        unsigned pos = WarpExclusivePrefix(__popc(mask));
        WaitForWarpPrefetch();
        while (mask) {
            const unsigned literal = shared[pos++];
            scratch_bytes[ZipCCLScratchByte(mask)] = (literal >> 1) | ((literal & 1u) << 7);
            mask &= mask - 1;
        }
    }
    unsigned out_sign = 0, out_d[2] = {}, exceptions = 0;
    uint4 out_low[2];
    uint4 sums[4];
    uint4 pair;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (!(j & 1)) {
            if constexpr (!DecodesInput<Op>) pair = operands[j / 2];
            else pair = ZipCCLReadB(shared, j / 2);
        }
        unsigned x = j & 1 ? pair.z : pair.x;
        unsigned y = j & 1 ? pair.w : pair.y;
        if constexpr (DecodesInput<Op>) {
            const unsigned lo = Uint4Word(lows[j / 4], j & 3);
            const unsigned sign = (signs << j) & msb;
            const unsigned patch = scratch[j * 32];
            const unsigned raw_lo = lo ^ (patch & msb);
            const unsigned high = (patch & ~msb) | sign;
            unsigned a0 = __byte_perm(raw_lo, high, 0x5140);
            unsigned a1 = __byte_perm(raw_lo, high, 0x7362);
            x = ZipCCLAddPair(a0, x);
            y = ZipCCLAddPair(a1, y);
        }
        if constexpr (!EncodesOutput<Op>) {
            if (j & 1) {
                sums[j / 2].z = x;
                sums[j / 2].w = y;
            } else {
                sums[j / 2].x = x;
                sums[j / 2].y = y;
            }
            continue;
        }
        const unsigned e = __byte_perm(x >> 7, y >> 7, 0x6420);
        scratch[j * 32] = e;
        unsigned below, above;
        // Seven-bit sums stay within a byte. Bit 7 flags the bounds;
        // the low three bits of biased already contain the code.
        const unsigned v = e & ~msb;
        const unsigned lower = v + (128 - (next & 127)) * ones;
        const unsigned biased = v + ((121 - next) & 127) * ones;
        if constexpr (OutputWindow == WindowRange::Low) {
            below = ~lower & ~e;
            above = biased | e;
        } else if constexpr (OutputWindow == WindowRange::High) {
            below = ~lower | ~e;
            above = biased & e;
        } else {
            below = ~lower & ~e;
            above = biased & e;
        }
        const unsigned normal = ~ExpandByteSignBits(below | above);
        const unsigned mantissa = __byte_perm(x, y, 0x6420) & ~msb;
        const unsigned literal = ~normal;
        const unsigned c = biased & normal;
        const unsigned normal_low = mantissa | ((c << 7) & msb);
        out_sign |= (__byte_perm(x, y, 0x7531) & msb) >> j;
        exceptions |= (literal & msb) >> j;
        out_d[j / 4] |= ((c >> 1) & 0x03030303u) << (2 * (j & 3));
        reinterpret_cast<unsigned*>(&out_low[j / 4])[j & 3] = normal_low;
    }
    if constexpr (!EncodesOutput<Op>) {
        auto* out = reinterpret_cast<uint4*>(dst.code_mantissa);
        if constexpr (Op == SegmentOp::CopySend) {
            ZipCCLSendSums(out + seg * 128, shared, sums);
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) out[word * 4 + i] = sums[i];
        }
        __syncwarp();
        return;
    }
    // Release fixed-stream results before reserving variable-length outlier storage.
    auto* mantissa = reinterpret_cast<uint4*>(dst.code_mantissa) + seg * 64 + lane;
    mantissa[0] = out_low[0];
    mantissa[32] = out_low[1];
    dst.codes_2bit[word] = make_uint2(out_d[0], out_d[1]);
    dst.signs[word] = out_sign;
    const unsigned size = __popc(exceptions);
    const unsigned reserved = SegmentStorageBytes(__reduce_add_sync(0xffffffffu, size));
    const unsigned prior = ReserveSegment(state, reserved);
    unsigned pos = WarpExclusivePrefix(size);
    auto* slot = FinishSegment(dst, seg, reserved, prior);
    while (exceptions) {
        slot[pos++] = scratch_bytes[ZipCCLScratchByte(exceptions)];
        exceptions &= exceptions - 1;
    }
    __syncwarp();
}

} // namespace device
} // namespace zipccl
