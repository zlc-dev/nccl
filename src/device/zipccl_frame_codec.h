#pragma once
#include <cuda/atomic>
#include "zipccl_segment.h"

namespace ncclZipRing {
using namespace zipccl::device;
static_assert(ncclZipCtasPerChannel == 2, "one pair of CTAs per channel");
constexpr unsigned stepsPerSlice = NCCL_STEPS / ncclZipFifoSlices;
static_assert(stepsPerSlice >= 2, "need distinct joining and completed steps");
constexpr unsigned maxSegments = FrameLayout(ncclZipRawSliceBytes / sizeof(uint16_t)).segments;
static_assert(maxSegments <= ncclZipWorkerWarps * kIndicesPerWarp, "index scratch too small");
static_assert(maxSegments * kDreValuesPerWarp < (1u << 21), "segment index offset overflow");
static_assert(sizeof(RingFrameHeader) + ncclZipRawSliceBytes <= stepsPerSlice * ncclZipStepBytes,
              "raw frame exceeds FIFO slice");

__device__ __forceinline__ unsigned* indexScratch() {
  auto* scratch = static_cast<unsigned char*>(ncclScratchForWarp(0));
  return reinterpret_cast<unsigned*>(scratch + ncclZipWorkerWarps * kSegmentScratchBytes);
}

// After acquiring credit, CTA 0 can join a first send until CTA 1 closes it.
// A slot holds a previous step, step+1 (helper active), or the completed step.
// Never reset the tag: a late helper must skip even a recycled FIFO slot.
using StepRef = cuda::atomic_ref<uint64_t, cuda::thread_scope_system>;

__device__ __forceinline__ StepRef assistTag(ncclZipChannelState& state, uint64_t step) {
  return StepRef(state.sendAssist[(step % NCCL_STEPS) / stepsPerSlice]);
}

__device__ __forceinline__ bool tryAssist(ncclZipChannelState& state, uint64_t step) {
  auto tag = assistTag(state, step);
  uint64_t old = tag.load(cuda::memory_order_relaxed);
  return old <= step && tag.compare_exchange_strong(old, step + 1, cuda::memory_order_relaxed);
}

template<class P>
__device__ inline void finishFirstSend(P& p, int tid, ncclZipChannelState& state, uint64_t step) {
  p.syncCodecWorkers();
  if (tid != 0) return;
  auto tag = assistTag(state, step);
  const uint64_t target = step + stepsPerSlice;
  if (blockIdx.y == 0) {
    tag.store(target, cuda::memory_order_release);
    return;
  }
  uint64_t old = tag.load(cuda::memory_order_acquire);
  if (old <= step && tag.compare_exchange_strong(old, target, cuda::memory_order_acquire)) return;
  int abort = 0, spins = 0;
  while (old < target) {
    if (checkAbort(abort, 1, spins)) break;
    old = tag.load(cuda::memory_order_acquire);
  }
}

// Ordinary paired slices: a later release from CTA 1 covers its earlier slices.
template<class P>
__device__ inline void finishSlice(P& p, int tid, uint64_t& completed, uint64_t step) {
  p.syncCodecWorkers();
  if (tid != 0) return;
  StepRef done(completed);
  const uint64_t target = step + stepsPerSlice;
  if (blockIdx.y != 0) {
    done.store(target, cuda::memory_order_release);
  } else {
    int abort = 0, spins = 0;
    while (done.load(cuda::memory_order_acquire) < target)
      if (checkAbort(abort, 1, spins)) break;
  }
}

__device__ inline unsigned window(float sigma) {
  if (!(sigma > 0) || !isfinite(sigma)) return 0;
  float logSigma = log2f(sigma);
  int lo = max(-127, min(121, __float2int_rd(logSigma - 5.3606617f)));
  float x = exp2f(lo - logSigma - 0.5f);
  return 127 + lo + (erff(256*x) - erff(2*x) > erff(128*x) - erff(x));
}

// Sends share one queue per FIFO slot. Final local copies keep their static stride.
template<bool Send, class Full, class Tail>
__device__ __forceinline__ void forSegments(unsigned n, ncclZipSliceCounters* counter, bool overlap,
                                            Full processFull, Tail processTail) {
  const unsigned warp = threadIdx.x / kWarpSize, lane = threadIdx.x % kWarpSize;
  const unsigned stride = (overlap ? 1 : ncclZipCtasPerChannel) * ncclZipWorkerWarps;
  unsigned seg = overlap ? warp : warp * ncclZipCtasPerChannel + blockIdx.y;
  if constexpr (Send) {
    // While CTA 0 finishes the previous DRC, CTA 1 owns the first stride.
    // CTA 0 has no reserved segments and can only take unclaimed tickets.
    if (overlap && blockIdx.y == 0) {
      unsigned ticket = lane == 0 ? atomicAdd(&counter->nextSegment, 1u) : 0;
      seg = stride + __shfl_sync(0xffffffffu, ticket, 0);
    }
  }
  const unsigned full = n / kDreValuesPerWarp;
  // Delay the ticket broadcast so the atomic can overlap segment processing.
  while (seg < full) {
    unsigned ticket = seg;
    if constexpr (Send) ticket = lane == 0 ? atomicAdd(&counter->nextSegment, 1u) : 0;
    processFull(seg);
    if constexpr (Send) ticket = __shfl_sync(0xffffffffu, ticket, 0);
    seg = stride + ticket;
  }
  if (seg < FrameLayout(n).segments) processTail(seg);
}

template<SegmentOp Op, WindowParity InputWindow, WindowRange OutputWindow>
__device__ __noinline__ void transform(const uint8_t* input, uint8_t* output, const uint16_t* local,
                                      unsigned n, unsigned base, unsigned next, ncclZipSliceCounters* counter,
                                      uint8_t* outliers, bool overlap) {
  const auto layout = FrameLayout(n);
  EncodedInput src{};
  EncodedOutput dst{};
  if constexpr (DecodesInput<Op>) src = MakeInput(input, layout);
  if constexpr (Op == SegmentOp::ReduceEncode) src.code_mantissa = input;
  if constexpr (EncodesOutput<Op>) {
    dst = MakeOutput(output, layout);
    dst.outliers = outliers;
  } else dst.code_mantissa = output;

  auto* scratch = static_cast<unsigned char*>(ncclScratchForWarp(0));
  auto* buf = scratch + (threadIdx.x / kWarpSize) * kSegmentScratchBytes;
  auto* indices = indexScratch();
  // Only the final copy and the next chunk's first send can overlap.
  constexpr bool canOverlap = Op == SegmentOp::Copy || Op == SegmentOp::Encode;
  forSegments<Op != SegmentOp::Copy>(n, counter, canOverlap && overlap,
      [&](unsigned seg) {
        const unsigned entry = DecodesInput<Op> ? indices[seg] : 0;
        ProcessSegment<Op, InputWindow, OutputWindow>(
            src, base, local, next, dst, seg, entry, buf, &counter->outlierBytes);
      },
      [&](unsigned seg) {
        const unsigned entry = DecodesInput<Op> ? indices[seg] : 0;
        ProcessTail<Op>(src, base, local, n, next, dst, seg, entry, buf, &counter->outlierBytes);
      });
}

template<SegmentOp Op, WindowParity InputWindow>
__device__ __forceinline__ void dispatchWindow(const uint8_t* input, uint8_t* output, const uint16_t* local,
                                         unsigned n, unsigned base, unsigned next, ncclZipSliceCounters* counter,
                                         uint8_t* outliers, bool overlap) {
  if constexpr (EncodesOutput<Op>) {
    if (next >= 128) return transform<Op, InputWindow, WindowRange::High>(input, output, local, n, base, next, counter, outliers, overlap);
    if (next > 121) return transform<Op, InputWindow, WindowRange::Cross>(input, output, local, n, base, next, counter, outliers, overlap);
  }
  transform<Op, InputWindow, WindowRange::Low>(input, output, local, n, base, next, counter, outliers, overlap);
}

template<SegmentOp Op>
__device__ __forceinline__ void dispatch(const uint8_t* input, uint8_t* output, const uint16_t* local,
                                         unsigned n, unsigned base, unsigned next, ncclZipSliceCounters* counter,
                                         uint8_t* outliers, bool overlap) {
  if constexpr (DecodesInput<Op>) {
    if (base & 1) return dispatchWindow<Op, WindowParity::Odd>(input, output, local, n, base, next, counter, outliers, overlap);
  }
  dispatchWindow<Op, WindowParity::Even>(input, output, local, n, base, next, counter, outliers, overlap);
}

__device__ __forceinline__ void copyOutliers(int tid, uint8_t* dst, const uint8_t* src, unsigned bytes) {
  constexpr unsigned workers = ncclZipWorkerWarps * 32;
  for (unsigned i = tid; i < bytes / 16; i += workers)
    reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[i];
  // Segment reservations are multiples of four bytes, including the last one.
  unsigned tail = (bytes / 16) * 4 + tid;
  if (tail < bytes / 4) reinterpret_cast<unsigned*>(dst)[tail] = reinterpret_cast<const unsigned*>(src)[tail];
}

// The BF16 rank stride and slice boundaries are multiples of eight values.
template<bool Reduce, bool Send>
__device__ __forceinline__ void rawTransfer(const uint8_t* input, const uint16_t* local, uint8_t* output,
                                            unsigned n, ncclZipSliceCounters* counter, bool overlap) {
  constexpr unsigned vectors = kDreValuesPerWarp / 8;
  const unsigned lane = threadIdx.x % kWarpSize;
  const auto* a = reinterpret_cast<const uint4*>(input);
  const auto* b = reinterpret_cast<const uint4*>(local);
  auto* dst = reinterpret_cast<uint4*>(output);
  auto load = [&](unsigned i) {
    if constexpr (Reduce) return ZipCCLAddVector(a[i], b[i]);
    else return b[i];
  };
  forSegments<Send>(n, counter, overlap,
      [&](unsigned seg) {
        const unsigned first = seg * vectors + lane;
        uint4 values[vectors / kWarpSize];
#pragma unroll
        for (unsigned k = 0; k < vectors / kWarpSize; ++k) values[k] = load(first + k * kWarpSize);
#pragma unroll
        for (unsigned k = 0; k < vectors / kWarpSize; ++k) dst[first + k * kWarpSize] = values[k];
      },
      [&](unsigned seg) {
        for (unsigned i = seg * vectors + lane; i < n / 8; i += kWarpSize) dst[i] = load(i);
      });
}

template<SegmentOp Op, class P>
__device__ int run(P& p, int tid, const uint16_t* local, unsigned n, const float* suppliedSigma,
                   const RingFrameHeader* src, RingFrameHeader* dst, uint16_t* dense,
                   ncclZipChannelState& state, uint64_t step, uint8_t* outliers, bool overlap, bool rawRecv, bool rawSend) {
  constexpr bool recv = Op != SegmentOp::Encode, send = Op != SegmentOp::Copy;
  const bool firstSend = !recv && overlap;
  const bool publisher = blockIdx.y == unsigned(firstSend);
  const bool leader = publisher && tid == 0;
  if (ncclShmem.aborted) return 0;
  const bool decode = recv && !rawRecv;
  const bool encode = send && !rawSend;
  const auto* input = recv ? reinterpret_cast<const uint8_t*>(src + 1) : nullptr;
  auto* output = send ? reinterpret_cast<uint8_t*>(dst + 1) : reinterpret_cast<uint8_t*>(dense);
  const unsigned slot = (step % NCCL_STEPS) / stepsPerSlice;
  auto* counter = &state.reservations[slot];
  if (encode) outliers += slot * ncclZipOutlierBytes;
  if (decode) {
    const auto layout = FrameLayout(n);
    if (tid < layout.segments) indexScratch()[tid] = MakeInput(input, layout).segment_indices[tid];
  }
  const unsigned base = decode ? src->base : 0;
  unsigned next = 0;
  float sigma = 0;
  unsigned contributors = 1;
  if constexpr (send) {
    if (leader || (encode && tid % 32 == 0)) {
      sigma = *suppliedSigma;
      if (!isfinite(sigma) || sigma < 0) sigma = 0;
      if constexpr (recv) {
        sigma = hypotf(src->sigma, sigma);
        if (leader) contributors += src->contributors;
      }
      if (encode) next = window(sigma);
    }
    if (encode) next = __shfl_sync(0xffffffffu, next, 0);
  }
  if (decode) {
    p.syncCodecWorkers();
    if (encode) dispatch<SegmentOp::Dre>(input, output, local, n, base, next, counter, outliers, false);
    else {
      constexpr auto mode = send ? SegmentOp::CopySend : SegmentOp::Copy;
      dispatch<mode>(input, output, local, n, base, 0, counter, nullptr, overlap);
    }
  } else if (encode) {
    constexpr auto mode = recv ? SegmentOp::ReduceEncode : SegmentOp::Encode;
    dispatch<mode>(input, output, local, n, 0, next, counter, outliers, overlap);
  } else {
    rawTransfer<recv, send>(input, local, output, n, counter, overlap);
  }
  // A solo DRC needs only the normal Simple barrier before posting head.
  if (!send && overlap) return 0;
  if (firstSend) finishFirstSend(p, tid, state, step);
  else finishSlice(p, tid, send ? state.sendDone : state.recvDone, step);
  if constexpr (send) {
    // The publishing CTA owns the final count, outlier copy and frame header.
    if (!publisher) return 0;
    if (rawSend) {
      if (tid != 0) return 0;
      const unsigned bytes = sizeof(RingFrameHeader) + n * sizeof(uint16_t);
      *dst = {n, contributors, 0, 1, sigma, bytes};
      counter->nextSegment = 0;
      return bytes;
    }
    __shared__ unsigned used;
    if (tid == 0) used = counter->outlierBytes;
    p.syncCodecWorkers();
    if (ncclShmem.aborted) return 0;
    const unsigned offset = FrameLayout(n).outliers;
    copyOutliers(tid, output + offset, outliers, used);
    if (tid != 0) return 0;
    unsigned bytes = sizeof(RingFrameHeader) + offset + used;
    *dst = {n, contributors, uint16_t(next), 0, sigma, bytes};
    // Reset before posting; neither CTA can reuse this FIFO slot until credit returns.
    *counter = {};
    return bytes;
  }
  return 0;
}
} // namespace ncclZipRing
