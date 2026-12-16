#pragma once
#include <cuda/atomic>
#include "zipccl_segment.h"

namespace ncclZipRing {
using namespace zipccl::device;
static_assert(ncclZipCtasPerChannel == 2, "one publisher and one follower per channel");
constexpr unsigned stepsPerSlice = NCCL_STEPS / ncclZipFifoSlices;
constexpr unsigned maxSegments = FrameLayout(ncclZipRawSliceBytes / sizeof(uint16_t)).segments;
static_assert(maxSegments <= ncclZipWorkerWarps * kIndicesPerWarp, "index scratch too small");
static_assert(maxSegments * kDreValuesPerWarp < (1u << 21), "segment index offset overflow");
static_assert(sizeof(RingFrameHeader) + ncclZipRawSliceBytes <= stepsPerSlice * ncclZipStepBytes,
              "raw frame exceeds FIFO slice");

__device__ __forceinline__ unsigned* indexScratch() {
  auto* scratch = static_cast<unsigned char*>(ncclScratchForWarp(0));
  return reinterpret_cast<unsigned*>(scratch + ncclZipWorkerWarps * kSegmentScratchBytes);
}

// A later release from CTA 1 also covers its earlier slices. FIFO credits bound
// how far ahead it can run. Only CTA 0 needs to wait before posting head/tail.
template<class P>
__device__ inline void finishSlice(P& p, int tid, uint64_t& completed, uint64_t step) {
  p.syncCodecWorkers();
  if (tid != 0) return;
  cuda::atomic_ref<uint64_t, cuda::thread_scope_system> done(completed);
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

template<SegmentOp Op, WindowParity InputWindow, WindowRange OutputWindow>
__device__ __noinline__ void transform(const uint8_t* input, uint8_t* output, const uint16_t* local,
                                      unsigned n, unsigned base, unsigned next, ncclZipSliceCounters* counter,
                                      uint8_t* outliers, bool overlap) {
  const auto layout = FrameLayout(n);
  EncodedInput src{};
  EncodedOutput dst{};
  if constexpr (DecodesInput<Op>) src = MakeInput(input, layout);
  if constexpr (Op == SegmentOp::ReduceEncode) src.code_mantissa = input;
  if constexpr (Op != SegmentOp::Copy) {
    dst = MakeOutput(output, layout);
    dst.outliers = outliers;
  } else dst.code_mantissa = output;

  // All worker warps share one scratch arena, with indices after the segment tiles.
  auto* scratch = static_cast<unsigned char*>(ncclScratchForWarp(0));
  const unsigned tid = threadIdx.x;
  const bool solo = overlap && (Op == SegmentOp::Copy || Op == SegmentOp::Encode);
  const unsigned ctas = solo ? 1 : ncclZipCtasPerChannel;
  const unsigned stride = ctas * ncclZipWorkerWarps;
  const unsigned warp = tid / 32, lane = tid % 32;
  unsigned first = solo ? warp : warp * ncclZipCtasPerChannel + blockIdx.y;
  if constexpr (Op == SegmentOp::Encode) {
    // CTA 1 owns the initial stride. CTA 0 joins the running queue after DRC,
    // even if CTA 1 has already exhausted this slice.
    if (overlap && blockIdx.y == 0) {
      unsigned ticket = lane == 0 ? atomicAdd(&counter->nextSegment, 1u) : 0;
      first = stride + __shfl_sync(0xffffffffu, ticket, 0);
    }
  }
  const unsigned segments = layout.segments;
  auto* buf = scratch + warp * kSegmentScratchBytes;
  auto* indices = indexScratch();
  const unsigned full = n / kDreValuesPerWarp;
  unsigned seg = first;
  // Delay the ticket broadcast so the atomic can overlap segment processing.
  while (seg < full) {
    unsigned ticket = seg;
    if constexpr (Op != SegmentOp::Copy) {
      ticket = lane == 0 ? atomicAdd(&counter->nextSegment, 1u) : 0;
    }
    const unsigned entry = DecodesInput<Op> ? indices[seg] : 0;
    ProcessSegment<Op, InputWindow, OutputWindow>(
        src, base, local, next, dst, seg, entry, buf, &counter->outlierBytes);
    if constexpr (Op != SegmentOp::Copy) ticket = __shfl_sync(0xffffffffu, ticket, 0);
    seg = stride + ticket;
  }
  if (seg < segments) {
    const unsigned entry = DecodesInput<Op> ? indices[seg] : 0;
    ProcessTail<Op>(src, base, local, n, next, dst, seg, entry, buf, &counter->outlierBytes);
  }
}

template<SegmentOp Op, WindowParity InputWindow>
__device__ __forceinline__ void dispatchWindow(const uint8_t* input, uint8_t* output, const uint16_t* local,
                                         unsigned n, unsigned base, unsigned next, ncclZipSliceCounters* counter,
                                         uint8_t* outliers, bool overlap) {
  if constexpr (Op != SegmentOp::Copy) {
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
template<bool Reduce>
__device__ __forceinline__ void rawTransfer(int tid, const uint8_t* input, const uint16_t* local,
                                            uint8_t* output, unsigned n, bool solo) {
  constexpr unsigned workers = ncclZipWorkerWarps * kWarpSize;
  const unsigned stride = solo ? workers : workers * ncclZipCtasPerChannel;
  for (unsigned i = blockIdx.y * workers + tid; i < n / 8; i += stride) {
    uint4 v = reinterpret_cast<const uint4*>(local)[i];
    if constexpr (Reduce) v = ZipCCLAddVector(reinterpret_cast<const uint4*>(input)[i], v);
    reinterpret_cast<uint4*>(output)[i] = v;
  }
}

template<SegmentOp Op, class P>
__device__ int run(P& p, int tid, const uint16_t* local, unsigned n, const float* suppliedSigma,
                   const RingFrameHeader* src, RingFrameHeader* dst, uint16_t* dense,
                   ncclZipChannelState& state, uint64_t step, uint8_t* outliers, bool overlap, bool rawSend) {
  constexpr bool recv = Op != SegmentOp::Encode, send = Op != SegmentOp::Copy;
  const bool leader = blockIdx.y == 0 && tid == 0;
  if (ncclShmem.aborted) return 0;
  const bool decode = recv && !src->raw;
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
    else dispatch<SegmentOp::Copy>(input, output, local, n, base, 0, counter, nullptr, overlap);
  } else if (encode) {
    constexpr auto mode = recv ? SegmentOp::ReduceEncode : SegmentOp::Encode;
    dispatch<mode>(input, output, local, n, 0, next, counter, outliers, overlap);
  } else {
    rawTransfer<recv>(tid, input, local, output, n, !send && overlap);
  }
  // A solo DRC needs only the normal Simple barrier before posting head.
  if (!send && overlap) return 0;
  finishSlice(p, tid, send ? state.sendDone : state.recvDone, step);
  if constexpr (send) {
    // Only CTA 0 waits for the final allocation count. CTA 1 can immediately
    // work on the next FIFO slot. Simple's post barrier covers the copy.
    if (blockIdx.y != 0) return 0;
    if (rawSend) {
      if (tid != 0) return 0;
      const unsigned bytes = sizeof(RingFrameHeader) + n * sizeof(uint16_t);
      *dst = {n, contributors, 0, 1, sigma, bytes};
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
