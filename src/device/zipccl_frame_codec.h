#pragma once
#include <cuda/atomic>
#include "zipccl_segment.h"

namespace ncclZipRing {
using namespace zipccl::device;
static_assert(ncclZipCtasPerChannel == 2, "pair barrier requires two CTAs");
static_assert(ncclZipSlicesPerChunk >= 2, "counter reuse requires an intervening slice");
static_assert(ncclZipRawSliceBytes <= 2 * kDreValuesPerWarp * ncclZipWorkerWarps *
              ncclZipCtasPerChannel * kIndicesPerWarp, "index scratch too small");

// Each pair of arrivals advances the generation. An early CTA can enter the
// next generation but cannot finish it until its peer has observed this one.
template<bool Staging, class P>
__device__ inline void join(P& p, int tid, ncclZipChannelState& state) {
  p.syncCodecWorkers();
  if (tid == 0) {
    constexpr auto scope = Staging ? cuda::thread_scope_device : cuda::thread_scope_system;
    cuda::atomic_ref<unsigned, scope> arrivals(state.arrivals);
    unsigned old = arrivals.fetch_add(1u, cuda::memory_order_acq_rel);
    if (!(old & 1)) {
      int abort = 0, spins = 0;
      while (arrivals.load(cuda::memory_order_acquire) == old + 1)
        if (checkAbort(abort, 1, spins)) break;
    }
  }
  // After compute only the leader consumes the result. process() barriers before posting.
  if constexpr (Staging) p.syncCodecWorkers();
}

__device__ inline unsigned window(float sigma) {
  if (!(sigma > 0) || !isfinite(sigma)) return 0;
  float logSigma = log2f(sigma);
  int lo = max(-127, min(121, __float2int_rd(logSigma - 5.3606617f)));
  float x = exp2f(lo - logSigma - 0.5f);
  return 127 + lo + (erff(256*x) - erff(2*x) > erff(128*x) - erff(x));
}

struct Payload {
  EncodedInput src;
  EncodedOutput dst;
  const uint16_t* local;
  unsigned n, base, next;
  unsigned* counter;
};

template<SegmentOp Op, WindowParity InputWindow, WindowRange OutputWindow>
__device__ __noinline__ void transform(const Payload& a, unsigned tid, unsigned char* scratch) {
  constexpr unsigned stride = ncclZipCtasPerChannel * ncclZipWorkerWarps;
  const unsigned warp = tid / 32, lane = tid % 32;
  const unsigned first = warp * ncclZipCtasPerChannel + blockIdx.y;
  const unsigned segments = (a.n + 1023) / 1024;
  auto* buf = scratch + warp * kSegmentScratchBytes;
  auto* indices = reinterpret_cast<unsigned*>(scratch + ncclZipWorkerWarps * kSegmentScratchBytes)
                  + warp * kIndicesPerWarp;
  if constexpr (Op != SegmentOp::Encode) {
    unsigned index = first + lane * stride;
    if (index < segments) indices[lane] = a.src.segment_indices[index];
    __syncwarp();
  }
  const bool aligned = !(reinterpret_cast<uintptr_t>(a.local) & 15) &&
      (Op != SegmentOp::Copy || !(reinterpret_cast<uintptr_t>(a.dst.code_mantissa) & 15));
  const unsigned full = aligned ? a.n / kDreValuesPerWarp : 0;
  unsigned seg = first, r = 0;
  for (; seg < full; seg += stride, ++r) {
    const unsigned entry = Op == SegmentOp::Encode ? 0 : indices[r];
    ProcessSegment<true, Op, InputWindow, OutputWindow>(a.src, a.base, a.local, a.n, a.next, a.dst,
                                                      seg, entry, buf, a.counter);
  }
  for (; seg < segments; seg += stride, ++r) {
    const unsigned entry = Op == SegmentOp::Encode ? 0 : indices[r];
    ProcessSegment<false, Op, InputWindow, OutputWindow>(a.src, a.base, a.local, a.n, a.next, a.dst,
                                                       seg, entry, buf, a.counter);
  }
}

template<SegmentOp Op, WindowParity InputWindow>
__device__ inline void dispatch(const Payload& a, unsigned tid, unsigned char* scratch) {
  if constexpr (Op != SegmentOp::Copy) {
    if (a.next >= 128) return transform<Op, InputWindow, WindowRange::High>(a, tid, scratch);
    if (a.next > 121) return transform<Op, InputWindow, WindowRange::Cross>(a, tid, scratch);
  }
  transform<Op, InputWindow, WindowRange::Low>(a, tid, scratch);
}

template<SegmentOp Op, class P>
__device__ int run(P& p, int tid, const uint16_t* local, unsigned n, const float* suppliedSigma,
                   const RingFrameHeader* src, RingFrameHeader* dst, uint16_t* dense,
                   ncclZipChannelState& state, unsigned slice, uint8_t* staging, unsigned capacity) {
  constexpr bool decode = Op != SegmentOp::Encode, encode = Op != SegmentOp::Copy;
  const bool leader = blockIdx.y == 0 && tid == 0;
  if (decode && staging) {
    unsigned bytes = min(src->frameBytes, capacity);
    unsigned i = blockIdx.y * ncclZipWorkerWarps * 32 + tid;
    constexpr unsigned stride = ncclZipCtasPerChannel * ncclZipWorkerWarps * 32;
    for (; i < bytes / 16; i += stride)
      reinterpret_cast<uint4*>(staging)[i] = reinterpret_cast<const uint4*>(src)[i];
    for (unsigned j = (bytes & ~15u) + blockIdx.y * ncclZipWorkerWarps * 32 + tid; j < bytes; j += stride)
      staging[j] = reinterpret_cast<const uint8_t*>(src)[j];
    src = reinterpret_cast<const RingFrameHeader*>(staging);
    join<true>(p, tid, state);
  }
  if (ncclShmem.aborted) return 0;
  auto layout = FrameLayout(n);
  auto* scratch = static_cast<unsigned char*>(p.codecScratch());
  Payload a{};
  a.local = local;
  a.n = n;
  a.counter = &state.outlierBytes[slice];
  if constexpr (decode) {
    a.src = MakeInput(reinterpret_cast<const uint8_t*>(src + 1), layout);
    a.base = src->base;
  }
  float sigma = 0;
  unsigned contributors = 1;
  if constexpr (encode) {
    if (tid % 32 == 0) {
      sigma = *suppliedSigma;
      if (!isfinite(sigma) || sigma < 0) sigma = 0;
      if constexpr (decode) {
        sigma = hypotf(src->sigma, sigma);
        if (leader) contributors += src->contributors;
      }
      a.next = window(sigma);
    }
    a.next = __shfl_sync(0xffffffffu, a.next, 0);
    a.dst = MakeOutput(reinterpret_cast<uint8_t*>(dst + 1), layout);
  } else {
    a.dst.code_mantissa = reinterpret_cast<uint8_t*>(dense);
  }
  if constexpr (!decode) dispatch<Op, WindowParity::Even>(a, tid, scratch);
  else if (a.base & 1) dispatch<Op, WindowParity::Odd>(a, tid, scratch);
  else dispatch<Op, WindowParity::Even>(a, tid, scratch);
  join<false>(p, tid, state);
  if (leader && encode && !ncclShmem.aborted) {
    unsigned bytes = sizeof(RingFrameHeader) + layout.outliers + *a.counter;
    *dst = {n, contributors, uint16_t(a.next), 0, sigma, bytes};
    // Initially zero. Both CTAs must join on the next slice before reusing this counter.
    *a.counter = 0;
    return bytes;
  }
  return 0;
}
} // namespace ncclZipRing
