#pragma once
#include <cuda/atomic>
#include "zipccl_segment.h"

namespace ncclZipRing {
using namespace zipccl::device;

struct RecvStage {
  const uint8_t* remote;
  uint8_t* local;
  ncclZipStageProgress* progress;
  uint64_t epoch;

  template<class T> using Atomic = cuda::atomic_ref<T, cuda::thread_scope_device>;

  // Only warp zero of each participating CTA competes for the variable stream.
  __device__ void publishTail(const Layout& layout, unsigned frameBytes) const {
    const unsigned lane = threadIdx.x % 32;
    unsigned owner = 0;
    if (lane == 0) {
      Atomic<uint64_t> claim(progress->ownerStep);
      uint64_t old = claim.load(cuda::memory_order_relaxed);
      owner = old != epoch && claim.compare_exchange_strong(old, epoch, cuda::memory_order_relaxed);
    }
    if (!__shfl_sync(0xffffffffu, owner, 0)) return;

    auto* indices = reinterpret_cast<unsigned*>(local + layout.segment_indices);
    auto* source = reinterpret_cast<const unsigned*>(remote + layout.segment_indices);
    for (unsigned i = lane; i < layout.segments; i += 32) indices[i] = source[i];
    __syncwarp();
    Atomic<unsigned> ready(progress->readyBytes);
    if (lane == 0) {
      // FIFO credit prevents reuse until every consumer has finished this epoch.
      ready.store(0, cuda::memory_order_relaxed);
      Atomic<uint64_t>(progress->indexStep).store(epoch, cuda::memory_order_release);
    }
    const unsigned bytes = frameBytes - sizeof(RingFrameHeader) - layout.outliers;
    auto* dst = local + layout.outliers;
    auto* src = remote + layout.outliers;
    constexpr unsigned batch = 2048;
    for (unsigned start = 0; start < bytes; start += batch) {
      const unsigned end = min(start + batch, bytes);
      uint4 data[4];
#pragma unroll
      for (unsigned j = 0; j < 4; ++j) {
        unsigned i = start / 16 + lane + j * 32;
        if (i < end / 16) data[j] = reinterpret_cast<const uint4*>(src)[i];
      }
#pragma unroll
      for (unsigned j = 0; j < 4; ++j) {
        unsigned i = start / 16 + lane + j * 32;
        if (i < end / 16) reinterpret_cast<uint4*>(dst)[i] = data[j];
      }
      unsigned i = end / 16 * 4 + lane;
      if (i < end / 4) reinterpret_cast<unsigned*>(dst)[i] = reinterpret_cast<const unsigned*>(src)[i];
      __syncwarp();
      if (lane == 0) ready.store(end, cuda::memory_order_release);
    }
  }

  __device__ void copyFixed(const Layout& layout, unsigned seg, unsigned n) const {
    const unsigned lane = threadIdx.x % 32;
    const unsigned begin = seg * kDreValuesPerWarp;
    const unsigned word = seg * 32 + lane;
    const auto* codes = reinterpret_cast<const uint2*>(remote + layout.codes_2bit);
    const auto* signs = reinterpret_cast<const unsigned*>(remote + layout.signs);
    auto* localCodes = reinterpret_cast<uint2*>(local + layout.codes_2bit);
    auto* localSigns = reinterpret_cast<unsigned*>(local + layout.signs);
    if (begin + kDreValuesPerWarp <= n) {
      const auto* in = reinterpret_cast<const uint4*>(remote + begin);
      auto* out = reinterpret_cast<uint4*>(local + begin);
      uint4 a = in[lane], b = in[lane + 32];
      uint2 code = codes[word];
      unsigned sign = signs[word];
      out[lane] = a;
      out[lane + 32] = b;
      localCodes[word] = code;
      localSigns[word] = sign;
    } else {
      for (unsigned i = begin + lane; i < n; i += 32) local[i] = remote[i];
      if (word < layout.groups) {
        localCodes[word] = codes[word];
        localSigns[word] = signs[word];
      }
    }
    __syncwarp();
  }

  __device__ bool waitEntry(const unsigned* indices, unsigned seg, unsigned& entry, unsigned& available) const {
    unsigned ok = 1;
    entry = 0;
    if (threadIdx.x % 32 == 0) {
      int abort = 0, spins = 0;
      if (available == ~0u) {
        Atomic<uint64_t> published(progress->indexStep);
        while (published.load(cuda::memory_order_acquire) != epoch) {
          if (checkAbort(abort, 1, spins)) { ok = 0; break; }
        }
        available = 0;
      }
      if (ok) {
        entry = indices[seg];
        const unsigned length = entry & 2047u;
        Atomic<unsigned> ready(progress->readyBytes);
        while (length && available < (entry >> 11) + length) {
          available = ready.load(cuda::memory_order_acquire);
          if (checkAbort(abort, 1, spins)) { ok = 0; break; }
        }
      }
    }
    __syncwarp();
    entry = __shfl_sync(0xffffffffu, entry, 0);
    return __shfl_sync(0xffffffffu, ok, 0);
  }
};
} // namespace ncclZipRing
