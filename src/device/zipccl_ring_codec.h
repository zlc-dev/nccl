#pragma once

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#include "zipccl_frame_codec.h"

template<class Prims, zipccl::device::SegmentOp Op>
struct ZipCclRingProcess {
  Prims* prims;
  ncclDevWorkColl* work;
  intptr_t inpIx, outIx;
  int eltN;
  bool overlap;
  bool rawRecv, rawSend;

  __device__ ncclZipChannelState& channelState() const {
    auto* comm = reinterpret_cast<ncclKernelCommAndChannels*>(ncclShmem.args.comm);
    return comm->zipState[ncclShmem.channelId];
  }

  __device__ bool independentSend() const {
    return Op == zipccl::device::SegmentOp::Encode && overlap;
  }

  __device__ bool publishes() const { return blockIdx.y == unsigned(independentSend()); }

  __device__ bool joinSend(uint64_t step) const {
    return !independentSend() || blockIdx.y != 0 || ncclZipRing::tryAssist(channelState(), step);
  }

  __device__ static uint64_t& fifoStep() {
    __shared__ uint64_t step;
    return step;
  }

  __device__ int sliceSize() const { return divUp(eltN, 16 * ncclZipSlicesPerChunk) * 16; }
  __device__ int sliceElements(int slice) const {
    return min(sliceSize(), max(0, eltN - slice * sliceSize()));
  }

  template<int Slices, int, int, int, int, int, int>
  __device__ void operator()(int tid, int, int slice, int, int nSrcs, void** srcs,
                             int nDsts, void** dsts, int32_t* sizes, uint32_t, uint32_t) {
    using namespace zipccl::device;
    static_assert(Slices == ncclZipSlicesPerChunk, "Simple slice count mismatch");
    constexpr bool recv = Op != SegmentOp::Encode, send = Op != SegmentOp::Copy;
    const int begin = min(eltN, slice * sliceSize());
    const int n = sliceElements(slice);
    if ((recv && !nSrcs) || (send && !nDsts)) return;
    auto* comm = reinterpret_cast<ncclKernelCommAndChannels*>(ncclShmem.args.comm);
    const unsigned channel = ncclShmem.channelId;
    const auto* local = static_cast<const uint16_t*>(work->sendbuff) + inpIx + begin;
    auto* dense = send ? nullptr : static_cast<uint16_t*>(work->recvbuff) + outIx + begin;
    auto* outliers = send && !rawSend ? comm->zipSendOutliers + channel * ncclZipFifoSlices * ncclZipOutlierBytes : nullptr;
    int bytes = ncclZipRing::run<Op>(*prims, tid, local, n, work->zipSigma,
        recv ? static_cast<const RingFrameHeader*>(srcs[0]) : nullptr,
        send ? static_cast<RingFrameHeader*>(dsts[0]) : nullptr, dense, comm->zipState[channel], fifoStep(),
        outliers, overlap, rawRecv, rawSend);
    if (send && tid == 0 && publishes()) sizes[0] = bytes / sizeof(uint16_t);
  }
};

template<int Slices, int Steps, int Unroll, int Srcs, int Dsts>
struct ReduceScatterRingCodec<__nv_bfloat16, FuncSum<__nv_bfloat16>, ProtoSimple<Slices, Steps, Unroll, Srcs, Dsts>> {
  static constexpr bool IsEncoded = true;
  static_assert(Steps * ncclZipFifoSlices == NCCL_STEPS, "ZipCCL counter count must match the FIFO");
  using Op = zipccl::device::SegmentOp;
  bool rawRecv, rawSend;

  template<class P> __device__ void encodeSend(P& p, ncclDevWorkColl* w, intptr_t in, int n, bool hasPrev = false) const {
    p.template process<0, 1, true>(ZipCclRingProcess<P, Op::Encode>{&p, w, in, 0, n, hasPrev, false, rawSend});
  }
  template<class P> __device__ void decodeReduceEncodeSend(P& p, ncclDevWorkColl* w, intptr_t in, int n) const {
    p.template process<1, 1, true>(ZipCclRingProcess<P, Op::Dre>{&p, w, in, 0, n, false, rawRecv, rawSend});
  }
  template<class P> __device__ void decodeReduceCopy(P& p, ncclDevWorkColl* w, intptr_t in,
                                                     intptr_t out, int n, bool, bool hasNext = false) const {
    if (hasNext && blockIdx.y != 0) return p.zipSkipRecvChunk();
    p.template process<1, 0, true>(ZipCclRingProcess<P, Op::Copy>{&p, w, in, out, n, hasNext, rawRecv, false});
  }
};
#endif
