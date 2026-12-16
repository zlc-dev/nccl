#pragma once

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#include "zipccl_frame_codec.h"

template<class Prims, zipccl::device::SegmentOp Op>
struct ZipCclRingProcess {
  Prims* prims;
  ncclDevWorkColl* work;
  intptr_t inpIx, outIx;
  int eltN;
  bool overlap = false;

  __device__ static uint64_t& fifoStep(bool send) {
    __shared__ uint64_t steps[2];
    return steps[send];
  }

  __device__ int sliceSize() const { return divUp(eltN, 16 * ncclZipSlicesPerChunk) * 16; }
  __device__ int sliceElements(int slice) const {
    return min(sliceSize(), max(0, eltN - slice * sliceSize()));
  }

  template<int Slices, int, int, int, int, int, int>
  __device__ void operator()(int tid, int, int slice, int fifoElements, int nSrcs, void** srcs,
                             int nDsts, void** dsts, int32_t* sizes, uint32_t, uint32_t) {
    using namespace zipccl::device;
    static_assert(Slices == ncclZipSlicesPerChunk, "Simple slice count mismatch");
    constexpr bool decode = Op != SegmentOp::Encode, encode = Op != SegmentOp::Copy;
    const int begin = min(eltN, slice * sliceSize());
    const int n = sliceElements(slice);
    if ((decode && !nSrcs) || (encode && !nDsts)) return;
    auto* comm = reinterpret_cast<ncclKernelCommAndChannels*>(ncclShmem.args.comm);
    const unsigned channel = ncclShmem.channelId;
    const unsigned capacity = fifoElements * sizeof(uint16_t);
    const uint64_t recvStep = decode ? fifoStep(false) : 0;
    const unsigned recvSlot = (recvStep % NCCL_STEPS) / ncclZipRing::stepsPerSlice;
    uint8_t* staged = decode && prims->zipStageRecv() ? comm->zipRecvFrames +
        (channel * ncclZipFifoSlices + recvSlot) * capacity : nullptr;
    const auto* local = static_cast<const uint16_t*>(work->sendbuff) + inpIx + begin;
    auto* dense = encode ? nullptr : static_cast<uint16_t*>(work->recvbuff) + outIx + begin;
    auto* outliers = encode ? comm->zipSendOutliers + channel * ncclZipFifoSlices * ncclZipOutlierBytes : nullptr;
    int bytes = ncclZipRing::run<Op>(*prims, tid, local, n, work->zipSigma,
        decode ? static_cast<const RingFrameHeader*>(srcs[0]) : nullptr,
        encode ? static_cast<RingFrameHeader*>(dsts[0]) : nullptr, dense, comm->zipState[channel], fifoStep(encode),
        outliers, staged, recvStep, overlap);
    if (encode && tid == 0 && blockIdx.y == 0) sizes[0] = bytes / sizeof(uint16_t);
  }
};

template<int Slices, int Steps, int Unroll, int Srcs, int Dsts>
struct ReduceScatterRingCodec<__nv_bfloat16, FuncSum<__nv_bfloat16>, ProtoSimple<Slices, Steps, Unroll, Srcs, Dsts>> {
  static constexpr bool IsEncoded = true;
  static_assert(Steps * ncclZipFifoSlices == NCCL_STEPS, "ZipCCL counter count must match the FIFO");
  using Op = zipccl::device::SegmentOp;

  template<class P> static __device__ void encodeSend(P& p, ncclDevWorkColl* w, intptr_t in, int n, bool hasPrev = false) {
    p.template process<0, 1, true>(ZipCclRingProcess<P, Op::Encode>{&p, w, in, 0, n, hasPrev});
  }
  template<class P> static __device__ void decodeReduceEncodeSend(P& p, ncclDevWorkColl* w, intptr_t in, int n) {
    p.template process<1, 1, true>(ZipCclRingProcess<P, Op::Dre>{&p, w, in, 0, n});
  }
  template<class P> static __device__ void decodeReduceCopy(P& p, ncclDevWorkColl* w, intptr_t in,
                                                            intptr_t out, int n, bool, bool hasNext = false) {
    if (hasNext && blockIdx.y != 0) return p.zipSkipRecvChunk();
    p.template process<1, 0, true>(ZipCclRingProcess<P, Op::Copy>{&p, w, in, out, n, hasNext});
  }
};
#endif
