#include "common.h"
#include "reduce_scatter_ring_codec.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

__shared__ ncclShmemData ncclShmem;
using namespace zipccl::device;
constexpr int chunk = ncclZipRawSliceBytes * ncclZipSlicesPerChunk / 2;
constexpr int scratch = RingDreScratchBytes(ncclZipWorkerWarps);

// Loop back the production Simple FIFO on one device, including credit wraparound.
__global__ void loopback(ncclKernelCommAndChannels* comm, ncclDevChannelPeer** peers,
                         ncclDevWorkColl work, int n, bool secondRaw) {
  if (threadIdx.x == 0) {
    ncclShmem.args.comm = &comm->comm;
    ncclShmem.channelId = 0;
    ncclShmem.channel.peers = peers;
    ncclShmem.channel.ring.prev = 0;
    ncclShmem.comm.abortFlag = comm->comm.abortFlag;
    ncclShmem.aborted = 0;
  }
  __syncthreads();
  int peer = 0;
  using Proto = ProtoSimple<ncclZipSlicesPerChunk, REDUCESCATTER_SLICESTEPS>;
  using Codec = ReduceScatterRingCodec<__nv_bfloat16, FuncSum<__nv_bfloat16>, Proto>;
  Primitives<__nv_bfloat16, FuncSum<__nv_bfloat16>, FanSymmetric<1>, 0, Proto, 0> p(
      threadIdx.x, blockDim.x, &peer, &peer, nullptr, nullptr, 0, 0, NCCL_CONN_ZIPCCL, NCCL_CONN_ZIPCCL);
  for (int i = 0; i < 3; ++i) {
    Codec::encodeSend(p, &work, 0, n, i != 0);
    // A loopback has just one send connection. Override its second hop to
    // exercise a change of format as well as the normal same-format path.
    if (secondRaw == p.zipRawSend()) Codec::decodeReduceEncodeSend(p, &work, n, n);
    else p.process<1, 1, true>(ZipCclRingProcess<decltype(p), SegmentOp::Dre>{&p, &work, n, 0, n, false, secondRaw});
    Codec::decodeReduceCopy(p, &work, 2*n, i*n, n, true, i != 2);
  }
}

void check(cudaError_t e) {
  if (e != cudaSuccess) {
    fprintf(stderr, "%s\n", cudaGetErrorString(e));
    exit(1);
  }
}

template<class T> T* allocate(size_t count = 1) {
  T* ptr;
  check(cudaMalloc(&ptr, count * sizeof(T)));
  check(cudaMemset(ptr, 0, count * sizeof(T)));
  return ptr;
}

int main() {
  check(cudaFuncSetAttribute(loopback, cudaFuncAttributeMaxDynamicSharedMemorySize, scratch));
  auto* comm = allocate<ncclKernelCommAndChannels>();
  auto* abortFlag = allocate<unsigned>();
  auto* outliers = allocate<uint8_t>(ncclZipFifoSlices * ncclZipOutlierBytes);
  check(cudaMemcpy(&comm->zipSendOutliers, &outliers, sizeof(outliers), cudaMemcpyHostToDevice));
  check(cudaMemcpy(&comm->comm.abortFlag, &abortFlag, sizeof(abortFlag), cudaMemcpyHostToDevice));
  auto* peer = allocate<ncclDevChannelPeer>();
  auto** peers = allocate<ncclDevChannelPeer*>();
  check(cudaMemcpy(peers, &peer, sizeof(peer), cudaMemcpyHostToDevice));
  auto* progress = allocate<uint64_t>(2);
  auto* input = allocate<uint16_t>(3*chunk);
  auto* output = allocate<uint16_t>(3*chunk + 16);
  auto* sigma = allocate<float>();
  std::vector<uint16_t> x(3*chunk), y(3*chunk);
  auto* local = allocate<char>(ncclZipStepBytes * NCCL_STEPS);
  char* host;
  check(cudaHostAlloc(&host, ncclZipStepBytes * NCCL_STEPS, cudaHostAllocMapped));
  ncclDevChannelPeer links{};
  auto& send = links.send[NCCL_CONN_ZIPCCL];
  auto& recv = links.recv[NCCL_CONN_ZIPCCL];
  send.head = progress;
  send.tail = progress + 1;
  send.stepSize = ncclZipStepBytes;
  ncclDevWorkColl work{};
  work.zipSigma = sigma;
  uint64_t expected = 0;
  for (bool hostFifo : {false, true}) for (bool firstRaw : {false, true}) for (bool secondRaw : {false, true}) {
    send.buffs[NCCL_PROTO_SIMPLE] = hostFifo ? host : local;
    recv = send;
    send.flags = firstRaw ? NCCL_ZIP_RAW_SEND : 0;
    check(cudaMemcpy(peer, &links, sizeof(links), cudaMemcpyHostToDevice));
    for (int n : {8, 16, 24, 32, 88, 96, 104, 120, 2040, 2048, 2056, 4096, 8192+24, chunk-8, chunk}) {
      work.sendbuff = input;
      auto* result = output + 8;
      work.recvbuff = result;
      for (float s : {1.f, 0.f, .02f, 256.f}) {
        for (int i = 0; i < 3*n; ++i) {
          float v = ((i*37%101)-48) * (i%29 ? .0005f : 1.f);
          if (s == 0) v = 1.f + i%7;
          x[i] = __bfloat16_as_ushort(__float2bfloat16(v));
        }
        check(cudaMemcpy(work.sendbuff, x.data(), 6*n, cudaMemcpyHostToDevice));
        check(cudaMemset(result - 1, 0xa5, (3*n + 2) * sizeof(uint16_t)));
        check(cudaMemcpy(sigma, &s, sizeof(s), cudaMemcpyHostToDevice));
        void* args[] = {&comm, &peers, &work, &n, &secondRaw};
        check(cudaLaunchCooperativeKernel((void*)loopback, dim3(1, ncclZipCtasPerChannel),
                                          ncclZipTotalWarps * 32, args, scratch));
        check(cudaDeviceSynchronize());
        check(cudaMemcpy(y.data(), work.recvbuff, 6*n, cudaMemcpyDeviceToHost));
        uint16_t before, after;
        check(cudaMemcpy(&before, result - 1, 2, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(&after, result + 3*n, 2, cudaMemcpyDeviceToHost));
        if (before != 0xa5a5 || after != 0xa5a5) return 4;
        check(cudaMemcpy(&links, peer, sizeof(links), cudaMemcpyDeviceToHost));
        uint64_t steps[2];
        check(cudaMemcpy(steps, progress, sizeof(steps), cudaMemcpyDeviceToHost));
        expected += 6 * REDUCESCATTER_CHUNKSTEPS;
        if (steps[0] != expected || steps[1] != expected || send.step != expected || recv.step != expected) return 2;
        for (unsigned hop = 0; hop < 2; ++hop) {
          RingFrameHeader header;
          const unsigned step = (expected - (2 - hop) * REDUCESCATTER_CHUNKSTEPS) % NCCL_STEPS;
          check(cudaMemcpy(&header, send.buffs[NCCL_PROTO_SIMPLE] + step * ncclZipStepBytes,
                           sizeof(header), cudaMemcpyDefault));
          const unsigned elements = std::min(n, ((n + 31) / 32) * 16);
          const bool raw = hop ? secondRaw : firstRaw;
          if (header.raw != raw || header.elements != elements || header.contributors != hop + 1 ||
              std::abs(header.sigma - (hop ? std::hypot(s, s) : s)) > 1e-5f * s ||
              (raw && header.frameBytes != sizeof(header) + 2 * elements)) return 5;
        }
        for (int i = 0; i < n; ++i) {
          auto a = __ushort_as_bfloat16(x[i]);
          for (int j = 1; j < 3; ++j)
            a = __float2bfloat16(float(a) + float(__ushort_as_bfloat16(x[i+j*n])));
          for (int k = 0; k < 3; ++k) {
            if (__bfloat16_as_ushort(a) != y[k*n+i]) {
              fprintf(stderr, "hostFifo=%d n=%d sigma=%g chunk=%d index=%d expected=%04x actual=%04x\n",
                      hostFifo, n, s, k, i, __bfloat16_as_ushort(a), y[k*n+i]);
              return 3;
            }
          }
        }
      }
    }
  }
  check(cudaFreeHost(host));
  for (void* p : std::vector<void*>{comm, abortFlag, outliers, peer, peers, progress, input, output, sigma, local})
    check(cudaFree(p));
  puts("PASS: paired CTAs, two Simple slices, local/host FIFO wraparound, all raw/ZipCCL hop pairs");
}
