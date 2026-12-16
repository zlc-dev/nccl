#include "common.h"
#include "reduce_scatter_ring_codec.h"
#include <cstdio>
#include <cstdlib>
#include <vector>

__shared__ ncclShmemData ncclShmem;
using namespace zipccl::device;
constexpr int capacity = ncclZipStepBytes * REDUCESCATTER_SLICESTEPS;
constexpr int chunk = ncclZipRawSliceBytes * ncclZipSlicesPerChunk / 2;
constexpr int scratch = RingDreScratchBytes(ncclZipWorkerWarps);

// Loop back the production Simple FIFO on one device, including credit wraparound.
__global__ void loopback(ncclKernelCommAndChannels* comm, ncclDevChannelPeer** peers,
                         ncclDevWorkColl work, int n) {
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
    Codec::decodeReduceEncodeSend(p, &work, n, n);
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
  auto* staging = ncclZipEnableRecvStage ? allocate<uint8_t>(ncclZipFifoSlices * capacity) : nullptr;
  auto* outliers = allocate<uint8_t>(ncclZipFifoSlices * ncclZipOutlierBytes);
  check(cudaMemcpy(&comm->zipSendOutliers, &outliers, sizeof(outliers), cudaMemcpyHostToDevice));
  check(cudaMemcpy(&comm->comm.abortFlag, &abortFlag, sizeof(abortFlag), cudaMemcpyHostToDevice));
  check(cudaMemcpy(&comm->zipRecvFrames, &staging, sizeof(staging), cudaMemcpyHostToDevice));
  auto* peer = allocate<ncclDevChannelPeer>();
  auto** peers = allocate<ncclDevChannelPeer*>();
  check(cudaMemcpy(peers, &peer, sizeof(peer), cudaMemcpyHostToDevice));
  auto* progress = allocate<uint64_t>(2);
  auto* input = allocate<uint16_t>(3*chunk + 7);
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
  for (bool staged : {false, true}) {
    send.buffs[NCCL_PROTO_SIMPLE] = staged ? host : local;
    recv = send;
    if (staged) recv.flags |= ncclZipStageRecv;
    check(cudaMemcpy(peer, &links, sizeof(links), cudaMemcpyHostToDevice));
    struct Case { int elements, offset; };
    constexpr Case cases[] = {{1, 0}, {31, 0}, {1025, 0}, {8195, 0}, {chunk-1, 0}, {chunk, 0},
                              {4096, 0}, {4096, 1}, {4096, 2}, {4096, 3}, {4096, 4}, {4096, 5},
                              {4096, 6}, {4096, 7}, {chunk, 7}};
    for (auto [n, offset] : cases) {
      work.sendbuff = input + offset;
      auto* result = output + 8 + ((offset * 5) & 7);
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
        void* args[] = {&comm, &peers, &work, &n};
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
        for (int i = 0; i < n; ++i) {
          auto a = __ushort_as_bfloat16(x[i]);
          for (int j = 1; j < 3; ++j)
            a = __float2bfloat16(float(a) + float(__ushort_as_bfloat16(x[i+j*n])));
          for (int k = 0; k < 3; ++k) {
            if (__bfloat16_as_ushort(a) != y[k*n+i]) {
              fprintf(stderr, "staged=%d n=%d sigma=%g chunk=%d index=%d expected=%04x actual=%04x\n",
                      staged, n, s, k, i, __bfloat16_as_ushort(a), y[k*n+i]);
              return 3;
            }
          }
        }
      }
    }
  }
  check(cudaFreeHost(host));
  for (void* p : std::vector<void*>{comm, abortFlag, staging, outliers, peer, peers, progress, input, output, sigma, local})
    check(cudaFree(p));
  printf("PASS: paired CTAs, two Simple slices, local/host FIFO wraparound, BF16 Encode/DRE/Copy, stage=%d\n",
         int(ncclZipEnableRecvStage));
}
