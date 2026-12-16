#include <nccl.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

#include <pthread.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

#ifdef ZIPCCL_BENCH_MPI
#include <mpi.h>
#else
#include <arpa/inet.h>
#include <array>
#include <netinet/tcp.h>
#include <sys/socket.h>
#endif

namespace {
using BF = __nv_bfloat16;

void check(cudaError_t e, const char* call) {
  if (e != cudaSuccess) throw std::runtime_error(std::string(call) + ": " + cudaGetErrorString(e));
}
void check(ncclResult_t e, const char* call) {
  if (e != ncclSuccess) throw std::runtime_error(std::string(call) + ": " + ncclGetErrorString(e));
}
#define CHECK(call) check((call), #call)

enum class Mix { None, Separate, Grouped };

struct Options {
  size_t begin = 1 << 20, end = 64 << 20;
  int gpus = 4, factor = 2, warmup = 5, iterations = 20, validate = 1;
  unsigned long long seed = 1234;
  float sigma = 0.02f;
  bool native = false;
  bool supplySigma = false;
  bool allOutliers = false;
  Mix mix = Mix::None;
#ifndef ZIPCCL_BENCH_MPI
  int nodes = 1, nodeRank = -1;
  sockaddr_in master{};
#endif
};

void usage() {
  puts("zipccl_reduce_scatter_perf [-g GPUs] [-b minBytes] [-e maxBytes] [-f factor]\n"
       "  [-w warmups] [-n iterations] [-c 0|1] [--sigma stddev] [--seed integer] [--native]\n"
       "  [--mix separate|grouped] alternates AllGather and ReduceScatter on the same stream.\n"
       "Without --sigma, generate inputs at sigma=0.02 and supply that device scalar.\n"
       "--all-outliers uses positive BF16 inputs and supplies device sigma=0 to ZipCCL.\n"
       "Sizes are total uncompressed send bytes per GPU. K/M/G use powers of 1024.\n"
       "Each GPU receives size / global ranks bytes. BF16 Sum, out-of-place.");
#ifdef ZIPCCL_BENCH_MPI
  puts("Launch with mpirun, one process per GPU. -g defaults to the MPI world size.");
#else
  puts("-g is GPUs per node. Launch once per node, one process per local GPU.\n"
       "Multi-node: --nodes N --node-rank 0..N-1 --master IPv4:port (node 0).\n"
       "Use identical benchmark settings on all nodes.");
#endif
}

unsigned long long number(const std::string& s, bool sizes = false) {
  if (s.empty() || s[0] < '0' || s[0] > '9') throw std::invalid_argument("invalid number: " + s);
  char* end;
  errno = 0;
  auto value = std::strtoull(s.c_str(), &end, 10);
  unsigned shift = 0;
  if (sizes && *end && !end[1]) {
    switch (*end) {
      case 'k': case 'K': shift = 10; break;
      case 'm': case 'M': shift = 20; break;
      case 'g': case 'G': shift = 30; break;
    }
  }
  if ((*end && !shift) || errno || value > (ULLONG_MAX >> shift))
    throw std::invalid_argument("invalid number: " + s);
  return value << shift;
}

Options parse(int argc, char** argv, int defaultGpus = 4) {
  Options o;
  o.gpus = defaultGpus;
  for (int i = 1; i < argc; ++i) {
    std::string key = argv[i];
    if (key == "-h" || key == "--help") { usage(); std::exit(0); }
    if (key == "--native") { o.native = true; continue; }
    if (key == "--all-outliers") { o.allOutliers = true; continue; }
    // Accept the old flag in existing benchmark commands.
    if (key == "--multi-process") continue;
    if (++i == argc) throw std::invalid_argument("missing value for " + key);
    std::string val = argv[i];
    if (key == "-b") o.begin = number(val, true);
    else if (key == "-e") o.end = number(val, true);
    else if (key == "--seed") o.seed = number(val);
#ifndef ZIPCCL_BENCH_MPI
    else if (key == "--master") {
      auto pos = val.find(':');
      if (pos == std::string::npos || inet_pton(AF_INET, val.substr(0, pos).c_str(), &o.master.sin_addr) != 1)
        throw std::invalid_argument("--master requires IPv4:port");
      auto port = number(val.substr(pos + 1));
      if (!port || port > 65535) throw std::invalid_argument("invalid master port");
      o.master.sin_family = AF_INET;
      o.master.sin_port = htons(port);
    }
#endif
    else if (key == "--mix") {
      if (val == "separate") o.mix = Mix::Separate;
      else if (val == "grouped") o.mix = Mix::Grouped;
      else throw std::invalid_argument("--mix must be separate or grouped");
    } else if (key == "--sigma") {
      size_t used;
      o.sigma = std::stof(val, &used);
      o.supplySigma = true;
      if (used != val.size() || !std::isfinite(o.sigma) || o.sigma <= 0)
        throw std::invalid_argument("sigma must be finite and positive");
    } else {
      auto v = number(val);
      if (v > INT_MAX) throw std::invalid_argument("integer too large: " + val);
      if (key == "-g") o.gpus = int(v);
#ifndef ZIPCCL_BENCH_MPI
      else if (key == "--nodes") o.nodes = int(v);
      else if (key == "--node-rank") o.nodeRank = int(v);
#endif
      else if (key == "-f") o.factor = int(v);
      else if (key == "-w") o.warmup = int(v);
      else if (key == "-n") o.iterations = int(v);
      else if (key == "-c") o.validate = int(v);
      else throw std::invalid_argument("unknown option: " + key);
    }
  }
#ifndef ZIPCCL_BENCH_MPI
  if (o.nodes == 1 && o.nodeRank == -1) o.nodeRank = 0;
  if (o.nodes < 1 || o.nodeRank < 0 || o.nodeRank >= o.nodes ||
      (o.nodes > 1) != (o.master.sin_port != 0) || o.gpus > INT_MAX / o.nodes)
    throw std::invalid_argument("check --nodes, --node-rank, --master IPv4:port and GPUs per node");
  o.gpus *= o.nodes;
#endif
  if (o.gpus < 1 || o.begin < sizeof(BF)*o.gpus || o.end < o.begin ||
      o.factor < 2 || !o.iterations || o.validate > 1)
    throw std::invalid_argument("invalid size range, GPU count, factor, iteration count or check mode");
  if (o.allOutliers && o.supplySigma)
    throw std::invalid_argument("--all-outliers sets the device sigma and cannot be combined with --sigma");
  return o;
}

// SplitMix64 supplies counter-based uniforms. Box-Muller yields four normal
// variates from two independent pairs, reproducibly at any rank and index.
__device__ uint64_t mix(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}
__device__ float2 normalPair(uint64_t bits) {
  constexpr float scale = 1.0f / 8388608.0f;
  float u = (float(bits >> 41) + 0.5f) * scale;
  float v = (float(unsigned(bits) >> 9) + 0.5f) * scale;
  float sine, cosine;
  sincosf(6.283185307179586f * v, &sine, &cosine);
  float radius = sqrtf(-2.0f * logf(u));
  return make_float2(radius * cosine, radius * sine);
}
__device__ float4 sample(unsigned long long seed, int rank, size_t packet, bool allOutliers) {
  if (allOutliers) {
    if ((packet ^ unsigned(rank)) & 1) return make_float4(2, 1, 2, 1);
    return make_float4(1, 2, 1, 2);
  }
  uint64_t key = mix(seed + rank);
  float2 a = normalPair(mix(key + 2*packet));
  float2 b = normalPair(mix(key + 2*packet + 1));
  return make_float4(a.x, a.y, b.x, b.y);
}
__device__ float component(float4 v, int lane) {
  return lane < 2 ? (lane ? v.y : v.x) : (lane == 2 ? v.z : v.w);
}
__global__ void generate(BF* data, size_t count, unsigned long long seed, int rank, float scale,
                         bool allOutliers, float* deviceSigma) {
  if (deviceSigma && blockIdx.x == 0 && threadIdx.x == 0) *deviceSigma = allOutliers ? 0.0f : scale;
  for (size_t i = size_t(blockIdx.x * blockDim.x + threadIdx.x)*4; i < count;
       i += size_t(gridDim.x)*blockDim.x*4) {
    float4 v = sample(seed, rank, i/4, allOutliers);
    for (int j = 0; j < 4 && i+j < count; ++j) data[i+j] = __float2bfloat16_rn(scale * component(v,j));
  }
}
__device__ float addBF(float a, float b) { return __bfloat162float(__float2bfloat16_rn(a+b)); }

__global__ void verifyGather(const BF* output, size_t count, int ranks, float scale,
                             unsigned long long seed, bool allOutliers, unsigned long long* errors) {
  unsigned long long localErrors = 0;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count * ranks; i += size_t(blockDim.x)*gridDim.x) {
    size_t index = i % count;
    BF expected = __float2bfloat16_rn(scale * component(sample(seed, i / count, index / 4, allOutliers), int(index % 4)));
    localErrors += __bfloat16_as_ushort(output[i]) != __bfloat16_as_ushort(expected);
  }
  if (localErrors) atomicAdd(errors, localErrors);
}

__global__ void verify(const BF* output, size_t count, int dest, int ranks, float scale,
                       unsigned long long seed, bool allOutliers, unsigned long long* errors) {
  unsigned long long localErrors = 0;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += size_t(blockDim.x)*gridDim.x) {
    size_t index = size_t(dest)*count + i;
    float others[3] = {}, last = 0;
    int n = 0;
    double sum = 0, magnitude = 0;
    for (int r = 0; r < ranks; ++r) {
      float x = __bfloat162float(__float2bfloat16_rn(
          scale * component(sample(seed, r, index/4, allOutliers), int(index%4))));
      sum += x;
      magnitude += fabs(double(x));
      if (r == dest) last = x;
      else if (ranks <= 4) others[n++] = x;
    }
    float got = __bfloat162float(output[i]);
    // Every directed Ring finishes with the destination rank's own summand.
    bool ok;
    if (allOutliers && ranks <= 128) ok = got == sum; // All positive integer partial sums fit exactly in BF16.
    else if (ranks == 1) ok = got == last;
    else if (ranks == 2) ok = got == addBF(others[0], last);
    else if (ranks == 3) ok = got == addBF(addBF(others[0], others[1]), last);
    else if (ranks == 4) {
      ok = false;
      for (int k = 0; k < 3; ++k)
        ok |= got == addBF(addBF(addBF(others[k], others[(k+1)%3]), others[(k+2)%3]), last);
    } else {
      double bound = expm1((ranks-1) * log1p(1.0/256)) * magnitude;
      ok = isfinite(got) && fabs(double(got)-sum) <= bound;
    }
    localErrors += !ok;
  }
  if (localErrors) atomicAdd(errors, localErrors);
}

struct Rank {
  ncclComm_t comm;
  cudaStream_t stream;
  BF *send, *recv;
  BF* gathered;
  float* sigma;
  unsigned long long* errors;
};

struct RankResult {
  double seconds;
  unsigned long long wrong;
};

#ifndef ZIPCCL_BENCH_MPI
struct SharedRun {
  pthread_barrier_t barrier;
  ncclUniqueId id;
  RankResult* results;
  RankResult total;

  void wait() {
    int result = pthread_barrier_wait(&barrier);
    if (result != 0 && result != PTHREAD_BARRIER_SERIAL_THREAD)
      throw std::runtime_error(std::string("pthread_barrier_wait: ") + std::strerror(result));
  }

};

int socketCheck(int rc, const char* op) {
  if (rc < 0) throw std::runtime_error(std::string(op) + ": " + std::strerror(errno));
  return rc;
}

template<typename T>
void transfer(int fd, T& value, bool sending) {
  char* p = reinterpret_cast<char*>(&value);
  size_t left = sizeof(value);
  while (left) {
    int n = sending ? send(fd, p, left, MSG_NOSIGNAL) : recv(fd, p, left, 0);
    if (n < 0 && errno == EINTR) continue;
    socketCheck(n, sending ? "control send" : "control recv");
    if (!n) throw std::runtime_error("control connection closed by peer");
    p += n;
    left -= n;
  }
}

// Only local rank zero opens sockets, after fork. Worker exit closes them.
struct NodeRun {
  SharedRun& shared;
  int localRank, localSize;
  bool root, multiNode;
  std::vector<int> peers;

  NodeRun(SharedRun& s, const Options& o, int local)
      : shared(s), localRank(local), localSize(o.gpus / o.nodes), root(o.nodeRank == 0), multiNode(o.nodes > 1) {
    if (localRank || o.nodes == 1) return;
    fprintf(stderr, "# node %d/%d, ranks %d..%d, master %s:%d\n", o.nodeRank, o.nodes,
            o.nodeRank * localSize, (o.nodeRank + 1) * localSize - 1,
            inet_ntoa(o.master.sin_addr), ntohs(o.master.sin_port));
    uint32_t sigma;
    memcpy(&sigma, &o.sigma, sizeof(sigma));
    using Config = std::array<uint64_t, 14>;
    Config config{1, unsigned(o.nodes), unsigned(o.gpus), o.begin, o.end, unsigned(o.factor),
                  unsigned(o.warmup), unsigned(o.iterations), unsigned(o.validate), o.seed,
                  sigma, o.native, o.allOutliers, unsigned(o.mix)};
    auto address = reinterpret_cast<const sockaddr*>(&o.master);
    auto openSocket = [] {
      int fd = socketCheck(socket(AF_INET, SOCK_STREAM, 0), "control socket");
      timeval timeout{180, 0};
      int one = 1;
      socketCheck(setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)), "recv timeout");
      socketCheck(setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout)), "send timeout");
      socketCheck(setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one)), "TCP_NODELAY");
      return fd;
    };
    if (root) {
      int listener = openSocket(), one = 1;
      socketCheck(setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one)), "SO_REUSEADDR");
      socketCheck(bind(listener, address, sizeof(o.master)), "bind master");
      socketCheck(listen(listener, o.nodes), "listen");
      std::vector<bool> seen(o.nodes);
      for (int i = 1; i < o.nodes; ++i) {
        int fd = socketCheck(accept(listener, nullptr, nullptr), "accept node");
        int node;
        Config remote;
        transfer(fd, node, false);
        transfer(fd, remote, false);
        if (node <= 0 || node >= o.nodes || seen[node] || remote != config)
          throw std::runtime_error("duplicate/invalid node rank or mismatched benchmark settings: node " + std::to_string(node));
        seen[node] = true;
        peers.push_back(fd);
      }
      close(listener);
    } else {
      auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(180);
      for (;;) {
        int fd = openSocket();
        if (connect(fd, address, sizeof(o.master)) == 0) {
          int node = o.nodeRank;
          transfer(fd, node, true);
          transfer(fd, config, true);
          peers.push_back(fd);
          break;
        }
        if (errno != ECONNREFUSED || std::chrono::steady_clock::now() >= deadline)
          socketCheck(-1, "connect master");
        close(fd);
        usleep(200000);
      }
    }
  }

  ncclUniqueId uniqueId(int rank) {
    if (rank == 0) CHECK(ncclGetUniqueId(&shared.id));
    for (int fd : peers) transfer(fd, shared.id, root);
    shared.wait();
    return shared.id;
  }

  void wait() {
    shared.wait();
    if (!multiNode) return;
    char ready = 1;
    for (int fd : peers) transfer(fd, ready, !root);
    for (int fd : peers) transfer(fd, ready, root);
    shared.wait();
  }

  RankResult collect(int, int, RankResult local) {
    shared.results[localRank] = local;
    shared.wait();
    if (localRank == 0) {
      RankResult total{};
      auto add = [&](RankResult r) {
        total.seconds = std::max(total.seconds, r.seconds);
        total.wrong += r.wrong;
      };
      for (int i = 0; i < localSize; ++i) add(shared.results[i]);
      for (int fd : peers) {
        RankResult remote = total;
        transfer(fd, remote, !root);
        if (root) add(remote);
      }
      for (int fd : peers) transfer(fd, total, root);
      shared.total = total;
    }
    shared.wait();
    return shared.total;
  }
};

#else
void checkMpi(int result, const char* call) {
  if (result == MPI_SUCCESS) return;
  char message[MPI_MAX_ERROR_STRING];
  int length;
  MPI_Error_string(result, message, &length);
  throw std::runtime_error(std::string(call) + ": " + std::string(message, length));
}
#define CHECK_MPI(call) checkMpi((call), #call)

struct MpiRun {
  void wait() { CHECK_MPI(MPI_Barrier(MPI_COMM_WORLD)); }

  ncclUniqueId uniqueId(int rank) {
    ncclUniqueId id{};
    if (rank == 0) CHECK(ncclGetUniqueId(&id));
    CHECK_MPI(MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD));
    return id;
  }

  RankResult collect(int, int, RankResult local) {
    RankResult total{};
    CHECK_MPI(MPI_Reduce(&local.seconds, &total.seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD));
    CHECK_MPI(MPI_Reduce(&local.wrong, &total.wrong, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD));
    return total;
  }
};
#endif

void collective(const Rank& p, size_t count, const Options& o) {
  if (o.mix == Mix::Grouped) CHECK(ncclGroupStart());
  if (o.mix != Mix::None)
    CHECK(ncclAllGather(p.send, p.gathered, count, ncclBfloat16, p.comm, p.stream));
  if (o.native)
    CHECK(ncclReduceScatter(p.send, p.recv, count, ncclBfloat16, ncclSum, p.comm, p.stream));
  else
    CHECK(ncclZipCCLReduceScatter(p.send, p.recv, count, ncclBfloat16, ncclSum, p.comm, p.stream, p.sigma));
  if (o.mix == Mix::Grouped) CHECK(ncclGroupEnd());
}

template <typename Run>
int runRank(const Options& o, int rank, int localRank, Run& shared) {
  const float scale = o.allOutliers ? 1.0f : o.sigma;
  int available;
  CHECK(cudaGetDeviceCount(&available));
  if (localRank >= available) throw std::runtime_error("local rank exceeds the number of visible GPUs");
  CHECK(cudaSetDevice(localRank));
  const auto id = shared.uniqueId(rank);
  Rank p{};
  CHECK(ncclCommInitRank(&p.comm, o.gpus, id, rank));

  size_t maxCount = o.end / sizeof(BF) / o.gpus;
  CHECK(cudaStreamCreateWithFlags(&p.stream, cudaStreamNonBlocking));
  CHECK(cudaMalloc(&p.send, maxCount * o.gpus * sizeof(BF)));
  CHECK(cudaMalloc(&p.recv, maxCount * sizeof(BF)));
  CHECK(cudaMalloc(&p.errors, sizeof(*p.errors)));
  if (o.mix != Mix::None) CHECK(cudaMalloc(&p.gathered, maxCount * o.gpus * sizeof(BF)));
  if (!o.native) CHECK(cudaMalloc(&p.sigma, sizeof(*p.sigma)));
  generate<<<256,256,0,p.stream>>>(p.send, maxCount * o.gpus, o.seed, rank, scale, o.allOutliers, p.sigma);
  CHECK(cudaGetLastError());
  CHECK(cudaStreamSynchronize(p.stream));

  if (rank == 0) {
    printf("# %s BF16 Sum, %d ranks, warmup=%d iterations=%d\n",
           o.native ? "ncclReduceScatter" : "ZipCCLReduceScatter", o.gpus, o.warmup, o.iterations);
    if (o.mix != Mix::None)
      printf("# AllGather + ReduceScatter (%s); bandwidth uses ReduceScatter bytes and pair time\n",
             o.mix == Mix::Grouped ? "grouped" : "separate");
    puts("# send_bytes/GPU  recv_count/GPU  time_us  algbw_GB/s  busbw_GB/s  wrong");
    fflush(stdout);
  }

  bool passed = true;
  for (size_t requested = o.begin;;) {
    size_t count = requested / sizeof(BF) / o.gpus;
    size_t bytes = count * sizeof(BF) * o.gpus;
    for (int w = 0; w < o.warmup; ++w) collective(p, count, o);
    CHECK(cudaStreamSynchronize(p.stream));
    shared.wait();

    auto start = std::chrono::steady_clock::now();
    for (int n = 0; n < o.iterations; ++n) collective(p, count, o);
    CHECK(cudaStreamSynchronize(p.stream));
    double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() / o.iterations;

    unsigned long long wrong = 0;
    if (o.validate) {
      CHECK(cudaMemsetAsync(p.errors, 0, sizeof(*p.errors), p.stream));
      verify<<<256,256,0,p.stream>>>(p.recv, count, rank, o.gpus, scale, o.seed, o.allOutliers, p.errors);
      CHECK(cudaGetLastError());
      if (p.gathered) {
        verifyGather<<<256,256,0,p.stream>>>(p.gathered, count, o.gpus, scale, o.seed, o.allOutliers, p.errors);
        CHECK(cudaGetLastError());
      }
      CHECK(cudaStreamSynchronize(p.stream));
      CHECK(cudaMemcpy(&wrong, p.errors, sizeof(wrong), cudaMemcpyDeviceToHost));
    }

    const RankResult total = shared.collect(rank, o.gpus, {seconds, wrong});
    passed &= total.wrong == 0;
    if (rank == 0) {
      seconds = total.seconds;
      wrong = total.wrong;
      double alg = double(bytes) / seconds / 1e9;
      printf("%16zu %15zu %9.2f %11.3f %11.3f ", bytes, count, seconds * 1e6, alg, alg * (o.gpus - 1) / o.gpus);
      if (o.validate) printf("%llu\n", wrong);
      else puts("off");
      fflush(stdout);
    }
    if (requested > o.end / o.factor) break;
    requested *= o.factor;
  }

  CHECK(ncclCommDestroy(p.comm));
  if (p.gathered) CHECK(cudaFree(p.gathered));
  if (p.sigma) CHECK(cudaFree(p.sigma));
  CHECK(cudaFree(p.errors));
  CHECK(cudaFree(p.recv));
  CHECK(cudaFree(p.send));
  CHECK(cudaStreamDestroy(p.stream));
  return passed ? 0 : 2;
}

#ifndef ZIPCCL_BENCH_MPI
int runProcesses(const Options& o) {
  const int localSize = o.gpus / o.nodes;
  std::vector<pid_t> children;
  children.reserve(localSize);
  size_t bytes = sizeof(SharedRun) + size_t(localSize) * sizeof(RankResult);
  void* mapping = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
  if (mapping == MAP_FAILED) throw std::runtime_error(std::string("mmap: ") + std::strerror(errno));
  auto* shared = new (mapping) SharedRun{};
  shared->results = new (shared + 1) RankResult[localSize]{};
  pthread_barrierattr_t attr;
  int error = pthread_barrierattr_init(&attr);
  if (!error) {
    error = pthread_barrierattr_setpshared(&attr, PTHREAD_PROCESS_SHARED);
    if (!error) error = pthread_barrier_init(&shared->barrier, &attr, localSize);
    pthread_barrierattr_destroy(&attr);
  }
  if (error) {
    munmap(mapping, bytes);
    throw std::runtime_error(std::string("initializing process barrier: ") + std::strerror(error));
  }

  // The parent only launches and reaps children. CUDA is initialized inside each rank.
  const pid_t parent = getpid();
  int result = 0;
  for (int local = 0; local < localSize; ++local) {
    int rank = o.nodeRank * localSize + local;
    pid_t child = fork();
    if (child == 0) {
      if (prctl(PR_SET_PDEATHSIG, SIGKILL) != 0 || getppid() != parent) _exit(1);
      try {
        NodeRun run(*shared, o, local);
        _exit(runRank(o, rank, local, run));
      } catch (const std::exception& e) {
        fprintf(stderr, "rank %d: %s\n", rank, e.what());
        _exit(1);
      }
    }
    if (child < 0) {
      fprintf(stderr, "fork: %s\n", std::strerror(errno));
      result = 1;
      break;
    }
    children.push_back(child);
  }

  while (result != 1 && !children.empty()) {
    int status;
    pid_t child = waitpid(-1, &status, 0);
    if (child < 0) {
      if (errno == EINTR) continue;
      fprintf(stderr, "waitpid: %s\n", std::strerror(errno));
      result = 1;
      break;
    }
    auto it = std::find(children.begin(), children.end(), child);
    if (it == children.end()) continue;
    children.erase(it);
    if (WIFEXITED(status) && WEXITSTATUS(status) == 2) {
      result = 2;
    } else if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
      fprintf(stderr, "benchmark worker %ld failed\n", static_cast<long>(child));
      result = 1;
    }
  }
  if (result == 1) {
    for (pid_t child : children) kill(child, SIGKILL);
    for (pid_t child : children) {
      while (waitpid(child, nullptr, 0) < 0 && errno == EINTR) {}
    }
  } else {
    pthread_barrier_destroy(&shared->barrier);
  }
  munmap(mapping, bytes);
  return result;
}
#endif
} // namespace

int main(int argc, char** argv) {
#ifdef ZIPCCL_BENCH_MPI
  if (MPI_Init(&argc, &argv) != MPI_SUCCESS) return 1;
  int rank = -1;
  try {
    CHECK_MPI(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
    int ranks;
    CHECK_MPI(MPI_Comm_size(MPI_COMM_WORLD, &ranks));
    if (argc == 2 && (std::strcmp(argv[1], "-h") == 0 || std::strcmp(argv[1], "--help") == 0)) {
      if (rank == 0) usage();
      return MPI_Finalize() == MPI_SUCCESS ? 0 : 1;
    }
    const Options options = parse(argc, argv, ranks);
    if (options.gpus != ranks) throw std::invalid_argument("-g must match the MPI world size");
    MPI_Comm local;
    CHECK_MPI(MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &local));
    int localRank;
    CHECK_MPI(MPI_Comm_rank(local, &localRank));
    CHECK_MPI(MPI_Comm_free(&local));
    MpiRun run;
    const int result = runRank(options, rank, localRank, run);
    CHECK_MPI(MPI_Finalize());
    return result;
  } catch (const std::exception& e) {
    fprintf(stderr, "rank %d: %s\n", rank, e.what());
    MPI_Abort(MPI_COMM_WORLD, 1);
    return 1;
  }
#else
  try {
    return runProcesses(parse(argc, argv));
  } catch (const std::exception& e) {
    fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
#endif
}
