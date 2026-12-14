// gpu_probe: what scripts/gpu/health.py judges a GPU machine on, as one JSON object on stdout.
//
// For every GPU CUDA can see (so CUDA_VISIBLE_DEVICES picks them), from NVML: the fabric registration the
// NVSwitch fabric manager completes, each NVLink's state, version, far end and error counters, volatile ECC and
// remapped rows, clock event reasons, PCIe link and replays, temperature and power. Then it moves data and
// measures: pinned host to device and back, every ordered pair of GPUs one way and both ways at once, a ring in
// which every GPU sends to the next at the same time, and the latency of a dependent remote read. Each link's and
// the PCIe replay counters are read before and after that traffic, so a link that only fails under load shows as a
// delta rather than as a count left over from boot.
//
// Build: nvcc -O2 -std=c++17 -o gpu_probe gpu_probe.cu -lnvidia-ml
// Run:   CUDA_VISIBLE_DEVICES=2,3,4 ./gpu_probe [--mib 256] [--iters 8] [--no-traffic]
#include <cuda_runtime.h>
#include <nvml.h>
#include <sched.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr int kProbeFormat = 1;

void die(const char *what, const char *why) {
  std::fprintf(stderr, "gpu_probe: %s: %s\n", what, why);
  std::exit(2);
}

#define CUDA(call)                                                     \
  do {                                                                 \
    cudaError_t e_ = (call);                                           \
    if (e_ != cudaSuccess) die(#call, cudaGetErrorString(e_));         \
  } while (0)

// JSON values, built by hand so the probe needs nothing beyond CUDA and NVML.
std::string quote(const std::string &s) {
  std::string out = "\"";
  for (char c : s) {
    if (c == '"' || c == '\\') {
      out += '\\';
      out += c;
    } else if (static_cast<unsigned char>(c) < 0x20) {
      char buf[8];
      std::snprintf(buf, sizeof buf, "\\u%04x", c);
      out += buf;
    } else {
      out += c;
    }
  }
  return out + "\"";
}

std::string num(double v) {
  char buf[32];
  std::snprintf(buf, sizeof buf, "%.3f", v);
  return buf;
}

// An NVML reading that the device may not support is JSON null, never a made-up zero.
template <typename T>
std::string opt(nvmlReturn_t r, T v) {
  return r == NVML_SUCCESS ? std::to_string(v) : "null";
}

class Obj {
 public:
  Obj &add(const std::string &key, const std::string &raw) {
    s_ += (s_.empty() ? "" : ",") + quote(key) + ":" + raw;
    return *this;
  }
  std::string str() const { return "{" + s_ + "}"; }

 private:
  std::string s_;
};

std::string arr(const std::vector<std::string> &items) {
  std::string out = "[";
  for (size_t i = 0; i < items.size(); ++i) out += (i ? "," : "") + items[i];
  return out + "]";
}

std::vector<int> parse_cpulist(const std::string &list) {
  std::vector<int> cpus;
  std::stringstream ss(list);
  std::string part;
  while (std::getline(ss, part, ',')) {
    if (part.empty()) continue;
    size_t dash = part.find('-');
    int lo = std::atoi(part.substr(0, dash).c_str());
    int hi = dash == std::string::npos ? lo : std::atoi(part.substr(dash + 1).c_str());
    for (int c = lo; c <= hi; ++c) cpus.push_back(c);
  }
  return cpus;
}

std::string read_line(const std::string &path) {
  std::ifstream f(path);
  std::string line;
  std::getline(f, line);
  return line;
}

// NUMA node of every CPU, from sysfs.
std::map<int, int> cpu_nodes() {
  std::map<int, int> nodes;
  for (int n = 0; n < 64; ++n) {
    std::string list = read_line("/sys/devices/system/node/node" + std::to_string(n) + "/cpulist");
    if (list.empty()) continue;
    for (int c : parse_cpulist(list)) nodes[c] = n;
  }
  return nodes;
}

std::string lower(std::string s) {
  for (auto &c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

const char *fabric_state(unsigned s) {
  switch (s) {
    case NVML_GPU_FABRIC_STATE_NOT_SUPPORTED: return "not_supported";
    case NVML_GPU_FABRIC_STATE_NOT_STARTED: return "not_started";
    case NVML_GPU_FABRIC_STATE_IN_PROGRESS: return "in_progress";
    case NVML_GPU_FABRIC_STATE_COMPLETED: return "completed";
    default: return "unknown";
  }
}

std::vector<std::string> clock_reasons(unsigned long long mask) {
  static const std::pair<unsigned long long, const char *> names[] = {
      {0x1ULL, "gpu_idle"},           {0x2ULL, "applications_clocks"},
      {0x4ULL, "sw_power_cap"},       {0x8ULL, "hw_slowdown"},
      {0x10ULL, "sync_boost"},        {0x20ULL, "sw_thermal_slowdown"},
      {0x40ULL, "hw_thermal_slowdown"}, {0x80ULL, "hw_power_brake_slowdown"},
      {0x100ULL, "display_clock"},
  };
  std::vector<std::string> out;
  for (auto &[bit, name] : names)
    if (mask & bit) out.push_back(quote(name));
  return out;
}

// Per-link error counters, read before and after the traffic. NVML keeps them since the driver loaded, so the
// delta is what this probe's own traffic caused. -1 marks a counter the device does not report.
constexpr int kKinds = 4;
const nvmlNvLinkErrorCounter_t kKind[kKinds] = {NVML_NVLINK_ERROR_DL_REPLAY, NVML_NVLINK_ERROR_DL_RECOVERY,
                                                NVML_NVLINK_ERROR_DL_CRC_FLIT, NVML_NVLINK_ERROR_DL_CRC_DATA};
const char *kKindName[kKinds] = {"replay", "recovery", "crc_flit", "crc_data"};

struct Counters {
  long long link[NVML_NVLINK_MAX_LINKS][kKinds];
  long long pcie_replay;
};

Counters read_counters(nvmlDevice_t dev) {
  Counters c;
  for (unsigned l = 0; l < NVML_NVLINK_MAX_LINKS; ++l)
    for (int k = 0; k < kKinds; ++k) {
      unsigned long long v = 0;
      c.link[l][k] = nvmlDeviceGetNvLinkErrorCounter(dev, l, kKind[k], &v) == NVML_SUCCESS ? static_cast<long long>(v) : -1;
    }
  unsigned replay = 0;
  c.pcie_replay = nvmlDeviceGetPcieReplayCounter(dev, &replay) == NVML_SUCCESS ? static_cast<long long>(replay) : -1;
  return c;
}

std::string counter(long long v) { return v < 0 ? "null" : std::to_string(v); }

std::string delta(long long before, long long after) {
  return before < 0 || after < 0 ? "null" : std::to_string(after - before);
}

struct Gpu {
  int ordinal;
  nvmlDevice_t dev;
  std::string pci;
  int numa;
  void *send = nullptr, *recv = nullptr;
  cudaStream_t stream{};
};

double elapsed_ms(cudaEvent_t a, cudaEvent_t b) {
  float ms = 0;
  CUDA(cudaEventElapsedTime(&ms, a, b));
  return ms;
}

// GB/s of `iters` copies of `bytes` that `launch` enqueues on `stream`, after one warm-up copy.
template <typename F>
double copy_gbps(cudaStream_t stream, size_t bytes, int iters, F launch) {
  cudaEvent_t a, b;
  CUDA(cudaEventCreate(&a));
  CUDA(cudaEventCreate(&b));
  launch();
  CUDA(cudaEventRecord(a, stream));
  for (int i = 0; i < iters; ++i) launch();
  CUDA(cudaEventRecord(b, stream));
  CUDA(cudaEventSynchronize(b));
  double ms = elapsed_ms(a, b);
  CUDA(cudaEventDestroy(a));
  CUDA(cudaEventDestroy(b));
  return static_cast<double>(bytes) * iters / (ms * 1e6);
}

// One thread follows a chain of indices that lives on another GPU, so every load waits for the previous one.
__global__ void chase(const unsigned *chain, unsigned steps, unsigned *sink) {
  unsigned i = 0;
  for (unsigned s = 0; s < steps; ++s) i = chain[i];
  *sink = i;
}

__global__ void fill_chain(unsigned *chain, unsigned n, unsigned stride) {
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    chain[i] = (i + stride) % n;
}

}  // namespace

int main(int argc, char **argv) {
  size_t mib = 256;
  int iters = 8;
  bool traffic = true;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--mib" && i + 1 < argc) mib = std::strtoul(argv[++i], nullptr, 10);
    else if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
    else if (a == "--no-traffic") traffic = false;
    else die("usage", "gpu_probe [--mib N] [--iters N] [--no-traffic]");
  }
  if (mib == 0 || iters <= 0) die("usage", "--mib and --iters must be positive");
  const size_t bytes = mib << 20;
  auto t0 = std::chrono::steady_clock::now();

  if (nvmlInit_v2() != NVML_SUCCESS) die("nvmlInit", "NVML did not initialize");
  char driver[96] = "", nvml_version[96] = "";
  nvmlSystemGetDriverVersion(driver, sizeof driver);
  nvmlSystemGetNVMLVersion(nvml_version, sizeof nvml_version);
  int runtime = 0, count = 0;
  CUDA(cudaRuntimeGetVersion(&runtime));
  CUDA(cudaGetDeviceCount(&count));

  // This process's CPUs and their NUMA nodes: a GPU on another node reaches our pinned memory across sockets.
  std::map<int, int> nodes = cpu_nodes();
  cpu_set_t set;
  CPU_ZERO(&set);
  sched_getaffinity(0, sizeof set, &set);
  std::vector<std::string> cpus;
  std::set<int> my_nodes;
  for (int c = 0; c < CPU_SETSIZE; ++c)
    if (CPU_ISSET(c, &set)) {
      cpus.push_back(std::to_string(c));
      if (nodes.count(c)) my_nodes.insert(nodes[c]);
    }
  std::vector<std::string> my_nodes_json;
  for (int n : my_nodes) my_nodes_json.push_back(std::to_string(n));

  std::vector<Gpu> gpus;
  for (int d = 0; d < count; ++d) {
    char bus[32];
    CUDA(cudaDeviceGetPCIBusId(bus, sizeof bus, d));
    Gpu g{d, nullptr, lower(bus), -1};
    if (nvmlDeviceGetHandleByPciBusId_v2(bus, &g.dev) != NVML_SUCCESS) die("NVML handle for", bus);
    std::string numa = read_line("/sys/bus/pci/devices/" + g.pci + "/numa_node");
    g.numa = numa.empty() ? -1 : std::atoi(numa.c_str());
    gpus.push_back(g);
  }

  std::vector<Counters> before;
  for (auto &g : gpus) before.push_back(read_counters(g.dev));

  // Traffic: host <-> device on one portable pinned buffer, then every ordered pair, then the ring.
  std::vector<std::string> host, pairs, ring;
  if (traffic && !gpus.empty()) {
    void *pinned = nullptr;
    CUDA(cudaHostAlloc(&pinned, bytes, cudaHostAllocPortable));
    std::memset(pinned, 1, bytes);  // first touch: the pages land on this process's NUMA node
    for (auto &g : gpus) {
      CUDA(cudaSetDevice(g.ordinal));
      CUDA(cudaMalloc(&g.send, bytes));
      CUDA(cudaMalloc(&g.recv, bytes));
      CUDA(cudaMemset(g.send, 1, bytes));
      CUDA(cudaStreamCreateWithFlags(&g.stream, cudaStreamNonBlocking));
      double h2d = copy_gbps(g.stream, bytes, iters, [&] {
        CUDA(cudaMemcpyAsync(g.recv, pinned, bytes, cudaMemcpyHostToDevice, g.stream));
      });
      double d2h = copy_gbps(g.stream, bytes, iters, [&] {
        CUDA(cudaMemcpyAsync(pinned, g.send, bytes, cudaMemcpyDeviceToHost, g.stream));
      });
      host.push_back(Obj().add("gpu", std::to_string(g.ordinal)).add("h2d_gbps", num(h2d)).add("d2h_gbps", num(d2h)).str());
    }

    const unsigned chain_n = 1u << 20, stride = 4097, steps = 20000;
    for (auto &src : gpus) {
      for (auto &dst : gpus) {
        if (src.ordinal == dst.ordinal) continue;
        int can = 0;
        CUDA(cudaDeviceCanAccessPeer(&can, src.ordinal, dst.ordinal));
        Obj o;
        o.add("src", std::to_string(src.ordinal)).add("dst", std::to_string(dst.ordinal)).add("peer", can ? "true" : "false");
        if (!can) {
          pairs.push_back(o.str());
          continue;
        }
        for (auto [a, b] : {std::pair{&src, &dst}, std::pair{&dst, &src}}) {
          CUDA(cudaSetDevice(a->ordinal));
          cudaError_t e = cudaDeviceEnablePeerAccess(b->ordinal, 0);
          if (e == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
          else if (e != cudaSuccess) die("cudaDeviceEnablePeerAccess", cudaGetErrorString(e));
        }
        CUDA(cudaSetDevice(src.ordinal));
        double one_way = copy_gbps(src.stream, bytes, iters, [&] {
          CUDA(cudaMemcpyPeerAsync(dst.recv, dst.ordinal, src.send, src.ordinal, bytes, src.stream));
        });
        // Both ways at once: dst's stream waits for src's start, so the two directions start together. Events can
        // only be timed against events of their own device, so each direction keeps its own pair.
        cudaEvent_t start_a, end_a, start_b, end_b;
        CUDA(cudaEventCreate(&start_a));
        CUDA(cudaEventCreate(&end_a));
        CUDA(cudaSetDevice(dst.ordinal));
        CUDA(cudaEventCreate(&start_b));
        CUDA(cudaEventCreate(&end_b));
        CUDA(cudaSetDevice(src.ordinal));
        CUDA(cudaEventRecord(start_a, src.stream));
        CUDA(cudaStreamWaitEvent(dst.stream, start_a, 0));
        CUDA(cudaSetDevice(dst.ordinal));
        CUDA(cudaEventRecord(start_b, dst.stream));
        for (int i = 0; i < iters; ++i) {
          CUDA(cudaSetDevice(src.ordinal));
          CUDA(cudaMemcpyPeerAsync(dst.recv, dst.ordinal, src.send, src.ordinal, bytes, src.stream));
          CUDA(cudaSetDevice(dst.ordinal));
          CUDA(cudaMemcpyPeerAsync(src.recv, src.ordinal, dst.send, dst.ordinal, bytes, dst.stream));
        }
        CUDA(cudaEventRecord(end_b, dst.stream));
        CUDA(cudaSetDevice(src.ordinal));
        CUDA(cudaEventRecord(end_a, src.stream));
        CUDA(cudaEventSynchronize(end_a));
        CUDA(cudaEventSynchronize(end_b));
        double ms = std::max(elapsed_ms(start_a, end_a), elapsed_ms(start_b, end_b));
        double both = 2.0 * static_cast<double>(bytes) * iters / (ms * 1e6);
        CUDA(cudaEventDestroy(start_a));
        CUDA(cudaEventDestroy(end_a));
        CUDA(cudaSetDevice(dst.ordinal));
        CUDA(cudaEventDestroy(start_b));
        CUDA(cudaEventDestroy(end_b));
        CUDA(cudaSetDevice(src.ordinal));

        // Latency: the chain lives in dst's recv buffer, src's kernel walks it.
        CUDA(cudaSetDevice(dst.ordinal));
        fill_chain<<<256, 256, 0, dst.stream>>>(static_cast<unsigned *>(dst.recv), chain_n, stride);
        CUDA(cudaStreamSynchronize(dst.stream));
        CUDA(cudaSetDevice(src.ordinal));
        unsigned *sink = static_cast<unsigned *>(src.send);
        chase<<<1, 1, 0, src.stream>>>(static_cast<const unsigned *>(dst.recv), 64, sink);  // warm up
        cudaEvent_t a, b;
        CUDA(cudaEventCreate(&a));
        CUDA(cudaEventCreate(&b));
        CUDA(cudaEventRecord(a, src.stream));
        chase<<<1, 1, 0, src.stream>>>(static_cast<const unsigned *>(dst.recv), steps, sink);
        CUDA(cudaEventRecord(b, src.stream));
        CUDA(cudaEventSynchronize(b));
        CUDA(cudaGetLastError());
        double latency_us = elapsed_ms(a, b) * 1e3 / steps;
        CUDA(cudaEventDestroy(a));
        CUDA(cudaEventDestroy(b));
        o.add("gbps", num(one_way)).add("bidir_gbps", num(both)).add("read_latency_us", num(latency_us));
        pairs.push_back(o.str());
      }
    }

    // Ring: every GPU sends to the next one at the same time, which loads every GPU's links in both directions.
    if (gpus.size() > 1) {
      bool all_peer = true;
      for (size_t i = 0; i < gpus.size(); ++i) {
        int can = 0;
        CUDA(cudaDeviceCanAccessPeer(&can, gpus[i].ordinal, gpus[(i + 1) % gpus.size()].ordinal));
        all_peer = all_peer && can;
      }
      if (all_peer) {
        std::vector<cudaEvent_t> starts(gpus.size()), ends(gpus.size());
        for (size_t i = 0; i < gpus.size(); ++i) {
          CUDA(cudaSetDevice(gpus[i].ordinal));
          CUDA(cudaEventCreate(&starts[i]));
          CUDA(cudaEventCreate(&ends[i]));
          CUDA(cudaDeviceSynchronize());
        }
        for (size_t i = 0; i < gpus.size(); ++i) {
          Gpu &s = gpus[i], &d = gpus[(i + 1) % gpus.size()];
          CUDA(cudaSetDevice(s.ordinal));
          CUDA(cudaEventRecord(starts[i], s.stream));
          for (int k = 0; k < iters; ++k)
            CUDA(cudaMemcpyPeerAsync(d.recv, d.ordinal, s.send, s.ordinal, bytes, s.stream));
          CUDA(cudaEventRecord(ends[i], s.stream));
        }
        for (size_t i = 0; i < gpus.size(); ++i) {
          CUDA(cudaSetDevice(gpus[i].ordinal));
          CUDA(cudaEventSynchronize(ends[i]));
          double gbps = static_cast<double>(bytes) * iters / (elapsed_ms(starts[i], ends[i]) * 1e6);
          ring.push_back(Obj().add("src", std::to_string(gpus[i].ordinal))
                             .add("dst", std::to_string(gpus[(i + 1) % gpus.size()].ordinal))
                             .add("gbps", num(gbps)).str());
          CUDA(cudaEventDestroy(starts[i]));
          CUDA(cudaEventDestroy(ends[i]));
        }
      }
    }
    for (auto &g : gpus) {
      CUDA(cudaSetDevice(g.ordinal));
      CUDA(cudaStreamDestroy(g.stream));
      CUDA(cudaFree(g.send));
      CUDA(cudaFree(g.recv));
    }
    CUDA(cudaFreeHost(pinned));
  }

  std::vector<std::string> gpu_json;
  for (size_t i = 0; i < gpus.size(); ++i) {
    Gpu &g = gpus[i];
    nvmlDevice_t dev = g.dev;
    Counters after = read_counters(dev);
    char name[96] = "", uuid[96] = "";
    nvmlDeviceGetName(dev, name, sizeof name);
    nvmlDeviceGetUUID(dev, uuid, sizeof uuid);
    unsigned index = 0, power = 0, gen = 0, width = 0, max_gen = 0, max_width = 0;
    nvmlReturn_t r_index = nvmlDeviceGetIndex(dev, &index);
    nvmlTemperature_t temp{};
    temp.version = nvmlTemperature_v1;
    temp.sensorType = NVML_TEMPERATURE_GPU;
    nvmlReturn_t r_temp = nvmlDeviceGetTemperatureV(dev, &temp);
    nvmlReturn_t r_power = nvmlDeviceGetPowerUsage(dev, &power);
    unsigned long long reasons = 0;
    nvmlReturn_t r_reasons = nvmlDeviceGetCurrentClocksEventReasons(dev, &reasons);
    unsigned long long ecc_unc = 0, ecc_corr = 0;
    nvmlReturn_t r_unc = nvmlDeviceGetTotalEccErrors(dev, NVML_MEMORY_ERROR_TYPE_UNCORRECTED, NVML_VOLATILE_ECC, &ecc_unc);
    nvmlReturn_t r_corr = nvmlDeviceGetTotalEccErrors(dev, NVML_MEMORY_ERROR_TYPE_CORRECTED, NVML_VOLATILE_ECC, &ecc_corr);
    unsigned rows_corr = 0, rows_unc = 0, rows_pending = 0, rows_failed = 0;
    nvmlReturn_t r_rows = nvmlDeviceGetRemappedRows(dev, &rows_corr, &rows_unc, &rows_pending, &rows_failed);
    nvmlReturn_t r_gen = nvmlDeviceGetCurrPcieLinkGeneration(dev, &gen);
    nvmlReturn_t r_width = nvmlDeviceGetCurrPcieLinkWidth(dev, &width);
    nvmlReturn_t r_max_gen = nvmlDeviceGetMaxPcieLinkGeneration(dev, &max_gen);
    nvmlReturn_t r_max_width = nvmlDeviceGetMaxPcieLinkWidth(dev, &max_width);

    nvmlGpuFabricInfoV_t fabric{};
    fabric.version = nvmlGpuFabricInfo_v3;
    Obj fab;
    if (nvmlDeviceGetGpuFabricInfoV(dev, &fabric) == NVML_SUCCESS) {
      fab.add("state", quote(fabric_state(fabric.state)))
          .add("status", quote(fabric.status == NVML_SUCCESS ? "success" : nvmlErrorString(fabric.status)))
          .add("clique_id", std::to_string(fabric.cliqueId))
          .add("health_mask", std::to_string(fabric.healthMask));
    } else {
      fab.add("state", quote("unavailable"));
    }

    std::vector<std::string> links;
    int active = 0;
    for (unsigned l = 0; l < NVML_NVLINK_MAX_LINKS; ++l) {
      nvmlEnableState_t on;
      if (nvmlDeviceGetNvLinkState(dev, l, &on) != NVML_SUCCESS) continue;
      active += on == NVML_FEATURE_ENABLED;
      unsigned version = 0;
      nvmlReturn_t r_version = nvmlDeviceGetNvLinkVersion(dev, l, &version);
      nvmlPciInfo_t remote{};
      nvmlReturn_t r_remote = nvmlDeviceGetNvLinkRemotePciInfo_v2(dev, l, &remote);
      nvmlIntNvLinkDeviceType_t type = NVML_NVLINK_DEVICE_TYPE_UNKNOWN;
      nvmlDeviceGetNvLinkRemoteDeviceType(dev, l, &type);
      const char *far = type == NVML_NVLINK_DEVICE_TYPE_GPU ? "gpu" : type == NVML_NVLINK_DEVICE_TYPE_SWITCH ? "switch" : "unknown";
      nvmlFieldValue_t speed{};
      speed.fieldId = NVML_FI_DEV_NVLINK_GET_SPEED;
      speed.scopeId = l;
      bool have_speed = nvmlDeviceGetFieldValues(dev, 1, &speed) == NVML_SUCCESS && speed.nvmlReturn == NVML_SUCCESS;
      Obj errors, fresh;
      for (int k = 0; k < kKinds; ++k) {
        errors.add(kKindName[k], counter(after.link[l][k]));
        fresh.add(kKindName[k], delta(before[i].link[l][k], after.link[l][k]));
      }
      links.push_back(Obj()
                          .add("link", std::to_string(l))
                          .add("active", on == NVML_FEATURE_ENABLED ? "true" : "false")
                          .add("version", opt(r_version, version))
                          .add("speed_mbps", have_speed ? std::to_string(speed.value.uiVal) : "null")
                          .add("far_end", quote(far))
                          .add("far_pci", r_remote == NVML_SUCCESS ? quote(lower(remote.busId)) : "null")
                          .add("errors", errors.str())
                          .add("errors_new", fresh.str())
                          .str());
    }
    gpu_json.push_back(
        Obj()
            .add("gpu", std::to_string(g.ordinal))
            .add("nvml_index", opt(r_index, index))
            .add("name", quote(name))
            .add("uuid", quote(uuid))
            .add("pci", quote(g.pci))
            .add("numa", std::to_string(g.numa))
            .add("numa_local", my_nodes.count(g.numa) ? "true" : "false")
            .add("temperature_c", opt(r_temp, temp.temperature))
            .add("power_w", r_power == NVML_SUCCESS ? num(power / 1000.0) : "null")
            .add("clock_event_reasons", r_reasons == NVML_SUCCESS ? arr(clock_reasons(reasons)) : "null")
            .add("ecc", Obj().add("volatile_corrected", opt(r_corr, ecc_corr)).add("volatile_uncorrected", opt(r_unc, ecc_unc)).str())
            .add("remapped_rows", r_rows == NVML_SUCCESS
                                      ? Obj().add("correctable", std::to_string(rows_corr))
                                            .add("uncorrectable", std::to_string(rows_unc))
                                            .add("pending", rows_pending ? "true" : "false")
                                            .add("failure", rows_failed ? "true" : "false").str()
                                      : "null")
            .add("pcie", Obj().add("gen", opt(r_gen, gen)).add("width", opt(r_width, width))
                             .add("max_gen", opt(r_max_gen, max_gen)).add("max_width", opt(r_max_width, max_width)).str())
            .add("fabric", fab.str())
            .add("nvlink", Obj().add("active", std::to_string(active)).add("present", std::to_string(links.size()))
                               .add("links", arr(links)).str())
            .add("pcie_replay", counter(after.pcie_replay))
            .add("pcie_replay_new", delta(before[i].pcie_replay, after.pcie_replay))
            .str());
  }

  double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  char hostname[256] = "";
  gethostname(hostname, sizeof hostname);
  std::printf("%s\n", Obj()
                          .add("format", std::to_string(kProbeFormat))
                          .add("host", quote(hostname))
                          .add("driver", quote(driver))
                          .add("nvml", quote(nvml_version))
                          .add("cuda_runtime", std::to_string(runtime))
                          .add("bytes", std::to_string(bytes))
                          .add("iters", std::to_string(iters))
                          .add("process", Obj().add("cpus", arr(cpus)).add("numa_nodes", arr(my_nodes_json)).str())
                          .add("gpus", arr(gpu_json))
                          .add("host_copies", arr(host))
                          .add("pairs", arr(pairs))
                          .add("ring", arr(ring))
                          .add("seconds", num(seconds))
                          .str()
                          .c_str());
  nvmlShutdown();
  return 0;
}
