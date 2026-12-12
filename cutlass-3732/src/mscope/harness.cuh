// GPU Microscope measurement core (MS-01). SPDX-License-Identifier: Apache-2.0
//
// Header-only CUDA-event harness. One process runs a *schedule* of timed windows over several variants, so that
// compared variants share thermal and power history (Cosmos E04/E06/E08). Output is machine-readable JSONL:
//   {"type":"header",...}   protocol, device, driver/runtime versions, argv
//   {"type":"tel",...}      NVML telemetry sample (background thread, fixed period)
//   {"type":"sample",...}   one timed window: variant, block, position, launches, event time, host timestamps
//   {"type":"check",...}    correctness check result per variant
//   {"type":"footer",...}   quiet-GPU check result at the end, totals
// Everything here is class M (measured) or S (static device attributes). Interpretation happens in Python.
//
// Timing model. A *window* is W back-to-back launches of one variant bracketed by one CUDA event pair (explicit
// window control, E08). Optional per-launch events give a within-window profile. Modes:
//   burst     : before every window the GPU idles for gap_ms (host sleep), so each window starts from a
//               low-power state, like a fresh benchmark process.
//   sustained : windows back to back with no host gaps, so the power controller reaches steady state.
//   Either mode may first run soak_s seconds of the schedule's own variants (not recorded).
// Schedules: "interleaved" = blocks; in each block every variant appears once in an order shuffled by a seeded
// RNG (randomised, balanced). "blocked" = all windows of variant 0, then variant 1, ... (for demonstrating drift).
#pragma once
#include <cuda_runtime.h>
#include <nvml.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <ctime>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#define MS_CUDA(call)                                                                                    \
    do {                                                                                                 \
        cudaError_t e_ = (call);                                                                         \
        if (e_ != cudaSuccess) throw std::runtime_error(std::string(#call) + ": " + cudaGetErrorString(e_)); \
    } while (0)

namespace mscope {

inline std::string utc_now() {  // wall clock, ISO 8601 UTC, for ordering against the prediction ledger
    std::time_t t = std::time(nullptr); char b[32]; std::strftime(b, sizeof b, "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&t)); return b;
}
inline int64_t mono_ns() {  // CLOCK_MONOTONIC on Linux glibc; same clock as Python time.monotonic_ns()
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ------------------------------------------------------------------------------------------------ JSON helpers
inline std::string jstr(const std::string& s) {
    std::string o = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += c; }
        else if (c == '\n') o += "\\n";
        else if (static_cast<unsigned char>(c) < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); o += b; }
        else o += c;
    }
    return o + "\"";
}
inline std::string jnum(double x) {
    if (!(x == x) || x > 1e300 || x < -1e300) return "null";
    char b[40]; std::snprintf(b, sizeof b, "%.9g", x); return b;
}

class Sink {  // thread-safe line writer
  public:
    explicit Sink(const std::string& path) : f_(path, std::ios::app) {
        if (!f_) throw std::runtime_error("cannot open " + path);
    }
    void line(const std::string& s) { std::lock_guard<std::mutex> g(m_); f_ << s << '\n'; f_.flush(); }
  private:
    std::ofstream f_; std::mutex m_;
};

// ------------------------------------------------------------------------------------------------ NVML
struct Tel { int64_t t_ns = 0; unsigned sm = 0, mem = 0, gr = 0, power_mw = 0, temp = 0; unsigned long long reasons = 0; bool ok = false;
             // power_mw: nvmlDeviceGetPowerUsage = 1 s average on Ampere+ (nvml.h). power_inst_mw: NVML_FI_DEV_POWER_INSTANT. -1 = unavailable.
             long long power_inst_mw = -1; int pstate = -1; };

class Nvml {
  public:
    Nvml() {
        if (nvmlInit_v2() != NVML_SUCCESS) return;
        int cudaDev = 0; MS_CUDA(cudaGetDevice(&cudaDev));
        char pci[32]; MS_CUDA(cudaDeviceGetPCIBusId(pci, sizeof pci, cudaDev));
        if (nvmlDeviceGetHandleByPciBusId_v2(pci, &h_) != NVML_SUCCESS) return;
        ok_ = true;
    }
    ~Nvml() { if (ok_) nvmlShutdown(); }
    bool ok() const { return ok_; }
    Tel read() const {
        Tel t; t.t_ns = mono_ns(); if (!ok_) return t;
        t.ok = nvmlDeviceGetClockInfo(h_, NVML_CLOCK_SM, &t.sm) == NVML_SUCCESS;
        nvmlDeviceGetClockInfo(h_, NVML_CLOCK_MEM, &t.mem);
        nvmlDeviceGetClockInfo(h_, NVML_CLOCK_GRAPHICS, &t.gr);
        nvmlDeviceGetPowerUsage(h_, &t.power_mw);
        nvmlDeviceGetTemperature(h_, NVML_TEMPERATURE_GPU, &t.temp);
        nvmlDeviceGetCurrentClocksEventReasons(h_, &t.reasons);
        nvmlPstates_t ps; if (nvmlDeviceGetPerformanceState(h_, &ps) == NVML_SUCCESS) t.pstate = (int)ps;
        nvmlFieldValue_t fv{}; fv.fieldId = NVML_FI_DEV_POWER_INSTANT;
        if (nvmlDeviceGetFieldValues(h_, 1, &fv) == NVML_SUCCESS && fv.nvmlReturn == NVML_SUCCESS) t.power_inst_mw = (long long)fv.value.uiVal;
        return t;
    }
    // Quiet-GPU guard: compute processes on the device other than this one. Reads only the PID list NVML
    // exposes; never inspects or attaches to another process.
    int other_compute_procs() const {
        if (!ok_) return -1;
        unsigned n = 64; nvmlProcessInfo_t p[64];
        if (nvmlDeviceGetComputeRunningProcesses_v3(h_, &n, p) != NVML_SUCCESS) return -1;
        int others = 0; for (unsigned i = 0; i < n; ++i) if (p[i].pid != static_cast<unsigned>(getpid())) ++others;
        return others;
    }
    std::string static_json() const {
        if (!ok_) return "{\"nvml\":false}";
        char name[96] = {}, drv[80] = {}; unsigned plim = 0, maxsm = 0, maxmem = 0;
        nvmlDeviceGetName(h_, name, sizeof name); nvmlSystemGetDriverVersion(drv, sizeof drv);
        nvmlDeviceGetEnforcedPowerLimit(h_, &plim);
        nvmlDeviceGetMaxClockInfo(h_, NVML_CLOCK_SM, &maxsm); nvmlDeviceGetMaxClockInfo(h_, NVML_CLOCK_MEM, &maxmem);
        std::ostringstream o;
        o << "{\"nvml\":true,\"name\":" << jstr(name) << ",\"driver\":" << jstr(drv) << ",\"power_limit_mw\":" << plim
          << ",\"max_sm_mhz\":" << maxsm << ",\"max_mem_mhz\":" << maxmem << "}";
        return o.str();
    }
    static std::string tel_json(const Tel& t) {
        std::ostringstream o;
        o << "{\"t_ns\":" << t.t_ns << ",\"ok\":" << (t.ok ? "true" : "false") << ",\"sm_mhz\":" << t.sm << ",\"mem_mhz\":" << t.mem
          << ",\"gr_mhz\":" << t.gr << ",\"power_mw\":" << t.power_mw << ",\"temp_c\":" << t.temp << ",\"reasons\":" << t.reasons
          << ",\"power_inst_mw\":" << t.power_inst_mw << ",\"pstate\":" << t.pstate << "}";
        return o.str();
    }
  private:
    nvmlDevice_t h_{}; bool ok_ = false;
};

class TelemetryThread {  // samples NVML every period_ms into the sink as {"type":"tel",...}
  public:
    TelemetryThread(const Nvml& n, Sink& s, double period_ms) : n_(n), s_(s), period_(period_ms) {
        if (n_.ok() && period_ms > 0) th_ = std::thread([this] { loop(); });
    }
    ~TelemetryThread() { stop_ = true; if (th_.joinable()) th_.join(); }
  private:
    void loop() {
        auto next = std::chrono::steady_clock::now();
        while (!stop_) {
            Tel t = n_.read();
            std::string j = Nvml::tel_json(t); j.insert(1, "\"type\":\"tel\",");
            s_.line(j);
            next += std::chrono::microseconds(static_cast<int64_t>(period_ * 1000));
            std::this_thread::sleep_until(next);
        }
    }
    const Nvml& n_; Sink& s_; double period_; std::atomic<bool> stop_{false}; std::thread th_;
};

// ------------------------------------------------------------------------------------------------ variants
struct Variant {
    std::string name;
    std::function<void(cudaStream_t)> launch;  // enqueue exactly one launch (or one "step")
    std::function<std::string()> check;        // optional: returns JSON object text with at least {"pass":bool}
    std::string meta = "{}";                   // JSON object with static facts (grid, block, bytes, flops, ...)
};

struct Protocol {
    std::string mode = "sustained";      // burst | sustained
    std::string schedule = "interleaved";// interleaved | blocked
    int window = 10;                     // launches per timed window
    int blocks = 20;                     // windows per variant
    double gap_ms = 1000;                // burst: idle before each window
    double soak_s = 10;                  // unrecorded warm-up with the schedule's variants before recording (0 = none)
    int warmup_windows = 1;              // per variant, before recording (both modes): JIT, caches, allocations
    bool per_launch_events = false;      // also time each launch inside the window
    double telemetry_ms = 20;
    uint64_t seed = 1;
    std::string tag;                     // free label copied into every sample
    bool require_quiet = true;           // refuse to start if another compute process is on the GPU (not overridable from the CLI)
    std::string json() const {
        std::ostringstream o;
        o << "{\"mode\":" << jstr(mode) << ",\"schedule\":" << jstr(schedule) << ",\"window\":" << window << ",\"blocks\":" << blocks
          << ",\"gap_ms\":" << jnum(gap_ms) << ",\"soak_s\":" << jnum(soak_s) << ",\"warmup_windows\":" << warmup_windows
          << ",\"per_launch_events\":" << (per_launch_events ? "true" : "false") << ",\"telemetry_ms\":" << jnum(telemetry_ms)
          << ",\"seed\":" << seed << ",\"tag\":" << jstr(tag) << "}";
        return o.str();
    }
};

inline std::string device_json() {
    int d = 0; MS_CUDA(cudaGetDevice(&d)); cudaDeviceProp p{}; MS_CUDA(cudaGetDeviceProperties(&p, d));
    int drv = 0, rt = 0; MS_CUDA(cudaDriverGetVersion(&drv)); MS_CUDA(cudaRuntimeGetVersion(&rt));
    int clk = 0, l2 = 0; cudaDeviceGetAttribute(&clk, cudaDevAttrClockRate, d); cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, d);
    std::ostringstream o;
    o << "{\"name\":" << jstr(p.name) << ",\"cc\":\"" << p.major << "." << p.minor << "\",\"sms\":" << p.multiProcessorCount
      << ",\"l2_bytes\":" << l2 << ",\"smem_per_sm\":" << p.sharedMemPerMultiprocessor << ",\"smem_optin_per_block\":" << p.sharedMemPerBlockOptin
      << ",\"regs_per_sm\":" << p.regsPerMultiprocessor << ",\"max_threads_per_sm\":" << p.maxThreadsPerMultiProcessor
      << ",\"global_mem\":" << p.totalGlobalMem << ",\"rated_clock_khz\":" << clk << ",\"cuda_driver\":" << drv << ",\"cuda_runtime\":" << rt << "}";
    return o.str();
}

// ------------------------------------------------------------------------------------------------ runner
class Runner {
  public:
    Runner(const std::string& out, int argc = 0, char** argv = nullptr) : sink_(out) {
        for (int i = 0; i < argc; ++i) argv_.push_back(argv[i]);
        MS_CUDA(cudaStreamCreateWithFlags(&st_, cudaStreamNonBlocking));
        MS_CUDA(cudaEventCreate(&e0_)); MS_CUDA(cudaEventCreate(&e1_));
    }
    ~Runner() { cudaEventDestroy(e0_); cudaEventDestroy(e1_); cudaStreamDestroy(st_); }
    cudaStream_t stream() const { return st_; }
    Sink& sink() { return sink_; }
    const Nvml& nvml() const { return nvml_; }

    // Runs the protocol over the variants. Returns false (and writes a refusal record) if the GPU is not quiet.
    bool run(const std::vector<Variant>& vs, const Protocol& pr) {
        header(vs, pr);
        const int others = nvml_.other_compute_procs();
        if (pr.require_quiet && others != 0) {
            sink_.line("{\"type\":\"refused\",\"reason\":\"other compute processes on GPU or NVML unavailable\",\"others\":" + std::to_string(others) + "}");
            std::fprintf(stderr, "[mscope] refused: other compute processes = %d\n", others);
            return false;
        }
        TelemetryThread tel(nvml_, sink_, pr.telemetry_ms);
        // Warm-up (not recorded): JIT/module load, first-touch, cache state.
        for (int w = 0; w < pr.warmup_windows; ++w) for (const auto& v : vs) time_window(v, pr.window, false, nullptr);
        if (pr.soak_s > 0) {  // both modes may soak first; burst then idles gap_ms before every window (E08 protocol)
            const int64_t end = mono_ns() + static_cast<int64_t>(pr.soak_s * 1e9);
            sink_.line("{\"type\":\"phase\",\"phase\":\"soak_start\",\"t_ns\":" + std::to_string(mono_ns()) + "}");
            while (mono_ns() < end) for (const auto& v : vs) time_window(v, pr.window, false, nullptr);
            sink_.line("{\"type\":\"phase\",\"phase\":\"soak_end\",\"t_ns\":" + std::to_string(mono_ns()) + "}");
        }
        // Order.
        std::vector<std::pair<int, int>> order;  // (block, variant)
        std::mt19937_64 rng(pr.seed);
        if (pr.schedule == "blocked") { for (size_t v = 0; v < vs.size(); ++v) for (int b = 0; b < pr.blocks; ++b) order.push_back({b, int(v)}); }
        else {
            for (int b = 0; b < pr.blocks; ++b) {
                std::vector<int> p(vs.size()); for (size_t i = 0; i < p.size(); ++i) p[i] = int(i);
                std::shuffle(p.begin(), p.end(), rng);
                for (int v : p) order.push_back({b, v});
            }
        }
        int pos = 0;
        for (auto [b, vi] : order) {
            if (pr.mode == "burst" && pr.gap_ms > 0) std::this_thread::sleep_for(std::chrono::microseconds(static_cast<int64_t>(pr.gap_ms * 1000)));
            std::vector<float> per;
            Tel t0 = nvml_.read();
            const int64_t h0 = mono_ns();
            const float ms = time_window(vs[vi], pr.window, pr.per_launch_events, &per);
            const int64_t h1 = mono_ns();
            Tel t1 = nvml_.read();
            std::ostringstream o;
            o << "{\"type\":\"sample\",\"variant\":" << jstr(vs[vi].name) << ",\"block\":" << b << ",\"pos\":" << pos++ << ",\"window\":" << pr.window
              << ",\"ms\":" << jnum(ms) << ",\"ms_per_launch\":" << jnum(ms / pr.window) << ",\"host_t0_ns\":" << h0 << ",\"host_t1_ns\":" << h1
              << ",\"tel0\":" << Nvml::tel_json(t0) << ",\"tel1\":" << Nvml::tel_json(t1) << ",\"tag\":" << jstr(pr.tag);
            if (!per.empty()) { o << ",\"launch_ms\":["; for (size_t i = 0; i < per.size(); ++i) o << (i ? "," : "") << jnum(per[i]); o << "]"; }
            o << "}";
            sink_.line(o.str());
        }
        for (const auto& v : vs) if (v.check) sink_.line("{\"type\":\"check\",\"variant\":" + jstr(v.name) + ",\"result\":" + v.check() + "}");
        sink_.line("{\"type\":\"footer\",\"t_ns\":" + std::to_string(mono_ns()) + ",\"others_end\":" + std::to_string(nvml_.other_compute_procs()) + "}");
        return true;
    }

  private:
    float time_window(const Variant& v, int W, bool per_launch, std::vector<float>* per) {
        if (per_launch) {
            std::vector<cudaEvent_t> ev(W + 1);
            for (auto& e : ev) MS_CUDA(cudaEventCreate(&e));
            MS_CUDA(cudaEventRecord(ev[0], st_));
            for (int i = 0; i < W; ++i) { v.launch(st_); MS_CUDA(cudaEventRecord(ev[i + 1], st_)); }
            MS_CUDA(cudaEventSynchronize(ev[W])); MS_CUDA(cudaGetLastError());
            float total = 0; MS_CUDA(cudaEventElapsedTime(&total, ev[0], ev[W]));
            if (per) for (int i = 0; i < W; ++i) { float x; MS_CUDA(cudaEventElapsedTime(&x, ev[i], ev[i + 1])); per->push_back(x); }
            for (auto& e : ev) cudaEventDestroy(e);
            return total;
        }
        MS_CUDA(cudaEventRecord(e0_, st_));
        for (int i = 0; i < W; ++i) v.launch(st_);
        MS_CUDA(cudaEventRecord(e1_, st_));
        MS_CUDA(cudaEventSynchronize(e1_)); MS_CUDA(cudaGetLastError());
        float ms = 0; MS_CUDA(cudaEventElapsedTime(&ms, e0_, e1_));
        return ms;
    }
    void header(const std::vector<Variant>& vs, const Protocol& pr) {
        std::ostringstream o;
        o << "{\"type\":\"header\",\"schema\":\"mscope.raw.v1\",\"utc\":\"" << utc_now() << "\",\"t_ns\":" << mono_ns() << ",\"protocol\":" << pr.json() << ",\"device\":" << device_json()
          << ",\"nvml\":" << nvml_.static_json() << ",\"argv\":[";
        for (size_t i = 0; i < argv_.size(); ++i) o << (i ? "," : "") << jstr(argv_[i]);
        o << "],\"variants\":[";
        for (size_t i = 0; i < vs.size(); ++i) o << (i ? "," : "") << "{\"name\":" << jstr(vs[i].name) << ",\"meta\":" << vs[i].meta << "}";
        o << "]}";
        sink_.line(o.str());
    }
    Sink sink_; Nvml nvml_; std::vector<std::string> argv_;
    cudaStream_t st_{}; cudaEvent_t e0_{}, e1_{};
};

// ------------------------------------------------------------------------------------------------ CLI helpers
struct Args {
    std::map<std::string, std::string> kv;
    Args(int argc, char** argv) {
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a.rfind("--", 0) != 0) throw std::runtime_error("bad argument " + a);
            if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) kv[a.substr(2)] = argv[++i]; else kv[a.substr(2)] = "1";
        }
    }
    std::string s(const std::string& k, const std::string& d) const { auto it = kv.find(k); return it == kv.end() ? d : it->second; }
    double d(const std::string& k, double d) const { auto it = kv.find(k); return it == kv.end() ? d : std::stod(it->second); }
    long long i(const std::string& k, long long d) const { auto it = kv.find(k); return it == kv.end() ? d : std::stoll(it->second); }
    bool has(const std::string& k) const { return kv.count(k) > 0; }
    Protocol protocol() const {
        Protocol p;
        p.mode = s("mode", p.mode); p.schedule = s("schedule", p.schedule); p.window = int(i("window", p.window)); p.blocks = int(i("blocks", p.blocks));
        p.gap_ms = d("gap-ms", p.gap_ms); p.soak_s = d("soak-s", p.soak_s); p.warmup_windows = int(i("warmup-windows", p.warmup_windows));
        p.per_launch_events = has("per-launch"); p.telemetry_ms = d("telemetry-ms", p.telemetry_ms); p.seed = uint64_t(i("seed", 1));
        p.tag = s("tag", "");  // require_quiet stays true: no override flag by design
        return p;
    }
};

}  // namespace mscope
