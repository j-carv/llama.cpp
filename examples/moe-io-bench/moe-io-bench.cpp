// moe-io-bench: random-read ceiling of a disk with expert-sized blocks, direct I/O, N parallel readers.
//
// Standalone (standard library + Win32/POSIX only, no llama). Mirrors the read path of the MoE expert
// cache (docs/moe-cache.md): N worker threads, each doing BLOCKING reads that bypass the OS page cache
// (Windows: CreateFileW + FILE_FLAG_NO_BUFFERING; Linux: O_DIRECT + pread), so queue depth == threads.
// Per (block size x parallelism) cell it reports GB/s, IOPS and per-read latency percentiles.
//
// The test file is read-only unless --create is given. Files made with --create carry a header and
// deterministic, incompressible content (a pure function of seed and offset), so --verify can check
// what comes back from the disk without keeping anything in memory: nothing here scales with the
// file size, offsets are 64-bit everywhere.
//
//   llama-moe-io-bench --file D:/bench.bin --create 16G --label "Samsung 980 Pro" --out r.json
//   llama-moe-io-bench --selftest

#ifndef _GNU_SOURCE
#define _GNU_SOURCE 1
#endif
#ifndef _FILE_OFFSET_BITS
#define _FILE_OFFSET_BITS 64
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <malloc.h>
#ifdef _MSC_VER
#pragma comment(lib, "advapi32.lib")
#endif
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/sysinfo.h>
#include <sys/utsname.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;
using clk = std::chrono::steady_clock;

namespace {

constexpr uint64_t ALIGN         = 4096;                  // offsets, sizes and buffers are multiples of this
constexpr uint64_t KiB           = 1024ULL;
constexpr uint64_t MiB           = 1024ULL * KiB;
constexpr uint64_t GiB           = 1024ULL * MiB;
constexpr uint64_t CREATE_CHUNK  = 16 * MiB;              // streaming chunk of --create
constexpr uint64_t MAX_BLOCK     = 1 * GiB;               // ReadFile takes a DWORD; also a sanity limit
constexpr uint64_t VERIFY_BLOCK  = 1 * MiB;               // size of the blocks read by --verify
constexpr uint64_t MAX_SAMPLES   = 5000000;               // latency samples kept per cell (all threads together)
constexpr double   WARMUP_S      = 1.0;                   // discarded at the start of every cell
constexpr uint64_t SEQ_BLOCK     = 16 * MiB;              // block of the --sequential reference line
constexpr char     MAGIC[8]      = { 'M','O','E','I','O','B','N','1' };
constexpr const char * DIRECT_IO = "direct-io: unbuffered(win)|O_DIRECT(linux)";
constexpr const char * TOOL_VER  = "1";
constexpr uint64_t SELFTEST_FREE = 1 * GiB;               // selftest files are tiny: keep only 1 GiB free instead of max(5 GiB, 10%)

std::atomic<bool> g_stop{false};                           // set by SIGINT: abort and clean up

void on_sigint(int) { g_stop.store(true); }

uint64_t round_up(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

// ---------------------------------------------------------------------------------------------
// deterministic content: word k of the file (8 bytes, little endian) = splitmix64 output k of `seed`
// ---------------------------------------------------------------------------------------------

inline uint64_t mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline uint64_t word_at(uint64_t seed, uint64_t k) { return mix64(seed + (k + 1) * 0x9E3779B97F4A7C15ULL); }

void put_u64(uint8_t * p, uint64_t v) { for (int i = 0; i < 8; i++) p[i] = (uint8_t) (v >> (8 * i)); }
uint64_t get_u64(const uint8_t * p)   { uint64_t v = 0; for (int i = 7; i >= 0; i--) v = (v << 8) | p[i]; return v; }

// the bytes [off, off + len) of a file made by this tool (off, len multiples of ALIGN)
void expected_bytes(uint8_t * dst, uint64_t len, uint64_t off, uint64_t seed, uint64_t file_size) {
    for (uint64_t i = 0; i < len / 8; i++) put_u64(dst + 8 * i, word_at(seed, off / 8 + i));
    if (off == 0) {                                        // header: magic, seed, size over the first bytes
        memcpy(dst, MAGIC, 8);
        put_u64(dst + 8,  seed);
        put_u64(dst + 16, file_size);
    }
}

// ---------------------------------------------------------------------------------------------
// platform layer: aligned memory, direct-I/O file, host information
// ---------------------------------------------------------------------------------------------

struct aligned_free_t {
    void operator()(void * p) const {
#ifdef _WIN32
        _aligned_free(p);
#else
        free(p);
#endif
    }
};
using aligned_buf = std::unique_ptr<uint8_t, aligned_free_t>;

aligned_buf alloc_aligned(size_t size) {
    void * p = nullptr;
#ifdef _WIN32
    p = _aligned_malloc(size, ALIGN);
#else
    if (posix_memalign(&p, ALIGN, size) != 0) p = nullptr;
#endif
    if (!p) throw std::runtime_error("cannot allocate " + std::to_string(size) + " aligned bytes");
    return aligned_buf((uint8_t *) p);
}

std::string path_str(const fs::path & p) {
    auto s = p.u8string();
    return std::string(s.begin(), s.end());
}

std::string sys_error(const std::string & what) {
#ifdef _WIN32
    DWORD e = GetLastError();
    char msg[256] = {0};
    FormatMessageA(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, nullptr, e, 0, msg, sizeof(msg) - 1, nullptr);
    std::string m = msg;
    while (!m.empty() && (m.back() == '\n' || m.back() == '\r' || m.back() == ' ')) m.pop_back();
    return what + ": error " + std::to_string((unsigned long) e) + " (" + m + ")";
#else
    int e = errno;
    return what + ": errno " + std::to_string(e) + " (" + strerror(e) + ")";
#endif
}

// A file opened for direct I/O. One instance per thread: synchronous handles serialize concurrent calls.
class dio_file {
public:
    dio_file() = default;
    dio_file(const dio_file &) = delete;
    dio_file & operator=(const dio_file &) = delete;
    ~dio_file() { close(); }

    void open_read(const fs::path & p) {
#ifdef _WIN32
        h = CreateFileW(p.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, nullptr);
        if (h == INVALID_HANDLE_VALUE) throw std::runtime_error(sys_error("cannot open for unbuffered read " + path_str(p)));
#else
        fd = ::open(p.c_str(), O_RDONLY | O_DIRECT);
        if (fd < 0) throw std::runtime_error(sys_error("cannot open with O_DIRECT " + path_str(p)) +
                                             "; the filesystem may not support O_DIRECT (tmpfs, some overlay/network FS): pick another path");
#endif
    }

    // fails if the file exists (never overwrites)
    void create_new(const fs::path & p) {
#ifdef _WIN32
        h = CreateFileW(p.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_FLAG_NO_BUFFERING | FILE_FLAG_WRITE_THROUGH, nullptr);
        if (h == INVALID_HANDLE_VALUE) throw std::runtime_error(sys_error("cannot create " + path_str(p)));
#else
        fd = ::open(p.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_DIRECT, 0644);
        if (fd < 0) throw std::runtime_error(sys_error("cannot create with O_DIRECT " + path_str(p)) +
                                             "; the filesystem may not support O_DIRECT");
#endif
    }

    // blocking read of exactly `size` bytes at `off`; offset, size and buffer must be aligned
    void read_at(void * buf, size_t size, uint64_t off) const {
        if (((off | size | (uint64_t) (uintptr_t) buf) & (ALIGN - 1)) != 0)
            throw std::runtime_error("unaligned direct read (offset " + std::to_string(off) + ", size " + std::to_string(size) + ")");
#ifdef _WIN32
        OVERLAPPED ov = {};                                // only carries the 64-bit offset (handle is synchronous)
        ov.Offset     = (DWORD) (off & 0xFFFFFFFFULL);
        ov.OffsetHigh = (DWORD) (off >> 32);
        DWORD got = 0;
        if (!ReadFile(h, buf, (DWORD) size, &got, &ov)) throw std::runtime_error(sys_error("read failed at offset " + std::to_string(off)));
        if (got != size) throw std::runtime_error("short read at offset " + std::to_string(off) + ": " + std::to_string(got) + " of " + std::to_string(size));
#else
        ssize_t r;
        do { r = pread(fd, buf, size, (off_t) off); } while (r < 0 && errno == EINTR);
        if (r < 0) throw std::runtime_error(sys_error("read failed at offset " + std::to_string(off)));
        if ((size_t) r != size) throw std::runtime_error("short read at offset " + std::to_string(off) + ": " + std::to_string(r) + " of " + std::to_string(size));
#endif
    }

    void write_all(const void * buf, size_t size) const {
#ifdef _WIN32
        DWORD put = 0;
        if (!WriteFile(h, buf, (DWORD) size, &put, nullptr) || put != size) throw std::runtime_error(sys_error("write failed (disk full?)"));
#else
        const char * p = (const char *) buf;
        while (size > 0) {
            ssize_t w = ::write(fd, p, size);
            if (w < 0 && errno == EINTR) continue;
            if (w <= 0) throw std::runtime_error(sys_error("write failed (disk full?)"));
            p += w; size -= (size_t) w;
        }
#endif
    }

    void sync() const {
#ifdef _WIN32
        if (!FlushFileBuffers(h)) throw std::runtime_error(sys_error("flush failed"));
#else
        if (fsync(fd) != 0) throw std::runtime_error(sys_error("fsync failed"));
#endif
    }

    void close() {
#ifdef _WIN32
        if (h != INVALID_HANDLE_VALUE) { CloseHandle(h); h = INVALID_HANDLE_VALUE; }
#else
        if (fd >= 0) { ::close(fd); fd = -1; }
#endif
    }

private:
#ifdef _WIN32
    HANDLE h = INVALID_HANDLE_VALUE;
#else
    int fd = -1;
#endif
};

// test helper: xor one byte of a file with 0xFF, through the normal (cached) path, and flush it
void flip_byte(const fs::path & p, uint64_t off) {
#ifdef _WIN32
    HANDLE h = CreateFileW(p.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) throw std::runtime_error(sys_error("flip_byte: open"));
    LARGE_INTEGER li; li.QuadPart = (LONGLONG) off;
    unsigned char c = 0; DWORD n = 0;
    bool ok = SetFilePointerEx(h, li, nullptr, FILE_BEGIN) && ReadFile(h, &c, 1, &n, nullptr) && n == 1;
    c ^= 0xFF;
    ok = ok && SetFilePointerEx(h, li, nullptr, FILE_BEGIN) && WriteFile(h, &c, 1, &n, nullptr) && FlushFileBuffers(h);
    CloseHandle(h);
    if (!ok) throw std::runtime_error(sys_error("flip_byte"));
#else
    int fd = ::open(p.c_str(), O_RDWR);
    if (fd < 0) throw std::runtime_error(sys_error("flip_byte: open"));
    unsigned char c = 0;
    bool ok = pread(fd, &c, 1, (off_t) off) == 1;
    c ^= 0xFF;
    ok = ok && pwrite(fd, &c, 1, (off_t) off) == 1 && fsync(fd) == 0;
    ::close(fd);
    if (!ok) throw std::runtime_error(sys_error("flip_byte"));
#endif
}

struct host_info {
    std::string os = "unknown", cpu = "unknown";
    unsigned threads = 0;
    uint64_t ram_total = 0, ram_avail = 0;
};

#ifdef _WIN32
std::string wide_to_utf8(const wchar_t * w) {
    int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    if (n <= 1) return "";
    std::string s((size_t) n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w, -1, &s[0], n, nullptr, nullptr);
    s.resize((size_t) n - 1);
    return s;
}

std::string reg_string(const wchar_t * sub, const wchar_t * val) {
    wchar_t buf[512]; DWORD sz = sizeof(buf);
    if (RegGetValueW(HKEY_LOCAL_MACHINE, sub, val, RRF_RT_REG_SZ, nullptr, buf, &sz) != ERROR_SUCCESS) return "";
    return wide_to_utf8(buf);
}
#endif

std::string trim(const std::string & s) {
    size_t a = s.find_first_not_of(" \t\r\n"), b = s.find_last_not_of(" \t\r\n");
    return a == std::string::npos ? "" : s.substr(a, b - a + 1);
}

host_info get_host_info() {
    host_info h;
    h.threads = std::thread::hardware_concurrency();
#ifdef _WIN32
    const wchar_t * cv = L"SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion";
    std::string name = reg_string(cv, L"ProductName"), ver = reg_string(cv, L"DisplayVersion"), build = reg_string(cv, L"CurrentBuildNumber");
    if (!build.empty() && atoi(build.c_str()) >= 22000) {   // the registry still says "Windows 10" on Windows 11
        size_t k = name.find("Windows 10");
        if (k != std::string::npos) name.replace(k, 10, "Windows 11");
    }
    if (!name.empty()) h.os = name + (ver.empty() ? "" : " " + ver) + (build.empty() ? "" : " (build " + build + ")");
    std::string cpu = reg_string(L"HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0", L"ProcessorNameString");
    if (!trim(cpu).empty()) h.cpu = trim(cpu);
    MEMORYSTATUSEX ms = {}; ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) { h.ram_total = ms.ullTotalPhys; h.ram_avail = ms.ullAvailPhys; }
#else
    struct utsname u;
    if (uname(&u) == 0) h.os = std::string(u.sysname) + " " + u.release;
    std::ifstream osr("/etc/os-release");
    for (std::string l; std::getline(osr, l); )
        if (l.rfind("PRETTY_NAME=", 0) == 0) { std::string v = l.substr(12); v.erase(std::remove(v.begin(), v.end(), '"'), v.end()); h.os = v + " / " + h.os; }
    std::ifstream ci("/proc/cpuinfo");
    for (std::string l; std::getline(ci, l); )
        if (l.rfind("model name", 0) == 0 && l.find(':') != std::string::npos) { h.cpu = trim(l.substr(l.find(':') + 1)); break; }
    struct sysinfo si;
    if (sysinfo(&si) == 0) { h.ram_total = (uint64_t) si.totalram * si.mem_unit; h.ram_avail = (uint64_t) si.freeram * si.mem_unit; }
    std::ifstream mi("/proc/meminfo");
    for (std::string l; std::getline(mi, l); )
        if (l.rfind("MemAvailable:", 0) == 0) h.ram_avail = strtoull(l.c_str() + 13, nullptr, 10) * 1024ULL;
#endif
    return h;
}

// volume of an existing path: mount point / drive root and filesystem type
std::string volume_of(const fs::path & p) {
#ifdef _WIN32
    wchar_t root[MAX_PATH + 1] = {0}, fsn[MAX_PATH + 1] = {0};
    if (!GetVolumePathNameW(fs::absolute(p).c_str(), root, MAX_PATH)) return "unknown";
    GetVolumeInformationW(root, nullptr, 0, nullptr, nullptr, nullptr, fsn, MAX_PATH);
    return wide_to_utf8(root) + " (" + (fsn[0] ? wide_to_utf8(fsn) : "unknown fs") + ")";
#else
    std::error_code ec;
    std::string target = path_str(fs::canonical(p, ec)), best = "unknown";
    size_t best_len = 0;
    std::ifstream mt("/proc/mounts");
    for (std::string l; std::getline(mt, l); ) {            // "device mountpoint fstype ..."; longest mount prefix wins
        size_t a = l.find(' '), b = a == std::string::npos ? a : l.find(' ', a + 1), c = b == std::string::npos ? b : l.find(' ', b + 1);
        if (c == std::string::npos) continue;
        std::string mnt = l.substr(a + 1, b - a - 1);
        bool match = target.rfind(mnt, 0) == 0 && (mnt == "/" || target.size() == mnt.size() || target[mnt.size()] == '/');
        if (match && mnt.size() >= best_len) { best_len = mnt.size(); best = mnt + " (" + l.substr(b + 1, c - b - 1) + ", " + l.substr(0, a) + ")"; }
    }
    return best;
#endif
}

std::string iso_utc_now() {
    time_t t = time(nullptr);
    struct tm tmv;
#ifdef _WIN32
    gmtime_s(&tmv, &t);
#else
    gmtime_r(&t, &tmv);
#endif
    char buf[32];
    strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tmv);
    return buf;
}

// ---------------------------------------------------------------------------------------------
// parsing and formatting helpers
// ---------------------------------------------------------------------------------------------

// "8G", "512M", "256K", "4096": binary multiples (K = 1024); throws on junk or overflow
uint64_t parse_size(const std::string & s) {
    if (s.empty() || !isdigit((unsigned char) s[0])) throw std::runtime_error("invalid size '" + s + "'");
    char * end = nullptr;
    errno = 0;
    unsigned long long v = strtoull(s.c_str(), &end, 10);
    if (errno != 0) throw std::runtime_error("size out of range '" + s + "'");
    uint64_t mult = 1;
    std::string suf = end;
    if (suf.size() > 1) throw std::runtime_error("invalid size '" + s + "'");
    if (suf.size() == 1) {
        switch (toupper((unsigned char) suf[0])) {
            case 'K': mult = KiB; break;
            case 'M': mult = MiB; break;
            case 'G': mult = GiB; break;
            case 'T': mult = GiB * 1024; break;
            default: throw std::runtime_error("invalid size suffix in '" + s + "' (use K, M, G or T)");
        }
    }
    if (v > UINT64_MAX / mult) throw std::runtime_error("size out of range '" + s + "'");
    return (uint64_t) v * mult;
}

std::vector<std::string> split(const std::string & s, char sep) {
    std::vector<std::string> out;
    size_t i = 0;
    while (true) {
        size_t j = s.find(sep, i);
        out.push_back(s.substr(i, j == std::string::npos ? std::string::npos : j - i));
        if (j == std::string::npos) break;
        i = j + 1;
    }
    return out;
}

std::string json_str(const std::string & s) {               // ASCII-only output: bytes >= 0x80 become \u00XX
    std::string o = "\"";
    for (unsigned char c : s) {
        char b[8];
        if (c == '"' || c == '\\') { o += '\\'; o += (char) c; }
        else if (c < 0x20 || c >= 0x80) { snprintf(b, sizeof(b), "\\u%04x", c); o += b; }
        else o += (char) c;
    }
    return o + "\"";
}

std::string json_num(double v) {
    if (!(v == v) || v > 1e300 || v < -1e300) return "null";
    char b[40];
    snprintf(b, sizeof(b), "%.6g", v);
    return b;
}

std::string u64s(uint64_t v) { return std::to_string((unsigned long long) v); }

// ---------------------------------------------------------------------------------------------
// test file: creation and recognition
// ---------------------------------------------------------------------------------------------

struct scoped_remove {                                       // removes the file we created (unless disarmed)
    fs::path path;
    bool armed = false;
    ~scoped_remove() { if (armed) { std::error_code ec; fs::remove(path, ec); } }
};

uint64_t free_floor(uint64_t capacity) { return std::max(5 * GiB, capacity / 10); }

// Creates `size` bytes (rounded up to ALIGN) of deterministic data. Refuses to overwrite, and refuses if
// the volume would keep less than max(5 GiB, 10%) free (`min_free` != 0 replaces that reserve: it is an
// explicit opt-in of --min-free, and the selftest). Returns the real size.
uint64_t create_file(const fs::path & path, uint64_t size, uint64_t seed, uint64_t min_free = 0) {
    if (size < ALIGN) throw std::runtime_error("--create size must be at least 4096 bytes");
    size = round_up(size, ALIGN);
    std::error_code ec;
    if (fs::exists(path, ec)) throw std::runtime_error("refusing to overwrite existing file " + path_str(path));
    fs::path parent = path.has_parent_path() ? path.parent_path() : fs::path(".");
    fs::space_info sp = fs::space(parent, ec);
    if (ec) throw std::runtime_error("cannot query free space of " + path_str(parent) + ": " + ec.message());
    uint64_t need = min_free ? min_free : free_floor(sp.capacity);
    if (sp.available < size || sp.available - size < need)
        throw std::runtime_error("refusing to create " + u64s(size) + " bytes: the volume has " + u64s(sp.available) +
                                 " bytes free and must keep at least " + u64s(need) + " free afterwards" + (min_free ? "" : " (max(5 GiB, 10% of the volume); lower it explicitly with --min-free)"));

    dio_file f;
    f.create_new(path);                                      // atomic: fails if the file appeared meanwhile
    try {
        aligned_buf buf = alloc_aligned(CREATE_CHUNK);
        int last_pct = -1;
        for (uint64_t off = 0; off < size; off += CREATE_CHUNK) {
            if (g_stop.load()) throw std::runtime_error("interrupted");
            uint64_t n = std::min(CREATE_CHUNK, size - off);
            expected_bytes(buf.get(), n, off, seed, size);
            f.write_all(buf.get(), (size_t) n);
            int pct = (int) ((off + n) * 100 / size);
            if (pct / 10 != last_pct / 10) { fprintf(stderr, "creating %s: %d%%\n", path_str(path).c_str(), pct); last_pct = pct; }
        }
        f.sync();
    } catch (...) {
        f.close();
        fs::remove(path, ec);                                // partial file made by us
        throw;
    }
    return size;
}

// true if the first block of the file is the header of a file made by this tool; sets its seed
bool recognize_file(const fs::path & path, uint64_t file_size, uint64_t & seed) {
    if (file_size < ALIGN) return false;
    dio_file f;
    f.open_read(path);
    aligned_buf b = alloc_aligned(ALIGN);
    f.read_at(b.get(), ALIGN, 0);
    if (memcmp(b.get(), MAGIC, 8) != 0 || get_u64(b.get() + 16) != file_size) return false;
    seed = get_u64(b.get() + 8);
    return true;
}

struct verify_result { uint64_t blocks = 0, mismatches = 0; };

// reads each block (direct I/O) and compares it with the expected content
verify_result verify_offsets(const fs::path & path, uint64_t seed, uint64_t file_size, uint64_t blk, const std::vector<uint64_t> & offs) {
    dio_file f;
    f.open_read(path);
    aligned_buf got = alloc_aligned(blk), want = alloc_aligned(blk);
    verify_result r;
    for (uint64_t off : offs) {
        f.read_at(got.get(), blk, off);
        expected_bytes(want.get(), blk, off, seed, file_size);
        r.blocks++;
        if (memcmp(got.get(), want.get(), blk) != 0) r.mismatches++;
    }
    return r;
}

// ---------------------------------------------------------------------------------------------
// the measurement
// ---------------------------------------------------------------------------------------------

// random 4096-aligned offset such that [off, off + block) lies inside the usable region
struct offset_gen {
    uint64_t state, slots;
    offset_gen(uint64_t seed, uint64_t usable, uint64_t block) : state(seed), slots((usable - block) / ALIGN + 1) {}
    uint64_t next() { state += 0x9E3779B97F4A7C15ULL; return (mix64(state) % slots) * ALIGN; }
};

// latency samples of one thread, decimated (every 2nd, stride doubled) when `cap` is reached
struct lat_samples {
    std::vector<uint32_t> us;                                // microseconds (saturated at ~71 min)
    uint64_t cap, stride = 1, counter = 0;
    explicit lat_samples(uint64_t c) : cap(c) { us.reserve((size_t) std::min<uint64_t>(c, 1 << 16)); }
    void add(uint32_t v) {
        if (counter++ % stride != 0) return;
        us.push_back(v);
        if (us.size() >= cap) {
            size_t w = 0;
            for (size_t i = 0; i < us.size(); i += 2) us[w++] = us[i];
            us.resize(w);
            stride *= 2;
        }
    }
};

struct cell_result {
    bool sequential = false;
    uint64_t block = 0;
    int parallel = 0;
    double seconds = 0;
    uint64_t reads = 0, bytes = 0, samples = 0;
    double gbps = 0, mibps = 0, iops = 0, p50 = 0, p99 = 0, max = 0;   // latencies in ms
};

cell_result run_cell(const fs::path & path, uint64_t usable, uint64_t block, int par, double duration, bool sequential, uint64_t seed) {
    struct worker {
        std::unique_ptr<dio_file> file = std::make_unique<dio_file>();
        aligned_buf buf;
        std::unique_ptr<lat_samples> lat;
        uint64_t reads = 0, bytes = 0;
        double max_ms = 0;
        std::string err;
    };
    std::vector<worker> ws((size_t) par);
    for (int i = 0; i < par; i++) {
        ws[i].file->open_read(path);
        ws[i].buf = alloc_aligned((size_t) block);
        ws[i].lat = std::make_unique<lat_samples>(std::max<uint64_t>(1024, MAX_SAMPLES / (uint64_t) par));
    }

    std::atomic<int> ready{0};
    std::atomic<bool> go{false}, failed{false};
    clk::time_point t_meas, t_end;                           // written before `go`, read after it

    auto body = [&](int idx) {
        worker & w = ws[(size_t) idx];
        offset_gen og(mix64(seed ^ (0xC0FFEEULL + (uint64_t) idx * 7919 + block * 31 + (uint64_t) par)), usable, block);
        uint64_t cursor = 0;
        ready.fetch_add(1);
        while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
        try {
            while (!failed.load() && !g_stop.load()) {
                uint64_t off = og.next();
                if (sequential) { off = cursor; cursor += block; if (cursor + block > usable) cursor = 0; }
                auto a = clk::now();
                w.file->read_at(w.buf.get(), (size_t) block, off);
                auto b = clk::now();
                if (b > t_end) break;
                if (b >= t_meas) {                           // reads that complete inside the window count
                    double us = std::chrono::duration<double, std::micro>(b - a).count();
                    w.reads++; w.bytes += block;
                    w.max_ms = std::max(w.max_ms, us / 1000.0);
                    w.lat->add((uint32_t) std::min(us, 4.0e9));
                }
            }
        } catch (const std::exception & e) {
            w.err = e.what();
            failed.store(true);
        }
    };

    std::vector<std::thread> th;
    for (int i = 0; i < par; i++) th.emplace_back(body, i);
    while (ready.load() < par) std::this_thread::yield();
    auto t0 = clk::now() + std::chrono::milliseconds(5);
    t_meas  = t0 + std::chrono::duration_cast<clk::duration>(std::chrono::duration<double>(WARMUP_S));
    t_end   = t_meas + std::chrono::duration_cast<clk::duration>(std::chrono::duration<double>(duration));
    go.store(true, std::memory_order_release);
    for (auto & t : th) t.join();

    for (auto & w : ws) if (!w.err.empty()) throw std::runtime_error("read error, cell discarded: " + w.err);
    if (g_stop.load()) throw std::runtime_error("interrupted");

    cell_result r;
    r.sequential = sequential; r.block = block; r.parallel = par; r.seconds = duration;
    std::vector<uint32_t> all;
    for (auto & w : ws) { r.reads += w.reads; r.bytes += w.bytes; r.max = std::max(r.max, w.max_ms); all.insert(all.end(), w.lat->us.begin(), w.lat->us.end()); }
    if (r.reads == 0) throw std::runtime_error("no read completed inside the measurement window (block too large for the duration?)");
    r.samples = all.size();
    auto pct = [&](double q) {
        size_t k = (size_t) std::max(0.0, std::ceil(q * (double) all.size()) - 1);
        std::nth_element(all.begin(), all.begin() + (std::ptrdiff_t) k, all.end());
        return all[k] / 1000.0;
    };
    r.p50 = pct(0.50); r.p99 = pct(0.99);
    r.gbps = (double) r.bytes / duration / 1e9;
    r.mibps = (double) r.bytes / duration / (double) MiB;
    r.iops = (double) r.reads / duration;
    return r;
}

std::vector<cell_result> run_matrix(const fs::path & path, uint64_t usable, const std::vector<uint64_t> & blocks, const std::vector<int> & pars,
                                    double duration, uint64_t seed, bool sequential, double bytes_per_token_gb) {
    std::vector<cell_result> out;
    auto show = [&](const cell_result & r) {
        printf("%-5s %8s %4d  %8.3f %9.1f %9.1f   %8.2f %8.2f %8.2f  %9llu %14llu",
               r.sequential ? "seq" : "rand", (r.block % MiB == 0 ? std::to_string(r.block / MiB) + "M" : std::to_string(r.block / KiB) + "K").c_str(),
               r.parallel, r.gbps, r.mibps, r.iops, r.p50, r.p99, r.max, (unsigned long long) r.reads, (unsigned long long) r.bytes);
        if (bytes_per_token_gb > 0) printf("  %10.2f", bytes_per_token_gb / r.gbps);
        printf("\n");
        fflush(stdout);
    };
    printf("\n%-5s %8s %4s  %8s %9s %9s   %8s %8s %8s  %9s %14s%s\n", "mode", "block", "par", "GB/s", "MiB/s", "IOPS", "p50 ms", "p99 ms", "max ms",
           "reads", "bytes", bytes_per_token_gb > 0 ? "  s/token(read-only)" : "");
    for (uint64_t b : blocks)
        for (int p : pars) { out.push_back(run_cell(path, usable, b, p, duration, false, seed)); show(out.back()); }
    if (sequential) { out.push_back(run_cell(path, usable, SEQ_BLOCK, 1, duration, true, seed)); show(out.back()); }
    return out;
}

// ---------------------------------------------------------------------------------------------
// command line
// ---------------------------------------------------------------------------------------------

struct options {
    fs::path file;
    bool have_file = false, selftest = false, sequential = false, keep = false, have_create = false;
    uint64_t create_size = 0, seed = 42, min_free = 0;
    std::vector<uint64_t> blocks = { 256 * KiB, 1 * MiB, 3 * MiB, 16 * MiB, 64 * MiB };
    std::vector<int> pars = { 1, 4, 8, 16 };
    double duration = 10;
    uint64_t verify = 64;
    double bytes_per_token_gb = 0;
    std::string out, label;
};

void usage(FILE * f) {
    fprintf(f,
        "llama-moe-io-bench: random-read ceiling of a disk for MoE expert-sized blocks (direct I/O, N parallel readers)\n"
        "\n"
        "usage: llama-moe-io-bench --file PATH [options]\n"
        "       llama-moe-io-bench --selftest [--file PATH]\n"
        "\n"
        "  --file PATH              test file (required). Read-only unless --create is given\n"
        "  --create SIZE            create the file first (e.g. 8G, 512M) with deterministic incompressible data.\n"
        "                           Refuses to overwrite; refuses if less than max(5 GiB, 10%%) of the volume stays free.\n"
        "                           The file is removed at the end unless --keep\n"
        "  --min-free SIZE          explicit opt-in: free space that must remain after --create, instead of the default\n"
        "                           max(5 GiB, 10%% of the volume). Use only on small/shared volumes\n"
        "  --keep                   keep a file created by --create\n"
        "  --block LIST             block sizes, comma separated, suffixes K/M/G (default 256K,1M,3M,16M,64M;\n"
        "                           3M ~ Qwen3-30B-A3B expert, 16M ~ Kimi K3 expert). Rounded up to a multiple of 4096\n"
        "  --parallel LIST          number of parallel blocking readers = queue depth (default 1,4,8,16)\n"
        "  --duration SEC           seconds per cell, after a discarded 1 s warm-up (default 10, minimum 1)\n"
        "  --seed N                 seed of the random offsets and of the generated content (default 42)\n"
        "  --sequential             also measure one sequential reader with 16M blocks as a reference line\n"
        "  --verify N               before measuring, read N random 1 MiB blocks and compare them with the expected\n"
        "                           content (default 64; only for files made by this tool, others are skipped; 0 = off)\n"
        "  --bytes-per-token-gb X   print X / (measured GB/s) = s/token per cell: a read-only ceiling that ignores\n"
        "                           compute and prediction (the H19 estimate)\n"
        "  --out PATH.json          write the result as JSON (the table is always printed)\n"
        "  --label TEXT             free label stored in the table and JSON (e.g. the SSD model)\n"
        "  --selftest               small end-to-end self test (256 MiB file in the temp dir, or --file); exit 0 = PASS\n"
        "  -h, --help               this text (exit code 1)\n"
        "\n"
        "I/O model: each worker thread opens its own handle (Windows: FILE_FLAG_NO_BUFFERING; Linux: O_DIRECT) and does\n"
        "blocking reads at random 4096-aligned offsets, so queue depth = --parallel. GB/s = 10^9 bytes/s = bytes of the\n"
        "reads that complete inside the window / window length. Latency = time of each single read. Direct I/O bypasses\n"
        "the OS cache, NOT the cache/SLC of the SSD itself: use a large test file (>= 8 GiB recommended).\n"
        "Exit code != 0 on any error; no number is ever reported for a cell with a failed read.\n");
}

options parse_args(int argc, char ** argv) {
    options o;
    auto val = [&](int & i) -> std::string {
        if (i + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + argv[i]);
        return argv[++i];
    };
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--file")                  { o.file = fs::path(val(i)); o.have_file = true; }
        else if (a == "--create")           { o.create_size = parse_size(val(i)); o.have_create = true; }
        else if (a == "--keep")             o.keep = true;
        else if (a == "--min-free")         { o.min_free = parse_size(val(i)); if (o.min_free == 0) throw std::runtime_error("--min-free must be > 0"); }
        else if (a == "--block")            { o.blocks.clear(); for (auto & s : split(val(i), ',')) o.blocks.push_back(parse_size(s)); }
        else if (a == "--parallel")         {
            o.pars.clear();
            for (auto & s : split(val(i), ',')) {
                uint64_t n = parse_size(s);
                if (n < 1 || n > 4096) throw std::runtime_error("--parallel values must be in 1..4096");
                o.pars.push_back((int) n);
            }
        }
        else if (a == "--duration")         { char * e; std::string s = val(i); o.duration = strtod(s.c_str(), &e); if (*e || !(o.duration >= 1)) throw std::runtime_error("--duration must be a number >= 1"); }
        else if (a == "--seed")             o.seed = parse_size(val(i));
        else if (a == "--sequential")       o.sequential = true;
        else if (a == "--verify")           o.verify = parse_size(val(i));
        else if (a == "--bytes-per-token-gb") { char * e; std::string s = val(i); o.bytes_per_token_gb = strtod(s.c_str(), &e); if (*e || !(o.bytes_per_token_gb > 0)) throw std::runtime_error("--bytes-per-token-gb must be a number > 0"); }
        else if (a == "--out")              o.out = val(i);
        else if (a == "--label")            o.label = val(i);
        else if (a == "--selftest")         o.selftest = true;
        else throw std::runtime_error("unknown argument '" + a + "' (see --help)");
    }
    if (o.blocks.empty() || o.pars.empty()) throw std::runtime_error("--block and --parallel need at least one value");
    if (!o.selftest && !o.have_file) throw std::runtime_error("--file is required (see --help)");
    return o;
}

// ---------------------------------------------------------------------------------------------
// main flow
// ---------------------------------------------------------------------------------------------

std::vector<uint64_t> verify_plan(uint64_t n, uint64_t usable, uint64_t blk, uint64_t seed) {
    std::vector<uint64_t> offs;
    offset_gen og(mix64(seed ^ 0x5EEDFACEULL), usable, blk);
    for (uint64_t i = 0; i < n; i++) offs.push_back(i == 0 ? 0 : i == 1 ? usable - blk : og.next());   // always the header block and the last one
    return offs;
}

int run(const options & o) {
    scoped_remove created{ o.file, false };
    uint64_t file_size = 0;
    if (o.have_create) {
        file_size = create_file(o.file, o.create_size, o.seed, o.min_free);
        created.armed = !o.keep;
    } else {
        std::error_code ec;
        if (!fs::is_regular_file(o.file, ec)) throw std::runtime_error("test file not found (use --create SIZE to make one): " + path_str(o.file));
        file_size = fs::file_size(o.file);
    }
    const uint64_t usable = file_size / ALIGN * ALIGN;

    std::vector<std::string> warn;
    std::vector<uint64_t> blocks;
    for (uint64_t b : o.blocks) {
        uint64_t r = round_up(b, ALIGN);
        if (r != b) warn.push_back("block " + u64s(b) + " rounded up to " + u64s(r) + " (multiple of 4096)");
        if (r < ALIGN || r > MAX_BLOCK) throw std::runtime_error("block " + u64s(b) + " out of range (4096 .. 1 GiB)");
        blocks.push_back(r);
    }
    uint64_t maxb = *std::max_element(blocks.begin(), blocks.end());
    if (o.sequential) maxb = std::max(maxb, SEQ_BLOCK);
    if (usable < maxb) throw std::runtime_error("test file (" + u64s(file_size) + " bytes) is smaller than the largest block (" + u64s(maxb) + ")");

    host_info h = get_host_info();
    std::error_code ec;
    fs::space_info sp = fs::space(o.file.has_parent_path() ? o.file.parent_path() : fs::path("."), ec);
    std::string volume = volume_of(o.file);
    warn.push_back("direct I/O bypasses the OS cache, NOT the cache/SLC of the SSD itself; use a large test file (>= 8 GiB recommended)");
    if (file_size < 4 * GiB) warn.push_back("test file is smaller than 4 GiB: results may reflect the SSD cache");
    if (h.ram_total && file_size < 2 * h.ram_total) warn.push_back("test file is smaller than 2x the total RAM");
    if (h.ram_avail && h.ram_avail < 2 * GiB) warn.push_back("free RAM is below 2 GiB: the result may be affected by memory pressure");

    // verification, outside the timed region
    uint64_t file_seed = 0;
    bool ours = (o.have_create && file_size > 0) || recognize_file(o.file, file_size, file_seed);
    if (o.have_create) file_seed = o.seed;
    verify_result vr;
    std::string verify_note;
    if (o.verify == 0) verify_note = "disabled (--verify 0)";
    else if (!ours) verify_note = "skipped: not a file made by this tool";
    else {
        uint64_t vb = std::min(VERIFY_BLOCK, usable);
        vr = verify_offsets(o.file, file_seed, file_size, vb, verify_plan(o.verify, usable, vb, o.seed));
        verify_note = std::to_string(vr.blocks) + " blocks of " + u64s(vb) + " B, " + std::to_string(vr.mismatches) + " mismatches";
        if (vr.mismatches) throw std::runtime_error("verification FAILED: " + verify_note);
    }

    printf("moe-io-bench v%s%s%s\n", TOOL_VER, o.label.empty() ? "" : "  label: ", o.label.c_str());
    printf("  time (UTC)   : %s\n", iso_utc_now().c_str());
    printf("  os           : %s\n  cpu          : %s (%u logical threads)\n", h.os.c_str(), h.cpu.c_str(), h.threads);
    printf("  ram          : %.2f GiB total, %.2f GiB free\n", (double) h.ram_total / GiB, (double) h.ram_avail / GiB);
    printf("  file         : %s (%s, %.2f GiB)%s\n", path_str(o.file).c_str(), o.have_create ? "created by this run" : "existing, read-only", (double) file_size / GiB, o.have_create && o.keep ? ", kept" : "");
    printf("  volume       : %s, %.2f GiB free of %.2f GiB\n", volume.c_str(), (double) sp.available / GiB, (double) sp.capacity / GiB);
    printf("  %s\n", DIRECT_IO);
    printf("  duration/cell: %.1f s (+%.0f s warm-up), seed %llu, verify: %s\n", o.duration, WARMUP_S, (unsigned long long) o.seed, verify_note.c_str());
    for (auto & w : warn) printf("  WARNING: %s\n", w.c_str());

    std::vector<cell_result> res = run_matrix(o.file, usable, blocks, o.pars, o.duration, o.seed, o.sequential, o.bytes_per_token_gb);

    if (!o.out.empty()) {
        std::string j = "{\n";
        j += "  \"tool\": \"moe-io-bench\", \"version\": " + json_str(TOOL_VER) + ",\n";
        j += "  \"label\": " + json_str(o.label) + ",\n  \"timestamp_utc\": " + json_str(iso_utc_now()) + ",\n";
        j += "  \"direct_io\": " + json_str(DIRECT_IO) + ",\n";
        j += "  \"system\": {\"os\": " + json_str(h.os) + ", \"cpu\": " + json_str(h.cpu) + ", \"logical_threads\": " + std::to_string(h.threads) +
             ", \"ram_total_bytes\": " + u64s(h.ram_total) + ", \"ram_free_bytes\": " + u64s(h.ram_avail) + "},\n";
        j += "  \"file\": {\"path\": " + json_str(path_str(o.file)) + ", \"volume\": " + json_str(volume) + ", \"size_bytes\": " + u64s(file_size) +
             ", \"volume_free_bytes\": " + u64s(sp.available) + ", \"volume_capacity_bytes\": " + u64s(sp.capacity) +
             ", \"created_by_run\": " + (o.have_create ? "true" : "false") + ", \"kept\": " + (!o.have_create || o.keep ? "true" : "false") + "},\n";
        j += "  \"params\": {\"seed\": " + u64s(o.seed) + ", \"duration_s\": " + json_num(o.duration) + ", \"warmup_s\": " + json_num(WARMUP_S) +
             ", \"alignment\": " + u64s(ALIGN) + ", \"max_latency_samples_per_cell\": " + u64s(MAX_SAMPLES) +
             ", \"bytes_per_token_gb\": " + (o.bytes_per_token_gb > 0 ? json_num(o.bytes_per_token_gb) : "null") + "},\n";
        j += "  \"verify\": {\"note\": " + json_str(verify_note) + ", \"blocks\": " + u64s(vr.blocks) + ", \"mismatches\": " + u64s(vr.mismatches) + "},\n";
        j += "  \"warnings\": [";
        for (size_t i = 0; i < warn.size(); i++) j += (i ? ", " : "") + json_str(warn[i]);
        j += "],\n  \"results\": [\n";
        for (size_t i = 0; i < res.size(); i++) {
            const cell_result & r = res[i];
            j += std::string("    {\"mode\": ") + (r.sequential ? "\"sequential\"" : "\"random\"") + ", \"block_bytes\": " + u64s(r.block) + ", \"parallel\": " + std::to_string(r.parallel) +
                 ", \"seconds\": " + json_num(r.seconds) + ", \"gb_per_s\": " + json_num(r.gbps) + ", \"mib_per_s\": " + json_num(r.mibps) + ", \"iops\": " + json_num(r.iops) +
                 ", \"lat_p50_ms\": " + json_num(r.p50) + ", \"lat_p99_ms\": " + json_num(r.p99) + ", \"lat_max_ms\": " + json_num(r.max) +
                 ", \"reads\": " + u64s(r.reads) + ", \"bytes\": " + u64s(r.bytes) + ", \"latency_samples\": " + u64s(r.samples) +
                 ", \"s_per_token\": " + (o.bytes_per_token_gb > 0 ? json_num(o.bytes_per_token_gb / r.gbps) : "null") + "}" + (i + 1 < res.size() ? ",\n" : "\n");
        }
        j += "  ]\n}\n";
        std::ofstream f(o.out, std::ios::binary);
        f << j;
        f.close();
        if (!f) throw std::runtime_error("cannot write " + o.out);
        printf("\nresult written to %s\n", o.out.c_str());
    }
    if (created.armed) printf("removing %s (created by this run)\n", path_str(o.file).c_str());
    return 0;
}

// ---------------------------------------------------------------------------------------------
// --selftest
// ---------------------------------------------------------------------------------------------

int run_selftest(const options & o) {
    int fails = 0;
    auto check = [&](const std::string & name, bool ok, const std::string & detail = "") {
        printf("[%s] %s%s%s\n", ok ? "PASS" : "FAIL", name.c_str(), detail.empty() ? "" : " -- ", detail.c_str());
        if (!ok) fails++;
    };
    auto throws = [](auto fn) { try { fn(); } catch (const std::exception &) { return true; } return false; };

    const uint64_t seed = o.seed;
    fs::path path = o.have_file ? o.file : fs::temp_directory_path() / ("moe-io-bench-selftest-" + std::to_string((unsigned long long) std::chrono::system_clock::now().time_since_epoch().count()) + ".bin");
    fs::path side = path; side += ".corrupt";
    scoped_remove rm_main{ path, false }, rm_side{ side, false };
    printf("selftest: file %s\n", path_str(path).c_str());

    // (c) alignment and parsing; no disk involved
    check("round_up to 4096", round_up(1, ALIGN) == 4096 && round_up(4096, ALIGN) == 4096 && round_up(4097, ALIGN) == 8192 && round_up(MiB + 1, ALIGN) == MiB + 4096);
    check("parse_size", parse_size("3M") == 3 * MiB && parse_size("16m") == 16 * MiB && parse_size("8G") == 8 * GiB && parse_size("256K") == 256 * KiB &&
                        throws([] { parse_size("1x"); }) && throws([] { parse_size("99999999999999999999T"); }) && throws([] { parse_size(""); }));
    {
        offset_gen og(seed, 1 * GiB + 12345, 3 * MiB);
        bool ok = true;
        for (int i = 0; i < 200000 && ok; i++) { uint64_t off = og.next(); ok = off % ALIGN == 0 && off + 3 * MiB <= 1 * GiB + 12345; }
        check("random offsets aligned and inside the file", ok);
    }

    try {
        // refusal by free space: nothing may be created
        fs::path huge = path; huge += ".huge";
        check("create refuses a size that would leave the volume too full", throws([&] { create_file(huge, 1ULL << 60, seed); }) && !fs::exists(huge));

        // create, recognize
        uint64_t sz = create_file(path, 256 * MiB, seed, SELFTEST_FREE);
        rm_main.armed = true;                                // ours from here on
        uint64_t fseed = 0;
        check("create 256 MiB", sz == 256 * MiB && fs::file_size(path) == sz);
        check("file recognized by its header", recognize_file(path, sz, fseed) && fseed == seed);

        // (a) never overwrite
        check("create refuses to overwrite an existing file", throws([&] { create_file(path, 8 * MiB, seed + 1, SELFTEST_FREE); }) && fs::file_size(path) == sz);

        // direct-read alignment checks
        {
            dio_file f; f.open_read(path);
            aligned_buf b = alloc_aligned(2 * ALIGN);
            check("unaligned offset / size / buffer are rejected", throws([&] { f.read_at(b.get(), ALIGN, 1); }) && throws([&] { f.read_at(b.get(), 100, 0); }) &&
                                                                   throws([&] { f.read_at(b.get() + 1, ALIGN, 0); }));
            check("aligned read works", !throws([&] { f.read_at(b.get(), ALIGN, ALIGN); }));
        }

        // matrix: 2 blocks x 2 parallelisms x 1 s
        std::vector<cell_result> res = run_matrix(path, sz, { 1 * MiB, 4 * MiB }, { 1, 4 }, 1.0, seed, false, 0);
        bool ok = res.size() == 4;
        for (auto & r : res) ok = ok && r.reads > 0 && r.bytes == r.reads * r.block && r.gbps > 0 && r.p50 <= r.p99 && r.p99 <= r.max;
        check("matrix 1M,4M x 1,4 x 1 s: every cell has reads and sane latencies", ok);

        // verification of the real file
        verify_result vr = verify_offsets(path, seed, sz, VERIFY_BLOCK, verify_plan(64, sz, VERIFY_BLOCK, seed));
        check("verify 64 random blocks", vr.blocks == 64 && vr.mismatches == 0, std::to_string(vr.mismatches) + " mismatches");

        // (b) verification detects a corrupted byte
        uint64_t ssz = create_file(side, 8 * MiB, seed, SELFTEST_FREE);
        rm_side.armed = true;
        std::vector<uint64_t> all;
        for (uint64_t off = 0; off < ssz; off += VERIFY_BLOCK) all.push_back(off);
        verify_result clean = verify_offsets(side, seed, ssz, VERIFY_BLOCK, all);
        flip_byte(side, 5 * MiB + 123);
        verify_result bad = verify_offsets(side, seed, ssz, VERIFY_BLOCK, all);
        check("verify detects a single corrupted byte", clean.mismatches == 0 && bad.mismatches == 1 && bad.blocks == 8,
              "clean " + u64s(clean.mismatches) + " / corrupted " + u64s(bad.mismatches) + " mismatching blocks");
    } catch (const std::exception & e) {
        check("no unexpected exception", false, e.what());
    }

    // the destructors of rm_main / rm_side remove the files made by this run
    return fails == 0 ? (printf("selftest: PASS\n"), 0) : (printf("selftest: FAIL (%d check(s))\n", fails), 1);
}

} // namespace

int main(int argc, char ** argv) {
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") { usage(stdout); return 1; }
    }
    signal(SIGINT, on_sigint);
    try {
        options o = parse_args(argc, argv);
        return o.selftest ? run_selftest(o) : run(o);
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
