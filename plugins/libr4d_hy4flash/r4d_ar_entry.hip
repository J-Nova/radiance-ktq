/* All-reduce shims and IPC buffer init/fini for Hy4-flash iHC junctions
 * (ar_rmsnorm_ihc_junction at 2 and 4 ranks).
 *
 * Ranks are threads of one process sharing an address space. After
 * hipDeviceEnablePeerAccess, device pointers are valid across peer GPUs, so
 * ranks exchange scratch and flag pointers through a per-group rendezvous.
 */

#include "r4d_args.h"
#include "r4d.h"
#include "r4d_ar_arc2.h"
#include "r4d_ar_wide.h"
#include "r4d_ihc.h"

#include <hip/hip_runtime.h>

#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#define R4D_AR_MAX_BLOCKS 512
#define HIPOK(e) do { hipError_t _e = (e); if (_e != hipSuccess) \
    throw std::runtime_error(std::string("hip: ") + hipGetErrorString(_e)); } while (0)

static_assert(sizeof(hipIpcMemHandle_t) <= R4D_AR_HANDLE_BYTES,
              "ipc handle larger than the ABI buffer");

/* ------------------------------------------------------------------ host IPC helpers */

int r4d_ar_max_blocks(void) { return R4D_AR_MAX_BLOCKS; }

void r4d_ar_wide_dims(int* max_blocks, int* nb_design, int* max_peers) {
    if (max_blocks) *max_blocks = R4D_AR_WIDE_MAX_BLOCKS;
    if (nb_design)  *nb_design  = R4D_AR_NB_DESIGN;
    if (max_peers)  *max_peers  = R4D_AR_WIDE_MAX_PEERS;
}

int r4d_ar_coded2_ok(long n16, long slot_stride16, long stage) {
    return n16 > 0 && n16 % 32 == 0 && !stage &&
           r4d_arc2_bytes(n16) <= (size_t)slot_stride16 * 16;
}

long r4d_ar_coded2_bytes(long n16) {
    return (long)r4d_arc2_bytes((n16 + 31) / 32 * 32);
}

long r4d_ar_ipc_alloc(long size, int finegrained, char* out_handle, int* out_len) {
    void* p = nullptr;
    if (finegrained) HIPOK(hipExtMallocWithFlags(&p, size, hipDeviceMallocFinegrained));
    else HIPOK(hipMalloc(&p, size));
    HIPOK(hipMemset(p, 0, size));
    HIPOK(hipStreamSynchronize(nullptr));
    hipIpcMemHandle_t h;
    if (hipIpcGetMemHandle(&h, p) == hipSuccess) {
        std::memcpy(out_handle, &h, sizeof(h));
        *out_len = (int)sizeof(h);
    } else {
        (void)hipGetLastError();
        std::memset(out_handle, 0, R4D_AR_HANDLE_BYTES);
        *out_len = 0;
    }
    return (long)p;
}

void r4d_ar_ipc_free(long p) { if (p) (void)hipFree((void*)p); }

long r4d_ar_host_alloc(long size) {
    void* p = nullptr;
    HIPOK(hipHostMalloc(&p, size, hipHostMallocCoherent | hipHostMallocMapped |
                                  hipHostMallocPortable));
    std::memset(p, 0, (size_t)size);
    void* d = nullptr;
    const hipError_t e = hipHostGetDevicePointer(&d, p, 0);
    if (e != hipSuccess || d != p) {
        (void)hipHostFree(p);
        throw std::runtime_error(e != hipSuccess
            ? std::string("host mailbox: no card address: ") + hipGetErrorString(e)
            : std::string("host mailbox: the card address differs from the CPU address"));
    }
    return (long)p;
}

void r4d_ar_host_free(long p) { if (p) (void)hipHostFree((void*)p); }

void r4d_ar_ipc_enable_peer(long peer) {
    hipError_t e = hipDeviceEnablePeerAccess((int)peer, 0);
    if (e == hipErrorPeerAccessAlreadyEnabled) { (void)hipGetLastError(); return; }
    if (e != hipSuccess)
        throw std::runtime_error(std::string("enable_peer: ") + hipGetErrorString(e));
}

/* ------------------------------------------------------------------ throw conversion */

static int r4d_caught(const char* who, const char* what) {
    static bool said = false;
    if (!said) {
        said = true;
        std::fprintf(stderr, "[r4d] %s threw: %s\n", who, what ? what : "(null)");
    }
    return RAD_E_DEVICE;
}

#define R4D_TRY(who, ...)                                                       \
    do {                                                                        \
        try { __VA_ARGS__; }                                                    \
        catch (const std::exception& e_) { return r4d_caught(who, e_.what()); } \
        catch (...) { return r4d_caught(who, "unknown exception"); }            \
    } while (0)

/* ------------------------------------------------------------------ rendezvous & cache */

namespace {

struct Rendezvous {
    std::mutex              m;
    std::condition_variable cv;
    int  arrived = 0;
    int  epoch   = 0;
    long scratch[R4D_MAX_RANKS] = { 0 };
    long flags  [R4D_MAX_RANKS] = { 0 };
    long seq    [R4D_MAX_RANKS] = { 0 };
    int  dev    [R4D_MAX_RANKS] = { 0 };
};

std::mutex                                       g_rv_mu;
std::map<long long, std::unique_ptr<Rendezvous>> g_rvs;

Rendezvous& rv_for(long long group) {
    std::lock_guard<std::mutex> lk(g_rv_mu);
    std::unique_ptr<Rendezvous>& r = g_rvs[group];
    if (!r) r.reset(new Rendezvous());
    return *r;
}

int rv_barrier(Rendezvous& rv, int world) {
    std::unique_lock<std::mutex> lk(rv.m);
    const int e = rv.epoch;
    if (++rv.arrived == world) {
        rv.arrived = 0;
        rv.epoch++;
        rv.cv.notify_all();
        return RAD_OK;
    }
    const bool ok = rv.cv.wait_for(lk, std::chrono::seconds(60),
                                   [&] { return rv.epoch != e; });
    if (!ok) --rv.arrived;
    return ok ? RAD_OK : RAD_E_STATE;
}

struct ArInst {
    int  rank = 0, world = 0;
    long long group = 0;
    long my_scratch = 0, my_flags = 0, my_seq = 0;
    long my_stage = 0;
    long peer_scratch[R4D_MAX_PEERS] = { 0 };
    long peer_flags  [R4D_MAX_PEERS] = { 0 };
    long slot_bytes = 0;
    long slot16     = 0;
    long max_numel  = 0;
    int  esize      = 2;
    int  dtype      = 0;
    int  max_blocks = 0;
    int  nb_cap     = 0;
    int  host       = 0;
    long jparts     = 0;
};

long long pgeti_hi(const RadParam* p, int n_p, const char* k, long long dflt) {
    if (!p || !k) return dflt;
    for (int i = 0; i < n_p; ++i) {
        if (std::strcmp(p[i].key, k) != 0) continue;
        if (p[i].kind == RAD_P_INT)   return p[i].ival;
        if (p[i].kind == RAD_P_RANGE) return p[i].ihi;
    }
    return dflt;
}

long align16(long v) { return (v + 15) & ~15L; }
long kSeqWords(long nbw) { return 2L * nbw + 32; }
constexpr long kWakeBytes = 64;

void free_inst(ArInst* in) {
    if (!in) return;
    if (in->host) {
        r4d_ar_host_free(in->my_scratch);
        r4d_ar_host_free(in->my_flags);
    } else {
        r4d_ar_ipc_free(in->my_scratch);
        r4d_ar_ipc_free(in->my_flags);
    }
    r4d_ar_ipc_free(in->my_seq);
    r4d_ar_ipc_free(in->my_stage);
    r4d_ar_ipc_free(in->jparts);
    in->my_scratch = in->my_flags = in->my_seq = in->my_stage = in->jparts = 0;
}

int build(ArInst* in, long long group, int rank, int world, long long max_numel, int dtype_code,
          int host) {
    if (world != 2 && world != 4) return RAD_E_SHAPE;
    if (rank < 0 || rank >= world) return RAD_E_INVAL;
    if (max_numel <= 0) return RAD_E_INVAL;

    in->group = group;
    in->rank = rank;
    in->world = world;
    in->host = host;
    in->dtype = dtype_code;
    in->esize = r4d_ar_esize(dtype_code);
    in->max_numel = (long)max_numel;
    in->slot_bytes = align16((long)max_numel * in->esize);
    if (world == 2 && dtype_code == 0 && !host) {
        const long coded = align16(r4d_ar_coded2_bytes(in->slot_bytes / 16));
        if (coded > in->slot_bytes) in->slot_bytes = coded;
    }
    in->slot16 = in->slot_bytes / 16;

    int maxb = 0, nb_design = 0, max_peers = 0;
    if (world == 2) {
        maxb = r4d_ar_max_blocks();
    } else {
        r4d_ar_wide_dims(&maxb, &nb_design, &max_peers);
        if (world - 1 > max_peers) return RAD_E_SHAPE;
    }
    if (maxb <= 0) return RAD_E_DEVICE;
    in->max_blocks = maxb;
    if (const char* e = std::getenv("R4D_AR_MAX_BLOCKS")) {
        const int cap = std::atoi(e);
        if (cap > 0 && cap < in->max_blocks) in->max_blocks = cap;
    }
    in->nb_cap = (world == 2) ? 24 : (nb_design > 0 ? nb_design : maxb);
    if (in->nb_cap > in->max_blocks) in->nb_cap = in->max_blocks;

    const int  nslots     = (world == 2) ? 2 : 2 * world;
    const long flag_words = (long)maxb * ((world == 2) ? 1 : world);

    char handle[R4D_AR_HANDLE_BYTES];
    int  hlen = 0;
    int  dev = 0;

    R4D_TRY("ar_ipc_alloc",
        if (hipGetDevice(&dev) != hipSuccess) return RAD_E_DEVICE;
        if (host) {
            in->my_scratch = r4d_ar_host_alloc((long)nslots * in->slot_bytes);
            in->my_flags   = r4d_ar_host_alloc((flag_words + 2L * maxb) * 4 + kWakeBytes);
        } else {
            in->my_scratch = r4d_ar_ipc_alloc((long)nslots * in->slot_bytes, 1, handle, &hlen);
            in->my_flags   = r4d_ar_ipc_alloc((flag_words + 2L * maxb) * 4 + kWakeBytes, 1, handle, &hlen);
        }
        in->my_seq = r4d_ar_ipc_alloc(kSeqWords(maxb) * 4, 0, handle, &hlen));

    if (host && world == 2) {
        R4D_TRY("ar_ipc_alloc(stage)",
            in->my_stage = r4d_ar_ipc_alloc((long)nslots * in->slot_bytes, 0, handle, &hlen));
    }
    if (world == 2) {
        R4D_TRY("ar_ipc_alloc(jparts)",
            in->jparts = r4d_ar_ipc_alloc((long)sizeof(r4d_ihc::JuncSplit), 0, handle, &hlen));
    }

    Rendezvous& rv = rv_for(group);
    {
        std::lock_guard<std::mutex> lk(rv.m);
        rv.scratch[rank] = in->my_scratch;
        rv.flags[rank]   = in->my_flags;
        rv.seq[rank]     = in->my_seq;
        rv.dev[rank]     = dev;
    }
    auto clear_rv = [&]() {
        std::lock_guard<std::mutex> lk(rv.m);
        if (rv.scratch[rank] == in->my_scratch) rv.scratch[rank] = 0;
        if (rv.flags[rank] == in->my_flags)     rv.flags[rank] = 0;
        if (rv.seq[rank] == in->my_seq)         rv.seq[rank] = 0;
    };
    int rc = rv_barrier(rv, world);
    if (rc != RAD_OK) { clear_rv(); return rc; }

    int j = 0;
    for (int r = 0; r < world; ++r) {
        if (r == rank) continue;
        if (!rv.scratch[r] || !rv.flags[r]) { clear_rv(); return RAD_E_STATE; }
        in->peer_scratch[j] = rv.scratch[r];
        in->peer_flags[j]   = rv.flags[r];
        ++j;
        if (!host && rv.dev[r] != dev)
            R4D_TRY("ar_ipc_enable_peer", r4d_ar_ipc_enable_peer((long)rv.dev[r]));
    }
    rc = rv_barrier(rv, world);
    if (rc != RAD_OK) clear_rv();
    return rc;
}

struct CacheKey {
    long long group;
    int       rank, world, dtype;
    long long numel;
    int       host;
    bool operator==(const CacheKey& o) const {
        return group == o.group && rank == o.rank && world == o.world && dtype == o.dtype &&
               numel == o.numel && host == o.host;
    }
};

struct CacheSlot {
    CacheKey key;
    ArInst*  in   = nullptr;
    int      refs = 0;
};

std::mutex             g_cache_mu;
std::vector<CacheSlot> g_cache;

int acquire(const CacheKey& k, ArInst** out) {
    {
        std::lock_guard<std::mutex> lk(g_cache_mu);
        for (CacheSlot& s : g_cache)
            if (s.key == k && s.in) { ++s.refs; *out = s.in; return RAD_OK; }
    }
    ArInst* in = new (std::nothrow) ArInst();
    if (!in) return RAD_E_NOMEM;
    int rc = build(in, k.group, k.rank, k.world, k.numel, k.dtype, k.host);
    if (rc != RAD_OK) { free_inst(in); delete in; return rc; }
    {
        std::lock_guard<std::mutex> lk(g_cache_mu);
        g_cache.push_back(CacheSlot{ k, in, 1 });
    }
    *out = in;
    return RAD_OK;
}

void release(ArInst* in) {
    if (!in) return;
    {
        std::lock_guard<std::mutex> lk(g_cache_mu);
        for (size_t i = 0; i < g_cache.size(); ++i) {
            if (g_cache[i].in != in) continue;
            if (--g_cache[i].refs > 0) return;
            g_cache.erase(g_cache.begin() + (long)i);
            break;
        }
    }
    free_inst(in);
    delete in;
}

}  /* namespace */

/* ------------------------------------------------------------------ init / fini */

static int ar_mn_acquire(const RadParam* p, int n_p, int rank, int world, int host,
                         void** out) {
    const long long M = pgeti_hi(p, n_p, "M", 0);
    const long long K = pgeti_hi(p, n_p, "n", 0);
    if (M <= 0 || K <= 0) return RAD_E_INVAL;

    ArInst* in = nullptr;
    const long long group = pgeti_hi(p, n_p, "tp_group", 0);
    int rc = acquire(CacheKey{ group, rank, world, 0 /* bf16 */, M * K, host }, &in);
    if (rc != RAD_OK) return rc;
    *out = in;
    return RAD_OK;
}

static int ar_ln_init(const RadParam* p, int n_p, int rank, int world, int host, void** out) {
    if (!out) return RAD_E_INVAL;
    *out = nullptr;
    const long long ws_param = pgeti_hi(p, n_p, "world_size", world);
    if (ws_param != world) return RAD_E_SHAPE;
    if (world != 2) return RAD_E_SHAPE;
    return ar_mn_acquire(p, n_p, rank, world, host, out);
}

extern "C" int r4d_rad_ar_ln_init(const RadParam* p, int n_p, int rank, int world, void** out) {
    return ar_ln_init(p, n_p, rank, world, 0, out);
}
extern "C" int r4d_rad_ar_ln_host_init(const RadParam* p, int n_p, int rank, int world,
                                       void** out) {
    return ar_ln_init(p, n_p, rank, world, 1, out);
}

static int ar_hc_wide_init(const RadParam* p, int n_p, int rank, int world, int host,
                           void** out) {
    if (!out) return RAD_E_INVAL;
    *out = nullptr;
    const long long ws_param = pgeti_hi(p, n_p, "world_size", world);
    if (ws_param != world) return RAD_E_SHAPE;
    if (world != 4) return RAD_E_SHAPE;
    if (pgeti_hi(p, n_p, "wire", 0) != 0) return RAD_E_UNSUPPORTED;
    return ar_mn_acquire(p, n_p, rank, world, host, out);
}

extern "C" int r4d_rad_ar_hc_wide_init(const RadParam* p, int n_p, int rank, int world,
                                       void** out) {
    return ar_hc_wide_init(p, n_p, rank, world, 0, out);
}
extern "C" int r4d_rad_ar_hc_wide_host_init(const RadParam* p, int n_p, int rank, int world,
                                            void** out) {
    return ar_hc_wide_init(p, n_p, rank, world, 1, out);
}

extern "C" void r4d_rad_ar_fini(void* instance) {
    release((ArInst*)instance);
}

/* ------------------------------------------------------------------ ar_rmsnorm_ihc_junction */

enum { R4D_AR_CODED_MIN_BYTES = 512 * 1024 };

static long ar_coded(const RadArgs* a, const ArInst* in, long words16) {
    if (in->host || !r4d_ar_coded2_ok(words16, in->slot16, in->my_stage)) return 0;
    const long long pin = r4d_geti_or(a, "coded", -1);
    if (pin >= 0) return pin != 0;
    return (long long)words16 * 16 >= (long long)R4D_AR_CODED_MIN_BYTES;
}

static int ar_ihc_junction_common(const RadArgs* a, const ArInst* in, r4d_ihc::R4dIhcJunction* j,
                                  R4dArCfg* cfgv, int* nblocks) {
    if (in->dtype != 0) return RAD_E_DTYPE;
    const int rc = r4d_ihc_junction_args(a, j);
    if (rc != RAD_OK) return rc;
    if (j->hc != 2 && j->hc != 4 && j->hc != 8) return RAD_E_UNSUPPORTED;
    if (j->ap != (long long)j->r.n) return RAD_E_STRIDE;
    if (j->M * (long long)j->r.n > in->max_numel) return RAD_E_SHAPE;
    r4d_cfg_ar(a, cfgv);
    int nb = cfgv->nblocks > 0 ? cfgv->nblocks : (int)j->M;
    if (nb > (int)j->M) nb = (int)j->M;
    if (nb > 256) nb = 256;
    if (nb > in->max_blocks) nb = in->max_blocks;
    *nblocks = nb < 1 ? 1 : nb;
    return RAD_OK;
}

extern "C" int r4d_rad_ar_rmsnorm_ihc_junction(const RadArgs* a, RadStream s) {
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (in->world != 2) return RAD_E_SHAPE;
    r4d_ihc::R4dIhcJunction j;
    R4dArCfg cfgv;
    int nblocks = 1;
    const int rc = ar_ihc_junction_common(a, in, &j, &cfgv, &nblocks);
    if (rc != RAD_OK) return rc;
    const long words16 = (long)(j.M * (long long)j.r.n / 8);
    const long coded = j.r.n % 256 == 0 ? ar_coded(a, in, words16) : 0;
    const int chain = r4d_geti_or(a, "chain", 0) != 0 && j.M <= 64 ? 1 : 0;
    int parts = 0;
    if (cfgv.nblocks <= 0 && in->jparts && j.M >= 1 && j.M <= (long long)r4d_ihc::kSplitRows) {
        const int cap = in->nb_cap < in->max_blocks ? in->nb_cap : in->max_blocks;
        for (int b = (int)r4d_ihc::kSplitParts; b > 1; b >>= 1)
            if (j.M * b <= (long long)cap) { parts = b; break; }
        if (parts > 1) nblocks = (int)(j.M * (long long)parts);
    }
    const int e = r4d_ar_ihc_junction_2rank(in->peer_scratch[0], in->my_scratch, in->peer_flags[0],
                                            in->my_flags, in->my_seq, in->slot16, in->jparts, &j,
                                            (long)(uintptr_t)s, nblocks, cfgv.drain, cfgv.acq,
                                            in->my_stage, chain, coded ? 1 : 0);
    return e == 0 ? RAD_OK : RAD_E_SHAPE;
}

extern "C" int r4d_rad_ar_rmsnorm_ihc_junction_4rank(const RadArgs* a, RadStream s) {
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (in->world != 4) return RAD_E_SHAPE;
    r4d_ihc::R4dIhcJunction j;
    R4dArCfg cfgv;
    int nblocks = 1;
    const int rc = ar_ihc_junction_common(a, in, &j, &cfgv, &nblocks);
    if (rc != RAD_OK) return rc;
    const int chain = r4d_geti_or(a, "chain", 0) != 0 && j.M <= 64 ? 1 : 0;
    const int e = r4d_ar_ihc_junction_4rank(
        in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2], in->peer_flags[0],
        in->peer_flags[1], in->peer_flags[2], in->my_scratch, in->my_flags, in->my_seq,
        in->slot16, &j, (int)in->rank, (long)(uintptr_t)s, nblocks, cfgv.drain, cfgv.acq,
        cfgv.pub, chain);
    return e == 0 ? RAD_OK : RAD_E_SHAPE;
}
