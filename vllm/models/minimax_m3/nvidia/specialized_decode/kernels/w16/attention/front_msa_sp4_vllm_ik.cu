typedef signed char        int8_t;
typedef unsigned char      uint8_t;
typedef unsigned short     uint16_t;
typedef unsigned int       uint32_t;
#if defined(__CUDACC_RTC__)
typedef unsigned long long uint64_t;
#else
typedef unsigned long      uint64_t;
#endif
static_assert(sizeof(uint64_t) == 8, "Cake requires an LP64 CUDA host ABI");
typedef signed int         int32_t;
typedef short int          int16_t;
struct __align__(128) LoomTensorMap { uint64_t opaque[16]; };
struct __align__(64) LoomTensorMap64 { uint64_t opaque[16]; };
static_assert(sizeof(LoomTensorMap64) == 128, "64-aligned tensor-map ABI size");
static_assert(alignof(LoomTensorMap64) == 64, "64-aligned tensor-map ABI alignment");

#if defined(__CUDACC_RTC__)
typedef struct __align__(128) { uint64_t opaque[16]; } CUtensorMap;
#else
#include <cuda.h>
#endif

static_assert(sizeof(CUtensorMap) == 128, "CUtensorMap CUDA ABI must be 128 bytes");
static_assert(alignof(LoomTensorMap) >= alignof(CUtensorMap), "LoomTensorMap alignment must cover the CUtensorMap CUDA ABI");
#include <cuda_bf16.h>
#include <cuda_fp8.h>

template <typename T, int N>
struct LoomParamArray {
    T v[N];
    __device__ __forceinline__ const T& operator[](int i) const { return v[i]; }
};

#define LOOM_INF CUDART_INF_F
#define TMEM_NCOLS 64
#define TMEM_ACC_OFFSET 0
#define NUM_MAIN_STAGES 1
#define SMEM_WK_OFF 150528
#define SMEM_WK_STAGE_BYTES 5504
#define SMEM_WK_STRIDE 5504
#define SMEM_MISC_OFF 231104
#define SMEM_MISC_STAGE_BYTES 64
#define SMEM_MISC_STRIDE 64
#define SMEM_W_UNITS_OFF 156672
#define SMEM_W_UNITS_STAGE_BYTES 49152
#define SMEM_W_UNITS_STRIDE 49152
#define SMEM_S_UNITS_OFF 205824
#define SMEM_S_UNITS_STAGE_BYTES 1536
#define SMEM_S_UNITS_STRIDE 1536
#define SMEM_W_SCALES_OFF 205824
#define SMEM_W_SCALES_STAGE_BYTES 1536
#define SMEM_W_SCALES_STRIDE 1536
#define SMEM_CODES32_OFF 207360
#define SMEM_CODES32_STAGE_BYTES 12480
#define SMEM_CODES32_STRIDE 12480
#define SMEM_X_SCALES_OFF 219840
#define SMEM_X_SCALES_STAGE_BYTES 1536
#define SMEM_X_SCALES_STRIDE 1536
#define SMEM_PARTIAL_OFF 221376
#define SMEM_PARTIAL_STAGE_BYTES 6144
#define SMEM_PARTIAL_STRIDE 6144
#define SMEM_SLOTS_OFF 227520
#define SMEM_SLOTS_STAGE_BYTES 768
#define SMEM_SLOTS_STRIDE 768
#define SMEM_SLOTS2_OFF 230336
#define SMEM_SLOTS2_STAGE_BYTES 768
#define SMEM_SLOTS2_STRIDE 768
#define SMEM_GATHER_OFF 228288
#define SMEM_GATHER_STAGE_BYTES 1024
#define SMEM_GATHER_STRIDE 1024
#define SMEM_GATHER2_OFF 229312
#define SMEM_GATHER2_STAGE_BYTES 1024
#define SMEM_GATHER2_STRIDE 1024
#define SMEM_W_UNITS2_OFF 1024
#define SMEM_W_UNITS2_STAGE_BYTES 49152
#define SMEM_W_UNITS2_STRIDE 49152
#define SMEM_S_UNITS2_OFF 50176
#define SMEM_S_UNITS2_STAGE_BYTES 1536
#define SMEM_S_UNITS2_STRIDE 1536
#define SMEM_W_SCALES2_OFF 50176
#define SMEM_W_SCALES2_STAGE_BYTES 1536
#define SMEM_W_SCALES2_STRIDE 1536
#define SMEM_SMEM_K_OFF 1024
#define SMEM_SMEM_K_STAGE_BYTES 16384
#define SMEM_SMEM_K_STRIDE 16384
#define SMEM_TILE32_OFF 1024
#define SMEM_TILE32_STAGE_BYTES 65536
#define SMEM_TILE32_STRIDE 65536
#define SMEM_STAGE8_OFF 66560
#define SMEM_STAGE8_STAGE_BYTES 73728
#define SMEM_STAGE8_STRIDE 73728
#define SMEM_STAGE32_OFF 66560
#define SMEM_STAGE32_STAGE_BYTES 73728
#define SMEM_STAGE32_STRIDE 73728
#define SMEM_SMEM_Q_OFF 148480
#define SMEM_SMEM_Q_STAGE_BYTES 2048
#define SMEM_SMEM_Q_STRIDE 2048
#define SMEM_Q_WORDS_OFF 148480
#define SMEM_Q_WORDS_STAGE_BYTES 2048
#define SMEM_Q_WORDS_STRIDE 2048
#define SMEM_HEAD_WORDS_OFF 220608
#define SMEM_HEAD_WORDS_STAGE_BYTES 1024
#define SMEM_HEAD_WORDS_STRIDE 1024
#define SMEM_TOTAL 231168
#define THREADS 512

#include <math_constants.h>

__device__ __forceinline__ uint32_t elect_sync() {
    uint32_t pred = 0;
    asm volatile(
        "{\n\t"
        ".reg .pred %%px;\n\t"
        "elect.sync _|%%px, %1;\n\t"
        "@%%px mov.s32 %0, 1;\n\t"
        "}\n"
        : "+r"(pred)
        : "r"(0xFFFFFFFF));
    return pred;
}


__device__ __forceinline__ void mbarrier_init(int mbar_addr, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
        :: "r"(mbar_addr), "r"(count) : "memory");
}

__device__ __forceinline__ void mbarrier_init_generic(void* mbar_addr, int count) {
    asm volatile("mbarrier.init.b64 [%0], %1;"
        :: "l"(mbar_addr), "r"(count) : "memory");
}


__device__ __forceinline__ uint32_t mbarrier_try_wait_plain(int mbar_addr, int phase) {
    uint32_t token;
    asm volatile(
        "{\n\t"
        ".reg .pred P1;\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%1], %2;\n\t"
        "selp.u32 %0, 1, 0, P1;\n\t"
        "}\n"
        : "=r"(token)
        : "r"(mbar_addr), "r"(phase) : "memory");
    return token;
}

__device__ __forceinline__ uint32_t mbarrier_try_wait(int mbar_addr, int phase) {
    uint32_t token;
    asm volatile(
        "{\n\t"
        ".reg .pred P1;\n\t"
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64"
        " P1, [%1], %2;\n\t"
        "selp.u32 %0, 1, 0, P1;\n\t"
        "}\n"
        : "=r"(token)
        : "r"(mbar_addr), "r"(phase) : "memory");
    return token;
}

__device__ __forceinline__ uint32_t mbarrier_try_wait_cluster(int mbar_addr, int phase) {
    uint32_t token;
    asm volatile(
        "{\n\t"
        ".reg .pred P1;\n\t"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64"
        " P1, [%1], %2;\n\t"
        "selp.u32 %0, 1, 0, P1;\n\t"
        "}\n"
        : "=r"(token)
        : "r"(mbar_addr), "r"(phase) : "memory");
    return token;
}


// CTA-local pipelines have short, resident producer/consumer edges.  Omitting
// suspendTimeHint keeps a miss on the lightweight TRYWAIT retry path; the
// explicit loop still makes this helper blocking until acquire succeeds.
__device__ __forceinline__ void mbarrier_wait(int mbar_addr, int phase) {
    asm volatile(
        "{\n\t"
        ".reg .pred P1;\n\t"
        "LAB_WAIT:\n\t"
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64"
        " P1, [%0], %1;\n\t"
        "@P1 bra.uni DONE;\n\t"
        "bra.uni LAB_WAIT;\n\t"
        "DONE:\n\t"
        "}\n"
        :: "r"(mbar_addr), "r"(phase) : "memory");
}

// Source-faithful relaxed CTA wait used only by a typed protocol that does
// not attach the PTX acquire qualifier, such as FA4's interior P-ready edge.
__device__ __forceinline__ void mbarrier_wait_relaxed(int mbar_addr, int phase) {
    asm volatile(
        "{\n\t"
        ".reg .pred P1;\n\t"
        "LAB_WAIT_RELAXED:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64"
        " P1, [%0], %1, 10000000;\n\t"
        "@P1 bra.uni DONE_RELAXED;\n\t"
        "bra.uni LAB_WAIT_RELAXED;\n\t"
        "DONE_RELAXED:\n\t"
        "}\n"
        :: "r"(mbar_addr), "r"(phase) : "memory");
}

// Exact source ports may request the PTX suspendTimeHint operand explicitly.
// The hint is expressed in nanoseconds and is kept separate from the canonical
// no-hint CTA helper so unrelated schedules retain their existing retry path.
__device__ __forceinline__ void mbarrier_wait_suspend(
        int mbar_addr, int phase, uint32_t suspend_time_hint) {
    asm volatile(
        "{\n\t"
        ".reg .pred P1;\n\t"
        "LAB_WAIT_SUSPEND:\n\t"
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64"
        " P1, [%0], %1, %2;\n\t"
        "@P1 bra.uni DONE_SUSPEND;\n\t"
        "bra.uni LAB_WAIT_SUSPEND;\n\t"
        "DONE_SUSPEND:\n\t"
        "}\n"
        :: "r"(mbar_addr), "r"(phase), "r"(suspend_time_hint) : "memory");
}

__device__ __forceinline__ void mbarrier_wait_cluster(int mbar_addr, int phase) {
    asm volatile(
        "{\n\t"
        ".reg .pred P1;\n\t"
        "LAB_WAIT_CLUSTER:\n\t"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64"
        " P1, [%0], %1;\n\t"
        "@P1 bra.uni DONE_CLUSTER;\n\t"
        "bra.uni LAB_WAIT_CLUSTER;\n\t"
        "DONE_CLUSTER:\n\t"
        "}\n"
        :: "r"(mbar_addr), "r"(phase) : "memory");
}

__device__ __forceinline__ void mbarrier_wait_hint(
        int mbar_addr, int phase, uint32_t suspend_time_hint) {
    asm volatile(
        "{\n\t"
        ".reg .pred P1;\n\t"
        ".reg .u32 WAIT_ADDR;\n\t"
        "mov.u32 WAIT_ADDR, %0;\n\t"
        "LAB_WAIT_HINT:\n\t"
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64"
        " P1, [WAIT_ADDR], %1, %2;\n\t"
        "@P1 bra.uni DONE_HINT;\n\t"
        "bra.uni LAB_WAIT_HINT;\n\t"
        "DONE_HINT:\n\t"
        "}\n"
        :: "r"(mbar_addr), "r"(phase), "r"(suspend_time_hint) : "memory");
}

// Exact unqualified CTA wait used by source schedules whose PTX intentionally
// omits the acquire qualifier while retaining a typed suspendTimeHint operand.
__device__ __forceinline__ void mbarrier_wait_relaxed_hint(
        int mbar_addr, int phase, uint32_t suspend_time_hint) {
    asm volatile(
        "{\n\t"
        ".reg .pred P1;\n\t"
        "LAB_WAIT_RELAXED_HINT:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64"
        " P1, [%0], %1, %2;\n\t"
        "@P1 bra DONE_RELAXED_HINT;\n\t"
        "bra LAB_WAIT_RELAXED_HINT;\n\t"
        "DONE_RELAXED_HINT:\n\t"
        "}\n"
        :: "r"(mbar_addr), "r"(phase), "r"(suspend_time_hint));
}

__device__ __forceinline__ void mbarrier_wait_cluster_hint(
        int mbar_addr, int phase, uint32_t suspend_time_hint) {
    asm volatile(
        "{\n\t"
        ".reg .pred P1;\n\t"
        "LAB_WAIT_CLUSTER_HINT:\n\t"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64"
        " P1, [%0], %1, %2;\n\t"
        "@P1 bra.uni DONE_CLUSTER_HINT;\n\t"
        "bra.uni LAB_WAIT_CLUSTER_HINT;\n\t"
        "DONE_CLUSTER_HINT:\n\t"
        "}\n"
        :: "r"(mbar_addr), "r"(phase), "r"(suspend_time_hint) : "memory");
}

__device__ __forceinline__ void mbarrier_wait_token(int mbar_addr, int phase, uint32_t token) {
    if (token == 0) {
        mbarrier_wait(mbar_addr, phase);
    }
}

__device__ __forceinline__ void mbarrier_wait_token_suspend(
        int mbar_addr, int phase, uint32_t token, uint32_t suspend_time_hint) {
    if (token == 0) {
        mbarrier_wait_suspend(mbar_addr, phase, suspend_time_hint);
    }
}

__device__ __forceinline__ void mbarrier_wait_token_cluster(int mbar_addr, int phase, uint32_t token) {
    if (token == 0) {
        mbarrier_wait_cluster(mbar_addr, phase);
    }
}

__device__ __forceinline__ void mbarrier_wait_token_hint(
        int mbar_addr, int phase, uint32_t token, uint32_t suspend_time_hint) {
    if (token == 0) {
        mbarrier_wait_hint(mbar_addr, phase, suspend_time_hint);
    }
}

__device__ __forceinline__ void mbarrier_wait_token_cluster_hint(
        int mbar_addr, int phase, uint32_t token, uint32_t suspend_time_hint) {
    if (token == 0) {
        mbarrier_wait_cluster_hint(mbar_addr, phase, suspend_time_hint);
    }
}


__device__ __forceinline__ void tcgen05_mma_f8f6f4(
    int taddr, uint64_t a_desc, uint64_t b_desc,
    uint32_t i_desc, int enable_input_d) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %4, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, p;\n\t"
        "}\n"
        :: "r"(taddr), "l"(a_desc), "l"(b_desc),
           "r"(i_desc), "r"(enable_input_d)
         : "memory");
}


__device__ __forceinline__ uint64_t desc_encode(uint64_t x) {
    return (x & 0x3FFFFULL) >> 4ULL;
}


union MmaSmemDesc {
    uint64_t u64;
    uint32_t u32[2];
};

__device__ __forceinline__ void incr_smem_desc_lo(uint64_t& smem_desc, uint32_t offset) {
    MmaSmemDesc tmp;
    tmp.u64 = smem_desc;
    tmp.u32[0] += offset;
    smem_desc = tmp.u64;
}


__device__ __forceinline__ void elect_commit(int mbar_addr) {
    asm volatile(
        "{\n\t"
        ".reg .pred leader;\n\t"
        "elect.sync _|leader, 0xFFFFFFFF;\n\t"
        "@leader tcgen05.commit.cta_group::1.mbarrier::arrive::one"
        ".shared::cluster.b64 [%0];\n\t"
        "}\n"
        :: "r"(mbar_addr));
}


__device__ __forceinline__ void mbarrier_arrive(int mbar_addr) {
    asm volatile(
        "mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];"
        :: "r"(mbar_addr) : "memory");
}


__device__ __forceinline__ void mbarrier_arrive_expect_tx(int mbar_addr, uint32_t bytes) {
    asm volatile(
        "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;"
        :: "r"(mbar_addr), "r"(bytes) : "memory");
}


__device__ __forceinline__ uint32_t smem_addr(const void* ptr) {
    uint32_t addr;
    asm("{\n\t"
        ".reg .u64 u64addr;\n\t"
        "cvta.to.shared.u64 u64addr, %1;\n\t"
        "cvt.u32.u64 %0, u64addr;\n\t"
        "}\n" : "=r"(addr) : "l"(ptr));
    return addr;
}


__device__ __forceinline__ uint32_t mapa_to_rank(uint32_t local_addr, uint32_t rank) {
    uint32_t remote;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
        : "=r"(remote) : "r"(local_addr), "r"(rank));
    return remote;
}


__device__ __forceinline__ float max_noftz(float a, float b) {
    float c;
    asm("max.f32 %0, %1, %2;" : "=f"(c) : "f"(a), "f"(b));
    return c;
}


__device__ __forceinline__ void fence_async_shared() {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}


__device__ __forceinline__ uint64_t make_smem_desc(int addr) {
    const int SBO = 1024;
    return desc_encode(addr)
         | (desc_encode(SBO) << 32ULL)
         | (1ULL << 46ULL)
         | (2ULL << 61ULL);
}


__device__ __forceinline__ void tma_3d_gmem2smem(
    int dst, const void *tmap_ptr, int x, int y, int z, int mbar_addr) {
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cta.global"
        ".mbarrier::complete_tx::bytes"
        " [%0], [%1, {%2, %3, %4}], [%5];"
        :: "r"(dst), "l"(tmap_ptr), "r"(x), "r"(y), "r"(z),
           "r"(mbar_addr) : "memory");
}


__device__ __forceinline__ void tma_2d_gmem2smem(
    int dst, const void *tmap_ptr, int x, int y, int mbar_addr) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global"
        ".mbarrier::complete_tx::bytes"
        " [%0], [%1, {%2, %3}], [%4];"
        :: "r"(dst), "l"(tmap_ptr), "r"(x), "r"(y),
           "r"(mbar_addr) : "memory");
}


__device__ __forceinline__ void cp_async_bulk_gmem2smem(
    unsigned smem_addr, const void* gmem_ptr, unsigned bytes, int mbar_addr) {
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"
        " [%0], [%1], %2, [%3];"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(bytes), "r"(mbar_addr)
        : "memory");
}


__device__ __forceinline__ void tcgen05_commit(int mbar_addr) {
    asm volatile(
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one"
        ".shared::cluster.b64 [%0];"
        :: "r"(mbar_addr) : "memory");
}


__device__ __forceinline__ void tmem_ld_x4(float* dst, int tmem_addr) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x4.b32"
        " {%0, %1, %2, %3}, [%4];"
        : "=f"(dst[0]), "=f"(dst[1]), "=f"(dst[2]), "=f"(dst[3])
        : "r"(tmem_addr));
}


__device__ __forceinline__ void tmem_ld_x4_wait(float* dst, int addr) {
    tmem_ld_x4(dst, addr);
    asm volatile("tcgen05.wait::ld.sync.aligned;");
}


__device__ __forceinline__ uint32_t make_warp_uniform(uint32_t val) {
    uint32_t result;
    asm volatile("shfl.sync.idx.b32 %0, %1, 0, 0x1f, 0xffffffff;"
        : "=r"(result) : "r"(val));
    return result;
}


__device__ __forceinline__ unsigned int __as_u32(float v) {
    unsigned int u;
    asm("mov.b32 %0, %1;" : "=r"(u) : "f"(v));
    return u;
}
__device__ __forceinline__ unsigned int __as_u32(__nv_bfloat162 v) {
    return *reinterpret_cast<const unsigned int*>(&v);
}
__device__ __forceinline__ unsigned int __as_u32(unsigned int v) { return v; }
__device__ __forceinline__ unsigned int __as_u32(int v) {
    unsigned int u;
    asm("mov.b32 %0, %1;" : "=r"(u) : "r"(v));
    return u;
}

extern "C" {

__global__ __launch_bounds__(512, 1) __cluster_dims__(16,1,1) void
kernel_mm3c_att_front(uint8_t* IndexK, int* IkTable, const __grid_constant__ CUtensorMap W, const __grid_constant__ CUtensorMap S, unsigned int* __restrict__ Iq, unsigned int* __restrict__ Qkv, unsigned int* __restrict__ Normed, int* __restrict__ Control, unsigned int* __restrict__ Rope, float* __restrict__ Gamma, uint8_t* Kv, int* KvTable, uint8_t* IndexKW, unsigned int* __restrict__ Flags, float* __restrict__ Scores, unsigned int* __restrict__ Lists, unsigned int* __restrict__ Q, unsigned long long* __restrict__ Trace, int pages, int head, int modulus, int residue, int rows, int limit, int list_buffer, int ordinal, unsigned int* Epoch, unsigned long long* __restrict__ ScoresTag, const LoomParamArray<unsigned long long, 4> TrayLists)
{
    const int tid = threadIdx.x;
    const int warp = make_warp_uniform(tid / 32);
    const int lane = tid % 32;

    extern __shared__ __align__(1024) char smem_raw[];
    int smem;
    smem = (int)(unsigned long long)__cvta_generic_to_shared(smem_raw);

    const int mbar_base = smem;
    #define full_addr (mbar_base + 0)
    #define free_addr (mbar_base + 64)
    #define k_full_addr (mbar_base + 128)
    #define k_free_addr (mbar_base + 160)
    #define acc_full_addr (mbar_base + 192)
    #define acc_free_addr (mbar_base + 224)
    #define q_ready_addr (mbar_base + 256)
    #define spec_full_addr (mbar_base + 264)
    #define calibrated_addr (mbar_base + 280)
    #define weights_full_addr (mbar_base + 288)
    #define slots_full_addr (mbar_base + 296)
    #define slots_full2_addr (mbar_base + 304)
    #define head_full_addr (mbar_base + 312)
    #define head_full2_addr (mbar_base + 320)
    #define x_full_addr (mbar_base + 328)
    #define weights2_full_addr (mbar_base + 336)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;
    const unsigned int clusters_x = gridDim.x / 16;
    const unsigned int cluster_id = ((blockIdx.z * gridDim.y + blockIdx.y) * clusters_x) + blockIdx.x / 16;
    const unsigned int num_clusters = clusters_x * gridDim.y * gridDim.z;

    int cta_rank;
    asm volatile("mov.b32 %0, %%cluster_ctarank;" : "=r"(cta_rank));

    // Kernel setup ops
    unsigned int* wk = reinterpret_cast<unsigned int*>(smem_raw + 150528);
    const int wk_addr = smem + 150528;
    unsigned int* misc = reinterpret_cast<unsigned int*>(smem_raw + 231104);
    const int misc_addr = smem + 231104;
    uint8_t* w_units = reinterpret_cast<uint8_t*>(smem_raw + 156672);
    const int w_units_addr = smem + 156672;
    uint8_t* s_units = reinterpret_cast<uint8_t*>(smem_raw + 205824);
    const int s_units_addr = smem + 205824;
    uint8_t* w_scales = reinterpret_cast<uint8_t*>(smem_raw + 205824);
    const int w_scales_addr = smem + 205824;
    unsigned int* codes32 = reinterpret_cast<unsigned int*>(smem_raw + 207360);
    const int codes32_addr = smem + 207360;
    float* x_scales = reinterpret_cast<float*>(smem_raw + 219840);
    const int x_scales_addr = smem + 219840;
    float* partial = reinterpret_cast<float*>(smem_raw + 221376);
    const int partial_addr = smem + 221376;
    float* slots = reinterpret_cast<float*>(smem_raw + 227520);
    const int slots_addr = smem + 227520;
    float* slots2 = reinterpret_cast<float*>(smem_raw + 230336);
    const int slots2_addr = smem + 230336;
    unsigned int* gather = reinterpret_cast<unsigned int*>(smem_raw + 228288);
    const int gather_addr = smem + 228288;
    unsigned int* gather2 = reinterpret_cast<unsigned int*>(smem_raw + 229312);
    const int gather2_addr = smem + 229312;
    uint8_t* w_units2 = reinterpret_cast<uint8_t*>(smem_raw + 1024);
    const int w_units2_addr = smem + 1024;
    uint8_t* s_units2 = reinterpret_cast<uint8_t*>(smem_raw + 50176);
    const int s_units2_addr = smem + 50176;
    uint8_t* w_scales2 = reinterpret_cast<uint8_t*>(smem_raw + 50176);
    const int w_scales2_addr = smem + 50176;
    uint8_t* smem_k = reinterpret_cast<uint8_t*>(smem_raw + 1024);
    const int smem_k_addr = smem + 1024;
    unsigned int* tile32 = reinterpret_cast<unsigned int*>(smem_raw + 1024);
    const int tile32_addr = smem + 1024;
    uint8_t* stage8 = reinterpret_cast<uint8_t*>(smem_raw + 66560);
    const int stage8_addr = smem + 66560;
    unsigned int* stage32 = reinterpret_cast<unsigned int*>(smem_raw + 66560);
    const int stage32_addr = smem + 66560;
    uint8_t* smem_q = reinterpret_cast<uint8_t*>(smem_raw + 148480);
    const int smem_q_addr = smem + 148480;
    unsigned int* q_words = reinterpret_cast<unsigned int*>(smem_raw + 148480);
    const int q_words_addr = smem + 148480;
    unsigned int* head_words = reinterpret_cast<unsigned int*>(smem_raw + 220608);
    const int head_words_addr = smem + 220608;

    // Mbarrier init (16 pipeline groups, 0 ordered-sequence groups, 43 barriers)
    // Mbarriers at smem_raw[0..344)

    if (warp == 0) {
        uint32_t leader = elect_sync();
        if (leader) {
            // full: 8 barriers, init_count=1
            mbarrier_init(smem + 0, 1);
            mbarrier_init(smem + 8, 1);
            mbarrier_init(smem + 16, 1);
            mbarrier_init(smem + 24, 1);
            mbarrier_init(smem + 32, 1);
            mbarrier_init(smem + 40, 1);
            mbarrier_init(smem + 48, 1);
            mbarrier_init(smem + 56, 1);
            // free: 8 barriers, init_count=4
            mbarrier_init(smem + 64, 4);
            mbarrier_init(smem + 72, 4);
            mbarrier_init(smem + 80, 4);
            mbarrier_init(smem + 88, 4);
            mbarrier_init(smem + 96, 4);
            mbarrier_init(smem + 104, 4);
            mbarrier_init(smem + 112, 4);
            mbarrier_init(smem + 120, 4);
            // k_full: 4 barriers, init_count=4
            mbarrier_init(smem + 128, 4);
            mbarrier_init(smem + 136, 4);
            mbarrier_init(smem + 144, 4);
            mbarrier_init(smem + 152, 4);
            // k_free: 4 barriers, init_count=1
            mbarrier_init(smem + 160, 1);
            mbarrier_init(smem + 168, 1);
            mbarrier_init(smem + 176, 1);
            mbarrier_init(smem + 184, 1);
            // acc_full: 4 barriers, init_count=1
            mbarrier_init(smem + 192, 1);
            mbarrier_init(smem + 200, 1);
            mbarrier_init(smem + 208, 1);
            mbarrier_init(smem + 216, 1);
            // acc_free: 4 barriers, init_count=4
            mbarrier_init(smem + 224, 4);
            mbarrier_init(smem + 232, 4);
            mbarrier_init(smem + 240, 4);
            mbarrier_init(smem + 248, 4);
            // q_ready: 1 barriers, init_count=1
            mbarrier_init(smem + 256, 1);
            // spec_full: 2 barriers, init_count=1
            mbarrier_init(smem + 264, 1);
            mbarrier_init(smem + 272, 1);
            // calibrated: 1 barriers, init_count=2
            mbarrier_init(smem + 280, 2);
            // weights_full: 1 barriers, init_count=1
            mbarrier_init(smem + 288, 1);
            // slots_full: 1 barriers, init_count=1
            mbarrier_init(smem + 296, 1);
            // slots_full2: 1 barriers, init_count=1
            mbarrier_init(smem + 304, 1);
            // head_full: 1 barriers, init_count=1
            mbarrier_init(smem + 312, 1);
            // head_full2: 1 barriers, init_count=1
            mbarrier_init(smem + 320, 1);
            // x_full: 1 barriers, init_count=1
            mbarrier_init(smem + 328, 1);
            // weights2_full: 1 barriers, init_count=1
            mbarrier_init(smem + 336, 1);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncwarp();

    // TMEM alloc (64 columns, 64 used)
    volatile int* tmem_addr_storage = (volatile int*)(smem_raw + 344);
    if (warp == 0) {
        int _tmem_hold = smem + 344;
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(_tmem_hold), "r"(64) : "memory");
        __syncwarp();
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }

    __syncthreads();
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

    const int taddr = tmem_addr_storage[0];

    // Kernel post-init ops
    const int tmem_acc = taddr;

    // ---- Role: load ----
    if (warp == 0) {
        { // load_main
            if (blockIdx.x >= 16) {
                int _vec_load_0[1];
                {
                    uint32_t _scalar_bits_0;
                    asm volatile("ld.global.cg.b32 %0, [%1];"
                        : "=r"(_scalar_bits_0) : "l"((const void*)(Control + (0))) : "memory");
                    _vec_load_0[0] = (int32_t)_scalar_bits_0;
                }
                int start = _vec_load_0[0];
                int start_0 = start;
                int local = (start_0 + (rows - 1)) / 128;
                int _min_0 = ((local) < (pages) ? (local) : (pages));
                int end = _min_0;
                int count = 0;
                if (end > residue) {
                    count = (end - residue + modulus - 1) / modulus;
                }
                int count_1 = count;
                int local_2 = start_0 / 128;
                int _min_1 = ((local_2) < (pages) ? (local_2) : (pages));
                int end_3 = _min_1;
                int count_4 = 0;
                if (end_3 > residue) {
                    count_4 = (end_3 - residue + modulus - 1) / modulus;
                }
                int stable = count_4;
                int pages_5 = 0;
                if (count_1 > blockIdx.x - 16) {
                    pages_5 = (count_1 - 1 - (blockIdx.x - 16)) / 96 + 1;
                }
                int total = pages_5;
                int pages_6 = 0;
                if (stable > blockIdx.x - 16) {
                    pages_6 = (stable - 1 - (blockIdx.x - 16)) / 96 + 1;
                }
                int settled = pages_6;
                int _min_2 = ((settled) < (total) ? (settled) : (total));
                int _min_3 = ((_min_2) < (9) ? (_min_2) : (9));
                int early = _min_3;
                #pragma unroll 1
                for (int k = 0; k < early; k++) {
                    int slot = k % 8;
                    mbarrier_wait(free_addr + (slot) * 8, k / 8 % 2 ^ 1);
                    int page = residue + (blockIdx.x - 16 + k * 96) * modulus;
                    int _vec_load_1[1];
                    {
                        uint32_t _scalar_bits_1;
                        asm volatile("ld.global.cg.b32 %0, [%1];"
                            : "=r"(_scalar_bits_1) : "l"((const void*)(IkTable + (page))) : "memory");
                        _vec_load_1[0] = (int32_t)_scalar_bits_1;
                    }
                    if (elect_sync()) {
                        mbarrier_arrive_expect_tx(full_addr + (slot) * 8, 9216);
                        unsigned long long policy = 1364590687093260288;
                        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                            "[%0], [%1], %2, [%3], %4;"
                            :: "r"(stage8_addr + (unsigned int)(slot * 9216)), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(IndexK) + ((unsigned long long)((unsigned long long)_vec_load_1[0] * 9216) * (unsigned long long)1))), "r"((uint32_t)(9216)),
                               "r"(full_addr + (slot) * 8), "l"(policy) : "memory");
                    }
                }
                asm volatile("griddepcontrol.wait;" ::: "memory");
                #pragma unroll 1
                for (int k2 = early; k2 < total; k2++) {
                    if (settled <= k2) {
                        mbarrier_wait(calibrated_addr, 0);
                        unsigned int latency0 = misc[0];
                        unsigned int latency1 = misc[1];
                        unsigned long long address = (unsigned long long)Flags;
                        unsigned long long pad = 8192 - (address & 8191) & 8191;
                        if (lane == 0) {
                            #pragma unroll 1
                            for (int _poll = 0; _poll < 1; _poll += 0) {
                                unsigned int _load_acquire_0;
                                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(_load_acquire_0) : "l"((reinterpret_cast<unsigned int*>(Flags) + ((int)(pad >> 2) + (int)(latency1 < latency0) * 1024 + 2))) : "memory");
                                unsigned int seen = _load_acquire_0;
                                if (seen >= 1) {
                                    break;
                                }
                            }
                        }
                        __syncwarp();
                        asm volatile("fence.proxy.async;");
                    }
                    int slot_1 = k2 % 8;
                    mbarrier_wait(free_addr + (slot_1) * 8, k2 / 8 % 2 ^ 1);
                    int page_1 = residue + (blockIdx.x - 16 + k2 * 96) * modulus;
                    int _vec_load_2[1];
                    {
                        uint32_t _scalar_bits_2;
                        asm volatile("ld.global.cg.b32 %0, [%1];"
                            : "=r"(_scalar_bits_2) : "l"((const void*)(IkTable + (page_1))) : "memory");
                        _vec_load_2[0] = (int32_t)_scalar_bits_2;
                    }
                    if (elect_sync()) {
                        mbarrier_arrive_expect_tx(full_addr + (slot_1) * 8, 9216);
                        unsigned long long policy_1 = 1364590687093260288;
                        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                            "[%0], [%1], %2, [%3], %4;"
                            :: "r"(stage8_addr + (unsigned int)(slot_1 * 9216)), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(IndexK) + ((unsigned long long)((unsigned long long)_vec_load_2[0] * 9216) * (unsigned long long)1))), "r"((uint32_t)(9216)),
                               "r"(full_addr + (slot_1) * 8), "l"(policy_1) : "memory");
                    }
                }
                mbarrier_wait(q_ready_addr, 0);
                unsigned long long address_1 = (unsigned long long)Flags;
                unsigned long long pad_1 = 8192 - (address_1 & 8191) & 8191;
                int base_t = (int)(pad_1 >> 2);
                unsigned int ticket = 0;
                if (lane == 0) {
                    unsigned int _atomic_old_0;
                    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
                        : "=r"(_atomic_old_0) : "l"(Flags + (base_t + 192)), "r"(static_cast<uint32_t>(1)) : "memory");
                    ticket = _atomic_old_0;
                }
                unsigned int _shfl_0 = __shfl_sync(0xFFFFFFFF, ticket, 0);
                unsigned int last_t = _shfl_0;
                __syncwarp();
                if (last_t == 96) {
                    if (lane == 0) {
                        Flags[base_t] = 0;
                        Flags[base_t + 1] = 0;
                        Flags[base_t + 2] = 0;
                        Flags[base_t + 1024] = 0;
                        Flags[base_t + 1024 + 1] = 0;
                        Flags[base_t + 1024 + 2] = 0;
                        Flags[base_t + 192] = 0;
                    }
                    Flags[base_t + 256 + lane] = 0;
                    Flags[base_t + 1024 + 256 + lane] = 0;
                    Flags[base_t + 256 + 32 + lane] = 0;
                    Flags[base_t + 1024 + 256 + 32 + lane] = 0;
                    Flags[base_t + 256 + 64 + lane] = 0;
                    Flags[base_t + 1024 + 256 + 64 + lane] = 0;
                    Flags[base_t + 256 + 96 + lane] = 0;
                    Flags[base_t + 1024 + 256 + 96 + lane] = 0;
                    Flags[base_t + 256 + 128 + lane] = 0;
                    Flags[base_t + 1024 + 256 + 128 + lane] = 0;
                    Flags[base_t + 256 + 160 + lane] = 0;
                    Flags[base_t + 1024 + 256 + 160 + lane] = 0;
                    Flags[base_t + 256 + 192 + lane] = 0;
                    Flags[base_t + 1024 + 256 + 192 + lane] = 0;
                    Flags[base_t + 256 + 224 + lane] = 0;
                    Flags[base_t + 1024 + 256 + 224 + lane] = 0;
                }
            }
        }
    }
    // ---- Role: mma ----
    if (warp == 1) {
        { // mma_main
            if (blockIdx.x >= 16) {
                int cta_m = blockIdx.x - 16;
                int _vec_load_3[1];
                {
                    uint32_t _scalar_bits_0;
                    asm volatile("ld.global.cg.b32 %0, [%1];"
                        : "=r"(_scalar_bits_0) : "l"((const void*)(Control + (0))) : "memory");
                    _vec_load_3[0] = (int32_t)_scalar_bits_0;
                }
                int start_1 = _vec_load_3[0];
                int start_m = start_1;
                int local_1 = (start_m + (rows - 1)) / 128;
                int _min_4 = ((local_1) < (pages) ? (local_1) : (pages));
                int end_1 = _min_4;
                int count_2 = 0;
                if (end_1 > residue) {
                    count_2 = (end_1 - residue + modulus - 1) / modulus;
                }
                int count_m = count_2;
                int pages_0 = 0;
                if (count_m > cta_m) {
                    pages_0 = (count_m - 1 - cta_m) / 96 + 1;
                }
                int pages_m = pages_0;
                mbarrier_wait(q_ready_addr, 0);
                #pragma unroll 1
                for (int k_1 = 0; k_1 < pages_m; k_1++) {
                    int tile = k_1 % 4;
                    int stage = k_1 % 4;
                    mbarrier_wait(k_full_addr + (tile) * 8, k_1 / 4 % 2);
                    mbarrier_wait(acc_free_addr + (stage) * 8, k_1 / 4 % 2 ^ 1);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    int _mma_a_lo_0 = make_warp_uniform((((smem_k_addr) >> 4) & 0x3FFF) + (tile) * 1024);
                    int _mma_b_lo_0 = make_warp_uniform((((smem_q_addr) >> 4) & 0x3FFF) + (0) * 128);
                    {
                        uint64_t _mma_ss_a_desc_1 = (static_cast<uint64_t>(0x40004040U) << 32) | static_cast<uint32_t>(_mma_a_lo_0);
                        uint64_t _mma_ss_b_desc_1 = (static_cast<uint64_t>(0x40004040U) << 32) | static_cast<uint32_t>(_mma_b_lo_0);
                        if (elect_sync()) {
                            tcgen05_mma_f8f6f4((tmem_acc + (stage * 16)), _mma_ss_a_desc_1, _mma_ss_b_desc_1, 134479888, 0);
                        }
                        incr_smem_desc_lo(_mma_ss_a_desc_1, 2U);
                        incr_smem_desc_lo(_mma_ss_b_desc_1, 2U);
                        if (elect_sync()) {
                            tcgen05_mma_f8f6f4((tmem_acc + (stage * 16)), _mma_ss_a_desc_1, _mma_ss_b_desc_1, 134479888, 1);
                        }
                        incr_smem_desc_lo(_mma_ss_a_desc_1, 2U);
                        incr_smem_desc_lo(_mma_ss_b_desc_1, 2U);
                        if (elect_sync()) {
                            tcgen05_mma_f8f6f4((tmem_acc + (stage * 16)), _mma_ss_a_desc_1, _mma_ss_b_desc_1, 134479888, 1);
                        }
                        incr_smem_desc_lo(_mma_ss_a_desc_1, 2U);
                        incr_smem_desc_lo(_mma_ss_b_desc_1, 2U);
                        if (elect_sync()) {
                            tcgen05_mma_f8f6f4((tmem_acc + (stage * 16)), _mma_ss_a_desc_1, _mma_ss_b_desc_1, 134479888, 1);
                        }
                    }
                    elect_commit(k_free_addr + (tile) * 8);
                    elect_commit(acc_full_addr + (stage) * 8);
                }
            }
        }
    }
    // ---- Role: epi ----
    if (warp >= 2 && warp <= 5) {
        { // epi_main
            if (blockIdx.x >= 16) {
                int cta_e = blockIdx.x - 16;
                int thread_e = tid - 64;
                int row_e = warp - 2;
                int quadrant = warp % 4;
                if (warp >= 4 && lane == 0) {
                    unsigned long long address_2 = (unsigned long long)Flags;
                    unsigned long long pad_2 = 8192 - (address_2 & 8191) & 8191;
                    int calib_e = (int)(pad_2 >> 2) + (warp - 4) * 1024 + 3;
                    unsigned int _atomic_old_1 = atomicAdd(Flags + calib_e, 0);
                    unsigned int warm_e = _atomic_old_1;
                    unsigned long long before_e = 0;
                    if (warm_e != 4294967295u) {
                        unsigned long long gtimer_0;
                        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gtimer_0) :: "memory");
                        before_e = gtimer_0;
                    }
                    unsigned int _atomic_old_2 = atomicAdd(Flags + calib_e, 0);
                    unsigned int timed_e = _atomic_old_2;
                    unsigned long long after_e = before_e;
                    if (timed_e != 4294967295u) {
                        unsigned long long gtimer_0_1;
                        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gtimer_0_1) :: "memory");
                        after_e = gtimer_0_1;
                    }
                    misc[warp - 4] = (unsigned int)(after_e - before_e);
                    mbarrier_arrive(calibrated_addr);
                }
                asm volatile("griddepcontrol.wait;" ::: "memory");
                asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
                int _vec_load_5[1];
                {
                    uint32_t _scalar_bits_0;
                    asm volatile("ld.global.cg.b32 %0, [%1];"
                        : "=r"(_scalar_bits_0) : "l"((const void*)(Control + (0))) : "memory");
                    _vec_load_5[0] = (int32_t)_scalar_bits_0;
                }
                int start_2 = _vec_load_5[0];
                int start_e = start_2;
                int local_3 = (start_e + (rows - 1)) / 128;
                int _min_6 = ((local_3) < (pages) ? (local_3) : (pages));
                int end_2 = _min_6;
                int count_3 = 0;
                if (end_2 > residue) {
                    count_3 = (end_2 - residue + modulus - 1) / modulus;
                }
                int count_e = count_3;
                int pages_0_1 = 0;
                if (count_e > cta_e) {
                    pages_0_1 = (count_e - 1 - cta_e) / 96 + 1;
                }
                int pages_e = pages_0_1;
                mbarrier_wait(calibrated_addr, 0);
                unsigned int latency0_1 = misc[0];
                unsigned int latency1_1 = misc[1];
                unsigned long long address_3 = (unsigned long long)Flags;
                unsigned long long pad_3 = 8192 - (address_3 & 8191) & 8191;
                int iq_copy_t = (int)(pad_3 >> 2) + (int)(latency1_1 < latency0_1) * 1024;
                int row_t = thread_e / 8;
                int chunk_t = thread_e % 8;
                unsigned int payload_t[4];
                #pragma unroll
                for (int w_t = 0; w_t < 4; w_t++) {
                    payload_t[w_t] = 0;
                }
                if (thread_e < 32 && row_t < rows) {
                    unsigned long long first_t = (unsigned long long)Flags + (unsigned long long)((iq_copy_t + 256) * 4) + (unsigned long long)((row_t * 32 + chunk_t * 4) * 8);
                    #pragma unroll 1
                    for (int _poll_t = 0; _poll_t < 1; _poll_t += 0) {
                        unsigned int ready_t = 1;
                        unsigned long long word = reinterpret_cast<volatile unsigned long long*>(first_t)[0];
                        payload_t[0] = (unsigned int)(word & 4294967295);
                        if (word >> 32 != 1) {
                            ready_t = 0;
                        }
                        unsigned long long word_0 = reinterpret_cast<volatile unsigned long long*>(first_t + 8)[0];
                        payload_t[1] = (unsigned int)(word_0 & 4294967295);
                        if (word_0 >> 32 != 1) {
                            ready_t = 0;
                        }
                        unsigned long long word_1 = reinterpret_cast<volatile unsigned long long*>(first_t + 16)[0];
                        payload_t[2] = (unsigned int)(word_1 & 4294967295);
                        if (word_1 >> 32 != 1) {
                            ready_t = 0;
                        }
                        unsigned long long word_2 = reinterpret_cast<volatile unsigned long long*>(first_t + 24)[0];
                        payload_t[3] = (unsigned int)(word_2 & 4294967295);
                        if (word_2 >> 32 != 1) {
                            ready_t = 0;
                        }
                        if (ready_t != 0) {
                            break;
                        }
                    }
                }
                if (thread_e < 32) {
                }
                int base_t2 = (row_t * 128 + (chunk_t ^ row_t % 8) * 16) / 4;
                #pragma unroll
                for (int w_s = 0; w_s < 4; w_s++) {
                    q_words[base_t2 + w_s] = payload_t[w_s];
                }
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                asm volatile("barrier.sync 13, 128;" ::: "memory");
                if (warp == 2) {
                    if (elect_sync()) {
                        mbarrier_arrive(q_ready_addr);
                    }
                }
                int tmem_base = taddr + (unsigned int)(quadrant * 32 << 16);
                #pragma unroll 1
                for (int k_2 = 0; k_2 < pages_e; k_2++) {
                    int stage_1 = k_2 % 4;
                    mbarrier_wait(acc_full_addr + (stage_1) * 8, k_2 / 4 % 2);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    float _tmem_load_0[4];
                    tmem_ld_x4(&_tmem_load_0[0], tmem_base + stage_1 * 16);
                    asm volatile("tcgen05.wait::ld.sync.aligned;");
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    if (elect_sync()) {
                        mbarrier_arrive(acc_free_addr + (stage_1) * 8);
                    }
                    #pragma unroll
                    for (int r = 0; r < 4; r++) {
                        unsigned int bits = __as_u32(_tmem_load_0[r]);
                        if (bits == 2147483648u) {
                            bits = 0;
                        }
                        unsigned int key = bits | 2147483648u;
                        if (bits >= 2147483648u) {
                            key = bits ^ 4294967295u;
                        }
                        unsigned int _warp_redux_u32_0;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_0) : "r"(key));
                        unsigned int best = _warp_redux_u32_0;
                        if (lane == 0) {
                            wk[k_2 * 16 + r * 4 + quadrant] = best;
                        }
                    }
                }
                asm volatile("barrier.sync 13, 128;" ::: "memory");
                int local_1_1 = (start_e + row_e) / 128;
                int _min_7 = ((local_1_1) < (pages) ? (local_1_1) : (pages));
                int end_2_1 = _min_7;
                int count_3_1 = 0;
                if (end_2_1 > residue) {
                    count_3_1 = (end_2_1 - residue + modulus - 1) / modulus;
                }
                int count_r = count_3_1;
                int no_scores = 0;
                unsigned int minimum_r = 0;
                if (row_e < rows) {
                    if (pages_e <= 64) {
                        int stride = (pages + 3) / 4 * 4;
                        int lane_0 = lane;
                        int valid = 0;
                        if (count_r > cta_e) {
                            valid = (count_r - 1 - cta_e) / 96 + 1;
                        }
                        int _min_8 = ((valid) < (pages_e) ? (valid) : (pages_e));
                        valid = _min_8;
                        int k_3 = lane_0;
                        unsigned int key_1 = 0;
                        if (k_3 < valid) {
                            int base = k_3 * 16 + row_e * 4;
                            unsigned int w0 = wk[base];
                            unsigned int w1 = wk[base + 1];
                            unsigned int w2 = wk[base + 2];
                            unsigned int w3 = wk[base + 3];
                            unsigned int _max_0 = ((w0) > (w1) ? (w0) : (w1));
                            unsigned int _max_1 = ((w2) > (w3) ? (w2) : (w3));
                            unsigned int _max_2 = ((_max_0) > (_max_1) ? (_max_0) : (_max_1));
                            key_1 = _max_2;
                            int index = cta_e + k_3 * 96;
                            unsigned int bits_1 = key_1 ^ 4294967295u;
                            if (key_1 >= 2147483648u) {
                                bits_1 = key_1 ^ 2147483648u;
                            }
                            float value = __uint_as_float(bits_1);
                            float value_0 = value;
                            Scores[row_e * stride + index] = value_0;
                            if (no_scores != 0) {
                                Scores[row_e * pages + index] = value_0;
                            }
                        }
                        int k_1_1 = lane_0 + 32;
                        unsigned int key_2 = 0;
                        if (k_1_1 < valid) {
                            int base_1 = k_1_1 * 16 + row_e * 4;
                            unsigned int w0_1 = wk[base_1];
                            unsigned int w1_1 = wk[base_1 + 1];
                            unsigned int w2_1 = wk[base_1 + 2];
                            unsigned int w3_1 = wk[base_1 + 3];
                            unsigned int _max_3 = ((w0_1) > (w1_1) ? (w0_1) : (w1_1));
                            unsigned int _max_4 = ((w2_1) > (w3_1) ? (w2_1) : (w3_1));
                            unsigned int _max_5 = ((_max_3) > (_max_4) ? (_max_3) : (_max_4));
                            key_2 = _max_5;
                            int index_1 = cta_e + k_1_1 * 96;
                            unsigned int bits_2 = key_2 ^ 4294967295u;
                            if (key_2 >= 2147483648u) {
                                bits_2 = key_2 ^ 2147483648u;
                            }
                            float value_1 = __uint_as_float(bits_2);
                            float value_0_1 = value_1;
                            Scores[row_e * stride + index_1] = value_0_1;
                            if (no_scores != 0) {
                                Scores[row_e * pages + index_1] = value_0_1;
                            }
                        }
                        int head_3 = (row_e * 152 + cta_e) * 4;
                        unsigned int list_key = 0;
                        unsigned int list_idx = 0;
                        unsigned int key0 = key_1;
                        unsigned int key1 = key_2;
                        unsigned int _max_6 = ((key0) > (key1) ? (key0) : (key1));
                        unsigned int _warp_redux_u32_1;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_1) : "r"(_max_6));
                        unsigned int best_1 = _warp_redux_u32_1;
                        unsigned int holder = 65535;
                        if (key1 == best_1) {
                            holder = (unsigned int)(lane_0 + 32);
                        }
                        if (key0 == best_1) {
                            holder = (unsigned int)lane_0;
                        }
                        unsigned int _warp_redux_u32_2;
                        asm volatile("redux.sync.min.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_2) : "r"(holder));
                        unsigned int winner = _warp_redux_u32_2;
                        if (lane_0 == 0) {
                            list_key = best_1;
                            list_idx = (unsigned int)cta_e + winner * 96;
                        }
                        if (winner == (unsigned int)lane_0) {
                            key0 = 0;
                        }
                        if (winner == (unsigned int)(lane_0 + 32)) {
                            key1 = 0;
                        }
                        unsigned int _max_7 = ((key0) > (key1) ? (key0) : (key1));
                        unsigned int _warp_redux_u32_3;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_3) : "r"(_max_7));
                        unsigned int best_4 = _warp_redux_u32_3;
                        unsigned int holder_5 = 65535;
                        if (key1 == best_4) {
                            holder_5 = (unsigned int)(lane_0 + 32);
                        }
                        if (key0 == best_4) {
                            holder_5 = (unsigned int)lane_0;
                        }
                        unsigned int _warp_redux_u32_4;
                        asm volatile("redux.sync.min.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_4) : "r"(holder_5));
                        unsigned int winner_6 = _warp_redux_u32_4;
                        if (lane_0 == 1) {
                            list_key = best_4;
                            list_idx = (unsigned int)cta_e + winner_6 * 96;
                        }
                        if (winner_6 == (unsigned int)lane_0) {
                            key0 = 0;
                        }
                        if (winner_6 == (unsigned int)(lane_0 + 32)) {
                            key1 = 0;
                        }
                        unsigned int _max_8 = ((key0) > (key1) ? (key0) : (key1));
                        unsigned int _warp_redux_u32_5;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_5) : "r"(_max_8));
                        unsigned int best_7 = _warp_redux_u32_5;
                        unsigned int holder_8 = 65535;
                        if (key1 == best_7) {
                            holder_8 = (unsigned int)(lane_0 + 32);
                        }
                        if (key0 == best_7) {
                            holder_8 = (unsigned int)lane_0;
                        }
                        unsigned int _warp_redux_u32_6;
                        asm volatile("redux.sync.min.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_6) : "r"(holder_8));
                        unsigned int winner_9 = _warp_redux_u32_6;
                        if (lane_0 == 2) {
                            list_key = best_7;
                            list_idx = (unsigned int)cta_e + winner_9 * 96;
                        }
                        if (winner_9 == (unsigned int)lane_0) {
                            key0 = 0;
                        }
                        if (winner_9 == (unsigned int)(lane_0 + 32)) {
                            key1 = 0;
                        }
                        unsigned int _max_9 = ((key0) > (key1) ? (key0) : (key1));
                        unsigned int _warp_redux_u32_7;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_7) : "r"(_max_9));
                        unsigned int best_10 = _warp_redux_u32_7;
                        unsigned int holder_11 = 65535;
                        if (key1 == best_10) {
                            holder_11 = (unsigned int)(lane_0 + 32);
                        }
                        if (key0 == best_10) {
                            holder_11 = (unsigned int)lane_0;
                        }
                        unsigned int _warp_redux_u32_8;
                        asm volatile("redux.sync.min.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_8) : "r"(holder_11));
                        unsigned int winner_12 = _warp_redux_u32_8;
                        if (lane_0 == 3) {
                            list_key = best_10;
                            list_idx = (unsigned int)cta_e + winner_12 * 96;
                        }
                        if (winner_12 == (unsigned int)lane_0) {
                            key0 = 0;
                        }
                        if (winner_12 == (unsigned int)(lane_0 + 32)) {
                            key1 = 0;
                        }
                        if (lane_0 < 4) {
                            if (lane_0 == 3 && valid > 4) {
                                list_idx = list_idx | 2147483648u;
                            }
                            Lists[(head_3 + lane_0) * 2] = list_key;
                            Lists[(head_3 + lane_0) * 2 + 1] = list_idx;
                        }
                    } else {
                        int stride_1 = (pages + 3) / 4 * 4;
                        int lane_0_1 = lane;
                        int valid_1 = 0;
                        if (count_r > cta_e) {
                            valid_1 = (count_r - 1 - cta_e) / 96 + 1;
                        }
                        int _min_9 = ((valid_1) < (pages_e) ? (valid_1) : (pages_e));
                        valid_1 = _min_9;
                        int k_4 = lane_0_1;
                        unsigned int key_3 = 0;
                        if (k_4 < valid_1) {
                            int base_2 = k_4 * 16 + row_e * 4;
                            unsigned int w0_2 = wk[base_2];
                            unsigned int w1_2 = wk[base_2 + 1];
                            unsigned int w2_2 = wk[base_2 + 2];
                            unsigned int w3_2 = wk[base_2 + 3];
                            unsigned int _max_10 = ((w0_2) > (w1_2) ? (w0_2) : (w1_2));
                            unsigned int _max_11 = ((w2_2) > (w3_2) ? (w2_2) : (w3_2));
                            unsigned int _max_12 = ((_max_10) > (_max_11) ? (_max_10) : (_max_11));
                            key_3 = _max_12;
                            int index_2 = cta_e + k_4 * 96;
                            unsigned int bits_3 = key_3 ^ 4294967295u;
                            if (key_3 >= 2147483648u) {
                                bits_3 = key_3 ^ 2147483648u;
                            }
                            float value_2 = __uint_as_float(bits_3);
                            float value_0_2 = value_2;
                            Scores[row_e * stride_1 + index_2] = value_0_2;
                            if (no_scores != 0) {
                                Scores[row_e * pages + index_2] = value_0_2;
                            }
                        }
                        int k_1_2 = lane_0_1 + 32;
                        unsigned int key_2_1 = 0;
                        if (k_1_2 < valid_1) {
                            int base_3 = k_1_2 * 16 + row_e * 4;
                            unsigned int w0_3 = wk[base_3];
                            unsigned int w1_3 = wk[base_3 + 1];
                            unsigned int w2_3 = wk[base_3 + 2];
                            unsigned int w3_3 = wk[base_3 + 3];
                            unsigned int _max_13 = ((w0_3) > (w1_3) ? (w0_3) : (w1_3));
                            unsigned int _max_14 = ((w2_3) > (w3_3) ? (w2_3) : (w3_3));
                            unsigned int _max_15 = ((_max_13) > (_max_14) ? (_max_13) : (_max_14));
                            key_2_1 = _max_15;
                            int index_3 = cta_e + k_1_2 * 96;
                            unsigned int bits_4 = key_2_1 ^ 4294967295u;
                            if (key_2_1 >= 2147483648u) {
                                bits_4 = key_2_1 ^ 2147483648u;
                            }
                            float value_3 = __uint_as_float(bits_4);
                            float value_0_3 = value_3;
                            Scores[row_e * stride_1 + index_3] = value_0_3;
                            if (no_scores != 0) {
                                Scores[row_e * pages + index_3] = value_0_3;
                            }
                        }
                        int k_3_1 = lane_0_1 + 64;
                        unsigned int key_4 = 0;
                        if (k_3_1 < valid_1) {
                            int base_4 = k_3_1 * 16 + row_e * 4;
                            unsigned int w0_4 = wk[base_4];
                            unsigned int w1_4 = wk[base_4 + 1];
                            unsigned int w2_4 = wk[base_4 + 2];
                            unsigned int w3_4 = wk[base_4 + 3];
                            unsigned int _max_16 = ((w0_4) > (w1_4) ? (w0_4) : (w1_4));
                            unsigned int _max_17 = ((w2_4) > (w3_4) ? (w2_4) : (w3_4));
                            unsigned int _max_18 = ((_max_16) > (_max_17) ? (_max_16) : (_max_17));
                            key_4 = _max_18;
                            int index_4 = cta_e + k_3_1 * 96;
                            unsigned int bits_5 = key_4 ^ 4294967295u;
                            if (key_4 >= 2147483648u) {
                                bits_5 = key_4 ^ 2147483648u;
                            }
                            float value_4 = __uint_as_float(bits_5);
                            float value_0_4 = value_4;
                            Scores[row_e * stride_1 + index_4] = value_0_4;
                            if (no_scores != 0) {
                                Scores[row_e * pages + index_4] = value_0_4;
                            }
                        }
                        int head_5 = (row_e * 152 + cta_e) * 4;
                        unsigned int list_key_1 = 0;
                        unsigned int list_idx_1 = 0;
                        unsigned int key0_1 = key_3;
                        unsigned int key1_1 = key_2_1;
                        unsigned int key2 = key_4;
                        unsigned int _max_19 = ((key0_1) > (key1_1) ? (key0_1) : (key1_1));
                        unsigned int _max_20 = ((_max_19) > (key2) ? (_max_19) : (key2));
                        unsigned int _warp_redux_u32_9;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_9) : "r"(_max_20));
                        unsigned int best_2 = _warp_redux_u32_9;
                        unsigned int holder_1 = 65535;
                        if (key2 == best_2) {
                            holder_1 = (unsigned int)(lane_0_1 + 64);
                        }
                        if (key1_1 == best_2) {
                            holder_1 = (unsigned int)(lane_0_1 + 32);
                        }
                        if (key0_1 == best_2) {
                            holder_1 = (unsigned int)lane_0_1;
                        }
                        unsigned int _warp_redux_u32_10;
                        asm volatile("redux.sync.min.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_10) : "r"(holder_1));
                        unsigned int winner_1 = _warp_redux_u32_10;
                        if (lane_0_1 == 0) {
                            list_key_1 = best_2;
                            list_idx_1 = (unsigned int)cta_e + winner_1 * 96;
                        }
                        if (winner_1 == (unsigned int)lane_0_1) {
                            key0_1 = 0;
                        }
                        if (winner_1 == (unsigned int)(lane_0_1 + 32)) {
                            key1_1 = 0;
                        }
                        if (winner_1 == (unsigned int)(lane_0_1 + 64)) {
                            key2 = 0;
                        }
                        unsigned int _max_21 = ((key0_1) > (key1_1) ? (key0_1) : (key1_1));
                        unsigned int _max_22 = ((_max_21) > (key2) ? (_max_21) : (key2));
                        unsigned int _warp_redux_u32_11;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_11) : "r"(_max_22));
                        unsigned int best_6 = _warp_redux_u32_11;
                        unsigned int holder_7 = 65535;
                        if (key2 == best_6) {
                            holder_7 = (unsigned int)(lane_0_1 + 64);
                        }
                        if (key1_1 == best_6) {
                            holder_7 = (unsigned int)(lane_0_1 + 32);
                        }
                        if (key0_1 == best_6) {
                            holder_7 = (unsigned int)lane_0_1;
                        }
                        unsigned int _warp_redux_u32_12;
                        asm volatile("redux.sync.min.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_12) : "r"(holder_7));
                        unsigned int winner_8 = _warp_redux_u32_12;
                        if (lane_0_1 == 1) {
                            list_key_1 = best_6;
                            list_idx_1 = (unsigned int)cta_e + winner_8 * 96;
                        }
                        if (winner_8 == (unsigned int)lane_0_1) {
                            key0_1 = 0;
                        }
                        if (winner_8 == (unsigned int)(lane_0_1 + 32)) {
                            key1_1 = 0;
                        }
                        if (winner_8 == (unsigned int)(lane_0_1 + 64)) {
                            key2 = 0;
                        }
                        unsigned int _max_23 = ((key0_1) > (key1_1) ? (key0_1) : (key1_1));
                        unsigned int _max_24 = ((_max_23) > (key2) ? (_max_23) : (key2));
                        unsigned int _warp_redux_u32_13;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_13) : "r"(_max_24));
                        unsigned int best_9 = _warp_redux_u32_13;
                        unsigned int holder_10 = 65535;
                        if (key2 == best_9) {
                            holder_10 = (unsigned int)(lane_0_1 + 64);
                        }
                        if (key1_1 == best_9) {
                            holder_10 = (unsigned int)(lane_0_1 + 32);
                        }
                        if (key0_1 == best_9) {
                            holder_10 = (unsigned int)lane_0_1;
                        }
                        unsigned int _warp_redux_u32_14;
                        asm volatile("redux.sync.min.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_14) : "r"(holder_10));
                        unsigned int winner_11 = _warp_redux_u32_14;
                        if (lane_0_1 == 2) {
                            list_key_1 = best_9;
                            list_idx_1 = (unsigned int)cta_e + winner_11 * 96;
                        }
                        if (winner_11 == (unsigned int)lane_0_1) {
                            key0_1 = 0;
                        }
                        if (winner_11 == (unsigned int)(lane_0_1 + 32)) {
                            key1_1 = 0;
                        }
                        if (winner_11 == (unsigned int)(lane_0_1 + 64)) {
                            key2 = 0;
                        }
                        unsigned int _max_25 = ((key0_1) > (key1_1) ? (key0_1) : (key1_1));
                        unsigned int _max_26 = ((_max_25) > (key2) ? (_max_25) : (key2));
                        unsigned int _warp_redux_u32_15;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_15) : "r"(_max_26));
                        unsigned int best_12 = _warp_redux_u32_15;
                        unsigned int holder_13 = 65535;
                        if (key2 == best_12) {
                            holder_13 = (unsigned int)(lane_0_1 + 64);
                        }
                        if (key1_1 == best_12) {
                            holder_13 = (unsigned int)(lane_0_1 + 32);
                        }
                        if (key0_1 == best_12) {
                            holder_13 = (unsigned int)lane_0_1;
                        }
                        unsigned int _warp_redux_u32_16;
                        asm volatile("redux.sync.min.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_16) : "r"(holder_13));
                        unsigned int winner_14 = _warp_redux_u32_16;
                        if (lane_0_1 == 3) {
                            list_key_1 = best_12;
                            list_idx_1 = (unsigned int)cta_e + winner_14 * 96;
                        }
                        if (winner_14 == (unsigned int)lane_0_1) {
                            key0_1 = 0;
                        }
                        if (winner_14 == (unsigned int)(lane_0_1 + 32)) {
                            key1_1 = 0;
                        }
                        if (winner_14 == (unsigned int)(lane_0_1 + 64)) {
                            key2 = 0;
                        }
                        if (lane_0_1 < 4) {
                            if (lane_0_1 == 3 && valid_1 > 4) {
                                list_idx_1 = list_idx_1 | 2147483648u;
                            }
                            Lists[(head_5 + lane_0_1) * 2] = list_key_1;
                            Lists[(head_5 + lane_0_1) * 2 + 1] = list_idx_1;
                        }
                    }
                    int lane_0_2 = lane;
                    int valid_2 = 0;
                    if (count_r > cta_e) {
                        valid_2 = (count_r - 1 - cta_e) / 96 + 1;
                    }
                    int _min_10 = ((valid_2) < (pages_e) ? (valid_2) : (pages_e));
                    valid_2 = _min_10;
                    unsigned int least = 4294967295u;
                    int k_5 = lane_0_2;
                    if (k_5 < valid_2) {
                        int base_5 = k_5 * 16 + row_e * 4;
                        unsigned int w0_5 = wk[base_5];
                        unsigned int w1_5 = wk[base_5 + 1];
                        unsigned int w2_5 = wk[base_5 + 2];
                        unsigned int w3_5 = wk[base_5 + 3];
                        unsigned int _max_27 = ((w0_5) > (w1_5) ? (w0_5) : (w1_5));
                        unsigned int _max_28 = ((w2_5) > (w3_5) ? (w2_5) : (w3_5));
                        unsigned int _max_29 = ((_max_27) > (_max_28) ? (_max_27) : (_max_28));
                        unsigned int _min_11 = ((least) < (_max_29) ? (least) : (_max_29));
                        least = _min_11;
                    }
                    int k_1_3 = lane_0_2 + 32;
                    if (k_1_3 < valid_2) {
                        int base_6 = k_1_3 * 16 + row_e * 4;
                        unsigned int w0_6 = wk[base_6];
                        unsigned int w1_6 = wk[base_6 + 1];
                        unsigned int w2_6 = wk[base_6 + 2];
                        unsigned int w3_6 = wk[base_6 + 3];
                        unsigned int _max_30 = ((w0_6) > (w1_6) ? (w0_6) : (w1_6));
                        unsigned int _max_31 = ((w2_6) > (w3_6) ? (w2_6) : (w3_6));
                        unsigned int _max_32 = ((_max_30) > (_max_31) ? (_max_30) : (_max_31));
                        unsigned int _min_12 = ((least) < (_max_32) ? (least) : (_max_32));
                        least = _min_12;
                    }
                    int k_2_1 = lane_0_2 + 64;
                    if (k_2_1 < valid_2) {
                        int base_7 = k_2_1 * 16 + row_e * 4;
                        unsigned int w0_7 = wk[base_7];
                        unsigned int w1_7 = wk[base_7 + 1];
                        unsigned int w2_7 = wk[base_7 + 2];
                        unsigned int w3_7 = wk[base_7 + 3];
                        unsigned int _max_33 = ((w0_7) > (w1_7) ? (w0_7) : (w1_7));
                        unsigned int _max_34 = ((w2_7) > (w3_7) ? (w2_7) : (w3_7));
                        unsigned int _max_35 = ((_max_33) > (_max_34) ? (_max_33) : (_max_34));
                        unsigned int _min_13 = ((least) < (_max_35) ? (least) : (_max_35));
                        least = _min_13;
                    }
                    unsigned int _warp_redux_u32_17;
                    asm volatile("redux.sync.min.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_17) : "r"(least));
                    least = _warp_redux_u32_17;
                    unsigned int minimum = 0;
                    if (valid_2 > 0) {
                        minimum = least;
                    }
                    if (lane_0_2 == 0) {
                        int at = ((row_e * 152 + 96 + cta_e / 4) * 4 + cta_e % 4) * 2;
                        Lists[at] = minimum;
                        Lists[at + 1] = 2147483646;
                    }
                    minimum_r = minimum;
                }
                if (cta_e < 32 && row_e < rows) {
                    int lane_0_3 = lane;
                    if (lane_0_3 < 4) {
                        int head_0 = (row_e * 152 + (cta_e + 96 + 24)) * 4;
                        Lists[(head_0 + lane_0_3) * 2] = 0;
                        Lists[(head_0 + lane_0_3) * 2 + 1] = (unsigned int)(cta_e + 96 + 24);
                    }
                }
                int lane_s = lane;
                int stride_s = (pages + 3) / 4 * 4;
                int valid_s = 0;
                if (count_r > cta_e) {
                    valid_s = (count_r - 1 - cta_e) / 96 + 1;
                }
                int _min_14 = ((valid_s) < (pages_e) ? (valid_s) : (pages_e));
                valid_s = _min_14;
                uint32_t _relaxed_ld_0;
                asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_relaxed_ld_0) : "l"(Epoch + 0) : "memory");
                unsigned int epoch_s = _relaxed_ld_0;
                unsigned int tag_s = (epoch_s & 67108863) << 6 | (unsigned int)ordinal;
                unsigned long long high_s = (unsigned long long)tag_s << 32;
                if (row_e < rows) {
                    int k_s = lane_s;
                    if (k_s < valid_s) {
                        int index_s = row_e * stride_s + cta_e + k_s * 96;
                        unsigned int bits_s = __as_u32(Scores[index_s]);
                        ScoresTag[index_s] = high_s | (unsigned long long)bits_s;
                    }
                    int k_s_0 = lane_s + 32;
                    if (k_s_0 < valid_s) {
                        int index_s_1 = row_e * stride_s + cta_e + k_s_0 * 96;
                        unsigned int bits_s_1 = __as_u32(Scores[index_s_1]);
                        ScoresTag[index_s_1] = high_s | (unsigned long long)bits_s_1;
                    }
                    int k_s_1 = lane_s + 64;
                    if (k_s_1 < valid_s) {
                        int index_s_2 = row_e * stride_s + cta_e + k_s_1 * 96;
                        unsigned int bits_s_2 = __as_u32(Scores[index_s_2]);
                        ScoresTag[index_s_2] = high_s | (unsigned long long)bits_s_2;
                    }
                }
                __syncwarp();
                if (row_e < rows && lane_s < 9) {
                    int peer_m = lane_s / 3;
                    int part_m = lane_s % 3;
                    int position_m = peer_m;
                    if (peer_m >= residue) {
                        position_m = peer_m + 1;
                    }
                    unsigned int record_m[4];
                    if (part_m < 2) {
                        int entry_m = ((row_e * 152 + cta_e) * 4 + 2 * part_m) * 2;
                        unsigned int shard = Lists[entry_m + 1] & 2147483647;
                        unsigned int page_2 = shard * 4 + (unsigned int)residue;
                        unsigned int word_key = Lists[entry_m] ^ 4294967295u;
                        unsigned int word_page = page_2 | 1073741824 | Lists[entry_m + 1] & 2147483648u;
                        record_m[0] = word_key;
                        record_m[1] = word_page;
                        unsigned int shard_0 = Lists[entry_m + 2 + 1] & 2147483647;
                        unsigned int page_1_1 = shard_0 * 4 + (unsigned int)residue;
                        unsigned int word_key_2 = Lists[entry_m + 2] ^ 4294967295u;
                        unsigned int word_page_3 = page_1_1 | 1073741824 | Lists[entry_m + 2 + 1] & 2147483648u;
                        record_m[2] = word_key_2;
                        record_m[3] = word_page_3;
                    } else {
                        unsigned int w0_8 = minimum_r ^ 4294967295u;
                        unsigned int w1_8 = 2147483647;
                        unsigned int w2_8 = 4294967295u;
                        unsigned int w3_8 = 4294967295u;
                        record_m[0] = w0_8;
                        record_m[1] = w1_8;
                        record_m[2] = w2_8;
                        record_m[3] = w3_8;
                    }
                    int slot_m = (((list_buffer * 4 + residue) * 4 + row_e) * 96 + cta_e) * 3 + part_m;
                    unsigned long long base_8 = TrayLists[0];
                    if (position_m == 1) {
                        base_8 = TrayLists[1];
                    }
                    if (position_m == 2) {
                        base_8 = TrayLists[2];
                    }
                    if (position_m == 3) {
                        base_8 = TrayLists[3];
                    }
                    unsigned long long base_m = base_8;
                    asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_m + (unsigned long long)slot_m * 16)), "r"((record_m)[0]), "r"((record_m)[1]), "r"((record_m)[2]), "r"((record_m)[3]) : "memory");
                }
            }
        }
    }
    // ---- Role: front ----
    if (warp >= 6 && warp <= 11) {
        { // front_main
            int warp_f = warp;
            int lane_f = lane;
            int cluster_u = blockIdx.x / 16;
            int rank_u = blockIdx.x % 16;
            int tile_u = rank_u / 2;
            int odd_u = rank_u % 2;
            int warp_u = warp_f - 6;
            int tid_u = tid - 192;
            int row0_u = (cluster_u - 1) * 128;
            if (cluster_u == 0) {
                row0_u = (6 + head) * 128;
            }
            if (cluster_u == 5) {
                row0_u = 512;
            }
            if (cluster_u == 6) {
                row0_u = 640;
            }
            if (warp == 6) {
                if (elect_sync()) {
                    mbarrier_arrive_expect_tx(weights_full_addr, 50688);
                    asm volatile(
                        "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                        " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                        :: "r"(w_units_addr), "l"((&W)), "r"(0), "r"(row0_u + tile_u * 16), "r"(odd_u * 3 * 8),
                           "r"(weights_full_addr), "l"(0x12F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                        " [%0], [%1, {%2, %3}], [%4], %5;"
                        :: "r"(s_units_addr), "l"((&S)), "r"(odd_u * 96), "r"(row0_u + tile_u * 16),
                           "r"(weights_full_addr), "l"(0x12F0000000000000ULL) : "memory");
                    if (odd_u == 0) {
                        mbarrier_arrive_expect_tx(slots_full_addr, 768);
                        if (cluster_u == 0) {
                            mbarrier_arrive_expect_tx(slots_full2_addr, 768);
                        }
                    }
                    if (cluster_u == 0) {
                        int ik_pre = 1280 + tile_u * 16;
                        mbarrier_arrive_expect_tx(weights2_full_addr, 50688);
                        asm volatile(
                            "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                            :: "r"(w_units2_addr), "l"((&W)), "r"(0), "r"(ik_pre), "r"(odd_u * 3 * 8),
                               "r"(weights2_full_addr), "l"(0x12F0000000000000ULL) : "memory");
                        asm volatile(
                            "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3}], [%4], %5;"
                            :: "r"(s_units2_addr), "l"((&S)), "r"(odd_u * 96), "r"(ik_pre),
                               "r"(weights2_full_addr), "l"(0x12F0000000000000ULL) : "memory");
                    }
                    mbarrier_arrive_expect_tx(x_full_addr, 13824);
                    if (rank_u == 0) {
                        mbarrier_arrive_expect_tx(head_full_addr, 1024);
                        if (cluster_u == 0) {
                            mbarrier_arrive_expect_tx(head_full2_addr, 1024);
                        }
                    }
                }
            }
            int _vec_load_6[1];
            {
                uint32_t _scalar_bits_0;
                asm volatile("ld.global.cg.b32 %0, [%1];"
                    : "=r"(_scalar_bits_0) : "l"((const void*)(Control + (0))) : "memory");
                _vec_load_6[0] = (int32_t)_scalar_bits_0;
            }
            int start_3 = _vec_load_6[0];
            int start_u = start_3;
            int position_u = start_u + warp_u;
            int apply_u = 0;
            if (position_u >= 0 && position_u < limit) {
                apply_u = 1;
            }
            float ga_u[4];
            float gb_u[4];
            float cos_u[4];
            float sin_u[4];
            #pragma unroll
            for (int z_u = 0; z_u < 4; z_u++) {
                ga_u[z_u] = 0.0f;
                gb_u[z_u] = 0.0f;
                cos_u[z_u] = 0.0f;
                sin_u[z_u] = 0.0f;
            }
            if (rank_u == 0 && warp_u < 4) {
                int gamma_u = 0;
                if (cluster_u == 0) {
                    gamma_u = 2;
                    int lane_0_4 = lane;
                    float _vec_load_7[4];
                    {
                        unsigned _v4_1_0;
                        unsigned _v4_1_1;
                        unsigned _v4_1_2;
                        unsigned _v4_1_3;
                        asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                            : "=r"(_v4_1_0), "=r"(_v4_1_1), "=r"(_v4_1_2), "=r"(_v4_1_3) : "l"((const void*)(Gamma + (384 + 4 * lane_0_4))) : "memory");
                        _vec_load_7[0 + 0] = __uint_as_float(_v4_1_0);
                        _vec_load_7[0 + 1] = __uint_as_float(_v4_1_1);
                        _vec_load_7[0 + 2] = __uint_as_float(_v4_1_2);
                        _vec_load_7[0 + 3] = __uint_as_float(_v4_1_3);
                    }
                    #pragma unroll
                    for (int i = 0; i < 4; i++) {
                        gb_u[i] = _vec_load_7[i];
                    }
                }
                if (cluster_u == 5) {
                    gamma_u = 1;
                }
                if (cluster_u != 6) {
                    int lane_0_5 = lane;
                    float _vec_load_8[4];
                    {
                        unsigned _v4_2_0;
                        unsigned _v4_2_1;
                        unsigned _v4_2_2;
                        unsigned _v4_2_3;
                        asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                            : "=r"(_v4_2_0), "=r"(_v4_2_1), "=r"(_v4_2_2), "=r"(_v4_2_3) : "l"((const void*)(Gamma + (gamma_u * 128 + 4 * lane_0_5))) : "memory");
                        _vec_load_8[0 + 0] = __uint_as_float(_v4_2_0);
                        _vec_load_8[0 + 1] = __uint_as_float(_v4_2_1);
                        _vec_load_8[0 + 2] = __uint_as_float(_v4_2_2);
                        _vec_load_8[0 + 3] = __uint_as_float(_v4_2_3);
                    }
                    #pragma unroll
                    for (int i_1 = 0; i_1 < 4; i_1++) {
                        ga_u[i_1] = _vec_load_8[i_1];
                    }
                    int lane_1 = lane;
                    #pragma unroll
                    for (int z = 0; z < 4; z++) {
                        cos_u[z] = 0.0f;
                        sin_u[z] = 0.0f;
                    }
                    if (lane_1 < 16 && apply_u != 0) {
                        int base_9 = 4 * (lane_1 % 8);
                        int row_word = position_u * 32;
                        unsigned int _vec_load_9[2];
                        {
                            const uint2* _ivptr_3 = reinterpret_cast<const uint2*>(Rope + row_word + base_9 / 2);
                            uint2 _ivld_3;
                            asm volatile("ld.global.cg.v2.b32 {%0, %1}, [%2];"
                                : "=r"(_ivld_3.x), "=r"(_ivld_3.y) : "l"((const void*)(_ivptr_3)) : "memory");
                            _vec_load_9[0 + 0] = _ivld_3.x;
                            _vec_load_9[0 + 1] = _ivld_3.y;
                        }
                        unsigned int _vec_load_10[2];
                        {
                            const uint2* _ivptr_4 = reinterpret_cast<const uint2*>(Rope + row_word + (32 + base_9) / 2);
                            uint2 _ivld_4;
                            asm volatile("ld.global.cg.v2.b32 {%0, %1}, [%2];"
                                : "=r"(_ivld_4.x), "=r"(_ivld_4.y) : "l"((const void*)(_ivptr_4)) : "memory");
                            _vec_load_10[0 + 0] = _ivld_4.x;
                            _vec_load_10[0 + 1] = _ivld_4.y;
                        }
                        #pragma unroll
                        for (int h = 0; h < 2; h++) {
                            cos_u[2 * h] = __uint_as_float(_vec_load_9[h] << 16);
                            cos_u[2 * h + 1] = __uint_as_float(_vec_load_9[h] & 4294901760u);
                            sin_u[2 * h] = __uint_as_float(_vec_load_10[h] << 16);
                            sin_u[2 * h + 1] = __uint_as_float(_vec_load_10[h] & 4294901760u);
                        }
                    }
                }
            }
            asm volatile("griddepcontrol.wait;" ::: "memory");
            asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
            int lane_0_6 = lane;
            unsigned int words[4];
            int i_2 = tid_u;
            words[0] = 0;
            words[1] = 0;
            words[2] = 0;
            words[3] = 0;
            if (i_2 < 192) {
                unsigned int _vec_load_11[4];
                {
                    uint32_t _uv4_5_0;
                    uint32_t _uv4_5_1;
                    uint32_t _uv4_5_2;
                    uint32_t _uv4_5_3;
                    asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                        : "=r"(_uv4_5_0), "=r"(_uv4_5_1), "=r"(_uv4_5_2), "=r"(_uv4_5_3) : "l"((const void*)(Normed + ((i_2 / 48 * 6144 + odd_u * 3072 + rank_u / 2 * 384 + i_2 % 48 * 8) / 2))) : "memory");
                    _vec_load_11[0 + 0] = _uv4_5_0;
                    _vec_load_11[0 + 1] = _uv4_5_1;
                    _vec_load_11[0 + 2] = _uv4_5_2;
                    _vec_load_11[0 + 3] = _uv4_5_3;
                }
                words[0] = _vec_load_11[0];
                words[1] = _vec_load_11[1];
                words[2] = _vec_load_11[2];
                words[3] = _vec_load_11[3];
            }
            int i2 = tid_u;
            float low = __uint_as_float(words[0] << 16);
            float high = __uint_as_float(words[0] & 4294901760u);
            float low_1 = __uint_as_float(words[1] << 16);
            float high_2 = __uint_as_float(words[1] & 4294901760u);
            float low_3 = __uint_as_float(words[2] << 16);
            float high_4 = __uint_as_float(words[2] & 4294901760u);
            float low_5 = __uint_as_float(words[3] << 16);
            float high_6 = __uint_as_float(words[3] & 4294901760u);
            float _fabs_0 = fabsf(low);
            float amax = _fabs_0;
            float _fabs_1 = fabsf(high);
            float _max_36 = max_noftz(amax, _fabs_1);
            amax = _max_36;
            float _fabs_2 = fabsf(low_1);
            float _max_37 = max_noftz(amax, _fabs_2);
            amax = _max_37;
            float _fabs_3 = fabsf(high_2);
            float _max_38 = max_noftz(amax, _fabs_3);
            amax = _max_38;
            float _fabs_4 = fabsf(low_3);
            float _max_39 = max_noftz(amax, _fabs_4);
            amax = _max_39;
            float _fabs_5 = fabsf(high_4);
            float _max_40 = max_noftz(amax, _fabs_5);
            amax = _max_40;
            float _fabs_6 = fabsf(low_5);
            float _max_41 = max_noftz(amax, _fabs_6);
            amax = _max_41;
            float _fabs_7 = fabsf(high_6);
            float _max_42 = max_noftz(amax, _fabs_7);
            amax = _max_42;
            float _shfl_xor_0 = __shfl_xor_sync(0xFFFFFFFF, amax, 1);
            float _max_43 = max_noftz(amax, _shfl_xor_0);
            amax = _max_43;
            float _shfl_xor_1 = __shfl_xor_sync(0xFFFFFFFF, amax, 2);
            float _max_44 = max_noftz(amax, _shfl_xor_1);
            amax = _max_44;
            unsigned int bits_6 = __as_u32(amax * 0.0022321429569274187f);
            unsigned int exponent = bits_6 >> 23 & 255;
            unsigned int mantissa = bits_6 & 8388607;
            unsigned int bump = 0;
            if (mantissa != 0) {
                bump = 1;
            }
            if (exponent == 0 && mantissa <= 4194304) {
                bump = 0;
            }
            unsigned int result = exponent + bump;
            if (result > 254) {
                result = 254;
            }
            if (amax * 0.0022321429569274187f <= 0.0f) {
                result = 0;
            }
            float inv = 0.0f;
            if (result != 0) {
                int exponent_0 = 254 - (int)result;
                if (exponent_0 < 0) {
                    exponent_0 = 0;
                }
                inv = __uint_as_float((unsigned int)exponent_0 << 23);
            }
            float _min_15 = fminf(low * inv, 448.0f);
            float _max_45 = max_noftz(_min_15, -448.0f);
            float sa = _max_45;
            float _min_16 = fminf(high * inv, 448.0f);
            float _max_46 = max_noftz(_min_16, -448.0f);
            float sb = _max_46;
            uint16_t _e4m3x2_f32_0;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_0) : "f"(sb), "f"(sa));
            unsigned int word_3 = (unsigned int)_e4m3x2_f32_0;
            float _min_17 = fminf(low_1 * inv, 448.0f);
            float _max_47 = max_noftz(_min_17, -448.0f);
            float sa_7 = _max_47;
            float _min_18 = fminf(high_2 * inv, 448.0f);
            float _max_48 = max_noftz(_min_18, -448.0f);
            float sb_8 = _max_48;
            uint16_t _e4m3x2_f32_1;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_1) : "f"(sb_8), "f"(sa_7));
            unsigned int word_9 = (unsigned int)_e4m3x2_f32_1;
            float _min_19 = fminf(low_3 * inv, 448.0f);
            float _max_49 = max_noftz(_min_19, -448.0f);
            float sa_10 = _max_49;
            float _min_20 = fminf(high_4 * inv, 448.0f);
            float _max_50 = max_noftz(_min_20, -448.0f);
            float sb_11 = _max_50;
            uint16_t _e4m3x2_f32_2;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_2) : "f"(sb_11), "f"(sa_10));
            unsigned int word_12 = (unsigned int)_e4m3x2_f32_2;
            float _min_21 = fminf(low_5 * inv, 448.0f);
            float _max_51 = max_noftz(_min_21, -448.0f);
            float sa_13 = _max_51;
            float _min_22 = fminf(high_6 * inv, 448.0f);
            float _max_52 = max_noftz(_min_22, -448.0f);
            float sb_14 = _max_52;
            uint16_t _e4m3x2_f32_3;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_3) : "f"(sb_14), "f"(sa_13));
            unsigned int word_15 = (unsigned int)_e4m3x2_f32_3;
            unsigned int lo = word_3 | word_9 << 16;
            unsigned int hi = word_12 | word_15 << 16;
            unsigned int _shfl_xor_2 = __shfl_xor_sync(0xFFFFFFFF, lo, 1);
            unsigned int next_lo = _shfl_xor_2;
            unsigned int _shfl_xor_3 = __shfl_xor_sync(0xFFFFFFFF, hi, 1);
            unsigned int next_hi = _shfl_xor_3;
            unsigned int bits_16 = result << 23;
            if (result == 0) {
                bits_16 = 4194304;
            }
            float value_5 = __uint_as_float(bits_16);
            float scale = value_5;
            if (i2 < 192) {
                int row = i2 / 48;
                int column = rank_u / 2 * 384 + i2 % 48 * 8;
                int unit = column / 1024;
                int group = column % 1024 / 8;
                int code_byte = (unit * 4 + row) * 1040 + group * 8;
                int scale_byte = ((unit * 4 + row) * 32 + group / 4) * 4;
                if (lane_0_6 % 2 == 0) {
                    uint32_t _mapa_0;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mapa_0) : "r"(codes32_addr + (unsigned int)code_byte), "r"(odd_u));
                    uint32_t _mapa_1;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mapa_1) : "r"(x_full_addr), "r"(odd_u));
                    asm volatile(
                        "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                        :: "r"(_mapa_0), "r"(lo), "r"(hi), "r"(next_lo), "r"(next_hi), "r"(_mapa_1) : "memory");
                    uint32_t _mapa_2;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mapa_2) : "r"(codes32_addr + (unsigned int)code_byte), "r"(odd_u + 2));
                    uint32_t _mapa_3;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mapa_3) : "r"(x_full_addr), "r"(odd_u + 2));
                    asm volatile(
                        "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                        :: "r"(_mapa_2), "r"(lo), "r"(hi), "r"(next_lo), "r"(next_hi), "r"(_mapa_3) : "memory");
                    uint32_t _mapa_4;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mapa_4) : "r"(codes32_addr + (unsigned int)code_byte), "r"(odd_u + 4));
                    uint32_t _mapa_5;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mapa_5) : "r"(x_full_addr), "r"(odd_u + 4));
                    asm volatile(
                        "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                        :: "r"(_mapa_4), "r"(lo), "r"(hi), "r"(next_lo), "r"(next_hi), "r"(_mapa_5) : "memory");
                    uint32_t _mapa_6;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mapa_6) : "r"(codes32_addr + (unsigned int)code_byte), "r"(odd_u + 6));
                    uint32_t _mapa_7;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mapa_7) : "r"(x_full_addr), "r"(odd_u + 6));
                    asm volatile(
                        "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                        :: "r"(_mapa_6), "r"(lo), "r"(hi), "r"(next_lo), "r"(next_hi), "r"(_mapa_7) : "memory");
                    uint32_t _mapa_8;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mapa_8) : "r"(codes32_addr + (unsigned int)code_byte), "r"(odd_u + 8));
                    uint32_t _mapa_9;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mapa_9) : "r"(x_full_addr), "r"(odd_u + 8));
                    asm volatile(
                        "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                        :: "r"(_mapa_8), "r"(lo), "r"(hi), "r"(next_lo), "r"(next_hi), "r"(_mapa_9) : "memory");
                    uint32_t _mapa_10;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mapa_10) : "r"(codes32_addr + (unsigned int)code_byte), "r"(odd_u + 10));
                    uint32_t _mapa_11;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mapa_11) : "r"(x_full_addr), "r"(odd_u + 10));
                    asm volatile(
                        "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                        :: "r"(_mapa_10), "r"(lo), "r"(hi), "r"(next_lo), "r"(next_hi), "r"(_mapa_11) : "memory");
                    uint32_t _mapa_12;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mapa_12) : "r"(codes32_addr + (unsigned int)code_byte), "r"(odd_u + 12));
                    uint32_t _mapa_13;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mapa_13) : "r"(x_full_addr), "r"(odd_u + 12));
                    asm volatile(
                        "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                        :: "r"(_mapa_12), "r"(lo), "r"(hi), "r"(next_lo), "r"(next_hi), "r"(_mapa_13) : "memory");
                    uint32_t _mapa_14;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mapa_14) : "r"(codes32_addr + (unsigned int)code_byte), "r"(odd_u + 14));
                    uint32_t _mapa_15;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mapa_15) : "r"(x_full_addr), "r"(odd_u + 14));
                    asm volatile(
                        "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                        :: "r"(_mapa_14), "r"(lo), "r"(hi), "r"(next_lo), "r"(next_hi), "r"(_mapa_15) : "memory");
                }
                if (lane_0_6 % 4 == 0) {
                    uint32_t _mapa_16;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mapa_16) : "r"(x_scales_addr + (unsigned int)scale_byte), "r"(odd_u));
                    uint32_t _mapa_17;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mapa_17) : "r"(x_full_addr), "r"(odd_u));
                    asm volatile(
                        "st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];"
                        :: "r"(_mapa_16), "f"(scale), "r"(_mapa_17) : "memory");
                    uint32_t _mapa_18;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mapa_18) : "r"(x_scales_addr + (unsigned int)scale_byte), "r"(odd_u + 2));
                    uint32_t _mapa_19;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mapa_19) : "r"(x_full_addr), "r"(odd_u + 2));
                    asm volatile(
                        "st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];"
                        :: "r"(_mapa_18), "f"(scale), "r"(_mapa_19) : "memory");
                    uint32_t _mapa_20;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mapa_20) : "r"(x_scales_addr + (unsigned int)scale_byte), "r"(odd_u + 4));
                    uint32_t _mapa_21;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mapa_21) : "r"(x_full_addr), "r"(odd_u + 4));
                    asm volatile(
                        "st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];"
                        :: "r"(_mapa_20), "f"(scale), "r"(_mapa_21) : "memory");
                    uint32_t _mapa_22;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mapa_22) : "r"(x_scales_addr + (unsigned int)scale_byte), "r"(odd_u + 6));
                    uint32_t _mapa_23;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mapa_23) : "r"(x_full_addr), "r"(odd_u + 6));
                    asm volatile(
                        "st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];"
                        :: "r"(_mapa_22), "f"(scale), "r"(_mapa_23) : "memory");
                    uint32_t _mapa_24;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mapa_24) : "r"(x_scales_addr + (unsigned int)scale_byte), "r"(odd_u + 8));
                    uint32_t _mapa_25;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mapa_25) : "r"(x_full_addr), "r"(odd_u + 8));
                    asm volatile(
                        "st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];"
                        :: "r"(_mapa_24), "f"(scale), "r"(_mapa_25) : "memory");
                    uint32_t _mapa_26;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mapa_26) : "r"(x_scales_addr + (unsigned int)scale_byte), "r"(odd_u + 10));
                    uint32_t _mapa_27;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mapa_27) : "r"(x_full_addr), "r"(odd_u + 10));
                    asm volatile(
                        "st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];"
                        :: "r"(_mapa_26), "f"(scale), "r"(_mapa_27) : "memory");
                    uint32_t _mapa_28;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mapa_28) : "r"(x_scales_addr + (unsigned int)scale_byte), "r"(odd_u + 12));
                    uint32_t _mapa_29;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mapa_29) : "r"(x_full_addr), "r"(odd_u + 12));
                    asm volatile(
                        "st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];"
                        :: "r"(_mapa_28), "f"(scale), "r"(_mapa_29) : "memory");
                    uint32_t _mapa_30;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mapa_30) : "r"(x_scales_addr + (unsigned int)scale_byte), "r"(odd_u + 14));
                    uint32_t _mapa_31;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mapa_31) : "r"(x_full_addr), "r"(odd_u + 14));
                    asm volatile(
                        "st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];"
                        :: "r"(_mapa_30), "f"(scale), "r"(_mapa_31) : "memory");
                }
            }
            mbarrier_wait_cluster_hint(x_full_addr, 0, 10000000);
            mbarrier_wait(weights_full_addr, 0);
            int lane_17 = lane;
            int g = lane_17 / 4;
            int t = lane_17 % 4;
            int matrix_row = lane_17 % 8 + 8 * (lane_17 / 8 % 2);
            int matrix_half = lane_17 / 16;
            float d[64];
            unsigned int a_base = w_units_addr + (unsigned int)(warp_u / 2 * 16384) + (unsigned int)(matrix_row * 128) + (unsigned int)((2 * (2 * (warp_u % 2)) + matrix_half ^ matrix_row % 8) * 16);
            int b_word = (warp_u / 2 * 4 + g) * 260 + 8 * (2 * (warp_u % 2)) + t;
            unsigned int a[4];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                : "r"(a_base)
                : "memory");
            unsigned int b[2];
            b[0] = 0;
            b[1] = 0;
            if (g < 4) {
                b[0] = codes32[b_word];
                b[1] = codes32[b_word + 4];
            }
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
                : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
            unsigned int a_18[4];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(a_18[0]), "=r"(a_18[1]), "=r"(a_18[2]), "=r"(a_18[3])
                : "r"(a_base + 2048)
                : "memory");
            unsigned int b_19[2];
            b_19[0] = 0;
            b_19[1] = 0;
            if (g < 4) {
                b_19[0] = codes32[b_word + 32];
                b_19[1] = codes32[b_word + 32 + 4];
            }
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                : "=f"(d[4]), "=f"(d[(4) + 1]), "=f"(d[(4) + 2]), "=f"(d[(4) + 3])
                : "r"(a_18[0]), "r"(a_18[1]), "r"(a_18[2]), "r"(a_18[3]), "r"(b_19[0]), "r"(b_19[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
            unsigned int a_20[4];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(a_20[0]), "=r"(a_20[1]), "=r"(a_20[2]), "=r"(a_20[3])
                : "r"(a_base + 4096)
                : "memory");
            unsigned int b_21[2];
            b_21[0] = 0;
            b_21[1] = 0;
            if (g < 4) {
                b_21[0] = codes32[b_word + 64];
                b_21[1] = codes32[b_word + 64 + 4];
            }
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                : "=f"(d[8]), "=f"(d[(8) + 1]), "=f"(d[(8) + 2]), "=f"(d[(8) + 3])
                : "r"(a_20[0]), "r"(a_20[1]), "r"(a_20[2]), "r"(a_20[3]), "r"(b_21[0]), "r"(b_21[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
            unsigned int a_22[4];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(a_22[0]), "=r"(a_22[1]), "=r"(a_22[2]), "=r"(a_22[3])
                : "r"(a_base + 6144)
                : "memory");
            unsigned int b_23[2];
            b_23[0] = 0;
            b_23[1] = 0;
            if (g < 4) {
                b_23[0] = codes32[b_word + 96];
                b_23[1] = codes32[b_word + 96 + 4];
            }
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                : "=f"(d[12]), "=f"(d[(12) + 1]), "=f"(d[(12) + 2]), "=f"(d[(12) + 3])
                : "r"(a_22[0]), "r"(a_22[1]), "r"(a_22[2]), "r"(a_22[3]), "r"(b_23[0]), "r"(b_23[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
            unsigned int a_24[4];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(a_24[0]), "=r"(a_24[1]), "=r"(a_24[2]), "=r"(a_24[3])
                : "r"(a_base + 8192)
                : "memory");
            unsigned int b_25[2];
            b_25[0] = 0;
            b_25[1] = 0;
            if (g < 4) {
                b_25[0] = codes32[b_word + 128];
                b_25[1] = codes32[b_word + 128 + 4];
            }
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                : "=f"(d[16]), "=f"(d[(16) + 1]), "=f"(d[(16) + 2]), "=f"(d[(16) + 3])
                : "r"(a_24[0]), "r"(a_24[1]), "r"(a_24[2]), "r"(a_24[3]), "r"(b_25[0]), "r"(b_25[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
            unsigned int a_26[4];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(a_26[0]), "=r"(a_26[1]), "=r"(a_26[2]), "=r"(a_26[3])
                : "r"(a_base + 10240)
                : "memory");
            unsigned int b_27[2];
            b_27[0] = 0;
            b_27[1] = 0;
            if (g < 4) {
                b_27[0] = codes32[b_word + 160];
                b_27[1] = codes32[b_word + 160 + 4];
            }
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                : "=f"(d[20]), "=f"(d[(20) + 1]), "=f"(d[(20) + 2]), "=f"(d[(20) + 3])
                : "r"(a_26[0]), "r"(a_26[1]), "r"(a_26[2]), "r"(a_26[3]), "r"(b_27[0]), "r"(b_27[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
            unsigned int a_28[4];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(a_28[0]), "=r"(a_28[1]), "=r"(a_28[2]), "=r"(a_28[3])
                : "r"(a_base + 12288)
                : "memory");
            unsigned int b_29[2];
            b_29[0] = 0;
            b_29[1] = 0;
            if (g < 4) {
                b_29[0] = codes32[b_word + 192];
                b_29[1] = codes32[b_word + 192 + 4];
            }
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                : "=f"(d[24]), "=f"(d[(24) + 1]), "=f"(d[(24) + 2]), "=f"(d[(24) + 3])
                : "r"(a_28[0]), "r"(a_28[1]), "r"(a_28[2]), "r"(a_28[3]), "r"(b_29[0]), "r"(b_29[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
            unsigned int a_30[4];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(a_30[0]), "=r"(a_30[1]), "=r"(a_30[2]), "=r"(a_30[3])
                : "r"(a_base + 14336)
                : "memory");
            unsigned int b_31[2];
            b_31[0] = 0;
            b_31[1] = 0;
            if (g < 4) {
                b_31[0] = codes32[b_word + 224];
                b_31[1] = codes32[b_word + 224 + 4];
            }
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                : "=f"(d[28]), "=f"(d[(28) + 1]), "=f"(d[(28) + 2]), "=f"(d[(28) + 3])
                : "r"(a_30[0]), "r"(a_30[1]), "r"(a_30[2]), "r"(a_30[3]), "r"(b_31[0]), "r"(b_31[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
            unsigned int a_base_32 = w_units_addr + (unsigned int)(warp_u / 2 * 16384) + (unsigned int)(matrix_row * 128) + (unsigned int)((2 * (2 * (warp_u % 2) + 1) + matrix_half ^ matrix_row % 8) * 16);
            int b_word_33 = (warp_u / 2 * 4 + g) * 260 + 8 * (2 * (warp_u % 2) + 1) + t;
            unsigned int a_34[4];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(a_34[0]), "=r"(a_34[1]), "=r"(a_34[2]), "=r"(a_34[3])
                : "r"(a_base_32)
                : "memory");
            unsigned int b_35[2];
            b_35[0] = 0;
            b_35[1] = 0;
            if (g < 4) {
                b_35[0] = codes32[b_word_33];
                b_35[1] = codes32[b_word_33 + 4];
            }
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                : "=f"(d[32]), "=f"(d[(32) + 1]), "=f"(d[(32) + 2]), "=f"(d[(32) + 3])
                : "r"(a_34[0]), "r"(a_34[1]), "r"(a_34[2]), "r"(a_34[3]), "r"(b_35[0]), "r"(b_35[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
            unsigned int a_36[4];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(a_36[0]), "=r"(a_36[1]), "=r"(a_36[2]), "=r"(a_36[3])
                : "r"(a_base_32 + 2048)
                : "memory");
            unsigned int b_37[2];
            b_37[0] = 0;
            b_37[1] = 0;
            if (g < 4) {
                b_37[0] = codes32[b_word_33 + 32];
                b_37[1] = codes32[b_word_33 + 32 + 4];
            }
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                : "=f"(d[36]), "=f"(d[(36) + 1]), "=f"(d[(36) + 2]), "=f"(d[(36) + 3])
                : "r"(a_36[0]), "r"(a_36[1]), "r"(a_36[2]), "r"(a_36[3]), "r"(b_37[0]), "r"(b_37[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
            unsigned int a_38[4];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(a_38[0]), "=r"(a_38[1]), "=r"(a_38[2]), "=r"(a_38[3])
                : "r"(a_base_32 + 4096)
                : "memory");
            unsigned int b_39[2];
            b_39[0] = 0;
            b_39[1] = 0;
            if (g < 4) {
                b_39[0] = codes32[b_word_33 + 64];
                b_39[1] = codes32[b_word_33 + 64 + 4];
            }
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                : "=f"(d[40]), "=f"(d[(40) + 1]), "=f"(d[(40) + 2]), "=f"(d[(40) + 3])
                : "r"(a_38[0]), "r"(a_38[1]), "r"(a_38[2]), "r"(a_38[3]), "r"(b_39[0]), "r"(b_39[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
            unsigned int a_40[4];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(a_40[0]), "=r"(a_40[1]), "=r"(a_40[2]), "=r"(a_40[3])
                : "r"(a_base_32 + 6144)
                : "memory");
            unsigned int b_41[2];
            b_41[0] = 0;
            b_41[1] = 0;
            if (g < 4) {
                b_41[0] = codes32[b_word_33 + 96];
                b_41[1] = codes32[b_word_33 + 96 + 4];
            }
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                : "=f"(d[44]), "=f"(d[(44) + 1]), "=f"(d[(44) + 2]), "=f"(d[(44) + 3])
                : "r"(a_40[0]), "r"(a_40[1]), "r"(a_40[2]), "r"(a_40[3]), "r"(b_41[0]), "r"(b_41[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
            unsigned int a_42[4];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(a_42[0]), "=r"(a_42[1]), "=r"(a_42[2]), "=r"(a_42[3])
                : "r"(a_base_32 + 8192)
                : "memory");
            unsigned int b_43[2];
            b_43[0] = 0;
            b_43[1] = 0;
            if (g < 4) {
                b_43[0] = codes32[b_word_33 + 128];
                b_43[1] = codes32[b_word_33 + 128 + 4];
            }
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                : "=f"(d[48]), "=f"(d[(48) + 1]), "=f"(d[(48) + 2]), "=f"(d[(48) + 3])
                : "r"(a_42[0]), "r"(a_42[1]), "r"(a_42[2]), "r"(a_42[3]), "r"(b_43[0]), "r"(b_43[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
            unsigned int a_44[4];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(a_44[0]), "=r"(a_44[1]), "=r"(a_44[2]), "=r"(a_44[3])
                : "r"(a_base_32 + 10240)
                : "memory");
            unsigned int b_45[2];
            b_45[0] = 0;
            b_45[1] = 0;
            if (g < 4) {
                b_45[0] = codes32[b_word_33 + 160];
                b_45[1] = codes32[b_word_33 + 160 + 4];
            }
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                : "=f"(d[52]), "=f"(d[(52) + 1]), "=f"(d[(52) + 2]), "=f"(d[(52) + 3])
                : "r"(a_44[0]), "r"(a_44[1]), "r"(a_44[2]), "r"(a_44[3]), "r"(b_45[0]), "r"(b_45[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
            unsigned int a_46[4];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(a_46[0]), "=r"(a_46[1]), "=r"(a_46[2]), "=r"(a_46[3])
                : "r"(a_base_32 + 12288)
                : "memory");
            unsigned int b_47[2];
            b_47[0] = 0;
            b_47[1] = 0;
            if (g < 4) {
                b_47[0] = codes32[b_word_33 + 192];
                b_47[1] = codes32[b_word_33 + 192 + 4];
            }
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                : "=f"(d[56]), "=f"(d[(56) + 1]), "=f"(d[(56) + 2]), "=f"(d[(56) + 3])
                : "r"(a_46[0]), "r"(a_46[1]), "r"(a_46[2]), "r"(a_46[3]), "r"(b_47[0]), "r"(b_47[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
            unsigned int a_48[4];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(a_48[0]), "=r"(a_48[1]), "=r"(a_48[2]), "=r"(a_48[3])
                : "r"(a_base_32 + 14336)
                : "memory");
            unsigned int b_49[2];
            b_49[0] = 0;
            b_49[1] = 0;
            if (g < 4) {
                b_49[0] = codes32[b_word_33 + 224];
                b_49[1] = codes32[b_word_33 + 224 + 4];
            }
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                : "=f"(d[60]), "=f"(d[(60) + 1]), "=f"(d[(60) + 2]), "=f"(d[(60) + 3])
                : "r"(a_48[0]), "r"(a_48[1]), "r"(a_48[2]), "r"(a_48[3]), "r"(b_49[0]), "r"(b_49[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
            int s_lo = g * 96 + warp_u / 2 * 32 + 2 * (warp_u % 2);
            int x_lo = (warp_u / 2 * 4 + 2 * t) * 32 + 2 * (warp_u % 2);
            float acc[4];
            acc[0] = 0.0f;
            acc[1] = 0.0f;
            acc[2] = 0.0f;
            acc[3] = 0.0f;
            uint8_t byte_lo = w_scales[s_lo];
            uint8_t byte_hi = w_scales[s_lo + 768];
            unsigned int bits_50 = (unsigned int)byte_lo << 23;
            if ((unsigned int)byte_lo == 0) {
                bits_50 = 4194304;
            }
            float value_51 = __uint_as_float(bits_50);
            unsigned int bits_52 = (unsigned int)byte_hi << 23;
            if ((unsigned int)byte_hi == 0) {
                bits_52 = 4194304;
            }
            float value_53 = __uint_as_float(bits_52);
            float x0 = 0.0f;
            float x1 = 0.0f;
            if (2 * t < 4) {
                x0 = x_scales[x_lo];
            }
            if (2 * t + 1 < 4) {
                x1 = x_scales[x_lo + 32];
            }
            float _fma_0 = __fmaf_rn(d[0], value_51 * x0, acc[0]);
            acc[0] = _fma_0;
            float _fma_1 = __fmaf_rn(d[1], value_51 * x1, acc[1]);
            acc[1] = _fma_1;
            float _fma_2 = __fmaf_rn(d[2], value_53 * x0, acc[2]);
            acc[2] = _fma_2;
            float _fma_3 = __fmaf_rn(d[3], value_53 * x1, acc[3]);
            acc[3] = _fma_3;
            uint8_t byte_lo_54 = w_scales[s_lo + 4];
            uint8_t byte_hi_55 = w_scales[s_lo + 768 + 4];
            unsigned int bits_56 = (unsigned int)byte_lo_54 << 23;
            if ((unsigned int)byte_lo_54 == 0) {
                bits_56 = 4194304;
            }
            float value_57 = __uint_as_float(bits_56);
            unsigned int bits_58 = (unsigned int)byte_hi_55 << 23;
            if ((unsigned int)byte_hi_55 == 0) {
                bits_58 = 4194304;
            }
            float value_59 = __uint_as_float(bits_58);
            float x0_60 = 0.0f;
            float x1_61 = 0.0f;
            if (2 * t < 4) {
                x0_60 = x_scales[x_lo + 4];
            }
            if (2 * t + 1 < 4) {
                x1_61 = x_scales[x_lo + 32 + 4];
            }
            float _fma_4 = __fmaf_rn(d[4], value_57 * x0_60, acc[0]);
            acc[0] = _fma_4;
            float _fma_5 = __fmaf_rn(d[5], value_57 * x1_61, acc[1]);
            acc[1] = _fma_5;
            float _fma_6 = __fmaf_rn(d[6], value_59 * x0_60, acc[2]);
            acc[2] = _fma_6;
            float _fma_7 = __fmaf_rn(d[7], value_59 * x1_61, acc[3]);
            acc[3] = _fma_7;
            uint8_t byte_lo_62 = w_scales[s_lo + 8];
            uint8_t byte_hi_63 = w_scales[s_lo + 768 + 8];
            unsigned int bits_64 = (unsigned int)byte_lo_62 << 23;
            if ((unsigned int)byte_lo_62 == 0) {
                bits_64 = 4194304;
            }
            float value_65 = __uint_as_float(bits_64);
            unsigned int bits_66 = (unsigned int)byte_hi_63 << 23;
            if ((unsigned int)byte_hi_63 == 0) {
                bits_66 = 4194304;
            }
            float value_67 = __uint_as_float(bits_66);
            float x0_68 = 0.0f;
            float x1_69 = 0.0f;
            if (2 * t < 4) {
                x0_68 = x_scales[x_lo + 8];
            }
            if (2 * t + 1 < 4) {
                x1_69 = x_scales[x_lo + 32 + 8];
            }
            float _fma_8 = __fmaf_rn(d[8], value_65 * x0_68, acc[0]);
            acc[0] = _fma_8;
            float _fma_9 = __fmaf_rn(d[9], value_65 * x1_69, acc[1]);
            acc[1] = _fma_9;
            float _fma_10 = __fmaf_rn(d[10], value_67 * x0_68, acc[2]);
            acc[2] = _fma_10;
            float _fma_11 = __fmaf_rn(d[11], value_67 * x1_69, acc[3]);
            acc[3] = _fma_11;
            uint8_t byte_lo_70 = w_scales[s_lo + 12];
            uint8_t byte_hi_71 = w_scales[s_lo + 768 + 12];
            unsigned int bits_72 = (unsigned int)byte_lo_70 << 23;
            if ((unsigned int)byte_lo_70 == 0) {
                bits_72 = 4194304;
            }
            float value_73 = __uint_as_float(bits_72);
            unsigned int bits_74 = (unsigned int)byte_hi_71 << 23;
            if ((unsigned int)byte_hi_71 == 0) {
                bits_74 = 4194304;
            }
            float value_75 = __uint_as_float(bits_74);
            float x0_76 = 0.0f;
            float x1_77 = 0.0f;
            if (2 * t < 4) {
                x0_76 = x_scales[x_lo + 12];
            }
            if (2 * t + 1 < 4) {
                x1_77 = x_scales[x_lo + 32 + 12];
            }
            float _fma_12 = __fmaf_rn(d[12], value_73 * x0_76, acc[0]);
            acc[0] = _fma_12;
            float _fma_13 = __fmaf_rn(d[13], value_73 * x1_77, acc[1]);
            acc[1] = _fma_13;
            float _fma_14 = __fmaf_rn(d[14], value_75 * x0_76, acc[2]);
            acc[2] = _fma_14;
            float _fma_15 = __fmaf_rn(d[15], value_75 * x1_77, acc[3]);
            acc[3] = _fma_15;
            uint8_t byte_lo_78 = w_scales[s_lo + 16];
            uint8_t byte_hi_79 = w_scales[s_lo + 768 + 16];
            unsigned int bits_80 = (unsigned int)byte_lo_78 << 23;
            if ((unsigned int)byte_lo_78 == 0) {
                bits_80 = 4194304;
            }
            float value_81 = __uint_as_float(bits_80);
            unsigned int bits_82 = (unsigned int)byte_hi_79 << 23;
            if ((unsigned int)byte_hi_79 == 0) {
                bits_82 = 4194304;
            }
            float value_83 = __uint_as_float(bits_82);
            float x0_84 = 0.0f;
            float x1_85 = 0.0f;
            if (2 * t < 4) {
                x0_84 = x_scales[x_lo + 16];
            }
            if (2 * t + 1 < 4) {
                x1_85 = x_scales[x_lo + 32 + 16];
            }
            float _fma_16 = __fmaf_rn(d[16], value_81 * x0_84, acc[0]);
            acc[0] = _fma_16;
            float _fma_17 = __fmaf_rn(d[17], value_81 * x1_85, acc[1]);
            acc[1] = _fma_17;
            float _fma_18 = __fmaf_rn(d[18], value_83 * x0_84, acc[2]);
            acc[2] = _fma_18;
            float _fma_19 = __fmaf_rn(d[19], value_83 * x1_85, acc[3]);
            acc[3] = _fma_19;
            uint8_t byte_lo_86 = w_scales[s_lo + 20];
            uint8_t byte_hi_87 = w_scales[s_lo + 768 + 20];
            unsigned int bits_88 = (unsigned int)byte_lo_86 << 23;
            if ((unsigned int)byte_lo_86 == 0) {
                bits_88 = 4194304;
            }
            float value_89 = __uint_as_float(bits_88);
            unsigned int bits_90 = (unsigned int)byte_hi_87 << 23;
            if ((unsigned int)byte_hi_87 == 0) {
                bits_90 = 4194304;
            }
            float value_91 = __uint_as_float(bits_90);
            float x0_92 = 0.0f;
            float x1_93 = 0.0f;
            if (2 * t < 4) {
                x0_92 = x_scales[x_lo + 20];
            }
            if (2 * t + 1 < 4) {
                x1_93 = x_scales[x_lo + 32 + 20];
            }
            float _fma_20 = __fmaf_rn(d[20], value_89 * x0_92, acc[0]);
            acc[0] = _fma_20;
            float _fma_21 = __fmaf_rn(d[21], value_89 * x1_93, acc[1]);
            acc[1] = _fma_21;
            float _fma_22 = __fmaf_rn(d[22], value_91 * x0_92, acc[2]);
            acc[2] = _fma_22;
            float _fma_23 = __fmaf_rn(d[23], value_91 * x1_93, acc[3]);
            acc[3] = _fma_23;
            uint8_t byte_lo_94 = w_scales[s_lo + 24];
            uint8_t byte_hi_95 = w_scales[s_lo + 768 + 24];
            unsigned int bits_96 = (unsigned int)byte_lo_94 << 23;
            if ((unsigned int)byte_lo_94 == 0) {
                bits_96 = 4194304;
            }
            float value_97 = __uint_as_float(bits_96);
            unsigned int bits_98 = (unsigned int)byte_hi_95 << 23;
            if ((unsigned int)byte_hi_95 == 0) {
                bits_98 = 4194304;
            }
            float value_99 = __uint_as_float(bits_98);
            float x0_100 = 0.0f;
            float x1_101 = 0.0f;
            if (2 * t < 4) {
                x0_100 = x_scales[x_lo + 24];
            }
            if (2 * t + 1 < 4) {
                x1_101 = x_scales[x_lo + 32 + 24];
            }
            float _fma_24 = __fmaf_rn(d[24], value_97 * x0_100, acc[0]);
            acc[0] = _fma_24;
            float _fma_25 = __fmaf_rn(d[25], value_97 * x1_101, acc[1]);
            acc[1] = _fma_25;
            float _fma_26 = __fmaf_rn(d[26], value_99 * x0_100, acc[2]);
            acc[2] = _fma_26;
            float _fma_27 = __fmaf_rn(d[27], value_99 * x1_101, acc[3]);
            acc[3] = _fma_27;
            uint8_t byte_lo_102 = w_scales[s_lo + 28];
            uint8_t byte_hi_103 = w_scales[s_lo + 768 + 28];
            unsigned int bits_104 = (unsigned int)byte_lo_102 << 23;
            if ((unsigned int)byte_lo_102 == 0) {
                bits_104 = 4194304;
            }
            float value_105 = __uint_as_float(bits_104);
            unsigned int bits_106 = (unsigned int)byte_hi_103 << 23;
            if ((unsigned int)byte_hi_103 == 0) {
                bits_106 = 4194304;
            }
            float value_107 = __uint_as_float(bits_106);
            float x0_108 = 0.0f;
            float x1_109 = 0.0f;
            if (2 * t < 4) {
                x0_108 = x_scales[x_lo + 28];
            }
            if (2 * t + 1 < 4) {
                x1_109 = x_scales[x_lo + 32 + 28];
            }
            float _fma_28 = __fmaf_rn(d[28], value_105 * x0_108, acc[0]);
            acc[0] = _fma_28;
            float _fma_29 = __fmaf_rn(d[29], value_105 * x1_109, acc[1]);
            acc[1] = _fma_29;
            float _fma_30 = __fmaf_rn(d[30], value_107 * x0_108, acc[2]);
            acc[2] = _fma_30;
            float _fma_31 = __fmaf_rn(d[31], value_107 * x1_109, acc[3]);
            acc[3] = _fma_31;
            int base_10 = ((warp_u / 2 * 4 + 2 * (warp_u % 2)) * 32 + lane_17) * 4;
            partial[base_10] = acc[0];
            partial[base_10 + 1] = acc[1];
            partial[base_10 + 2] = acc[2];
            partial[base_10 + 3] = acc[3];
            int s_lo_110 = g * 96 + warp_u / 2 * 32 + (2 * (warp_u % 2) + 1);
            int x_lo_111 = (warp_u / 2 * 4 + 2 * t) * 32 + (2 * (warp_u % 2) + 1);
            float acc_112[4];
            acc_112[0] = 0.0f;
            acc_112[1] = 0.0f;
            acc_112[2] = 0.0f;
            acc_112[3] = 0.0f;
            uint8_t byte_lo_113 = w_scales[s_lo_110];
            uint8_t byte_hi_114 = w_scales[s_lo_110 + 768];
            unsigned int bits_115 = (unsigned int)byte_lo_113 << 23;
            if ((unsigned int)byte_lo_113 == 0) {
                bits_115 = 4194304;
            }
            float value_116 = __uint_as_float(bits_115);
            unsigned int bits_117 = (unsigned int)byte_hi_114 << 23;
            if ((unsigned int)byte_hi_114 == 0) {
                bits_117 = 4194304;
            }
            float value_118 = __uint_as_float(bits_117);
            float x0_119 = 0.0f;
            float x1_120 = 0.0f;
            if (2 * t < 4) {
                x0_119 = x_scales[x_lo_111];
            }
            if (2 * t + 1 < 4) {
                x1_120 = x_scales[x_lo_111 + 32];
            }
            float _fma_32 = __fmaf_rn(d[32], value_116 * x0_119, acc_112[0]);
            acc_112[0] = _fma_32;
            float _fma_33 = __fmaf_rn(d[33], value_116 * x1_120, acc_112[1]);
            acc_112[1] = _fma_33;
            float _fma_34 = __fmaf_rn(d[34], value_118 * x0_119, acc_112[2]);
            acc_112[2] = _fma_34;
            float _fma_35 = __fmaf_rn(d[35], value_118 * x1_120, acc_112[3]);
            acc_112[3] = _fma_35;
            uint8_t byte_lo_121 = w_scales[s_lo_110 + 4];
            uint8_t byte_hi_122 = w_scales[s_lo_110 + 768 + 4];
            unsigned int bits_123 = (unsigned int)byte_lo_121 << 23;
            if ((unsigned int)byte_lo_121 == 0) {
                bits_123 = 4194304;
            }
            float value_124 = __uint_as_float(bits_123);
            unsigned int bits_125 = (unsigned int)byte_hi_122 << 23;
            if ((unsigned int)byte_hi_122 == 0) {
                bits_125 = 4194304;
            }
            float value_126 = __uint_as_float(bits_125);
            float x0_127 = 0.0f;
            float x1_128 = 0.0f;
            if (2 * t < 4) {
                x0_127 = x_scales[x_lo_111 + 4];
            }
            if (2 * t + 1 < 4) {
                x1_128 = x_scales[x_lo_111 + 32 + 4];
            }
            float _fma_36 = __fmaf_rn(d[36], value_124 * x0_127, acc_112[0]);
            acc_112[0] = _fma_36;
            float _fma_37 = __fmaf_rn(d[37], value_124 * x1_128, acc_112[1]);
            acc_112[1] = _fma_37;
            float _fma_38 = __fmaf_rn(d[38], value_126 * x0_127, acc_112[2]);
            acc_112[2] = _fma_38;
            float _fma_39 = __fmaf_rn(d[39], value_126 * x1_128, acc_112[3]);
            acc_112[3] = _fma_39;
            uint8_t byte_lo_129 = w_scales[s_lo_110 + 8];
            uint8_t byte_hi_130 = w_scales[s_lo_110 + 768 + 8];
            unsigned int bits_131 = (unsigned int)byte_lo_129 << 23;
            if ((unsigned int)byte_lo_129 == 0) {
                bits_131 = 4194304;
            }
            float value_132 = __uint_as_float(bits_131);
            unsigned int bits_133 = (unsigned int)byte_hi_130 << 23;
            if ((unsigned int)byte_hi_130 == 0) {
                bits_133 = 4194304;
            }
            float value_134 = __uint_as_float(bits_133);
            float x0_135 = 0.0f;
            float x1_136 = 0.0f;
            if (2 * t < 4) {
                x0_135 = x_scales[x_lo_111 + 8];
            }
            if (2 * t + 1 < 4) {
                x1_136 = x_scales[x_lo_111 + 32 + 8];
            }
            float _fma_40 = __fmaf_rn(d[40], value_132 * x0_135, acc_112[0]);
            acc_112[0] = _fma_40;
            float _fma_41 = __fmaf_rn(d[41], value_132 * x1_136, acc_112[1]);
            acc_112[1] = _fma_41;
            float _fma_42 = __fmaf_rn(d[42], value_134 * x0_135, acc_112[2]);
            acc_112[2] = _fma_42;
            float _fma_43 = __fmaf_rn(d[43], value_134 * x1_136, acc_112[3]);
            acc_112[3] = _fma_43;
            uint8_t byte_lo_137 = w_scales[s_lo_110 + 12];
            uint8_t byte_hi_138 = w_scales[s_lo_110 + 768 + 12];
            unsigned int bits_139 = (unsigned int)byte_lo_137 << 23;
            if ((unsigned int)byte_lo_137 == 0) {
                bits_139 = 4194304;
            }
            float value_140 = __uint_as_float(bits_139);
            unsigned int bits_141 = (unsigned int)byte_hi_138 << 23;
            if ((unsigned int)byte_hi_138 == 0) {
                bits_141 = 4194304;
            }
            float value_142 = __uint_as_float(bits_141);
            float x0_143 = 0.0f;
            float x1_144 = 0.0f;
            if (2 * t < 4) {
                x0_143 = x_scales[x_lo_111 + 12];
            }
            if (2 * t + 1 < 4) {
                x1_144 = x_scales[x_lo_111 + 32 + 12];
            }
            float _fma_44 = __fmaf_rn(d[44], value_140 * x0_143, acc_112[0]);
            acc_112[0] = _fma_44;
            float _fma_45 = __fmaf_rn(d[45], value_140 * x1_144, acc_112[1]);
            acc_112[1] = _fma_45;
            float _fma_46 = __fmaf_rn(d[46], value_142 * x0_143, acc_112[2]);
            acc_112[2] = _fma_46;
            float _fma_47 = __fmaf_rn(d[47], value_142 * x1_144, acc_112[3]);
            acc_112[3] = _fma_47;
            uint8_t byte_lo_145 = w_scales[s_lo_110 + 16];
            uint8_t byte_hi_146 = w_scales[s_lo_110 + 768 + 16];
            unsigned int bits_147 = (unsigned int)byte_lo_145 << 23;
            if ((unsigned int)byte_lo_145 == 0) {
                bits_147 = 4194304;
            }
            float value_148 = __uint_as_float(bits_147);
            unsigned int bits_149 = (unsigned int)byte_hi_146 << 23;
            if ((unsigned int)byte_hi_146 == 0) {
                bits_149 = 4194304;
            }
            float value_150 = __uint_as_float(bits_149);
            float x0_151 = 0.0f;
            float x1_152 = 0.0f;
            if (2 * t < 4) {
                x0_151 = x_scales[x_lo_111 + 16];
            }
            if (2 * t + 1 < 4) {
                x1_152 = x_scales[x_lo_111 + 32 + 16];
            }
            float _fma_48 = __fmaf_rn(d[48], value_148 * x0_151, acc_112[0]);
            acc_112[0] = _fma_48;
            float _fma_49 = __fmaf_rn(d[49], value_148 * x1_152, acc_112[1]);
            acc_112[1] = _fma_49;
            float _fma_50 = __fmaf_rn(d[50], value_150 * x0_151, acc_112[2]);
            acc_112[2] = _fma_50;
            float _fma_51 = __fmaf_rn(d[51], value_150 * x1_152, acc_112[3]);
            acc_112[3] = _fma_51;
            uint8_t byte_lo_153 = w_scales[s_lo_110 + 20];
            uint8_t byte_hi_154 = w_scales[s_lo_110 + 768 + 20];
            unsigned int bits_155 = (unsigned int)byte_lo_153 << 23;
            if ((unsigned int)byte_lo_153 == 0) {
                bits_155 = 4194304;
            }
            float value_156 = __uint_as_float(bits_155);
            unsigned int bits_157 = (unsigned int)byte_hi_154 << 23;
            if ((unsigned int)byte_hi_154 == 0) {
                bits_157 = 4194304;
            }
            float value_158 = __uint_as_float(bits_157);
            float x0_159 = 0.0f;
            float x1_160 = 0.0f;
            if (2 * t < 4) {
                x0_159 = x_scales[x_lo_111 + 20];
            }
            if (2 * t + 1 < 4) {
                x1_160 = x_scales[x_lo_111 + 32 + 20];
            }
            float _fma_52 = __fmaf_rn(d[52], value_156 * x0_159, acc_112[0]);
            acc_112[0] = _fma_52;
            float _fma_53 = __fmaf_rn(d[53], value_156 * x1_160, acc_112[1]);
            acc_112[1] = _fma_53;
            float _fma_54 = __fmaf_rn(d[54], value_158 * x0_159, acc_112[2]);
            acc_112[2] = _fma_54;
            float _fma_55 = __fmaf_rn(d[55], value_158 * x1_160, acc_112[3]);
            acc_112[3] = _fma_55;
            uint8_t byte_lo_161 = w_scales[s_lo_110 + 24];
            uint8_t byte_hi_162 = w_scales[s_lo_110 + 768 + 24];
            unsigned int bits_163 = (unsigned int)byte_lo_161 << 23;
            if ((unsigned int)byte_lo_161 == 0) {
                bits_163 = 4194304;
            }
            float value_164 = __uint_as_float(bits_163);
            unsigned int bits_165 = (unsigned int)byte_hi_162 << 23;
            if ((unsigned int)byte_hi_162 == 0) {
                bits_165 = 4194304;
            }
            float value_166 = __uint_as_float(bits_165);
            float x0_167 = 0.0f;
            float x1_168 = 0.0f;
            if (2 * t < 4) {
                x0_167 = x_scales[x_lo_111 + 24];
            }
            if (2 * t + 1 < 4) {
                x1_168 = x_scales[x_lo_111 + 32 + 24];
            }
            float _fma_56 = __fmaf_rn(d[56], value_164 * x0_167, acc_112[0]);
            acc_112[0] = _fma_56;
            float _fma_57 = __fmaf_rn(d[57], value_164 * x1_168, acc_112[1]);
            acc_112[1] = _fma_57;
            float _fma_58 = __fmaf_rn(d[58], value_166 * x0_167, acc_112[2]);
            acc_112[2] = _fma_58;
            float _fma_59 = __fmaf_rn(d[59], value_166 * x1_168, acc_112[3]);
            acc_112[3] = _fma_59;
            uint8_t byte_lo_169 = w_scales[s_lo_110 + 28];
            uint8_t byte_hi_170 = w_scales[s_lo_110 + 768 + 28];
            unsigned int bits_171 = (unsigned int)byte_lo_169 << 23;
            if ((unsigned int)byte_lo_169 == 0) {
                bits_171 = 4194304;
            }
            float value_172 = __uint_as_float(bits_171);
            unsigned int bits_173 = (unsigned int)byte_hi_170 << 23;
            if ((unsigned int)byte_hi_170 == 0) {
                bits_173 = 4194304;
            }
            float value_174 = __uint_as_float(bits_173);
            float x0_175 = 0.0f;
            float x1_176 = 0.0f;
            if (2 * t < 4) {
                x0_175 = x_scales[x_lo_111 + 28];
            }
            if (2 * t + 1 < 4) {
                x1_176 = x_scales[x_lo_111 + 32 + 28];
            }
            float _fma_60 = __fmaf_rn(d[60], value_172 * x0_175, acc_112[0]);
            acc_112[0] = _fma_60;
            float _fma_61 = __fmaf_rn(d[61], value_172 * x1_176, acc_112[1]);
            acc_112[1] = _fma_61;
            float _fma_62 = __fmaf_rn(d[62], value_174 * x0_175, acc_112[2]);
            acc_112[2] = _fma_62;
            float _fma_63 = __fmaf_rn(d[63], value_174 * x1_176, acc_112[3]);
            acc_112[3] = _fma_63;
            int base_177 = ((warp_u / 2 * 4 + (2 * (warp_u % 2) + 1)) * 32 + lane_17) * 4;
            partial[base_177] = acc_112[0];
            partial[base_177 + 1] = acc_112[1];
            partial[base_177 + 2] = acc_112[2];
            partial[base_177 + 3] = acc_112[3];
            asm volatile("barrier.sync 11, 192;" ::: "memory");
            if (odd_u == 1) {
                if (tid_u < 192) {
                    int u = tid_u / 64;
                    int rem = tid_u % 64;
                    int lane_s_1 = rem % 16 % 8 * 4 + rem / 16 / 2;
                    int element = rem % 16 / 8 * 2 + rem / 16 % 2;
                    float total_1 = partial[(u * 4 * 32 + lane_s_1) * 4 + element];
                    total_1 = total_1 + partial[((u * 4 + 1) * 32 + lane_s_1) * 4 + element];
                    total_1 = total_1 + partial[((u * 4 + 2) * 32 + lane_s_1) * 4 + element];
                    total_1 = total_1 + partial[((u * 4 + 3) * 32 + lane_s_1) * 4 + element];
                    uint32_t _mapa_32;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mapa_32) : "r"(slots_addr + (unsigned int)(tid_u * 4)), "r"(rank_u - 1));
                    uint32_t _mapa_33;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mapa_33) : "r"(slots_full_addr), "r"(rank_u - 1));
                    asm volatile(
                        "st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];"
                        :: "r"(_mapa_32), "f"(total_1), "r"(_mapa_33) : "memory");
                }
            }
            if (odd_u == 0) {
                if (tid_u < 64) {
                    int m_g = tid_u % 16;
                    int _min_23 = ((tid_u / 16) < (3) ? (tid_u / 16) : (3));
                    int j_g = _min_23;
                    int lane_s_2 = m_g % 8 * 4 + j_g / 2;
                    int element_1 = m_g / 8 * 2 + j_g % 2;
                    float total_2 = partial[lane_s_2 * 4 + element_1];
                    total_2 = total_2 + partial[(32 + lane_s_2) * 4 + element_1];
                    total_2 = total_2 + partial[(64 + lane_s_2) * 4 + element_1];
                    total_2 = total_2 + partial[(96 + lane_s_2) * 4 + element_1];
                    float total_0 = total_2;
                    int lane_s_1_1 = m_g % 8 * 4 + j_g / 2;
                    int element_2 = m_g / 8 * 2 + j_g % 2;
                    float total_3 = partial[(128 + lane_s_1_1) * 4 + element_2];
                    total_3 = total_3 + partial[(160 + lane_s_1_1) * 4 + element_2];
                    total_3 = total_3 + partial[(192 + lane_s_1_1) * 4 + element_2];
                    total_3 = total_3 + partial[(224 + lane_s_1_1) * 4 + element_2];
                    total_0 = total_0 + total_3;
                    int lane_s_4 = m_g % 8 * 4 + j_g / 2;
                    int element_5 = m_g / 8 * 2 + j_g % 2;
                    float total_6 = partial[(256 + lane_s_4) * 4 + element_5];
                    total_6 = total_6 + partial[(288 + lane_s_4) * 4 + element_5];
                    total_6 = total_6 + partial[(320 + lane_s_4) * 4 + element_5];
                    total_6 = total_6 + partial[(352 + lane_s_4) * 4 + element_5];
                    total_0 = total_0 + total_6;
                    mbarrier_wait_cluster_hint(slots_full_addr, 0, 10000000);
                    total_0 = total_0 + slots[j_g * 16 + m_g];
                    total_0 = total_0 + slots[64 + j_g * 16 + m_g];
                    total_0 = total_0 + slots[128 + j_g * 16 + m_g];
                    float _shfl_xor_4 = __shfl_xor_sync(0xFFFFFFFF, total_0, 1);
                    float other_g = _shfl_xor_4;
                    if (m_g % 2 == 0 && tid_u < 64) {
                        __nv_bfloat162 _bf16x2_0 = __float22bfloat162_rn(make_float2(total_0, other_g));
                        unsigned int packed_g = __as_u32(_bf16x2_0);
                        int word_g = j_g * 64 + tile_u * 8 + m_g / 2;
                        uint32_t _mapa_34;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_34) : "r"(gather_addr + (unsigned int)(word_g * 4)), "r"(0));
                        uint32_t _mapa_35;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_35) : "r"(head_full_addr), "r"(0));
                        asm volatile(
                            "st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];"
                            :: "r"(_mapa_34), "r"(packed_g), "r"(_mapa_35) : "memory");
                    }
                }
            }
            unsigned long long address_4 = (unsigned long long)Flags;
            unsigned long long pad_4 = 8192 - (address_4 & 8191) & 8191;
            int base_u = (int)(pad_4 >> 2);
            if (cluster_u == 0) {
                if (rank_u == 0) {
                    mbarrier_wait_cluster_hint(head_full_addr, 0, 10000000);
                    if (warp_u < 4) {
                        float x_iq[4];
                        int lane_1_1 = lane;
                        unsigned int low_2 = gather[warp_u * 64 + 2 * lane_1_1];
                        unsigned int high_3 = gather[warp_u * 64 + 2 * lane_1_1 + 1];
                        x_iq[0] = __uint_as_float(low_2 << 16);
                        x_iq[1] = __uint_as_float(low_2 & 4294901760u);
                        x_iq[2] = __uint_as_float(high_3 << 16);
                        x_iq[3] = __uint_as_float(high_3 & 4294901760u);
                        float sumsq = x_iq[0] * x_iq[0];
                        float _fma_64 = __fmaf_rn(x_iq[1], x_iq[1], sumsq);
                        sumsq = _fma_64;
                        float _fma_65 = __fmaf_rn(x_iq[2], x_iq[2], sumsq);
                        sumsq = _fma_65;
                        float _fma_66 = __fmaf_rn(x_iq[3], x_iq[3], sumsq);
                        sumsq = _fma_66;
                        float _shfl_xor_5 = __shfl_xor_sync(0xFFFFFFFF, sumsq, 16);
                        sumsq = sumsq + _shfl_xor_5;
                        float _shfl_xor_6 = __shfl_xor_sync(0xFFFFFFFF, sumsq, 8);
                        sumsq = sumsq + _shfl_xor_6;
                        float _shfl_xor_7 = __shfl_xor_sync(0xFFFFFFFF, sumsq, 4);
                        sumsq = sumsq + _shfl_xor_7;
                        float _shfl_xor_8 = __shfl_xor_sync(0xFFFFFFFF, sumsq, 2);
                        sumsq = sumsq + _shfl_xor_8;
                        float _shfl_xor_9 = __shfl_xor_sync(0xFFFFFFFF, sumsq, 1);
                        sumsq = sumsq + _shfl_xor_9;
                        float _fdiv_rn_0 = __fdiv_rn(sumsq, 128.0f);
                        float mean = _fdiv_rn_0;
                        float _rsqrt_0 = rsqrtf(mean + 1e-06f);
                        float rms = _rsqrt_0;
                        #pragma unroll
                        for (int i_3 = 0; i_3 < 4; i_3++) {
                            x_iq[i_3] = x_iq[i_3] * rms * ga_u[i_3];
                        }
                        int lane_4 = lane;
                        float partner[4];
                        #pragma unroll
                        for (int i_4 = 0; i_4 < 4; i_4++) {
                            float _shfl_xor_10 = __shfl_xor_sync(0xFFFFFFFF, x_iq[i_4], 8);
                            partner[i_4] = _shfl_xor_10;
                        }
                        if (lane_4 < 16 && apply_u != 0) {
                            if (lane_4 < 8) {
                                #pragma unroll
                                for (int i2_1 = 0; i2_1 < 4; i2_1++) {
                                    float _fma_67 = __fmaf_rn(x_iq[i2_1], cos_u[i2_1], -(partner[i2_1] * sin_u[i2_1]));
                                    x_iq[i2_1] = _fma_67;
                                }
                            } else {
                                #pragma unroll
                                for (int i3 = 0; i3 < 4; i3++) {
                                    float _fma_68 = __fmaf_rn(x_iq[i3], cos_u[i3], partner[i3] * sin_u[i3]);
                                    x_iq[i3] = _fma_68;
                                }
                            }
                        }
                        float y[4];
                        __nv_bfloat16 _cvt_bf16_0 = __float2bfloat16(x_iq[0]);
                        float _cvt_f32_0 = __bfloat162float(_cvt_bf16_0);
                        y[0] = _cvt_f32_0;
                        __nv_bfloat16 _cvt_bf16_1 = __float2bfloat16(x_iq[1]);
                        float _cvt_f32_1 = __bfloat162float(_cvt_bf16_1);
                        y[1] = _cvt_f32_1;
                        __nv_bfloat16 _cvt_bf16_2 = __float2bfloat16(x_iq[2]);
                        float _cvt_f32_2 = __bfloat162float(_cvt_bf16_2);
                        y[2] = _cvt_f32_2;
                        __nv_bfloat16 _cvt_bf16_3 = __float2bfloat16(x_iq[3]);
                        float _cvt_f32_3 = __bfloat162float(_cvt_bf16_3);
                        y[3] = _cvt_f32_3;
                        uint16_t _e4m3x2_f32_4;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_4) : "f"(y[1]), "f"(y[0]));
                        uint16_t _e4m3x2_f32_5;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_5) : "f"(y[3]), "f"(y[2]));
                        unsigned int word_5 = (unsigned int)_e4m3x2_f32_4 | (unsigned int)_e4m3x2_f32_5 << 16;
                        unsigned long long tag_at = (unsigned long long)Flags + (unsigned long long)((base_u + 256) * 4) + (unsigned long long)((warp_u * 32 + lane_f) * 8);
                        unsigned long long word_6 = (unsigned long long)1 << 32 | (unsigned long long)word_5;
                        reinterpret_cast<volatile unsigned long long*>(tag_at)[0] = word_6;
                        reinterpret_cast<volatile unsigned long long*>(tag_at + 4096)[0] = word_6;
                    }
                }
                asm volatile("barrier.sync 11, 192;" ::: "memory");
                mbarrier_wait(weights2_full_addr, 0);
                int lane_1_2 = lane;
                int g_2 = lane_1_2 / 4;
                int t_3 = lane_1_2 % 4;
                int matrix_row_4 = lane_1_2 % 8 + 8 * (lane_1_2 / 8 % 2);
                int matrix_half_5 = lane_1_2 / 16;
                float d_6[64];
                unsigned int a_base_7 = w_units2_addr + (unsigned int)(warp_u / 2 * 16384) + (unsigned int)(matrix_row_4 * 128) + (unsigned int)((2 * (2 * (warp_u % 2)) + matrix_half_5 ^ matrix_row_4 % 8) * 16);
                int b_word_8 = (warp_u / 2 * 4 + g_2) * 260 + 8 * (2 * (warp_u % 2)) + t_3;
                unsigned int a_9[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a_9[0]), "=r"(a_9[1]), "=r"(a_9[2]), "=r"(a_9[3])
                    : "r"(a_base_7)
                    : "memory");
                unsigned int b_10[2];
                b_10[0] = 0;
                b_10[1] = 0;
                if (g_2 < 4) {
                    b_10[0] = codes32[b_word_8];
                    b_10[1] = codes32[b_word_8 + 4];
                }
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(d_6[0]), "=f"(d_6[1]), "=f"(d_6[2]), "=f"(d_6[3])
                    : "r"(a_9[0]), "r"(a_9[1]), "r"(a_9[2]), "r"(a_9[3]), "r"(b_10[0]), "r"(b_10[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                unsigned int a_11[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a_11[0]), "=r"(a_11[1]), "=r"(a_11[2]), "=r"(a_11[3])
                    : "r"(a_base_7 + 2048)
                    : "memory");
                unsigned int b_12[2];
                b_12[0] = 0;
                b_12[1] = 0;
                if (g_2 < 4) {
                    b_12[0] = codes32[b_word_8 + 32];
                    b_12[1] = codes32[b_word_8 + 32 + 4];
                }
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(d_6[4]), "=f"(d_6[(4) + 1]), "=f"(d_6[(4) + 2]), "=f"(d_6[(4) + 3])
                    : "r"(a_11[0]), "r"(a_11[1]), "r"(a_11[2]), "r"(a_11[3]), "r"(b_12[0]), "r"(b_12[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                unsigned int a_13[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a_13[0]), "=r"(a_13[1]), "=r"(a_13[2]), "=r"(a_13[3])
                    : "r"(a_base_7 + 4096)
                    : "memory");
                unsigned int b_14[2];
                b_14[0] = 0;
                b_14[1] = 0;
                if (g_2 < 4) {
                    b_14[0] = codes32[b_word_8 + 64];
                    b_14[1] = codes32[b_word_8 + 64 + 4];
                }
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(d_6[8]), "=f"(d_6[(8) + 1]), "=f"(d_6[(8) + 2]), "=f"(d_6[(8) + 3])
                    : "r"(a_13[0]), "r"(a_13[1]), "r"(a_13[2]), "r"(a_13[3]), "r"(b_14[0]), "r"(b_14[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                unsigned int a_15[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a_15[0]), "=r"(a_15[1]), "=r"(a_15[2]), "=r"(a_15[3])
                    : "r"(a_base_7 + 6144)
                    : "memory");
                unsigned int b_16[2];
                b_16[0] = 0;
                b_16[1] = 0;
                if (g_2 < 4) {
                    b_16[0] = codes32[b_word_8 + 96];
                    b_16[1] = codes32[b_word_8 + 96 + 4];
                }
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(d_6[12]), "=f"(d_6[(12) + 1]), "=f"(d_6[(12) + 2]), "=f"(d_6[(12) + 3])
                    : "r"(a_15[0]), "r"(a_15[1]), "r"(a_15[2]), "r"(a_15[3]), "r"(b_16[0]), "r"(b_16[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                unsigned int a_17[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a_17[0]), "=r"(a_17[1]), "=r"(a_17[2]), "=r"(a_17[3])
                    : "r"(a_base_7 + 8192)
                    : "memory");
                unsigned int b_18[2];
                b_18[0] = 0;
                b_18[1] = 0;
                if (g_2 < 4) {
                    b_18[0] = codes32[b_word_8 + 128];
                    b_18[1] = codes32[b_word_8 + 128 + 4];
                }
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(d_6[16]), "=f"(d_6[(16) + 1]), "=f"(d_6[(16) + 2]), "=f"(d_6[(16) + 3])
                    : "r"(a_17[0]), "r"(a_17[1]), "r"(a_17[2]), "r"(a_17[3]), "r"(b_18[0]), "r"(b_18[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                unsigned int a_19[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a_19[0]), "=r"(a_19[1]), "=r"(a_19[2]), "=r"(a_19[3])
                    : "r"(a_base_7 + 10240)
                    : "memory");
                unsigned int b_20[2];
                b_20[0] = 0;
                b_20[1] = 0;
                if (g_2 < 4) {
                    b_20[0] = codes32[b_word_8 + 160];
                    b_20[1] = codes32[b_word_8 + 160 + 4];
                }
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(d_6[20]), "=f"(d_6[(20) + 1]), "=f"(d_6[(20) + 2]), "=f"(d_6[(20) + 3])
                    : "r"(a_19[0]), "r"(a_19[1]), "r"(a_19[2]), "r"(a_19[3]), "r"(b_20[0]), "r"(b_20[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                unsigned int a_21[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a_21[0]), "=r"(a_21[1]), "=r"(a_21[2]), "=r"(a_21[3])
                    : "r"(a_base_7 + 12288)
                    : "memory");
                unsigned int b_22[2];
                b_22[0] = 0;
                b_22[1] = 0;
                if (g_2 < 4) {
                    b_22[0] = codes32[b_word_8 + 192];
                    b_22[1] = codes32[b_word_8 + 192 + 4];
                }
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(d_6[24]), "=f"(d_6[(24) + 1]), "=f"(d_6[(24) + 2]), "=f"(d_6[(24) + 3])
                    : "r"(a_21[0]), "r"(a_21[1]), "r"(a_21[2]), "r"(a_21[3]), "r"(b_22[0]), "r"(b_22[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                unsigned int a_23[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a_23[0]), "=r"(a_23[1]), "=r"(a_23[2]), "=r"(a_23[3])
                    : "r"(a_base_7 + 14336)
                    : "memory");
                unsigned int b_24[2];
                b_24[0] = 0;
                b_24[1] = 0;
                if (g_2 < 4) {
                    b_24[0] = codes32[b_word_8 + 224];
                    b_24[1] = codes32[b_word_8 + 224 + 4];
                }
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(d_6[28]), "=f"(d_6[(28) + 1]), "=f"(d_6[(28) + 2]), "=f"(d_6[(28) + 3])
                    : "r"(a_23[0]), "r"(a_23[1]), "r"(a_23[2]), "r"(a_23[3]), "r"(b_24[0]), "r"(b_24[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                unsigned int a_base_25 = w_units2_addr + (unsigned int)(warp_u / 2 * 16384) + (unsigned int)(matrix_row_4 * 128) + (unsigned int)((2 * (2 * (warp_u % 2) + 1) + matrix_half_5 ^ matrix_row_4 % 8) * 16);
                int b_word_26 = (warp_u / 2 * 4 + g_2) * 260 + 8 * (2 * (warp_u % 2) + 1) + t_3;
                unsigned int a_27[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a_27[0]), "=r"(a_27[1]), "=r"(a_27[2]), "=r"(a_27[3])
                    : "r"(a_base_25)
                    : "memory");
                unsigned int b_28[2];
                b_28[0] = 0;
                b_28[1] = 0;
                if (g_2 < 4) {
                    b_28[0] = codes32[b_word_26];
                    b_28[1] = codes32[b_word_26 + 4];
                }
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(d_6[32]), "=f"(d_6[(32) + 1]), "=f"(d_6[(32) + 2]), "=f"(d_6[(32) + 3])
                    : "r"(a_27[0]), "r"(a_27[1]), "r"(a_27[2]), "r"(a_27[3]), "r"(b_28[0]), "r"(b_28[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                unsigned int a_29[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a_29[0]), "=r"(a_29[1]), "=r"(a_29[2]), "=r"(a_29[3])
                    : "r"(a_base_25 + 2048)
                    : "memory");
                unsigned int b_30[2];
                b_30[0] = 0;
                b_30[1] = 0;
                if (g_2 < 4) {
                    b_30[0] = codes32[b_word_26 + 32];
                    b_30[1] = codes32[b_word_26 + 32 + 4];
                }
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(d_6[36]), "=f"(d_6[(36) + 1]), "=f"(d_6[(36) + 2]), "=f"(d_6[(36) + 3])
                    : "r"(a_29[0]), "r"(a_29[1]), "r"(a_29[2]), "r"(a_29[3]), "r"(b_30[0]), "r"(b_30[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                unsigned int a_31[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a_31[0]), "=r"(a_31[1]), "=r"(a_31[2]), "=r"(a_31[3])
                    : "r"(a_base_25 + 4096)
                    : "memory");
                unsigned int b_32[2];
                b_32[0] = 0;
                b_32[1] = 0;
                if (g_2 < 4) {
                    b_32[0] = codes32[b_word_26 + 64];
                    b_32[1] = codes32[b_word_26 + 64 + 4];
                }
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(d_6[40]), "=f"(d_6[(40) + 1]), "=f"(d_6[(40) + 2]), "=f"(d_6[(40) + 3])
                    : "r"(a_31[0]), "r"(a_31[1]), "r"(a_31[2]), "r"(a_31[3]), "r"(b_32[0]), "r"(b_32[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                unsigned int a_33[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a_33[0]), "=r"(a_33[1]), "=r"(a_33[2]), "=r"(a_33[3])
                    : "r"(a_base_25 + 6144)
                    : "memory");
                unsigned int b_34[2];
                b_34[0] = 0;
                b_34[1] = 0;
                if (g_2 < 4) {
                    b_34[0] = codes32[b_word_26 + 96];
                    b_34[1] = codes32[b_word_26 + 96 + 4];
                }
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(d_6[44]), "=f"(d_6[(44) + 1]), "=f"(d_6[(44) + 2]), "=f"(d_6[(44) + 3])
                    : "r"(a_33[0]), "r"(a_33[1]), "r"(a_33[2]), "r"(a_33[3]), "r"(b_34[0]), "r"(b_34[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                unsigned int a_35[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a_35[0]), "=r"(a_35[1]), "=r"(a_35[2]), "=r"(a_35[3])
                    : "r"(a_base_25 + 8192)
                    : "memory");
                unsigned int b_36[2];
                b_36[0] = 0;
                b_36[1] = 0;
                if (g_2 < 4) {
                    b_36[0] = codes32[b_word_26 + 128];
                    b_36[1] = codes32[b_word_26 + 128 + 4];
                }
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(d_6[48]), "=f"(d_6[(48) + 1]), "=f"(d_6[(48) + 2]), "=f"(d_6[(48) + 3])
                    : "r"(a_35[0]), "r"(a_35[1]), "r"(a_35[2]), "r"(a_35[3]), "r"(b_36[0]), "r"(b_36[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                unsigned int a_37[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a_37[0]), "=r"(a_37[1]), "=r"(a_37[2]), "=r"(a_37[3])
                    : "r"(a_base_25 + 10240)
                    : "memory");
                unsigned int b_38[2];
                b_38[0] = 0;
                b_38[1] = 0;
                if (g_2 < 4) {
                    b_38[0] = codes32[b_word_26 + 160];
                    b_38[1] = codes32[b_word_26 + 160 + 4];
                }
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(d_6[52]), "=f"(d_6[(52) + 1]), "=f"(d_6[(52) + 2]), "=f"(d_6[(52) + 3])
                    : "r"(a_37[0]), "r"(a_37[1]), "r"(a_37[2]), "r"(a_37[3]), "r"(b_38[0]), "r"(b_38[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                unsigned int a_39[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a_39[0]), "=r"(a_39[1]), "=r"(a_39[2]), "=r"(a_39[3])
                    : "r"(a_base_25 + 12288)
                    : "memory");
                unsigned int b_40[2];
                b_40[0] = 0;
                b_40[1] = 0;
                if (g_2 < 4) {
                    b_40[0] = codes32[b_word_26 + 192];
                    b_40[1] = codes32[b_word_26 + 192 + 4];
                }
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(d_6[56]), "=f"(d_6[(56) + 1]), "=f"(d_6[(56) + 2]), "=f"(d_6[(56) + 3])
                    : "r"(a_39[0]), "r"(a_39[1]), "r"(a_39[2]), "r"(a_39[3]), "r"(b_40[0]), "r"(b_40[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                unsigned int a_41[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a_41[0]), "=r"(a_41[1]), "=r"(a_41[2]), "=r"(a_41[3])
                    : "r"(a_base_25 + 14336)
                    : "memory");
                unsigned int b_42[2];
                b_42[0] = 0;
                b_42[1] = 0;
                if (g_2 < 4) {
                    b_42[0] = codes32[b_word_26 + 224];
                    b_42[1] = codes32[b_word_26 + 224 + 4];
                }
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(d_6[60]), "=f"(d_6[(60) + 1]), "=f"(d_6[(60) + 2]), "=f"(d_6[(60) + 3])
                    : "r"(a_41[0]), "r"(a_41[1]), "r"(a_41[2]), "r"(a_41[3]), "r"(b_42[0]), "r"(b_42[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                int s_lo_43 = g_2 * 96 + warp_u / 2 * 32 + 2 * (warp_u % 2);
                int x_lo_44 = (warp_u / 2 * 4 + 2 * t_3) * 32 + 2 * (warp_u % 2);
                float acc_45[4];
                acc_45[0] = 0.0f;
                acc_45[1] = 0.0f;
                acc_45[2] = 0.0f;
                acc_45[3] = 0.0f;
                uint8_t byte_lo_46 = w_scales2[s_lo_43];
                uint8_t byte_hi_47 = w_scales2[s_lo_43 + 768];
                unsigned int bits_48 = (unsigned int)byte_lo_46 << 23;
                if ((unsigned int)byte_lo_46 == 0) {
                    bits_48 = 4194304;
                }
                float value_49 = __uint_as_float(bits_48);
                unsigned int bits_51 = (unsigned int)byte_hi_47 << 23;
                if ((unsigned int)byte_hi_47 == 0) {
                    bits_51 = 4194304;
                }
                float value_52 = __uint_as_float(bits_51);
                float x0_53 = 0.0f;
                float x1_54 = 0.0f;
                if (2 * t_3 < 4) {
                    x0_53 = x_scales[x_lo_44];
                }
                if (2 * t_3 + 1 < 4) {
                    x1_54 = x_scales[x_lo_44 + 32];
                }
                float _fma_69 = __fmaf_rn(d_6[0], value_49 * x0_53, acc_45[0]);
                acc_45[0] = _fma_69;
                float _fma_70 = __fmaf_rn(d_6[1], value_49 * x1_54, acc_45[1]);
                acc_45[1] = _fma_70;
                float _fma_71 = __fmaf_rn(d_6[2], value_52 * x0_53, acc_45[2]);
                acc_45[2] = _fma_71;
                float _fma_72 = __fmaf_rn(d_6[3], value_52 * x1_54, acc_45[3]);
                acc_45[3] = _fma_72;
                uint8_t byte_lo_55 = w_scales2[s_lo_43 + 4];
                uint8_t byte_hi_56 = w_scales2[s_lo_43 + 768 + 4];
                unsigned int bits_57 = (unsigned int)byte_lo_55 << 23;
                if ((unsigned int)byte_lo_55 == 0) {
                    bits_57 = 4194304;
                }
                float value_58 = __uint_as_float(bits_57);
                unsigned int bits_59 = (unsigned int)byte_hi_56 << 23;
                if ((unsigned int)byte_hi_56 == 0) {
                    bits_59 = 4194304;
                }
                float value_60 = __uint_as_float(bits_59);
                float x0_61 = 0.0f;
                float x1_62 = 0.0f;
                if (2 * t_3 < 4) {
                    x0_61 = x_scales[x_lo_44 + 4];
                }
                if (2 * t_3 + 1 < 4) {
                    x1_62 = x_scales[x_lo_44 + 32 + 4];
                }
                float _fma_73 = __fmaf_rn(d_6[4], value_58 * x0_61, acc_45[0]);
                acc_45[0] = _fma_73;
                float _fma_74 = __fmaf_rn(d_6[5], value_58 * x1_62, acc_45[1]);
                acc_45[1] = _fma_74;
                float _fma_75 = __fmaf_rn(d_6[6], value_60 * x0_61, acc_45[2]);
                acc_45[2] = _fma_75;
                float _fma_76 = __fmaf_rn(d_6[7], value_60 * x1_62, acc_45[3]);
                acc_45[3] = _fma_76;
                uint8_t byte_lo_63 = w_scales2[s_lo_43 + 8];
                uint8_t byte_hi_64 = w_scales2[s_lo_43 + 768 + 8];
                unsigned int bits_65 = (unsigned int)byte_lo_63 << 23;
                if ((unsigned int)byte_lo_63 == 0) {
                    bits_65 = 4194304;
                }
                float value_66 = __uint_as_float(bits_65);
                unsigned int bits_67 = (unsigned int)byte_hi_64 << 23;
                if ((unsigned int)byte_hi_64 == 0) {
                    bits_67 = 4194304;
                }
                float value_68 = __uint_as_float(bits_67);
                float x0_69 = 0.0f;
                float x1_70 = 0.0f;
                if (2 * t_3 < 4) {
                    x0_69 = x_scales[x_lo_44 + 8];
                }
                if (2 * t_3 + 1 < 4) {
                    x1_70 = x_scales[x_lo_44 + 32 + 8];
                }
                float _fma_77 = __fmaf_rn(d_6[8], value_66 * x0_69, acc_45[0]);
                acc_45[0] = _fma_77;
                float _fma_78 = __fmaf_rn(d_6[9], value_66 * x1_70, acc_45[1]);
                acc_45[1] = _fma_78;
                float _fma_79 = __fmaf_rn(d_6[10], value_68 * x0_69, acc_45[2]);
                acc_45[2] = _fma_79;
                float _fma_80 = __fmaf_rn(d_6[11], value_68 * x1_70, acc_45[3]);
                acc_45[3] = _fma_80;
                uint8_t byte_lo_71 = w_scales2[s_lo_43 + 12];
                uint8_t byte_hi_72 = w_scales2[s_lo_43 + 768 + 12];
                unsigned int bits_73 = (unsigned int)byte_lo_71 << 23;
                if ((unsigned int)byte_lo_71 == 0) {
                    bits_73 = 4194304;
                }
                float value_74 = __uint_as_float(bits_73);
                unsigned int bits_75 = (unsigned int)byte_hi_72 << 23;
                if ((unsigned int)byte_hi_72 == 0) {
                    bits_75 = 4194304;
                }
                float value_76 = __uint_as_float(bits_75);
                float x0_77 = 0.0f;
                float x1_78 = 0.0f;
                if (2 * t_3 < 4) {
                    x0_77 = x_scales[x_lo_44 + 12];
                }
                if (2 * t_3 + 1 < 4) {
                    x1_78 = x_scales[x_lo_44 + 32 + 12];
                }
                float _fma_81 = __fmaf_rn(d_6[12], value_74 * x0_77, acc_45[0]);
                acc_45[0] = _fma_81;
                float _fma_82 = __fmaf_rn(d_6[13], value_74 * x1_78, acc_45[1]);
                acc_45[1] = _fma_82;
                float _fma_83 = __fmaf_rn(d_6[14], value_76 * x0_77, acc_45[2]);
                acc_45[2] = _fma_83;
                float _fma_84 = __fmaf_rn(d_6[15], value_76 * x1_78, acc_45[3]);
                acc_45[3] = _fma_84;
                uint8_t byte_lo_79 = w_scales2[s_lo_43 + 16];
                uint8_t byte_hi_80 = w_scales2[s_lo_43 + 768 + 16];
                unsigned int bits_81 = (unsigned int)byte_lo_79 << 23;
                if ((unsigned int)byte_lo_79 == 0) {
                    bits_81 = 4194304;
                }
                float value_82 = __uint_as_float(bits_81);
                unsigned int bits_83 = (unsigned int)byte_hi_80 << 23;
                if ((unsigned int)byte_hi_80 == 0) {
                    bits_83 = 4194304;
                }
                float value_84 = __uint_as_float(bits_83);
                float x0_85 = 0.0f;
                float x1_86 = 0.0f;
                if (2 * t_3 < 4) {
                    x0_85 = x_scales[x_lo_44 + 16];
                }
                if (2 * t_3 + 1 < 4) {
                    x1_86 = x_scales[x_lo_44 + 32 + 16];
                }
                float _fma_85 = __fmaf_rn(d_6[16], value_82 * x0_85, acc_45[0]);
                acc_45[0] = _fma_85;
                float _fma_86 = __fmaf_rn(d_6[17], value_82 * x1_86, acc_45[1]);
                acc_45[1] = _fma_86;
                float _fma_87 = __fmaf_rn(d_6[18], value_84 * x0_85, acc_45[2]);
                acc_45[2] = _fma_87;
                float _fma_88 = __fmaf_rn(d_6[19], value_84 * x1_86, acc_45[3]);
                acc_45[3] = _fma_88;
                uint8_t byte_lo_87 = w_scales2[s_lo_43 + 20];
                uint8_t byte_hi_88 = w_scales2[s_lo_43 + 768 + 20];
                unsigned int bits_89 = (unsigned int)byte_lo_87 << 23;
                if ((unsigned int)byte_lo_87 == 0) {
                    bits_89 = 4194304;
                }
                float value_90 = __uint_as_float(bits_89);
                unsigned int bits_91 = (unsigned int)byte_hi_88 << 23;
                if ((unsigned int)byte_hi_88 == 0) {
                    bits_91 = 4194304;
                }
                float value_92 = __uint_as_float(bits_91);
                float x0_93 = 0.0f;
                float x1_94 = 0.0f;
                if (2 * t_3 < 4) {
                    x0_93 = x_scales[x_lo_44 + 20];
                }
                if (2 * t_3 + 1 < 4) {
                    x1_94 = x_scales[x_lo_44 + 32 + 20];
                }
                float _fma_89 = __fmaf_rn(d_6[20], value_90 * x0_93, acc_45[0]);
                acc_45[0] = _fma_89;
                float _fma_90 = __fmaf_rn(d_6[21], value_90 * x1_94, acc_45[1]);
                acc_45[1] = _fma_90;
                float _fma_91 = __fmaf_rn(d_6[22], value_92 * x0_93, acc_45[2]);
                acc_45[2] = _fma_91;
                float _fma_92 = __fmaf_rn(d_6[23], value_92 * x1_94, acc_45[3]);
                acc_45[3] = _fma_92;
                uint8_t byte_lo_95 = w_scales2[s_lo_43 + 24];
                uint8_t byte_hi_96 = w_scales2[s_lo_43 + 768 + 24];
                unsigned int bits_97 = (unsigned int)byte_lo_95 << 23;
                if ((unsigned int)byte_lo_95 == 0) {
                    bits_97 = 4194304;
                }
                float value_98 = __uint_as_float(bits_97);
                unsigned int bits_99 = (unsigned int)byte_hi_96 << 23;
                if ((unsigned int)byte_hi_96 == 0) {
                    bits_99 = 4194304;
                }
                float value_100 = __uint_as_float(bits_99);
                float x0_101 = 0.0f;
                float x1_102 = 0.0f;
                if (2 * t_3 < 4) {
                    x0_101 = x_scales[x_lo_44 + 24];
                }
                if (2 * t_3 + 1 < 4) {
                    x1_102 = x_scales[x_lo_44 + 32 + 24];
                }
                float _fma_93 = __fmaf_rn(d_6[24], value_98 * x0_101, acc_45[0]);
                acc_45[0] = _fma_93;
                float _fma_94 = __fmaf_rn(d_6[25], value_98 * x1_102, acc_45[1]);
                acc_45[1] = _fma_94;
                float _fma_95 = __fmaf_rn(d_6[26], value_100 * x0_101, acc_45[2]);
                acc_45[2] = _fma_95;
                float _fma_96 = __fmaf_rn(d_6[27], value_100 * x1_102, acc_45[3]);
                acc_45[3] = _fma_96;
                uint8_t byte_lo_103 = w_scales2[s_lo_43 + 28];
                uint8_t byte_hi_104 = w_scales2[s_lo_43 + 768 + 28];
                unsigned int bits_105 = (unsigned int)byte_lo_103 << 23;
                if ((unsigned int)byte_lo_103 == 0) {
                    bits_105 = 4194304;
                }
                float value_106 = __uint_as_float(bits_105);
                unsigned int bits_107 = (unsigned int)byte_hi_104 << 23;
                if ((unsigned int)byte_hi_104 == 0) {
                    bits_107 = 4194304;
                }
                float value_108 = __uint_as_float(bits_107);
                float x0_109 = 0.0f;
                float x1_110 = 0.0f;
                if (2 * t_3 < 4) {
                    x0_109 = x_scales[x_lo_44 + 28];
                }
                if (2 * t_3 + 1 < 4) {
                    x1_110 = x_scales[x_lo_44 + 32 + 28];
                }
                float _fma_97 = __fmaf_rn(d_6[28], value_106 * x0_109, acc_45[0]);
                acc_45[0] = _fma_97;
                float _fma_98 = __fmaf_rn(d_6[29], value_106 * x1_110, acc_45[1]);
                acc_45[1] = _fma_98;
                float _fma_99 = __fmaf_rn(d_6[30], value_108 * x0_109, acc_45[2]);
                acc_45[2] = _fma_99;
                float _fma_100 = __fmaf_rn(d_6[31], value_108 * x1_110, acc_45[3]);
                acc_45[3] = _fma_100;
                int base_111 = ((warp_u / 2 * 4 + 2 * (warp_u % 2)) * 32 + lane_1_2) * 4;
                partial[base_111] = acc_45[0];
                partial[base_111 + 1] = acc_45[1];
                partial[base_111 + 2] = acc_45[2];
                partial[base_111 + 3] = acc_45[3];
                int s_lo_112 = g_2 * 96 + warp_u / 2 * 32 + (2 * (warp_u % 2) + 1);
                int x_lo_113 = (warp_u / 2 * 4 + 2 * t_3) * 32 + (2 * (warp_u % 2) + 1);
                float acc_114[4];
                acc_114[0] = 0.0f;
                acc_114[1] = 0.0f;
                acc_114[2] = 0.0f;
                acc_114[3] = 0.0f;
                uint8_t byte_lo_115 = w_scales2[s_lo_112];
                uint8_t byte_hi_116 = w_scales2[s_lo_112 + 768];
                unsigned int bits_118 = (unsigned int)byte_lo_115 << 23;
                if ((unsigned int)byte_lo_115 == 0) {
                    bits_118 = 4194304;
                }
                float value_119 = __uint_as_float(bits_118);
                unsigned int bits_120 = (unsigned int)byte_hi_116 << 23;
                if ((unsigned int)byte_hi_116 == 0) {
                    bits_120 = 4194304;
                }
                float value_121 = __uint_as_float(bits_120);
                float x0_122 = 0.0f;
                float x1_123 = 0.0f;
                if (2 * t_3 < 4) {
                    x0_122 = x_scales[x_lo_113];
                }
                if (2 * t_3 + 1 < 4) {
                    x1_123 = x_scales[x_lo_113 + 32];
                }
                float _fma_101 = __fmaf_rn(d_6[32], value_119 * x0_122, acc_114[0]);
                acc_114[0] = _fma_101;
                float _fma_102 = __fmaf_rn(d_6[33], value_119 * x1_123, acc_114[1]);
                acc_114[1] = _fma_102;
                float _fma_103 = __fmaf_rn(d_6[34], value_121 * x0_122, acc_114[2]);
                acc_114[2] = _fma_103;
                float _fma_104 = __fmaf_rn(d_6[35], value_121 * x1_123, acc_114[3]);
                acc_114[3] = _fma_104;
                uint8_t byte_lo_124 = w_scales2[s_lo_112 + 4];
                uint8_t byte_hi_125 = w_scales2[s_lo_112 + 768 + 4];
                unsigned int bits_126 = (unsigned int)byte_lo_124 << 23;
                if ((unsigned int)byte_lo_124 == 0) {
                    bits_126 = 4194304;
                }
                float value_127 = __uint_as_float(bits_126);
                unsigned int bits_128 = (unsigned int)byte_hi_125 << 23;
                if ((unsigned int)byte_hi_125 == 0) {
                    bits_128 = 4194304;
                }
                float value_129 = __uint_as_float(bits_128);
                float x0_130 = 0.0f;
                float x1_131 = 0.0f;
                if (2 * t_3 < 4) {
                    x0_130 = x_scales[x_lo_113 + 4];
                }
                if (2 * t_3 + 1 < 4) {
                    x1_131 = x_scales[x_lo_113 + 32 + 4];
                }
                float _fma_105 = __fmaf_rn(d_6[36], value_127 * x0_130, acc_114[0]);
                acc_114[0] = _fma_105;
                float _fma_106 = __fmaf_rn(d_6[37], value_127 * x1_131, acc_114[1]);
                acc_114[1] = _fma_106;
                float _fma_107 = __fmaf_rn(d_6[38], value_129 * x0_130, acc_114[2]);
                acc_114[2] = _fma_107;
                float _fma_108 = __fmaf_rn(d_6[39], value_129 * x1_131, acc_114[3]);
                acc_114[3] = _fma_108;
                uint8_t byte_lo_132 = w_scales2[s_lo_112 + 8];
                uint8_t byte_hi_133 = w_scales2[s_lo_112 + 768 + 8];
                unsigned int bits_134 = (unsigned int)byte_lo_132 << 23;
                if ((unsigned int)byte_lo_132 == 0) {
                    bits_134 = 4194304;
                }
                float value_135 = __uint_as_float(bits_134);
                unsigned int bits_136 = (unsigned int)byte_hi_133 << 23;
                if ((unsigned int)byte_hi_133 == 0) {
                    bits_136 = 4194304;
                }
                float value_137 = __uint_as_float(bits_136);
                float x0_138 = 0.0f;
                float x1_139 = 0.0f;
                if (2 * t_3 < 4) {
                    x0_138 = x_scales[x_lo_113 + 8];
                }
                if (2 * t_3 + 1 < 4) {
                    x1_139 = x_scales[x_lo_113 + 32 + 8];
                }
                float _fma_109 = __fmaf_rn(d_6[40], value_135 * x0_138, acc_114[0]);
                acc_114[0] = _fma_109;
                float _fma_110 = __fmaf_rn(d_6[41], value_135 * x1_139, acc_114[1]);
                acc_114[1] = _fma_110;
                float _fma_111 = __fmaf_rn(d_6[42], value_137 * x0_138, acc_114[2]);
                acc_114[2] = _fma_111;
                float _fma_112 = __fmaf_rn(d_6[43], value_137 * x1_139, acc_114[3]);
                acc_114[3] = _fma_112;
                uint8_t byte_lo_140 = w_scales2[s_lo_112 + 12];
                uint8_t byte_hi_141 = w_scales2[s_lo_112 + 768 + 12];
                unsigned int bits_142 = (unsigned int)byte_lo_140 << 23;
                if ((unsigned int)byte_lo_140 == 0) {
                    bits_142 = 4194304;
                }
                float value_143 = __uint_as_float(bits_142);
                unsigned int bits_144 = (unsigned int)byte_hi_141 << 23;
                if ((unsigned int)byte_hi_141 == 0) {
                    bits_144 = 4194304;
                }
                float value_145 = __uint_as_float(bits_144);
                float x0_146 = 0.0f;
                float x1_147 = 0.0f;
                if (2 * t_3 < 4) {
                    x0_146 = x_scales[x_lo_113 + 12];
                }
                if (2 * t_3 + 1 < 4) {
                    x1_147 = x_scales[x_lo_113 + 32 + 12];
                }
                float _fma_113 = __fmaf_rn(d_6[44], value_143 * x0_146, acc_114[0]);
                acc_114[0] = _fma_113;
                float _fma_114 = __fmaf_rn(d_6[45], value_143 * x1_147, acc_114[1]);
                acc_114[1] = _fma_114;
                float _fma_115 = __fmaf_rn(d_6[46], value_145 * x0_146, acc_114[2]);
                acc_114[2] = _fma_115;
                float _fma_116 = __fmaf_rn(d_6[47], value_145 * x1_147, acc_114[3]);
                acc_114[3] = _fma_116;
                uint8_t byte_lo_148 = w_scales2[s_lo_112 + 16];
                uint8_t byte_hi_149 = w_scales2[s_lo_112 + 768 + 16];
                unsigned int bits_150 = (unsigned int)byte_lo_148 << 23;
                if ((unsigned int)byte_lo_148 == 0) {
                    bits_150 = 4194304;
                }
                float value_151 = __uint_as_float(bits_150);
                unsigned int bits_152 = (unsigned int)byte_hi_149 << 23;
                if ((unsigned int)byte_hi_149 == 0) {
                    bits_152 = 4194304;
                }
                float value_153 = __uint_as_float(bits_152);
                float x0_154 = 0.0f;
                float x1_155 = 0.0f;
                if (2 * t_3 < 4) {
                    x0_154 = x_scales[x_lo_113 + 16];
                }
                if (2 * t_3 + 1 < 4) {
                    x1_155 = x_scales[x_lo_113 + 32 + 16];
                }
                float _fma_117 = __fmaf_rn(d_6[48], value_151 * x0_154, acc_114[0]);
                acc_114[0] = _fma_117;
                float _fma_118 = __fmaf_rn(d_6[49], value_151 * x1_155, acc_114[1]);
                acc_114[1] = _fma_118;
                float _fma_119 = __fmaf_rn(d_6[50], value_153 * x0_154, acc_114[2]);
                acc_114[2] = _fma_119;
                float _fma_120 = __fmaf_rn(d_6[51], value_153 * x1_155, acc_114[3]);
                acc_114[3] = _fma_120;
                uint8_t byte_lo_156 = w_scales2[s_lo_112 + 20];
                uint8_t byte_hi_157 = w_scales2[s_lo_112 + 768 + 20];
                unsigned int bits_158 = (unsigned int)byte_lo_156 << 23;
                if ((unsigned int)byte_lo_156 == 0) {
                    bits_158 = 4194304;
                }
                float value_159 = __uint_as_float(bits_158);
                unsigned int bits_160 = (unsigned int)byte_hi_157 << 23;
                if ((unsigned int)byte_hi_157 == 0) {
                    bits_160 = 4194304;
                }
                float value_161 = __uint_as_float(bits_160);
                float x0_162 = 0.0f;
                float x1_163 = 0.0f;
                if (2 * t_3 < 4) {
                    x0_162 = x_scales[x_lo_113 + 20];
                }
                if (2 * t_3 + 1 < 4) {
                    x1_163 = x_scales[x_lo_113 + 32 + 20];
                }
                float _fma_121 = __fmaf_rn(d_6[52], value_159 * x0_162, acc_114[0]);
                acc_114[0] = _fma_121;
                float _fma_122 = __fmaf_rn(d_6[53], value_159 * x1_163, acc_114[1]);
                acc_114[1] = _fma_122;
                float _fma_123 = __fmaf_rn(d_6[54], value_161 * x0_162, acc_114[2]);
                acc_114[2] = _fma_123;
                float _fma_124 = __fmaf_rn(d_6[55], value_161 * x1_163, acc_114[3]);
                acc_114[3] = _fma_124;
                uint8_t byte_lo_164 = w_scales2[s_lo_112 + 24];
                uint8_t byte_hi_165 = w_scales2[s_lo_112 + 768 + 24];
                unsigned int bits_166 = (unsigned int)byte_lo_164 << 23;
                if ((unsigned int)byte_lo_164 == 0) {
                    bits_166 = 4194304;
                }
                float value_167 = __uint_as_float(bits_166);
                unsigned int bits_168 = (unsigned int)byte_hi_165 << 23;
                if ((unsigned int)byte_hi_165 == 0) {
                    bits_168 = 4194304;
                }
                float value_169 = __uint_as_float(bits_168);
                float x0_170 = 0.0f;
                float x1_171 = 0.0f;
                if (2 * t_3 < 4) {
                    x0_170 = x_scales[x_lo_113 + 24];
                }
                if (2 * t_3 + 1 < 4) {
                    x1_171 = x_scales[x_lo_113 + 32 + 24];
                }
                float _fma_125 = __fmaf_rn(d_6[56], value_167 * x0_170, acc_114[0]);
                acc_114[0] = _fma_125;
                float _fma_126 = __fmaf_rn(d_6[57], value_167 * x1_171, acc_114[1]);
                acc_114[1] = _fma_126;
                float _fma_127 = __fmaf_rn(d_6[58], value_169 * x0_170, acc_114[2]);
                acc_114[2] = _fma_127;
                float _fma_128 = __fmaf_rn(d_6[59], value_169 * x1_171, acc_114[3]);
                acc_114[3] = _fma_128;
                uint8_t byte_lo_172 = w_scales2[s_lo_112 + 28];
                uint8_t byte_hi_173 = w_scales2[s_lo_112 + 768 + 28];
                unsigned int bits_174 = (unsigned int)byte_lo_172 << 23;
                if ((unsigned int)byte_lo_172 == 0) {
                    bits_174 = 4194304;
                }
                float value_175 = __uint_as_float(bits_174);
                unsigned int bits_176 = (unsigned int)byte_hi_173 << 23;
                if ((unsigned int)byte_hi_173 == 0) {
                    bits_176 = 4194304;
                }
                float value_177 = __uint_as_float(bits_176);
                float x0_178 = 0.0f;
                float x1_179 = 0.0f;
                if (2 * t_3 < 4) {
                    x0_178 = x_scales[x_lo_113 + 28];
                }
                if (2 * t_3 + 1 < 4) {
                    x1_179 = x_scales[x_lo_113 + 32 + 28];
                }
                float _fma_129 = __fmaf_rn(d_6[60], value_175 * x0_178, acc_114[0]);
                acc_114[0] = _fma_129;
                float _fma_130 = __fmaf_rn(d_6[61], value_175 * x1_179, acc_114[1]);
                acc_114[1] = _fma_130;
                float _fma_131 = __fmaf_rn(d_6[62], value_177 * x0_178, acc_114[2]);
                acc_114[2] = _fma_131;
                float _fma_132 = __fmaf_rn(d_6[63], value_177 * x1_179, acc_114[3]);
                acc_114[3] = _fma_132;
                int base_180 = ((warp_u / 2 * 4 + (2 * (warp_u % 2) + 1)) * 32 + lane_1_2) * 4;
                partial[base_180] = acc_114[0];
                partial[base_180 + 1] = acc_114[1];
                partial[base_180 + 2] = acc_114[2];
                partial[base_180 + 3] = acc_114[3];
                asm volatile("barrier.sync 11, 192;" ::: "memory");
                if (odd_u == 1) {
                    if (tid_u < 192) {
                        int u_1 = tid_u / 64;
                        int rem_1 = tid_u % 64;
                        int lane_s_3 = rem_1 % 16 % 8 * 4 + rem_1 / 16 / 2;
                        int element_3 = rem_1 % 16 / 8 * 2 + rem_1 / 16 % 2;
                        float total_4 = partial[(u_1 * 4 * 32 + lane_s_3) * 4 + element_3];
                        total_4 = total_4 + partial[((u_1 * 4 + 1) * 32 + lane_s_3) * 4 + element_3];
                        total_4 = total_4 + partial[((u_1 * 4 + 2) * 32 + lane_s_3) * 4 + element_3];
                        total_4 = total_4 + partial[((u_1 * 4 + 3) * 32 + lane_s_3) * 4 + element_3];
                        uint32_t _mapa_36;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_36) : "r"(slots2_addr + (unsigned int)(tid_u * 4)), "r"(rank_u - 1));
                        uint32_t _mapa_37;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_37) : "r"(slots_full2_addr), "r"(rank_u - 1));
                        asm volatile(
                            "st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];"
                            :: "r"(_mapa_36), "f"(total_4), "r"(_mapa_37) : "memory");
                    }
                }
                if (odd_u == 0) {
                    if (tid_u < 64) {
                        int m_g_1 = tid_u % 16;
                        int _min_24 = ((tid_u / 16) < (3) ? (tid_u / 16) : (3));
                        int j_g_1 = _min_24;
                        int lane_s_5 = m_g_1 % 8 * 4 + j_g_1 / 2;
                        int element_4 = m_g_1 / 8 * 2 + j_g_1 % 2;
                        float total_5 = partial[lane_s_5 * 4 + element_4];
                        total_5 = total_5 + partial[(32 + lane_s_5) * 4 + element_4];
                        total_5 = total_5 + partial[(64 + lane_s_5) * 4 + element_4];
                        total_5 = total_5 + partial[(96 + lane_s_5) * 4 + element_4];
                        float total_0_1 = total_5;
                        int lane_s_1_2 = m_g_1 % 8 * 4 + j_g_1 / 2;
                        int element_2_1 = m_g_1 / 8 * 2 + j_g_1 % 2;
                        float total_3_1 = partial[(128 + lane_s_1_2) * 4 + element_2_1];
                        total_3_1 = total_3_1 + partial[(160 + lane_s_1_2) * 4 + element_2_1];
                        total_3_1 = total_3_1 + partial[(192 + lane_s_1_2) * 4 + element_2_1];
                        total_3_1 = total_3_1 + partial[(224 + lane_s_1_2) * 4 + element_2_1];
                        total_0_1 = total_0_1 + total_3_1;
                        int lane_s_4_1 = m_g_1 % 8 * 4 + j_g_1 / 2;
                        int element_5_1 = m_g_1 / 8 * 2 + j_g_1 % 2;
                        float total_6_1 = partial[(256 + lane_s_4_1) * 4 + element_5_1];
                        total_6_1 = total_6_1 + partial[(288 + lane_s_4_1) * 4 + element_5_1];
                        total_6_1 = total_6_1 + partial[(320 + lane_s_4_1) * 4 + element_5_1];
                        total_6_1 = total_6_1 + partial[(352 + lane_s_4_1) * 4 + element_5_1];
                        total_0_1 = total_0_1 + total_6_1;
                        mbarrier_wait_cluster_hint(slots_full2_addr, 0, 10000000);
                        total_0_1 = total_0_1 + slots2[j_g_1 * 16 + m_g_1];
                        total_0_1 = total_0_1 + slots2[64 + j_g_1 * 16 + m_g_1];
                        total_0_1 = total_0_1 + slots2[128 + j_g_1 * 16 + m_g_1];
                        float _shfl_xor_11 = __shfl_xor_sync(0xFFFFFFFF, total_0_1, 1);
                        float other_g_1 = _shfl_xor_11;
                        if (m_g_1 % 2 == 0 && tid_u < 64) {
                            __nv_bfloat162 _bf16x2_1 = __float22bfloat162_rn(make_float2(total_0_1, other_g_1));
                            unsigned int packed_g_1 = __as_u32(_bf16x2_1);
                            int word_g_1 = j_g_1 * 64 + tile_u * 8 + m_g_1 / 2;
                            uint32_t _mapa_38;
                            asm volatile(
                                "mapa.shared::cluster.u32 %0, %1, %2;"
                                : "=r"(_mapa_38) : "r"(gather2_addr + (unsigned int)(word_g_1 * 4)), "r"(0));
                            uint32_t _mapa_39;
                            asm volatile(
                                "mapa.shared::cluster.u32 %0, %1, %2;"
                                : "=r"(_mapa_39) : "r"(head_full2_addr), "r"(0));
                            asm volatile(
                                "st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];"
                                :: "r"(_mapa_38), "r"(packed_g_1), "r"(_mapa_39) : "memory");
                        }
                    }
                }
                if (rank_u == 0) {
                    mbarrier_wait_cluster_hint(head_full2_addr, 0, 10000000);
                    if (warp_u < 4) {
                        float x_ik[4];
                        int lane_2 = lane;
                        unsigned int low_4 = gather2[warp_u * 64 + 2 * lane_2];
                        unsigned int high_5 = gather2[warp_u * 64 + 2 * lane_2 + 1];
                        x_ik[0] = __uint_as_float(low_4 << 16);
                        x_ik[1] = __uint_as_float(low_4 & 4294901760u);
                        x_ik[2] = __uint_as_float(high_5 << 16);
                        x_ik[3] = __uint_as_float(high_5 & 4294901760u);
                        float sumsq_1 = x_ik[0] * x_ik[0];
                        float _fma_133 = __fmaf_rn(x_ik[1], x_ik[1], sumsq_1);
                        sumsq_1 = _fma_133;
                        float _fma_134 = __fmaf_rn(x_ik[2], x_ik[2], sumsq_1);
                        sumsq_1 = _fma_134;
                        float _fma_135 = __fmaf_rn(x_ik[3], x_ik[3], sumsq_1);
                        sumsq_1 = _fma_135;
                        float _shfl_xor_12 = __shfl_xor_sync(0xFFFFFFFF, sumsq_1, 16);
                        sumsq_1 = sumsq_1 + _shfl_xor_12;
                        float _shfl_xor_13 = __shfl_xor_sync(0xFFFFFFFF, sumsq_1, 8);
                        sumsq_1 = sumsq_1 + _shfl_xor_13;
                        float _shfl_xor_14 = __shfl_xor_sync(0xFFFFFFFF, sumsq_1, 4);
                        sumsq_1 = sumsq_1 + _shfl_xor_14;
                        float _shfl_xor_15 = __shfl_xor_sync(0xFFFFFFFF, sumsq_1, 2);
                        sumsq_1 = sumsq_1 + _shfl_xor_15;
                        float _shfl_xor_16 = __shfl_xor_sync(0xFFFFFFFF, sumsq_1, 1);
                        sumsq_1 = sumsq_1 + _shfl_xor_16;
                        float _fdiv_rn_1 = __fdiv_rn(sumsq_1, 128.0f);
                        float mean_1 = _fdiv_rn_1;
                        float _rsqrt_1 = rsqrtf(mean_1 + 1e-06f);
                        float rms_1 = _rsqrt_1;
                        #pragma unroll
                        for (int i_5 = 0; i_5 < 4; i_5++) {
                            x_ik[i_5] = x_ik[i_5] * rms_1 * gb_u[i_5];
                        }
                        int lane_6 = lane;
                        float partner_1[4];
                        #pragma unroll
                        for (int i_6 = 0; i_6 < 4; i_6++) {
                            float _shfl_xor_17 = __shfl_xor_sync(0xFFFFFFFF, x_ik[i_6], 8);
                            partner_1[i_6] = _shfl_xor_17;
                        }
                        if (lane_6 < 16 && apply_u != 0) {
                            if (lane_6 < 8) {
                                #pragma unroll
                                for (int i2_2 = 0; i2_2 < 4; i2_2++) {
                                    float _fma_136 = __fmaf_rn(x_ik[i2_2], cos_u[i2_2], -(partner_1[i2_2] * sin_u[i2_2]));
                                    x_ik[i2_2] = _fma_136;
                                }
                            } else {
                                #pragma unroll
                                for (int i3_1 = 0; i3_1 < 4; i3_1++) {
                                    float _fma_137 = __fmaf_rn(x_ik[i3_1], cos_u[i3_1], partner_1[i3_1] * sin_u[i3_1]);
                                    x_ik[i3_1] = _fma_137;
                                }
                            }
                        }
                        float r_1[4];
                        __nv_bfloat16 _cvt_bf16_4 = __float2bfloat16(x_ik[0]);
                        float _cvt_f32_4 = __bfloat162float(_cvt_bf16_4);
                        r_1[0] = _cvt_f32_4;
                        __nv_bfloat16 _cvt_bf16_5 = __float2bfloat16(x_ik[1]);
                        float _cvt_f32_5 = __bfloat162float(_cvt_bf16_5);
                        r_1[1] = _cvt_f32_5;
                        __nv_bfloat16 _cvt_bf16_6 = __float2bfloat16(x_ik[2]);
                        float _cvt_f32_6 = __bfloat162float(_cvt_bf16_6);
                        r_1[2] = _cvt_f32_6;
                        __nv_bfloat16 _cvt_bf16_7 = __float2bfloat16(x_ik[3]);
                        float _cvt_f32_7 = __bfloat162float(_cvt_bf16_7);
                        r_1[3] = _cvt_f32_7;
                        float _fabs_8 = fabsf(r_1[0]);
                        float _fabs_9 = fabsf(r_1[1]);
                        float _max_53 = max_noftz(_fabs_8, _fabs_9);
                        float _fabs_10 = fabsf(r_1[2]);
                        float _fabs_11 = fabsf(r_1[3]);
                        float _max_54 = max_noftz(_fabs_10, _fabs_11);
                        float _max_55 = max_noftz(_max_53, _max_54);
                        float group_max = _max_55;
                        float _shfl_xor_18 = __shfl_xor_sync(0xFFFFFFFF, group_max, 1);
                        float _max_56 = max_noftz(group_max, _shfl_xor_18);
                        group_max = _max_56;
                        float _shfl_xor_19 = __shfl_xor_sync(0xFFFFFFFF, group_max, 2);
                        float _max_57 = max_noftz(group_max, _shfl_xor_19);
                        group_max = _max_57;
                        float _max_58 = max_noftz(group_max * 0.1666666716337204f, 0.001953125f);
                        float sf_in = _max_58;
                        uint8_t _fp8_encode_raw_0;
                        float _fp8_encode_decoded_0;
                        uint16_t _e4m3x2_encode_6;
                        uint32_t _f16x2_encode_6;
                        asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_encode_6) : "f"(0.0f), "f"(sf_in));
                        _fp8_encode_raw_0 = (uint8_t)(_e4m3x2_encode_6 & 0x00ffu);
                        asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_encode_6) : "h"(_e4m3x2_encode_6));
                        uint16_t _fp8_encode_h0_6 = (uint16_t)(_f16x2_encode_6 & 0xffffu);
                        asm volatile("cvt.f32.f16 %0, %1;" : "=f"(_fp8_encode_decoded_0) : "h"(_fp8_encode_h0_6));
                        float _fdiv_rn_2 = __fdiv_rn(1.0f, _fp8_encode_decoded_0);
                        float rcp = _fdiv_rn_2;
                        float2 _f2_0 = make_float2(r_1[0], r_1[1]);
                        float2 _f2_1 = make_float2(rcp, rcp);
                        float2 _mul_f32x2_0;
                        asm("mul.rz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_0) : "l"(*(const unsigned long long*)&_f2_0), "l"(*(const unsigned long long*)&_f2_1));
                        float2 _f2_2 = make_float2(r_1[2], r_1[3]);
                        float2 _f2_3 = make_float2(rcp, rcp);
                        float2 _mul_f32x2_1;
                        asm("mul.rz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_1) : "l"(*(const unsigned long long*)&_f2_2), "l"(*(const unsigned long long*)&_f2_3));
                        uint32_t _fp4_pair_0;
                        asm volatile("{\n"             ".reg .b8 byte0;\n"             "cvt.rn.satfinite.e2m1x2.f32 byte0, %2, %1;\n"             "mov.b32 %0, {byte0, 0, 0, 0};\n"             "}\n"             : "=r"(_fp4_pair_0) : "f"(_mul_f32x2_0.x), "f"(_mul_f32x2_0.y));
                        unsigned int codes_lo = _fp4_pair_0 & ((_fp4_pair_0 & 119) + 119 | 119);
                        uint32_t _fp4_pair_1;
                        asm volatile("{\n"             ".reg .b8 byte0;\n"             "cvt.rn.satfinite.e2m1x2.f32 byte0, %2, %1;\n"             "mov.b32 %0, {byte0, 0, 0, 0};\n"             "}\n"             : "=r"(_fp4_pair_1) : "f"(_mul_f32x2_1.x), "f"(_mul_f32x2_1.y));
                        unsigned int codes_hi = _fp4_pair_1 & ((_fp4_pair_1 & 119) + 119 | 119);
                        unsigned int scale_byte_1 = (unsigned int)_fp8_encode_raw_0;
                        uint32_t _e4m3x2_to_f16x2_0;
                        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_e4m3x2_to_f16x2_0) : "h"((uint16_t)(scale_byte_1 | scale_byte_1 << 8)));
                        uint32_t _e2m1_to_f16x2_0;
                        asm("{ .reg .b8 _b, _z;                    \n\t"
                "  mov.b16 {_b, _z}, %1;                \n\t"
                "  cvt.rn.f16x2.e2m1x2 %0, _b;         }"
                : "=r"(_e2m1_to_f16x2_0) : "h"((uint16_t)(codes_lo)));
                        uint32_t _f16x2_scaled_0;
                        asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(_f16x2_scaled_0) : "r"(_e2m1_to_f16x2_0), "r"(_e4m3x2_to_f16x2_0));
                        uint16_t _e4m3x2_0;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_e4m3x2_0) : "r"(_f16x2_scaled_0));
                        uint32_t _e2m1_to_f16x2_1;
                        asm("{ .reg .b8 _b, _z;                    \n\t"
                "  mov.b16 {_b, _z}, %1;                \n\t"
                "  cvt.rn.f16x2.e2m1x2 %0, _b;         }"
                : "=r"(_e2m1_to_f16x2_1) : "h"((uint16_t)(codes_hi)));
                        uint32_t _f16x2_scaled_1;
                        asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(_f16x2_scaled_1) : "r"(_e2m1_to_f16x2_1), "r"(_e4m3x2_to_f16x2_0));
                        uint16_t _e4m3x2_1;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_e4m3x2_1) : "r"(_f16x2_scaled_1));
                        uint32_t _pack_u16x2_0;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_pack_u16x2_0) : "h"(_e4m3x2_0), "h"(_e4m3x2_1));
                        if (apply_u != 0) {
                            int _vec_load_12[1];
                            {
                                uint32_t _scalar_bits_7;
                                asm volatile("ld.global.cg.b32 %0, [%1];"
                                    : "=r"(_scalar_bits_7) : "l"((const void*)(IkTable + (position_u >> 7))) : "memory");
                                _vec_load_12[0] = (int32_t)_scalar_bits_7;
                            }
                            int lane_3 = lane;
                            float r_4[4];
                            __nv_bfloat16 _cvt_bf16_8 = __float2bfloat16(x_ik[0]);
                            float _cvt_f32_8 = __bfloat162float(_cvt_bf16_8);
                            r_4[0] = _cvt_f32_8;
                            __nv_bfloat16 _cvt_bf16_9 = __float2bfloat16(x_ik[1]);
                            float _cvt_f32_9 = __bfloat162float(_cvt_bf16_9);
                            r_4[1] = _cvt_f32_9;
                            __nv_bfloat16 _cvt_bf16_10 = __float2bfloat16(x_ik[2]);
                            float _cvt_f32_10 = __bfloat162float(_cvt_bf16_10);
                            r_4[2] = _cvt_f32_10;
                            __nv_bfloat16 _cvt_bf16_11 = __float2bfloat16(x_ik[3]);
                            float _cvt_f32_11 = __bfloat162float(_cvt_bf16_11);
                            r_4[3] = _cvt_f32_11;
                            float _fabs_12 = fabsf(r_4[0]);
                            float _fabs_13 = fabsf(r_4[1]);
                            float _max_59 = max_noftz(_fabs_12, _fabs_13);
                            float _fabs_14 = fabsf(r_4[2]);
                            float _fabs_15 = fabsf(r_4[3]);
                            float _max_60 = max_noftz(_fabs_14, _fabs_15);
                            float _max_61 = max_noftz(_max_59, _max_60);
                            float group_max_5 = _max_61;
                            float _shfl_xor_20 = __shfl_xor_sync(0xFFFFFFFF, group_max_5, 1);
                            float _max_62 = max_noftz(group_max_5, _shfl_xor_20);
                            group_max_5 = _max_62;
                            float _shfl_xor_21 = __shfl_xor_sync(0xFFFFFFFF, group_max_5, 2);
                            float _max_63 = max_noftz(group_max_5, _shfl_xor_21);
                            group_max_5 = _max_63;
                            float _max_64 = max_noftz(group_max_5 * 0.1666666716337204f, 0.001953125f);
                            float sf_in_6 = _max_64;
                            uint8_t _fp8_encode_raw_1;
                            float _fp8_encode_decoded_1;
                            uint16_t _e4m3x2_encode_8;
                            uint32_t _f16x2_encode_8;
                            asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_encode_8) : "f"(0.0f), "f"(sf_in_6));
                            _fp8_encode_raw_1 = (uint8_t)(_e4m3x2_encode_8 & 0x00ffu);
                            asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_encode_8) : "h"(_e4m3x2_encode_8));
                            uint16_t _fp8_encode_h0_8 = (uint16_t)(_f16x2_encode_8 & 0xffffu);
                            asm volatile("cvt.f32.f16 %0, %1;" : "=f"(_fp8_encode_decoded_1) : "h"(_fp8_encode_h0_8));
                            float _fdiv_rn_3 = __fdiv_rn(1.0f, _fp8_encode_decoded_1);
                            float rcp_7 = _fdiv_rn_3;
                            float2 _f2_4 = make_float2(r_4[0], r_4[1]);
                            float2 _f2_5 = make_float2(rcp_7, rcp_7);
                            float2 _mul_f32x2_2;
                            asm("mul.rz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_2) : "l"(*(const unsigned long long*)&_f2_4), "l"(*(const unsigned long long*)&_f2_5));
                            float2 _f2_6 = make_float2(r_4[2], r_4[3]);
                            float2 _f2_7 = make_float2(rcp_7, rcp_7);
                            float2 _mul_f32x2_3;
                            asm("mul.rz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_3) : "l"(*(const unsigned long long*)&_f2_6), "l"(*(const unsigned long long*)&_f2_7));
                            uint32_t _fp4_pair_2;
                            asm volatile("{\n"             ".reg .b8 byte0;\n"             "cvt.rn.satfinite.e2m1x2.f32 byte0, %2, %1;\n"             "mov.b32 %0, {byte0, 0, 0, 0};\n"             "}\n"             : "=r"(_fp4_pair_2) : "f"(_mul_f32x2_2.x), "f"(_mul_f32x2_2.y));
                            unsigned int byte0 = _fp4_pair_2 & ((_fp4_pair_2 & 119) + 119 | 119);
                            uint32_t _fp4_pair_3;
                            asm volatile("{\n"             ".reg .b8 byte0;\n"             "cvt.rn.satfinite.e2m1x2.f32 byte0, %2, %1;\n"             "mov.b32 %0, {byte0, 0, 0, 0};\n"             "}\n"             : "=r"(_fp4_pair_3) : "f"(_mul_f32x2_3.x), "f"(_mul_f32x2_3.y));
                            unsigned int byte1 = _fp4_pair_3 & ((_fp4_pair_3 & 119) + 119 | 119);
                            int entry = _vec_load_12[0] * 128 + (position_u & 127) >> 7;
                            int token = _vec_load_12[0] * 128 + (position_u & 127) & 127;
                            int slot_at = entry * 9216;
                            int data_at = slot_at + token * 64 + lane_3 * 2;
                            IndexKW[data_at] = (uint8_t)byte0;
                            IndexKW[data_at + 1] = (uint8_t)byte1;
                            int group_1 = lane_3 / 4;
                            if (lane_3 % 4 == 0) {
                                IndexKW[slot_at + 8192 + token * 8 + group_1] = (uint8_t)_fp8_encode_raw_1;
                            }
                        }
                    }
                    asm volatile("barrier.sync 11, 192;" ::: "memory");
                    if (tid_u == 0) {
                        int local_4 = start_u / 128;
                        int _min_25 = ((local_4) < (pages) ? (local_4) : (pages));
                        int end_4 = _min_25;
                        int count_5 = 0;
                        if (end_4 > residue) {
                            count_5 = (end_4 - residue + modulus - 1) / modulus;
                        }
                        int first_u = count_5;
                        int local_0 = (start_u + (rows - 1)) / 128;
                        int _min_26 = ((local_0) < (pages) ? (local_0) : (pages));
                        int end_1_1 = _min_26;
                        int count_2_1 = 0;
                        if (end_1_1 > residue) {
                            count_2_1 = (end_1_1 - residue + modulus - 1) / modulus;
                        }
                        int last_u = count_2_1;
                        if (last_u > first_u) {
                            asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (base_u + 2))), "r"(static_cast<unsigned int>(1)) : "memory");
                            asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (base_u + 1024 + 2))), "r"(static_cast<unsigned int>(1)) : "memory");
                        }
                    }
                    if (warp_u == 0) {
                        unsigned long long address_0 = (unsigned long long)Flags;
                        unsigned long long pad_1_1 = 8192 - (address_0 & 8191) & 8191;
                        int base_t_1 = (int)(pad_1_1 >> 2);
                        unsigned int ticket_1 = 0;
                        if (lane == 0) {
                            unsigned int _atomic_old_3;
                            asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
                                : "=r"(_atomic_old_3) : "l"(Flags + (base_t_1 + 192)), "r"(static_cast<uint32_t>(1)) : "memory");
                            ticket_1 = _atomic_old_3;
                        }
                        unsigned int _shfl_1 = __shfl_sync(0xFFFFFFFF, ticket_1, 0);
                        unsigned int last_t_1 = _shfl_1;
                        __syncwarp();
                        if (last_t_1 == 96) {
                            if (lane == 0) {
                                Flags[base_t_1] = 0;
                                Flags[base_t_1 + 1] = 0;
                                Flags[base_t_1 + 2] = 0;
                                Flags[base_t_1 + 1024] = 0;
                                Flags[base_t_1 + 1024 + 1] = 0;
                                Flags[base_t_1 + 1024 + 2] = 0;
                                Flags[base_t_1 + 192] = 0;
                            }
                            Flags[base_t_1 + 256 + lane] = 0;
                            Flags[base_t_1 + 1024 + 256 + lane] = 0;
                            Flags[base_t_1 + 256 + 32 + lane] = 0;
                            Flags[base_t_1 + 1024 + 256 + 32 + lane] = 0;
                            Flags[base_t_1 + 256 + 64 + lane] = 0;
                            Flags[base_t_1 + 1024 + 256 + 64 + lane] = 0;
                            Flags[base_t_1 + 256 + 96 + lane] = 0;
                            Flags[base_t_1 + 1024 + 256 + 96 + lane] = 0;
                            Flags[base_t_1 + 256 + 128 + lane] = 0;
                            Flags[base_t_1 + 1024 + 256 + 128 + lane] = 0;
                            Flags[base_t_1 + 256 + 160 + lane] = 0;
                            Flags[base_t_1 + 1024 + 256 + 160 + lane] = 0;
                            Flags[base_t_1 + 256 + 192 + lane] = 0;
                            Flags[base_t_1 + 1024 + 256 + 192 + lane] = 0;
                            Flags[base_t_1 + 256 + 224 + lane] = 0;
                            Flags[base_t_1 + 1024 + 256 + 224 + lane] = 0;
                        }
                    }
                }
            }
            if (cluster_u >= 1 && cluster_u < 5 && rank_u == 0) {
                mbarrier_wait_cluster_hint(head_full_addr, 0, 10000000);
                if (warp_u < 4) {
                    float x_q[4];
                    int lane_1_3 = lane;
                    unsigned int low_2_1 = gather[warp_u * 64 + 2 * lane_1_3];
                    unsigned int high_3_1 = gather[warp_u * 64 + 2 * lane_1_3 + 1];
                    x_q[0] = __uint_as_float(low_2_1 << 16);
                    x_q[1] = __uint_as_float(low_2_1 & 4294901760u);
                    x_q[2] = __uint_as_float(high_3_1 << 16);
                    x_q[3] = __uint_as_float(high_3_1 & 4294901760u);
                    float sumsq_2 = x_q[0] * x_q[0];
                    float _fma_138 = __fmaf_rn(x_q[1], x_q[1], sumsq_2);
                    sumsq_2 = _fma_138;
                    float _fma_139 = __fmaf_rn(x_q[2], x_q[2], sumsq_2);
                    sumsq_2 = _fma_139;
                    float _fma_140 = __fmaf_rn(x_q[3], x_q[3], sumsq_2);
                    sumsq_2 = _fma_140;
                    float _shfl_xor_22 = __shfl_xor_sync(0xFFFFFFFF, sumsq_2, 16);
                    sumsq_2 = sumsq_2 + _shfl_xor_22;
                    float _shfl_xor_23 = __shfl_xor_sync(0xFFFFFFFF, sumsq_2, 8);
                    sumsq_2 = sumsq_2 + _shfl_xor_23;
                    float _shfl_xor_24 = __shfl_xor_sync(0xFFFFFFFF, sumsq_2, 4);
                    sumsq_2 = sumsq_2 + _shfl_xor_24;
                    float _shfl_xor_25 = __shfl_xor_sync(0xFFFFFFFF, sumsq_2, 2);
                    sumsq_2 = sumsq_2 + _shfl_xor_25;
                    float _shfl_xor_26 = __shfl_xor_sync(0xFFFFFFFF, sumsq_2, 1);
                    sumsq_2 = sumsq_2 + _shfl_xor_26;
                    float _fdiv_rn_4 = __fdiv_rn(sumsq_2, 128.0f);
                    float mean_2 = _fdiv_rn_4;
                    float _rsqrt_2 = rsqrtf(mean_2 + 1e-06f);
                    float rms_2 = _rsqrt_2;
                    #pragma unroll
                    for (int i_7 = 0; i_7 < 4; i_7++) {
                        x_q[i_7] = x_q[i_7] * rms_2 * ga_u[i_7];
                    }
                    int lane_4_1 = lane;
                    float partner_2[4];
                    #pragma unroll
                    for (int i_8 = 0; i_8 < 4; i_8++) {
                        float _shfl_xor_27 = __shfl_xor_sync(0xFFFFFFFF, x_q[i_8], 8);
                        partner_2[i_8] = _shfl_xor_27;
                    }
                    if (lane_4_1 < 16 && apply_u != 0) {
                        if (lane_4_1 < 8) {
                            #pragma unroll
                            for (int i2_3 = 0; i2_3 < 4; i2_3++) {
                                float _fma_141 = __fmaf_rn(x_q[i2_3], cos_u[i2_3], -(partner_2[i2_3] * sin_u[i2_3]));
                                x_q[i2_3] = _fma_141;
                            }
                        } else {
                            #pragma unroll
                            for (int i3_2 = 0; i3_2 < 4; i3_2++) {
                                float _fma_142 = __fmaf_rn(x_q[i3_2], cos_u[i3_2], partner_2[i3_2] * sin_u[i3_2]);
                                x_q[i3_2] = _fma_142;
                            }
                        }
                    }
                    unsigned int q_words_5[2];
                    #pragma unroll
                    for (int _lp = 0; _lp < 2; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(x_q[_lp*2 + 0], x_q[_lp*2+1 + 0]));
                        q_words_5[_lp] = *(uint32_t*)&_bf2;
                    }
                    int q_at = (warp_u * 4 + cluster_u - 1) * 64 + 2 * lane_f;
                    Q[q_at] = q_words_5[0];
                    Q[q_at + 1] = q_words_5[1];
                }
            }
            if (cluster_u == 5 && rank_u == 0) {
                mbarrier_wait_cluster_hint(head_full_addr, 0, 10000000);
                if (warp_u < 4) {
                    float x_k[4];
                    int lane_1_4 = lane;
                    unsigned int low_2_2 = gather[warp_u * 64 + 2 * lane_1_4];
                    unsigned int high_3_2 = gather[warp_u * 64 + 2 * lane_1_4 + 1];
                    x_k[0] = __uint_as_float(low_2_2 << 16);
                    x_k[1] = __uint_as_float(low_2_2 & 4294901760u);
                    x_k[2] = __uint_as_float(high_3_2 << 16);
                    x_k[3] = __uint_as_float(high_3_2 & 4294901760u);
                    float sumsq_3 = x_k[0] * x_k[0];
                    float _fma_143 = __fmaf_rn(x_k[1], x_k[1], sumsq_3);
                    sumsq_3 = _fma_143;
                    float _fma_144 = __fmaf_rn(x_k[2], x_k[2], sumsq_3);
                    sumsq_3 = _fma_144;
                    float _fma_145 = __fmaf_rn(x_k[3], x_k[3], sumsq_3);
                    sumsq_3 = _fma_145;
                    float _shfl_xor_28 = __shfl_xor_sync(0xFFFFFFFF, sumsq_3, 16);
                    sumsq_3 = sumsq_3 + _shfl_xor_28;
                    float _shfl_xor_29 = __shfl_xor_sync(0xFFFFFFFF, sumsq_3, 8);
                    sumsq_3 = sumsq_3 + _shfl_xor_29;
                    float _shfl_xor_30 = __shfl_xor_sync(0xFFFFFFFF, sumsq_3, 4);
                    sumsq_3 = sumsq_3 + _shfl_xor_30;
                    float _shfl_xor_31 = __shfl_xor_sync(0xFFFFFFFF, sumsq_3, 2);
                    sumsq_3 = sumsq_3 + _shfl_xor_31;
                    float _shfl_xor_32 = __shfl_xor_sync(0xFFFFFFFF, sumsq_3, 1);
                    sumsq_3 = sumsq_3 + _shfl_xor_32;
                    float _fdiv_rn_5 = __fdiv_rn(sumsq_3, 128.0f);
                    float mean_3 = _fdiv_rn_5;
                    float _rsqrt_3 = rsqrtf(mean_3 + 1e-06f);
                    float rms_3 = _rsqrt_3;
                    #pragma unroll
                    for (int i_9 = 0; i_9 < 4; i_9++) {
                        x_k[i_9] = x_k[i_9] * rms_3 * ga_u[i_9];
                    }
                    int lane_4_2 = lane;
                    float partner_3[4];
                    #pragma unroll
                    for (int i_10 = 0; i_10 < 4; i_10++) {
                        float _shfl_xor_33 = __shfl_xor_sync(0xFFFFFFFF, x_k[i_10], 8);
                        partner_3[i_10] = _shfl_xor_33;
                    }
                    if (lane_4_2 < 16 && apply_u != 0) {
                        if (lane_4_2 < 8) {
                            #pragma unroll
                            for (int i2_4 = 0; i2_4 < 4; i2_4++) {
                                float _fma_146 = __fmaf_rn(x_k[i2_4], cos_u[i2_4], -(partner_3[i2_4] * sin_u[i2_4]));
                                x_k[i2_4] = _fma_146;
                            }
                        } else {
                            #pragma unroll
                            for (int i3_3 = 0; i3_3 < 4; i3_3++) {
                                float _fma_147 = __fmaf_rn(x_k[i3_3], cos_u[i3_3], partner_3[i3_3] * sin_u[i3_3]);
                                x_k[i3_3] = _fma_147;
                            }
                        }
                    }
                    float r_2[4];
                    __nv_bfloat16 _cvt_bf16_12 = __float2bfloat16(x_k[0]);
                    float _cvt_f32_12 = __bfloat162float(_cvt_bf16_12);
                    r_2[0] = _cvt_f32_12;
                    __nv_bfloat16 _cvt_bf16_13 = __float2bfloat16(x_k[1]);
                    float _cvt_f32_13 = __bfloat162float(_cvt_bf16_13);
                    r_2[1] = _cvt_f32_13;
                    __nv_bfloat16 _cvt_bf16_14 = __float2bfloat16(x_k[2]);
                    float _cvt_f32_14 = __bfloat162float(_cvt_bf16_14);
                    r_2[2] = _cvt_f32_14;
                    __nv_bfloat16 _cvt_bf16_15 = __float2bfloat16(x_k[3]);
                    float _cvt_f32_15 = __bfloat162float(_cvt_bf16_15);
                    r_2[3] = _cvt_f32_15;
                    float _fabs_16 = fabsf(r_2[0]);
                    float _fabs_17 = fabsf(r_2[1]);
                    float _max_65 = max_noftz(_fabs_16, _fabs_17);
                    float _fabs_18 = fabsf(r_2[2]);
                    float _fabs_19 = fabsf(r_2[3]);
                    float _max_66 = max_noftz(_fabs_18, _fabs_19);
                    float _max_67 = max_noftz(_max_65, _max_66);
                    float group_max_1 = _max_67;
                    float _shfl_xor_34 = __shfl_xor_sync(0xFFFFFFFF, group_max_1, 1);
                    float _max_68 = max_noftz(group_max_1, _shfl_xor_34);
                    group_max_1 = _max_68;
                    float _shfl_xor_35 = __shfl_xor_sync(0xFFFFFFFF, group_max_1, 2);
                    float _max_69 = max_noftz(group_max_1, _shfl_xor_35);
                    group_max_1 = _max_69;
                    float _max_70 = max_noftz(group_max_1 * 0.1666666716337204f, 0.001953125f);
                    float sf_in_1 = _max_70;
                    uint8_t _fp8_encode_raw_2;
                    float _fp8_encode_decoded_2;
                    uint16_t _e4m3x2_encode_9;
                    uint32_t _f16x2_encode_9;
                    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_encode_9) : "f"(0.0f), "f"(sf_in_1));
                    _fp8_encode_raw_2 = (uint8_t)(_e4m3x2_encode_9 & 0x00ffu);
                    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_encode_9) : "h"(_e4m3x2_encode_9));
                    uint16_t _fp8_encode_h0_9 = (uint16_t)(_f16x2_encode_9 & 0xffffu);
                    asm volatile("cvt.f32.f16 %0, %1;" : "=f"(_fp8_encode_decoded_2) : "h"(_fp8_encode_h0_9));
                    float _fdiv_rn_6 = __fdiv_rn(1.0f, _fp8_encode_decoded_2);
                    float rcp_1 = _fdiv_rn_6;
                    float2 _f2_8 = make_float2(r_2[0], r_2[1]);
                    float2 _f2_9 = make_float2(rcp_1, rcp_1);
                    float2 _mul_f32x2_4;
                    asm("mul.rz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_4) : "l"(*(const unsigned long long*)&_f2_8), "l"(*(const unsigned long long*)&_f2_9));
                    float2 _f2_10 = make_float2(r_2[2], r_2[3]);
                    float2 _f2_11 = make_float2(rcp_1, rcp_1);
                    float2 _mul_f32x2_5;
                    asm("mul.rz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_5) : "l"(*(const unsigned long long*)&_f2_10), "l"(*(const unsigned long long*)&_f2_11));
                    uint32_t _fp4_pair_4;
                    asm volatile("{\n"             ".reg .b8 byte0;\n"             "cvt.rn.satfinite.e2m1x2.f32 byte0, %2, %1;\n"             "mov.b32 %0, {byte0, 0, 0, 0};\n"             "}\n"             : "=r"(_fp4_pair_4) : "f"(_mul_f32x2_4.x), "f"(_mul_f32x2_4.y));
                    unsigned int codes_lo_1 = _fp4_pair_4 & ((_fp4_pair_4 & 119) + 119 | 119);
                    uint32_t _fp4_pair_5;
                    asm volatile("{\n"             ".reg .b8 byte0;\n"             "cvt.rn.satfinite.e2m1x2.f32 byte0, %2, %1;\n"             "mov.b32 %0, {byte0, 0, 0, 0};\n"             "}\n"             : "=r"(_fp4_pair_5) : "f"(_mul_f32x2_5.x), "f"(_mul_f32x2_5.y));
                    unsigned int codes_hi_1 = _fp4_pair_5 & ((_fp4_pair_5 & 119) + 119 | 119);
                    unsigned int scale_byte_2 = (unsigned int)_fp8_encode_raw_2;
                    uint32_t _e4m3x2_to_f16x2_1;
                    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_e4m3x2_to_f16x2_1) : "h"((uint16_t)(scale_byte_2 | scale_byte_2 << 8)));
                    uint32_t _e2m1_to_f16x2_2;
                    asm("{ .reg .b8 _b, _z;                    \n\t"
                "  mov.b16 {_b, _z}, %1;                \n\t"
                "  cvt.rn.f16x2.e2m1x2 %0, _b;         }"
                : "=r"(_e2m1_to_f16x2_2) : "h"((uint16_t)(codes_lo_1)));
                    uint32_t _f16x2_scaled_2;
                    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(_f16x2_scaled_2) : "r"(_e2m1_to_f16x2_2), "r"(_e4m3x2_to_f16x2_1));
                    uint16_t _e4m3x2_2;
                    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_e4m3x2_2) : "r"(_f16x2_scaled_2));
                    uint32_t _e2m1_to_f16x2_3;
                    asm("{ .reg .b8 _b, _z;                    \n\t"
                "  mov.b16 {_b, _z}, %1;                \n\t"
                "  cvt.rn.f16x2.e2m1x2 %0, _b;         }"
                : "=r"(_e2m1_to_f16x2_3) : "h"((uint16_t)(codes_hi_1)));
                    uint32_t _f16x2_scaled_3;
                    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(_f16x2_scaled_3) : "r"(_e2m1_to_f16x2_3), "r"(_e4m3x2_to_f16x2_1));
                    uint16_t _e4m3x2_3;
                    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_e4m3x2_3) : "r"(_f16x2_scaled_3));
                    uint32_t _pack_u16x2_1;
                    asm("mov.b32 %0, {%1, %2};" : "=r"(_pack_u16x2_1) : "h"(_e4m3x2_2), "h"(_e4m3x2_3));
                    if (apply_u != 0) {
                        int _vec_load_13[1];
                        {
                            uint32_t _scalar_bits_10;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_10) : "l"((const void*)(KvTable + (position_u >> 7))) : "memory");
                            _vec_load_13[0] = (int32_t)_scalar_bits_10;
                        }
                        int lane_2_1 = lane;
                        float r_3[4];
                        __nv_bfloat16 _cvt_bf16_16 = __float2bfloat16(x_k[0]);
                        float _cvt_f32_16 = __bfloat162float(_cvt_bf16_16);
                        r_3[0] = _cvt_f32_16;
                        __nv_bfloat16 _cvt_bf16_17 = __float2bfloat16(x_k[1]);
                        float _cvt_f32_17 = __bfloat162float(_cvt_bf16_17);
                        r_3[1] = _cvt_f32_17;
                        __nv_bfloat16 _cvt_bf16_18 = __float2bfloat16(x_k[2]);
                        float _cvt_f32_18 = __bfloat162float(_cvt_bf16_18);
                        r_3[2] = _cvt_f32_18;
                        __nv_bfloat16 _cvt_bf16_19 = __float2bfloat16(x_k[3]);
                        float _cvt_f32_19 = __bfloat162float(_cvt_bf16_19);
                        r_3[3] = _cvt_f32_19;
                        float _fabs_20 = fabsf(r_3[0]);
                        float _fabs_21 = fabsf(r_3[1]);
                        float _max_71 = max_noftz(_fabs_20, _fabs_21);
                        float _fabs_22 = fabsf(r_3[2]);
                        float _fabs_23 = fabsf(r_3[3]);
                        float _max_72 = max_noftz(_fabs_22, _fabs_23);
                        float _max_73 = max_noftz(_max_71, _max_72);
                        float group_max_4 = _max_73;
                        float _shfl_xor_36 = __shfl_xor_sync(0xFFFFFFFF, group_max_4, 1);
                        float _max_74 = max_noftz(group_max_4, _shfl_xor_36);
                        group_max_4 = _max_74;
                        float _shfl_xor_37 = __shfl_xor_sync(0xFFFFFFFF, group_max_4, 2);
                        float _max_75 = max_noftz(group_max_4, _shfl_xor_37);
                        group_max_4 = _max_75;
                        float _max_76 = max_noftz(group_max_4 * 0.1666666716337204f, 0.001953125f);
                        float sf_in_5 = _max_76;
                        uint8_t _fp8_encode_raw_3;
                        float _fp8_encode_decoded_3;
                        uint16_t _e4m3x2_encode_11;
                        uint32_t _f16x2_encode_11;
                        asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_encode_11) : "f"(0.0f), "f"(sf_in_5));
                        _fp8_encode_raw_3 = (uint8_t)(_e4m3x2_encode_11 & 0x00ffu);
                        asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_encode_11) : "h"(_e4m3x2_encode_11));
                        uint16_t _fp8_encode_h0_11 = (uint16_t)(_f16x2_encode_11 & 0xffffu);
                        asm volatile("cvt.f32.f16 %0, %1;" : "=f"(_fp8_encode_decoded_3) : "h"(_fp8_encode_h0_11));
                        float _fdiv_rn_7 = __fdiv_rn(1.0f, _fp8_encode_decoded_3);
                        float rcp_6 = _fdiv_rn_7;
                        float2 _f2_12 = make_float2(r_3[0], r_3[1]);
                        float2 _f2_13 = make_float2(rcp_6, rcp_6);
                        float2 _mul_f32x2_6;
                        asm("mul.rz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_6) : "l"(*(const unsigned long long*)&_f2_12), "l"(*(const unsigned long long*)&_f2_13));
                        float2 _f2_14 = make_float2(r_3[2], r_3[3]);
                        float2 _f2_15 = make_float2(rcp_6, rcp_6);
                        float2 _mul_f32x2_7;
                        asm("mul.rz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_7) : "l"(*(const unsigned long long*)&_f2_14), "l"(*(const unsigned long long*)&_f2_15));
                        uint32_t _fp4_pair_6;
                        asm volatile("{\n"             ".reg .b8 byte0;\n"             "cvt.rn.satfinite.e2m1x2.f32 byte0, %2, %1;\n"             "mov.b32 %0, {byte0, 0, 0, 0};\n"             "}\n"             : "=r"(_fp4_pair_6) : "f"(_mul_f32x2_6.x), "f"(_mul_f32x2_6.y));
                        unsigned int byte0_1 = _fp4_pair_6 & ((_fp4_pair_6 & 119) + 119 | 119);
                        uint32_t _fp4_pair_7;
                        asm volatile("{\n"             ".reg .b8 byte0;\n"             "cvt.rn.satfinite.e2m1x2.f32 byte0, %2, %1;\n"             "mov.b32 %0, {byte0, 0, 0, 0};\n"             "}\n"             : "=r"(_fp4_pair_7) : "f"(_mul_f32x2_7.x), "f"(_mul_f32x2_7.y));
                        unsigned int byte1_1 = _fp4_pair_7 & ((_fp4_pair_7 & 119) + 119 | 119);
                        int block = _vec_load_13[0] * 128 + (position_u & 127) >> 7;
                        int token_1 = _vec_load_13[0] * 128 + (position_u & 127) & 127;
                        int slot_at_1 = block * 18432;
                        int data_at_1 = slot_at_1 + token_1 * 64 + lane_2_1 * 2;
                        Kv[data_at_1] = (uint8_t)byte0_1;
                        Kv[data_at_1 + 1] = (uint8_t)byte1_1;
                        int group_2 = lane_2_1 / 4;
                        int offset = token_1 * 8 + group_2;
                        if (lane_2_1 % 4 == 0) {
                            Kv[slot_at_1 + 8192 + offset] = (uint8_t)_fp8_encode_raw_3;
                        }
                    }
                }
            }
            if (cluster_u == 6 && rank_u == 0) {
                mbarrier_wait_cluster_hint(head_full_addr, 0, 10000000);
                if (warp_u < 4) {
                    float x_v[4];
                    int lane_1_5 = lane;
                    unsigned int low_2_3 = gather[warp_u * 64 + 2 * lane_1_5];
                    unsigned int high_3_3 = gather[warp_u * 64 + 2 * lane_1_5 + 1];
                    x_v[0] = __uint_as_float(low_2_3 << 16);
                    x_v[1] = __uint_as_float(low_2_3 & 4294901760u);
                    x_v[2] = __uint_as_float(high_3_3 << 16);
                    x_v[3] = __uint_as_float(high_3_3 & 4294901760u);
                    float r_5[4];
                    __nv_bfloat16 _cvt_bf16_20 = __float2bfloat16(x_v[0]);
                    float _cvt_f32_20 = __bfloat162float(_cvt_bf16_20);
                    r_5[0] = _cvt_f32_20;
                    __nv_bfloat16 _cvt_bf16_21 = __float2bfloat16(x_v[1]);
                    float _cvt_f32_21 = __bfloat162float(_cvt_bf16_21);
                    r_5[1] = _cvt_f32_21;
                    __nv_bfloat16 _cvt_bf16_22 = __float2bfloat16(x_v[2]);
                    float _cvt_f32_22 = __bfloat162float(_cvt_bf16_22);
                    r_5[2] = _cvt_f32_22;
                    __nv_bfloat16 _cvt_bf16_23 = __float2bfloat16(x_v[3]);
                    float _cvt_f32_23 = __bfloat162float(_cvt_bf16_23);
                    r_5[3] = _cvt_f32_23;
                    float _fabs_24 = fabsf(r_5[0]);
                    float _fabs_25 = fabsf(r_5[1]);
                    float _max_77 = max_noftz(_fabs_24, _fabs_25);
                    float _fabs_26 = fabsf(r_5[2]);
                    float _fabs_27 = fabsf(r_5[3]);
                    float _max_78 = max_noftz(_fabs_26, _fabs_27);
                    float _max_79 = max_noftz(_max_77, _max_78);
                    float group_max_2 = _max_79;
                    float _shfl_xor_38 = __shfl_xor_sync(0xFFFFFFFF, group_max_2, 1);
                    float _max_80 = max_noftz(group_max_2, _shfl_xor_38);
                    group_max_2 = _max_80;
                    float _shfl_xor_39 = __shfl_xor_sync(0xFFFFFFFF, group_max_2, 2);
                    float _max_81 = max_noftz(group_max_2, _shfl_xor_39);
                    group_max_2 = _max_81;
                    float _max_82 = max_noftz(group_max_2 * 0.1666666716337204f, 0.001953125f);
                    float sf_in_2 = _max_82;
                    uint8_t _fp8_encode_raw_4;
                    float _fp8_encode_decoded_4;
                    uint16_t _e4m3x2_encode_12;
                    uint32_t _f16x2_encode_12;
                    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_encode_12) : "f"(0.0f), "f"(sf_in_2));
                    _fp8_encode_raw_4 = (uint8_t)(_e4m3x2_encode_12 & 0x00ffu);
                    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_encode_12) : "h"(_e4m3x2_encode_12));
                    uint16_t _fp8_encode_h0_12 = (uint16_t)(_f16x2_encode_12 & 0xffffu);
                    asm volatile("cvt.f32.f16 %0, %1;" : "=f"(_fp8_encode_decoded_4) : "h"(_fp8_encode_h0_12));
                    float _fdiv_rn_8 = __fdiv_rn(1.0f, _fp8_encode_decoded_4);
                    float rcp_2 = _fdiv_rn_8;
                    float2 _f2_16 = make_float2(r_5[0], r_5[1]);
                    float2 _f2_17 = make_float2(rcp_2, rcp_2);
                    float2 _mul_f32x2_8;
                    asm("mul.rz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_8) : "l"(*(const unsigned long long*)&_f2_16), "l"(*(const unsigned long long*)&_f2_17));
                    float2 _f2_18 = make_float2(r_5[2], r_5[3]);
                    float2 _f2_19 = make_float2(rcp_2, rcp_2);
                    float2 _mul_f32x2_9;
                    asm("mul.rz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_9) : "l"(*(const unsigned long long*)&_f2_18), "l"(*(const unsigned long long*)&_f2_19));
                    uint32_t _fp4_pair_8;
                    asm volatile("{\n"             ".reg .b8 byte0;\n"             "cvt.rn.satfinite.e2m1x2.f32 byte0, %2, %1;\n"             "mov.b32 %0, {byte0, 0, 0, 0};\n"             "}\n"             : "=r"(_fp4_pair_8) : "f"(_mul_f32x2_8.x), "f"(_mul_f32x2_8.y));
                    unsigned int codes_lo_2 = _fp4_pair_8 & ((_fp4_pair_8 & 119) + 119 | 119);
                    uint32_t _fp4_pair_9;
                    asm volatile("{\n"             ".reg .b8 byte0;\n"             "cvt.rn.satfinite.e2m1x2.f32 byte0, %2, %1;\n"             "mov.b32 %0, {byte0, 0, 0, 0};\n"             "}\n"             : "=r"(_fp4_pair_9) : "f"(_mul_f32x2_9.x), "f"(_mul_f32x2_9.y));
                    unsigned int codes_hi_2 = _fp4_pair_9 & ((_fp4_pair_9 & 119) + 119 | 119);
                    unsigned int scale_byte_3 = (unsigned int)_fp8_encode_raw_4;
                    uint32_t _e4m3x2_to_f16x2_2;
                    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_e4m3x2_to_f16x2_2) : "h"((uint16_t)(scale_byte_3 | scale_byte_3 << 8)));
                    uint32_t _e2m1_to_f16x2_4;
                    asm("{ .reg .b8 _b, _z;                    \n\t"
                "  mov.b16 {_b, _z}, %1;                \n\t"
                "  cvt.rn.f16x2.e2m1x2 %0, _b;         }"
                : "=r"(_e2m1_to_f16x2_4) : "h"((uint16_t)(codes_lo_2)));
                    uint32_t _f16x2_scaled_4;
                    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(_f16x2_scaled_4) : "r"(_e2m1_to_f16x2_4), "r"(_e4m3x2_to_f16x2_2));
                    uint16_t _e4m3x2_4;
                    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_e4m3x2_4) : "r"(_f16x2_scaled_4));
                    uint32_t _e2m1_to_f16x2_5;
                    asm("{ .reg .b8 _b, _z;                    \n\t"
                "  mov.b16 {_b, _z}, %1;                \n\t"
                "  cvt.rn.f16x2.e2m1x2 %0, _b;         }"
                : "=r"(_e2m1_to_f16x2_5) : "h"((uint16_t)(codes_hi_2)));
                    uint32_t _f16x2_scaled_5;
                    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(_f16x2_scaled_5) : "r"(_e2m1_to_f16x2_5), "r"(_e4m3x2_to_f16x2_2));
                    uint16_t _e4m3x2_5;
                    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_e4m3x2_5) : "r"(_f16x2_scaled_5));
                    uint32_t _pack_u16x2_2;
                    asm("mov.b32 %0, {%1, %2};" : "=r"(_pack_u16x2_2) : "h"(_e4m3x2_4), "h"(_e4m3x2_5));
                    if (apply_u != 0) {
                        int _vec_load_14[1];
                        {
                            uint32_t _scalar_bits_13;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_13) : "l"((const void*)(KvTable + (position_u >> 7))) : "memory");
                            _vec_load_14[0] = (int32_t)_scalar_bits_13;
                        }
                        int lane_2_2 = lane;
                        float r_3_1[4];
                        __nv_bfloat16 _cvt_bf16_24 = __float2bfloat16(x_v[0]);
                        float _cvt_f32_24 = __bfloat162float(_cvt_bf16_24);
                        r_3_1[0] = _cvt_f32_24;
                        __nv_bfloat16 _cvt_bf16_25 = __float2bfloat16(x_v[1]);
                        float _cvt_f32_25 = __bfloat162float(_cvt_bf16_25);
                        r_3_1[1] = _cvt_f32_25;
                        __nv_bfloat16 _cvt_bf16_26 = __float2bfloat16(x_v[2]);
                        float _cvt_f32_26 = __bfloat162float(_cvt_bf16_26);
                        r_3_1[2] = _cvt_f32_26;
                        __nv_bfloat16 _cvt_bf16_27 = __float2bfloat16(x_v[3]);
                        float _cvt_f32_27 = __bfloat162float(_cvt_bf16_27);
                        r_3_1[3] = _cvt_f32_27;
                        float _fabs_28 = fabsf(r_3_1[0]);
                        float _fabs_29 = fabsf(r_3_1[1]);
                        float _max_83 = max_noftz(_fabs_28, _fabs_29);
                        float _fabs_30 = fabsf(r_3_1[2]);
                        float _fabs_31 = fabsf(r_3_1[3]);
                        float _max_84 = max_noftz(_fabs_30, _fabs_31);
                        float _max_85 = max_noftz(_max_83, _max_84);
                        float group_max_4_1 = _max_85;
                        float _shfl_xor_40 = __shfl_xor_sync(0xFFFFFFFF, group_max_4_1, 1);
                        float _max_86 = max_noftz(group_max_4_1, _shfl_xor_40);
                        group_max_4_1 = _max_86;
                        float _shfl_xor_41 = __shfl_xor_sync(0xFFFFFFFF, group_max_4_1, 2);
                        float _max_87 = max_noftz(group_max_4_1, _shfl_xor_41);
                        group_max_4_1 = _max_87;
                        float _max_88 = max_noftz(group_max_4_1 * 0.1666666716337204f, 0.001953125f);
                        float sf_in_5_1 = _max_88;
                        uint8_t _fp8_encode_raw_5;
                        float _fp8_encode_decoded_5;
                        uint16_t _e4m3x2_encode_14;
                        uint32_t _f16x2_encode_14;
                        asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_encode_14) : "f"(0.0f), "f"(sf_in_5_1));
                        _fp8_encode_raw_5 = (uint8_t)(_e4m3x2_encode_14 & 0x00ffu);
                        asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_encode_14) : "h"(_e4m3x2_encode_14));
                        uint16_t _fp8_encode_h0_14 = (uint16_t)(_f16x2_encode_14 & 0xffffu);
                        asm volatile("cvt.f32.f16 %0, %1;" : "=f"(_fp8_encode_decoded_5) : "h"(_fp8_encode_h0_14));
                        float _fdiv_rn_9 = __fdiv_rn(1.0f, _fp8_encode_decoded_5);
                        float rcp_6_1 = _fdiv_rn_9;
                        float2 _f2_20 = make_float2(r_3_1[0], r_3_1[1]);
                        float2 _f2_21 = make_float2(rcp_6_1, rcp_6_1);
                        float2 _mul_f32x2_10;
                        asm("mul.rz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_10) : "l"(*(const unsigned long long*)&_f2_20), "l"(*(const unsigned long long*)&_f2_21));
                        float2 _f2_22 = make_float2(r_3_1[2], r_3_1[3]);
                        float2 _f2_23 = make_float2(rcp_6_1, rcp_6_1);
                        float2 _mul_f32x2_11;
                        asm("mul.rz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_11) : "l"(*(const unsigned long long*)&_f2_22), "l"(*(const unsigned long long*)&_f2_23));
                        uint32_t _fp4_pair_10;
                        asm volatile("{\n"             ".reg .b8 byte0;\n"             "cvt.rn.satfinite.e2m1x2.f32 byte0, %2, %1;\n"             "mov.b32 %0, {byte0, 0, 0, 0};\n"             "}\n"             : "=r"(_fp4_pair_10) : "f"(_mul_f32x2_10.x), "f"(_mul_f32x2_10.y));
                        unsigned int byte0_2 = _fp4_pair_10 & ((_fp4_pair_10 & 119) + 119 | 119);
                        uint32_t _fp4_pair_11;
                        asm volatile("{\n"             ".reg .b8 byte0;\n"             "cvt.rn.satfinite.e2m1x2.f32 byte0, %2, %1;\n"             "mov.b32 %0, {byte0, 0, 0, 0};\n"             "}\n"             : "=r"(_fp4_pair_11) : "f"(_mul_f32x2_11.x), "f"(_mul_f32x2_11.y));
                        unsigned int byte1_2 = _fp4_pair_11 & ((_fp4_pair_11 & 119) + 119 | 119);
                        int block_1 = _vec_load_14[0] * 128 + (position_u & 127) >> 7;
                        int token_2 = _vec_load_14[0] * 128 + (position_u & 127) & 127;
                        int slot_at_2 = block_1 * 18432 + 9216;
                        int data_at_2 = slot_at_2 + token_2 * 64 + lane_2_2 * 2;
                        Kv[data_at_2] = (uint8_t)byte0_2;
                        Kv[data_at_2 + 1] = (uint8_t)byte1_2;
                        int group_3 = lane_2_2 / 4;
                        int offset_1 = (token_2 / 4 * 4 + group_3 / 2) * 8 + group_3 % 2 * 4 + token_2 % 4;
                        if (lane_2_2 % 4 == 0) {
                            Kv[slot_at_2 + 8192 + offset_1] = (uint8_t)_fp8_encode_raw_5;
                        }
                    }
                }
            }
        }
    }
    // ---- Role: convert ----
    if (warp >= 12 && warp <= 15) {
        { // convert_main
            if (blockIdx.x >= 16) {
                int cta_c = blockIdx.x - 16;
                int _vec_load_4[1];
                {
                    uint32_t _scalar_bits_0;
                    asm volatile("ld.global.cg.b32 %0, [%1];"
                        : "=r"(_scalar_bits_0) : "l"((const void*)(Control + (0))) : "memory");
                    _vec_load_4[0] = (int32_t)_scalar_bits_0;
                }
                int start_4 = _vec_load_4[0];
                int start_c = start_4;
                int local_5 = (start_c + (rows - 1)) / 128;
                int _min_5 = ((local_5) < (pages) ? (local_5) : (pages));
                int end_5 = _min_5;
                int count_6 = 0;
                if (end_5 > residue) {
                    count_6 = (end_5 - residue + modulus - 1) / modulus;
                }
                int count_c = count_6;
                int pages_0_2 = 0;
                if (count_c > cta_c) {
                    pages_0_2 = (count_c - 1 - cta_c) / 96 + 1;
                }
                int pages_c = pages_0_2;
                #pragma unroll 1
                for (int k_6 = 0; k_6 < pages_c; k_6++) {
                    int fs = k_6 % 8;
                    int kt = k_6 % 4;
                    mbarrier_wait(full_addr + (fs) * 8, k_6 / 8 % 2);
                    mbarrier_wait(k_free_addr + (kt) * 8, k_6 / 4 % 2 ^ 1);
                    int src = fs * 2304;
                    int dst = kt * 16384;
                    int gp = tid - 384;
                    int token_3 = gp / 4;
                    int pair = gp % 4;
                    unsigned int _stage32_reg_0[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(stage32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _stage32_reg_0[_lr] = _smem_ptr[(src + token_3 * 16 + 4 * pair) + _lr];
                    }
                    unsigned int _stage32_reg_1[1];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(stage32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _stage32_reg_1[_lr] = _smem_ptr[(src + 2048 + 2 * token_3 + pair / 2) + _lr];
                    }
                    unsigned int scale_word = _stage32_reg_1[0];
                    unsigned int shift = (unsigned int)(pair % 2 * 16);
                    unsigned int scale0 = scale_word >> shift;
                    unsigned int out[8];
                    uint32_t _prmt_b32_0;
                    asm("prmt.b32 %0, %1, %2, 0x0000;" : "=r"(_prmt_b32_0) : "r"(scale0), "r"(scale0));
                    uint32_t qmul4_0, qmul4_1;
                    asm("{\n.reg .b16 q4lo, q4hi;\nmov.b32 {q4lo, q4hi}, %2;\nmul.rn.satfinite.e4m3x4.e2m1x4.e4m3x4 %0, q4lo, %3;\nmul.rn.satfinite.e4m3x4.e2m1x4.e4m3x4 %1, q4hi, %3;\n}" : "=r"(qmul4_0), "=r"(qmul4_1) : "r"((uint32_t)(_stage32_reg_0[0])), "r"((uint32_t)(_prmt_b32_0)));
                    out[0] = qmul4_0;
                    out[1] = qmul4_1;
                    uint32_t qmul4_2, qmul4_3;
                    asm("{\n.reg .b16 q4lo, q4hi;\nmov.b32 {q4lo, q4hi}, %2;\nmul.rn.satfinite.e4m3x4.e2m1x4.e4m3x4 %0, q4lo, %3;\nmul.rn.satfinite.e4m3x4.e2m1x4.e4m3x4 %1, q4hi, %3;\n}" : "=r"(qmul4_2), "=r"(qmul4_3) : "r"((uint32_t)(_stage32_reg_0[1])), "r"((uint32_t)(_prmt_b32_0)));
                    out[2] = qmul4_2;
                    out[3] = qmul4_3;
                    uint32_t _prmt_b32_1;
                    asm("prmt.b32 %0, %1, %2, 0x1111;" : "=r"(_prmt_b32_1) : "r"(scale0), "r"(scale0));
                    uint32_t qmul4_4, qmul4_5;
                    asm("{\n.reg .b16 q4lo, q4hi;\nmov.b32 {q4lo, q4hi}, %2;\nmul.rn.satfinite.e4m3x4.e2m1x4.e4m3x4 %0, q4lo, %3;\nmul.rn.satfinite.e4m3x4.e2m1x4.e4m3x4 %1, q4hi, %3;\n}" : "=r"(qmul4_4), "=r"(qmul4_5) : "r"((uint32_t)(_stage32_reg_0[2])), "r"((uint32_t)(_prmt_b32_1)));
                    out[4] = qmul4_4;
                    out[5] = qmul4_5;
                    uint32_t qmul4_6, qmul4_7;
                    asm("{\n.reg .b16 q4lo, q4hi;\nmov.b32 {q4lo, q4hi}, %2;\nmul.rn.satfinite.e4m3x4.e2m1x4.e4m3x4 %0, q4lo, %3;\nmul.rn.satfinite.e4m3x4.e2m1x4.e4m3x4 %1, q4hi, %3;\n}" : "=r"(qmul4_6), "=r"(qmul4_7) : "r"((uint32_t)(_stage32_reg_0[3])), "r"((uint32_t)(_prmt_b32_1)));
                    out[6] = qmul4_6;
                    out[7] = qmul4_7;
                    int row_at = dst + token_3 * 128;
                    int at0 = row_at + (2 * pair ^ token_3 % 8) * 16;
                    int at1 = row_at + (2 * pair + 1 ^ token_3 % 8) * 16;
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(tile32_addr + (unsigned int)at0), "r"(out[0]), "r"(out[1]), "r"(out[2]), "r"(out[3]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(tile32_addr + (unsigned int)at1), "r"(out[4]), "r"(out[5]), "r"(out[6]), "r"(out[7]) : "memory");
                    int gp_8 = tid - 384 + 128;
                    int token_9 = gp_8 / 4;
                    int pair_10 = gp_8 % 4;
                    unsigned int _stage32_reg_2[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(stage32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _stage32_reg_2[_lr] = _smem_ptr[(src + token_9 * 16 + 4 * pair_10) + _lr];
                    }
                    unsigned int _stage32_reg_3[1];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(stage32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _stage32_reg_3[_lr] = _smem_ptr[(src + 2048 + 2 * token_9 + pair_10 / 2) + _lr];
                    }
                    unsigned int scale_word_11 = _stage32_reg_3[0];
                    unsigned int shift_12 = (unsigned int)(pair_10 % 2 * 16);
                    unsigned int scale0_13 = scale_word_11 >> shift_12;
                    unsigned int out_14[8];
                    uint32_t _prmt_b32_2;
                    asm("prmt.b32 %0, %1, %2, 0x0000;" : "=r"(_prmt_b32_2) : "r"(scale0_13), "r"(scale0_13));
                    uint32_t qmul4_15, qmul4_16;
                    asm("{\n.reg .b16 q4lo, q4hi;\nmov.b32 {q4lo, q4hi}, %2;\nmul.rn.satfinite.e4m3x4.e2m1x4.e4m3x4 %0, q4lo, %3;\nmul.rn.satfinite.e4m3x4.e2m1x4.e4m3x4 %1, q4hi, %3;\n}" : "=r"(qmul4_15), "=r"(qmul4_16) : "r"((uint32_t)(_stage32_reg_2[0])), "r"((uint32_t)(_prmt_b32_2)));
                    out_14[0] = qmul4_15;
                    out_14[1] = qmul4_16;
                    uint32_t qmul4_17, qmul4_18;
                    asm("{\n.reg .b16 q4lo, q4hi;\nmov.b32 {q4lo, q4hi}, %2;\nmul.rn.satfinite.e4m3x4.e2m1x4.e4m3x4 %0, q4lo, %3;\nmul.rn.satfinite.e4m3x4.e2m1x4.e4m3x4 %1, q4hi, %3;\n}" : "=r"(qmul4_17), "=r"(qmul4_18) : "r"((uint32_t)(_stage32_reg_2[1])), "r"((uint32_t)(_prmt_b32_2)));
                    out_14[2] = qmul4_17;
                    out_14[3] = qmul4_18;
                    uint32_t _prmt_b32_3;
                    asm("prmt.b32 %0, %1, %2, 0x1111;" : "=r"(_prmt_b32_3) : "r"(scale0_13), "r"(scale0_13));
                    uint32_t qmul4_19, qmul4_20;
                    asm("{\n.reg .b16 q4lo, q4hi;\nmov.b32 {q4lo, q4hi}, %2;\nmul.rn.satfinite.e4m3x4.e2m1x4.e4m3x4 %0, q4lo, %3;\nmul.rn.satfinite.e4m3x4.e2m1x4.e4m3x4 %1, q4hi, %3;\n}" : "=r"(qmul4_19), "=r"(qmul4_20) : "r"((uint32_t)(_stage32_reg_2[2])), "r"((uint32_t)(_prmt_b32_3)));
                    out_14[4] = qmul4_19;
                    out_14[5] = qmul4_20;
                    uint32_t qmul4_21, qmul4_22;
                    asm("{\n.reg .b16 q4lo, q4hi;\nmov.b32 {q4lo, q4hi}, %2;\nmul.rn.satfinite.e4m3x4.e2m1x4.e4m3x4 %0, q4lo, %3;\nmul.rn.satfinite.e4m3x4.e2m1x4.e4m3x4 %1, q4hi, %3;\n}" : "=r"(qmul4_21), "=r"(qmul4_22) : "r"((uint32_t)(_stage32_reg_2[3])), "r"((uint32_t)(_prmt_b32_3)));
                    out_14[6] = qmul4_21;
                    out_14[7] = qmul4_22;
                    int row_at_23 = dst + token_9 * 128;
                    int at0_24 = row_at_23 + (2 * pair_10 ^ token_9 % 8) * 16;
                    int at1_25 = row_at_23 + (2 * pair_10 + 1 ^ token_9 % 8) * 16;
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(tile32_addr + (unsigned int)at0_24), "r"(out_14[0]), "r"(out_14[1]), "r"(out_14[2]), "r"(out_14[3]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(tile32_addr + (unsigned int)at1_25), "r"(out_14[4]), "r"(out_14[5]), "r"(out_14[6]), "r"(out_14[7]) : "memory");
                    int gp_26 = tid - 384 + 256;
                    int token_27 = gp_26 / 4;
                    int pair_28 = gp_26 % 4;
                    unsigned int _stage32_reg_4[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(stage32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _stage32_reg_4[_lr] = _smem_ptr[(src + token_27 * 16 + 4 * pair_28) + _lr];
                    }
                    unsigned int _stage32_reg_5[1];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(stage32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _stage32_reg_5[_lr] = _smem_ptr[(src + 2048 + 2 * token_27 + pair_28 / 2) + _lr];
                    }
                    unsigned int scale_word_29 = _stage32_reg_5[0];
                    unsigned int shift_30 = (unsigned int)(pair_28 % 2 * 16);
                    unsigned int scale0_31 = scale_word_29 >> shift_30;
                    unsigned int out_32[8];
                    uint32_t _prmt_b32_4;
                    asm("prmt.b32 %0, %1, %2, 0x0000;" : "=r"(_prmt_b32_4) : "r"(scale0_31), "r"(scale0_31));
                    uint32_t qmul4_33, qmul4_34;
                    asm("{\n.reg .b16 q4lo, q4hi;\nmov.b32 {q4lo, q4hi}, %2;\nmul.rn.satfinite.e4m3x4.e2m1x4.e4m3x4 %0, q4lo, %3;\nmul.rn.satfinite.e4m3x4.e2m1x4.e4m3x4 %1, q4hi, %3;\n}" : "=r"(qmul4_33), "=r"(qmul4_34) : "r"((uint32_t)(_stage32_reg_4[0])), "r"((uint32_t)(_prmt_b32_4)));
                    out_32[0] = qmul4_33;
                    out_32[1] = qmul4_34;
                    uint32_t qmul4_35, qmul4_36;
                    asm("{\n.reg .b16 q4lo, q4hi;\nmov.b32 {q4lo, q4hi}, %2;\nmul.rn.satfinite.e4m3x4.e2m1x4.e4m3x4 %0, q4lo, %3;\nmul.rn.satfinite.e4m3x4.e2m1x4.e4m3x4 %1, q4hi, %3;\n}" : "=r"(qmul4_35), "=r"(qmul4_36) : "r"((uint32_t)(_stage32_reg_4[1])), "r"((uint32_t)(_prmt_b32_4)));
                    out_32[2] = qmul4_35;
                    out_32[3] = qmul4_36;
                    uint32_t _prmt_b32_5;
                    asm("prmt.b32 %0, %1, %2, 0x1111;" : "=r"(_prmt_b32_5) : "r"(scale0_31), "r"(scale0_31));
                    uint32_t qmul4_37, qmul4_38;
                    asm("{\n.reg .b16 q4lo, q4hi;\nmov.b32 {q4lo, q4hi}, %2;\nmul.rn.satfinite.e4m3x4.e2m1x4.e4m3x4 %0, q4lo, %3;\nmul.rn.satfinite.e4m3x4.e2m1x4.e4m3x4 %1, q4hi, %3;\n}" : "=r"(qmul4_37), "=r"(qmul4_38) : "r"((uint32_t)(_stage32_reg_4[2])), "r"((uint32_t)(_prmt_b32_5)));
                    out_32[4] = qmul4_37;
                    out_32[5] = qmul4_38;
                    uint32_t qmul4_39, qmul4_40;
                    asm("{\n.reg .b16 q4lo, q4hi;\nmov.b32 {q4lo, q4hi}, %2;\nmul.rn.satfinite.e4m3x4.e2m1x4.e4m3x4 %0, q4lo, %3;\nmul.rn.satfinite.e4m3x4.e2m1x4.e4m3x4 %1, q4hi, %3;\n}" : "=r"(qmul4_39), "=r"(qmul4_40) : "r"((uint32_t)(_stage32_reg_4[3])), "r"((uint32_t)(_prmt_b32_5)));
                    out_32[6] = qmul4_39;
                    out_32[7] = qmul4_40;
                    int row_at_41 = dst + token_27 * 128;
                    int at0_42 = row_at_41 + (2 * pair_28 ^ token_27 % 8) * 16;
                    int at1_43 = row_at_41 + (2 * pair_28 + 1 ^ token_27 % 8) * 16;
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(tile32_addr + (unsigned int)at0_42), "r"(out_32[0]), "r"(out_32[1]), "r"(out_32[2]), "r"(out_32[3]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(tile32_addr + (unsigned int)at1_43), "r"(out_32[4]), "r"(out_32[5]), "r"(out_32[6]), "r"(out_32[7]) : "memory");
                    int gp_44 = tid - 384 + 384;
                    int token_45 = gp_44 / 4;
                    int pair_46 = gp_44 % 4;
                    unsigned int _stage32_reg_6[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(stage32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _stage32_reg_6[_lr] = _smem_ptr[(src + token_45 * 16 + 4 * pair_46) + _lr];
                    }
                    unsigned int _stage32_reg_7[1];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(stage32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _stage32_reg_7[_lr] = _smem_ptr[(src + 2048 + 2 * token_45 + pair_46 / 2) + _lr];
                    }
                    unsigned int scale_word_47 = _stage32_reg_7[0];
                    unsigned int shift_48 = (unsigned int)(pair_46 % 2 * 16);
                    unsigned int scale0_49 = scale_word_47 >> shift_48;
                    unsigned int out_50[8];
                    uint32_t _prmt_b32_6;
                    asm("prmt.b32 %0, %1, %2, 0x0000;" : "=r"(_prmt_b32_6) : "r"(scale0_49), "r"(scale0_49));
                    uint32_t qmul4_51, qmul4_52;
                    asm("{\n.reg .b16 q4lo, q4hi;\nmov.b32 {q4lo, q4hi}, %2;\nmul.rn.satfinite.e4m3x4.e2m1x4.e4m3x4 %0, q4lo, %3;\nmul.rn.satfinite.e4m3x4.e2m1x4.e4m3x4 %1, q4hi, %3;\n}" : "=r"(qmul4_51), "=r"(qmul4_52) : "r"((uint32_t)(_stage32_reg_6[0])), "r"((uint32_t)(_prmt_b32_6)));
                    out_50[0] = qmul4_51;
                    out_50[1] = qmul4_52;
                    uint32_t qmul4_53, qmul4_54;
                    asm("{\n.reg .b16 q4lo, q4hi;\nmov.b32 {q4lo, q4hi}, %2;\nmul.rn.satfinite.e4m3x4.e2m1x4.e4m3x4 %0, q4lo, %3;\nmul.rn.satfinite.e4m3x4.e2m1x4.e4m3x4 %1, q4hi, %3;\n}" : "=r"(qmul4_53), "=r"(qmul4_54) : "r"((uint32_t)(_stage32_reg_6[1])), "r"((uint32_t)(_prmt_b32_6)));
                    out_50[2] = qmul4_53;
                    out_50[3] = qmul4_54;
                    uint32_t _prmt_b32_7;
                    asm("prmt.b32 %0, %1, %2, 0x1111;" : "=r"(_prmt_b32_7) : "r"(scale0_49), "r"(scale0_49));
                    uint32_t qmul4_55, qmul4_56;
                    asm("{\n.reg .b16 q4lo, q4hi;\nmov.b32 {q4lo, q4hi}, %2;\nmul.rn.satfinite.e4m3x4.e2m1x4.e4m3x4 %0, q4lo, %3;\nmul.rn.satfinite.e4m3x4.e2m1x4.e4m3x4 %1, q4hi, %3;\n}" : "=r"(qmul4_55), "=r"(qmul4_56) : "r"((uint32_t)(_stage32_reg_6[2])), "r"((uint32_t)(_prmt_b32_7)));
                    out_50[4] = qmul4_55;
                    out_50[5] = qmul4_56;
                    uint32_t qmul4_57, qmul4_58;
                    asm("{\n.reg .b16 q4lo, q4hi;\nmov.b32 {q4lo, q4hi}, %2;\nmul.rn.satfinite.e4m3x4.e2m1x4.e4m3x4 %0, q4lo, %3;\nmul.rn.satfinite.e4m3x4.e2m1x4.e4m3x4 %1, q4hi, %3;\n}" : "=r"(qmul4_57), "=r"(qmul4_58) : "r"((uint32_t)(_stage32_reg_6[3])), "r"((uint32_t)(_prmt_b32_7)));
                    out_50[6] = qmul4_57;
                    out_50[7] = qmul4_58;
                    int row_at_59 = dst + token_45 * 128;
                    int at0_60 = row_at_59 + (2 * pair_46 ^ token_45 % 8) * 16;
                    int at1_61 = row_at_59 + (2 * pair_46 + 1 ^ token_45 % 8) * 16;
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(tile32_addr + (unsigned int)at0_60), "r"(out_50[0]), "r"(out_50[1]), "r"(out_50[2]), "r"(out_50[3]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(tile32_addr + (unsigned int)at1_61), "r"(out_50[4]), "r"(out_50[5]), "r"(out_50[6]), "r"(out_50[7]) : "memory");
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncwarp();
                    if (elect_sync()) {
                        mbarrier_arrive(free_addr + (fs) * 8);
                        mbarrier_arrive(k_full_addr + (kt) * 8);
                    }
                }
            }
        }
    }

    // Cleanup
    __syncthreads(); // barrier before TMEM dealloc

    if (warp == 0) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(tmem_addr_storage[0]), "r"(64));
    }
}

} // extern "C"

