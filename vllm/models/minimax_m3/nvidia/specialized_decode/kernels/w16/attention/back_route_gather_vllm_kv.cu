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

__device__ __forceinline__ int make_warp_uniform(int x) {
    int result;
    asm volatile("shfl.sync.idx.b32 %0, %1, 0, 0x1F, 0xFFFFFFFF;"
                 : "=r"(result) : "r"(x));
    return result;
}

template <typename T, int N>
struct LoomParamArray {
    T v[N];
    __device__ __forceinline__ const T& operator[](int i) const { return v[i]; }
};

#define LOOM_INF CUDART_INF_F
#define NUM_MAIN_STAGES 1
#define SMEM_KV_TILES_OFF 1024
#define SMEM_KV_TILES_STAGE_BYTES 18432
#define SMEM_KV_TILES_STRIDE 18432
#define SMEM_RING32_OFF 1024
#define SMEM_RING32_STAGE_BYTES 32768
#define SMEM_RING32_STRIDE 32768
#define SMEM_PART_OFF 33792
#define SMEM_PART_STAGE_BYTES 8192
#define SMEM_PART_STRIDE 8192
#define SMEM_PML_OFF 41984
#define SMEM_PML_STAGE_BYTES 128
#define SMEM_PML_STRIDE 128
#define SMEM_RECV_O_OFF 42112
#define SMEM_RECV_O_STAGE_BYTES 2048
#define SMEM_RECV_O_STRIDE 2048
#define SMEM_RECV_ML_OFF 44160
#define SMEM_RECV_ML_STAGE_BYTES 128
#define SMEM_RECV_ML_STRIDE 128
#define SMEM_PB32_OFF 44288
#define SMEM_PB32_STAGE_BYTES 4352
#define SMEM_PB32_STRIDE 4352
#define SMEM_XCH_OFF 48640
#define SMEM_XCH_STAGE_BYTES 512
#define SMEM_XCH_STRIDE 512
#define SMEM_META_OFF 49152
#define SMEM_META_STAGE_BYTES 144
#define SMEM_META_STRIDE 144
#define SMEM_QBUF_OFF 49296
#define SMEM_QBUF_STAGE_BYTES 1024
#define SMEM_QBUF_STRIDE 1024
#define SMEM_QBUF32_OFF 49296
#define SMEM_QBUF32_STAGE_BYTES 1024
#define SMEM_QBUF32_STRIDE 1024
#define SMEM_IDS_OFF 50320
#define SMEM_IDS_STAGE_BYTES 64
#define SMEM_IDS_STRIDE 64
#define SMEM_SEL_LISTS_OFF 50384
#define SMEM_SEL_LISTS_STAGE_BYTES 12288
#define SMEM_SEL_LISTS_STRIDE 12288
#define SMEM_SURV_KEY_OFF 62672
#define SMEM_SURV_KEY_STAGE_BYTES 1024
#define SMEM_SURV_KEY_STRIDE 1024
#define SMEM_SURV_IDX_OFF 63696
#define SMEM_SURV_IDX_STAGE_BYTES 1024
#define SMEM_SURV_IDX_STRIDE 1024
#define SMEM_BITS_OFF 64720
#define SMEM_BITS_STAGE_BYTES 1152
#define SMEM_BITS_STRIDE 1152
#define SMEM_SEL_SCORES_OFF 65872
#define SMEM_SEL_SCORES_STAGE_BYTES 32896
#define SMEM_SEL_SCORES_STRIDE 32896
#define SMEM_SEL_CTL_OFF 98768
#define SMEM_SEL_CTL_STAGE_BYTES 128
#define SMEM_SEL_CTL_STRIDE 128
#define SMEM_SEL_CTL_U_OFF 98768
#define SMEM_SEL_CTL_U_STAGE_BYTES 128
#define SMEM_SEL_CTL_U_STRIDE 128
#define SMEM_W_TILES_OFF 105472
#define SMEM_W_TILES_STAGE_BYTES 8192
#define SMEM_W_TILES_STRIDE 8192
#define SMEM_W_SCALES_OFF 138240
#define SMEM_W_SCALES_STAGE_BYTES 1024
#define SMEM_W_SCALES_STRIDE 1024
#define SMEM_CODES32_OFF 139264
#define SMEM_CODES32_STAGE_BYTES 2112
#define SMEM_CODES32_STRIDE 2112
#define SMEM_X_SCALES_OFF 141376
#define SMEM_X_SCALES_STAGE_BYTES 256
#define SMEM_X_SCALES_STRIDE 256
#define SMEM_PARTIAL_OFF 141632
#define SMEM_PARTIAL_STAGE_BYTES 8192
#define SMEM_PARTIAL_STRIDE 8192
#define SMEM_ROUTE_FOLD_OFF 149824
#define SMEM_ROUTE_FOLD_STAGE_BYTES 8192
#define SMEM_ROUTE_FOLD_STRIDE 8192
#define SMEM_ROUTE_Q_OFF 158016
#define SMEM_ROUTE_Q_STAGE_BYTES 64
#define SMEM_ROUTE_Q_STRIDE 64
#define SMEM_ROUTE_OUT_OFF 158080
#define SMEM_ROUTE_OUT_STAGE_BYTES 64
#define SMEM_ROUTE_OUT_STRIDE 64
#define SMEM_SEL_MINS_OFF 98896
#define SMEM_SEL_MINS_STAGE_BYTES 6144
#define SMEM_SEL_MINS_STRIDE 6144
#define SMEM_TOTAL 158208
#define THREADS 288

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


__device__ __forceinline__ float approx_exp2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}


__device__ __forceinline__ float max_noftz(float a, float b) {
    float c;
    asm("max.f32 %0, %1, %2;" : "=f"(c) : "f"(a), "f"(b));
    return c;
}


__device__ __forceinline__ void fence_async_shared() {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}


__device__ __forceinline__ uint64_t desc_encode(uint64_t x) {
    return (x & 0x3FFFFULL) >> 4ULL;
}


__device__ __forceinline__ uint64_t make_smem_desc(int addr) {
    const int SBO = 1024;
    return desc_encode(addr)
         | (desc_encode(SBO) << 32ULL)
         | (1ULL << 46ULL)
         | (2ULL << 61ULL);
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

__global__ __launch_bounds__(288, 1) __cluster_dims__(16,1,1) void
kernel_mm3c_katt_b(uint8_t* KV, int* KvTable, const __grid_constant__ CUtensorMap W, unsigned int* Lists, float* Scores, __nv_bfloat16* Q, int* Control, uint8_t* S, int* Arrivals, int* Sel, __nv_bfloat16* O, unsigned int* O32, __nv_bfloat16* Y, unsigned long long* Trace, int pages, float scale_log2, int rank, int publish_buffer, const LoomParamArray<unsigned long long, 16> peers, unsigned int* Residual, float* RouteFold, float* RouteGate, const LoomParamArray<unsigned long long, 16> route_peers, int* Epoch, int list_buffer, int ordinal, const LoomParamArray<unsigned long long, 5> sp4_bases, unsigned long long* OWords)
{
    const int tid = threadIdx.x;
    const int warp = make_warp_uniform(tid / 32);
    const int lane = tid % 32;

    extern __shared__ __align__(1024) char smem_raw[];
    int smem;
    smem = (int)(unsigned long long)__cvta_generic_to_shared(smem_raw);

    const int mbar_base = smem;
    #define full_addr (mbar_base + 0)
    #define meta_full_addr (mbar_base + 8)
    #define q_full_addr (mbar_base + 16)
    #define weights_full_addr (mbar_base + 24)
    #define o_ready_addr (mbar_base + 32)
    #define thr_full_addr (mbar_base + 40)
    #define sel_full_addr (mbar_base + 48)
    #define recv_full_addr (mbar_base + 56)
    #define gather_full_addr (mbar_base + 64)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;
    const unsigned int clusters_x = gridDim.x / 16;
    const unsigned int cluster_id = ((blockIdx.z * gridDim.y + blockIdx.y) * clusters_x) + blockIdx.x / 16;
    const unsigned int num_clusters = clusters_x * gridDim.y * gridDim.z;

    int cta_rank;
    asm volatile("mov.b32 %0, %%cluster_ctarank;" : "=r"(cta_rank));

    // Kernel setup ops
    uint8_t* kv_tiles = reinterpret_cast<uint8_t*>(smem_raw + 1024);
    const int kv_tiles_addr = smem + 1024;
    unsigned int* ring32 = reinterpret_cast<unsigned int*>(smem_raw + 1024);
    const int ring32_addr = smem + 1024;
    float* part = reinterpret_cast<float*>(smem_raw + 33792);
    const int part_addr = smem + 33792;
    float* pml = reinterpret_cast<float*>(smem_raw + 41984);
    const int pml_addr = smem + 41984;
    unsigned int* recv_o = reinterpret_cast<unsigned int*>(smem_raw + 42112);
    const int recv_o_addr = smem + 42112;
    unsigned int* recv_ml = reinterpret_cast<unsigned int*>(smem_raw + 44160);
    const int recv_ml_addr = smem + 44160;
    unsigned int* pb32 = reinterpret_cast<unsigned int*>(smem_raw + 44288);
    const int pb32_addr = smem + 44288;
    float* xch = reinterpret_cast<float*>(smem_raw + 48640);
    const int xch_addr = smem + 48640;
    int* meta = reinterpret_cast<int*>(smem_raw + 49152);
    const int meta_addr = smem + 49152;
    __nv_bfloat16* qbuf = reinterpret_cast<__nv_bfloat16*>(smem_raw + 49296);
    const int qbuf_addr = smem + 49296;
    unsigned int* qbuf32 = reinterpret_cast<unsigned int*>(smem_raw + 49296);
    const int qbuf32_addr = smem + 49296;
    int* ids = reinterpret_cast<int*>(smem_raw + 50320);
    const int ids_addr = smem + 50320;
    unsigned int* sel_lists = reinterpret_cast<unsigned int*>(smem_raw + 50384);
    const int sel_lists_addr = smem + 50384;
    unsigned int* surv_key = reinterpret_cast<unsigned int*>(smem_raw + 62672);
    const int surv_key_addr = smem + 62672;
    unsigned int* surv_idx = reinterpret_cast<unsigned int*>(smem_raw + 63696);
    const int surv_idx_addr = smem + 63696;
    unsigned int* bits = reinterpret_cast<unsigned int*>(smem_raw + 64720);
    const int bits_addr = smem + 64720;
    float* sel_scores = reinterpret_cast<float*>(smem_raw + 65872);
    const int sel_scores_addr = smem + 65872;
    int* sel_ctl = reinterpret_cast<int*>(smem_raw + 98768);
    const int sel_ctl_addr = smem + 98768;
    unsigned int* sel_ctl_u = reinterpret_cast<unsigned int*>(smem_raw + 98768);
    const int sel_ctl_u_addr = smem + 98768;
    uint8_t* w_tiles = reinterpret_cast<uint8_t*>(smem_raw + 105472);
    const int w_tiles_addr = smem + 105472;
    uint8_t* w_scales = reinterpret_cast<uint8_t*>(smem_raw + 138240);
    const int w_scales_addr = smem + 138240;
    unsigned int* codes32 = reinterpret_cast<unsigned int*>(smem_raw + 139264);
    const int codes32_addr = smem + 139264;
    float* x_scales = reinterpret_cast<float*>(smem_raw + 141376);
    const int x_scales_addr = smem + 141376;
    float* partial = reinterpret_cast<float*>(smem_raw + 141632);
    const int partial_addr = smem + 141632;
    float* route_fold = reinterpret_cast<float*>(smem_raw + 149824);
    const int route_fold_addr = smem + 149824;
    float* route_q = reinterpret_cast<float*>(smem_raw + 158016);
    const int route_q_addr = smem + 158016;
    float* route_out = reinterpret_cast<float*>(smem_raw + 158080);
    const int route_out_addr = smem + 158080;
    unsigned int* sel_mins = reinterpret_cast<unsigned int*>(smem_raw + 98896);
    const int sel_mins_addr = smem + 98896;

    // Mbarrier init (9 pipeline groups, 0 ordered-sequence groups, 9 barriers)
    // Mbarriers at smem_raw[0..72)

    if (warp == 0) {
        uint32_t leader = elect_sync();
        if (leader) {
            // full: 1 barriers, init_count=1
            mbarrier_init(smem + 0, 1);
            // meta_full: 1 barriers, init_count=1
            mbarrier_init(smem + 8, 1);
            // q_full: 1 barriers, init_count=1
            mbarrier_init(smem + 16, 1);
            // weights_full: 1 barriers, init_count=1
            mbarrier_init(smem + 24, 1);
            // o_ready: 1 barriers, init_count=1
            mbarrier_init(smem + 32, 1);
            // thr_full: 1 barriers, init_count=1
            mbarrier_init(smem + 40, 1);
            // sel_full: 1 barriers, init_count=1
            mbarrier_init(smem + 48, 1);
            // recv_full: 1 barriers, init_count=1
            mbarrier_init(smem + 56, 1);
            // gather_full: 1 barriers, init_count=1
            mbarrier_init(smem + 64, 1);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");

    // ---- Role: compute ----
    if (warp <= 7) {
        { // compute_main
            int cluster_c = blockIdx.x / 16;
            int rank_c2 = blockIdx.x % 16;
            int tid_0 = tid;
            int warp_c = warp;
            if (cluster_c < 4) {
                int row_c = cluster_c;
                int lane_c = lane;
                if (warp_c == 7) {
                    asm volatile("griddepcontrol.wait;" ::: "memory");
                    int own_g = rank % 4;
                    int peer_g = lane_c / 6;
                    int source_g = peer_g;
                    if (peer_g >= own_g) {
                        source_g = peer_g + 1;
                    }
                    int scan_g = rank_c2 + 16 * (lane_c % 6);
                    int slot_g = 4 * scan_g + source_g;
                    int record_g = (((list_buffer * 4 + source_g) * 4 + row_c) * 96 + scan_g) * 3;
                    unsigned long long first_g = sp4_bases[0] + (unsigned long long)record_g * 16;
                    unsigned long long second_g = first_g + 16;
                    unsigned long long third_g = second_g + 16;
                    unsigned int zero_g[4];
                    #pragma unroll
                    for (int z = 0; z < 4; z++) {
                        zero_g[z] = 0;
                    }
                    unsigned int words_g[12];
                    #pragma unroll
                    for (int w0 = 0; w0 < 12; w0++) {
                        words_g[w0] = 0;
                    }
                    int pending_g = 0;
                    if (lane_c < 18) {
                        pending_g = 1;
                    }
                    for (int _round = 0; _round < 1; _round += 0) {
                        if (pending_g != 0) {
                            uint32_t _sysv_ld_0[4];
                            asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_0[0]), "=r"(_sysv_ld_0[1]), "=r"(_sysv_ld_0[2]), "=r"(_sysv_ld_0[3]) : "l"(reinterpret_cast<unsigned int*>(first_g)) : "memory");
                            uint32_t _sysv_ld_1[4];
                            asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_1[0]), "=r"(_sysv_ld_1[1]), "=r"(_sysv_ld_1[2]), "=r"(_sysv_ld_1[3]) : "l"(reinterpret_cast<unsigned int*>(second_g)) : "memory");
                            uint32_t _sysv_ld_2[4];
                            asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_2[0]), "=r"(_sysv_ld_2[1]), "=r"(_sysv_ld_2[2]), "=r"(_sysv_ld_2[3]) : "l"(reinterpret_cast<unsigned int*>(third_g)) : "memory");
                            #pragma unroll
                            for (int w1 = 0; w1 < 4; w1++) {
                                words_g[w1] = _sysv_ld_0[w1];
                                words_g[4 + w1] = _sysv_ld_1[w1];
                                words_g[8 + w1] = _sysv_ld_2[w1];
                            }
                            int complete = 0;
                            if (_sysv_ld_0[0] != 0 && _sysv_ld_0[1] != 0 && _sysv_ld_0[2] != 0 && _sysv_ld_0[3] != 0) {
                                complete = 1;
                            }
                            int complete_0 = 0;
                            if (_sysv_ld_1[0] != 0 && _sysv_ld_1[1] != 0 && _sysv_ld_1[2] != 0 && _sysv_ld_1[3] != 0) {
                                complete_0 = 1;
                            }
                            int complete_1 = 0;
                            if (_sysv_ld_2[0] != 0 && _sysv_ld_2[1] != 0 && _sysv_ld_2[2] != 0 && _sysv_ld_2[3] != 0) {
                                complete_1 = 1;
                            }
                            if (complete != 0 && complete_0 != 0 && complete_1 != 0) {
                                pending_g = 0;
                                asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(first_g)), "r"((zero_g)[0]), "r"((zero_g)[1]), "r"((zero_g)[2]), "r"((zero_g)[3]) : "memory");
                                asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(second_g)), "r"((zero_g)[0]), "r"((zero_g)[1]), "r"((zero_g)[2]), "r"((zero_g)[3]) : "memory");
                                asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(third_g)), "r"((zero_g)[0]), "r"((zero_g)[1]), "r"((zero_g)[2]), "r"((zero_g)[3]) : "memory");
                            }
                        }
                        int _vote_5 = __any_sync(0xFFFFFFFF, pending_g != 0);
                        if (_vote_5 == 0) {
                            break;
                        }
                    }
                    unsigned int dec_g[8];
                    unsigned int key = words_g[0] ^ 4294967295u;
                    unsigned int index = words_g[1] & 3221225471u;
                    dec_g[0] = key;
                    dec_g[1] = index;
                    unsigned int key_0 = words_g[2] ^ 4294967295u;
                    unsigned int index_1 = words_g[3] & 3221225471u;
                    dec_g[2] = key_0;
                    dec_g[3] = index_1;
                    unsigned int key_2 = words_g[4] ^ 4294967295u;
                    unsigned int index_3 = words_g[5] & 3221225471u;
                    dec_g[4] = key_2;
                    dec_g[5] = index_3;
                    unsigned int key_4 = words_g[6] ^ 4294967295u;
                    unsigned int index_5 = words_g[7] & 3221225471u;
                    dec_g[6] = key_4;
                    dec_g[7] = index_5;
                    unsigned int minimum_g = words_g[8] ^ 4294967295u;
                    if (lane_c < 18) {
                        sel_lists[slot_g * 8] = dec_g[0];
                        sel_lists[slot_g * 8 + 1] = dec_g[1];
                        sel_lists[slot_g * 8 + 2] = dec_g[2];
                        sel_lists[slot_g * 8 + 3] = dec_g[3];
                        sel_lists[slot_g * 8 + 4] = dec_g[4];
                        sel_lists[slot_g * 8 + 5] = dec_g[5];
                        sel_lists[slot_g * 8 + 6] = dec_g[6];
                        sel_lists[slot_g * 8 + 7] = dec_g[7];
                        sel_mins[slot_g * 4] = minimum_g;
                        int target_t = 0;
                        if (rank_c2 <= 0) {
                            target_t = 1;
                        }
                        uint32_t _mapa_0;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_0) : "r"(gather_full_addr), "r"(target_t));
                        uint32_t _mapa_1;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_1) : "r"(sel_lists_addr + (unsigned int)(slot_g * 8 * 4)), "r"(target_t));
                        asm volatile(
                            "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                            :: "r"(_mapa_1), "r"(dec_g[0]), "r"(dec_g[1]), "r"(dec_g[2]), "r"(dec_g[3]), "r"(_mapa_0) : "memory");
                        uint32_t _mapa_2;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_2) : "r"(sel_lists_addr + (unsigned int)((slot_g * 8 + 4) * 4)), "r"(target_t));
                        asm volatile(
                            "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                            :: "r"(_mapa_2), "r"(dec_g[4]), "r"(dec_g[5]), "r"(dec_g[6]), "r"(dec_g[7]), "r"(_mapa_0) : "memory");
                        uint32_t _mapa_3;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_3) : "r"(sel_mins_addr + (unsigned int)(slot_g * 16)), "r"(target_t));
                        asm volatile(
                            "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                            :: "r"(_mapa_3), "r"(minimum_g), "r"(0), "r"(0), "r"(0), "r"(_mapa_0) : "memory");
                        int target_t_0 = 1;
                        if (rank_c2 <= 1) {
                            target_t_0 = 2;
                        }
                        uint32_t _mapa_4;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_4) : "r"(gather_full_addr), "r"(target_t_0));
                        uint32_t _mapa_5;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_5) : "r"(sel_lists_addr + (unsigned int)(slot_g * 8 * 4)), "r"(target_t_0));
                        asm volatile(
                            "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                            :: "r"(_mapa_5), "r"(dec_g[0]), "r"(dec_g[1]), "r"(dec_g[2]), "r"(dec_g[3]), "r"(_mapa_4) : "memory");
                        uint32_t _mapa_6;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_6) : "r"(sel_lists_addr + (unsigned int)((slot_g * 8 + 4) * 4)), "r"(target_t_0));
                        asm volatile(
                            "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                            :: "r"(_mapa_6), "r"(dec_g[4]), "r"(dec_g[5]), "r"(dec_g[6]), "r"(dec_g[7]), "r"(_mapa_4) : "memory");
                        uint32_t _mapa_7;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_7) : "r"(sel_mins_addr + (unsigned int)(slot_g * 16)), "r"(target_t_0));
                        asm volatile(
                            "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                            :: "r"(_mapa_7), "r"(minimum_g), "r"(0), "r"(0), "r"(0), "r"(_mapa_4) : "memory");
                        int target_t_1 = 2;
                        if (rank_c2 <= 2) {
                            target_t_1 = 3;
                        }
                        uint32_t _mapa_8;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_8) : "r"(gather_full_addr), "r"(target_t_1));
                        uint32_t _mapa_9;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_9) : "r"(sel_lists_addr + (unsigned int)(slot_g * 8 * 4)), "r"(target_t_1));
                        asm volatile(
                            "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                            :: "r"(_mapa_9), "r"(dec_g[0]), "r"(dec_g[1]), "r"(dec_g[2]), "r"(dec_g[3]), "r"(_mapa_8) : "memory");
                        uint32_t _mapa_10;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_10) : "r"(sel_lists_addr + (unsigned int)((slot_g * 8 + 4) * 4)), "r"(target_t_1));
                        asm volatile(
                            "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                            :: "r"(_mapa_10), "r"(dec_g[4]), "r"(dec_g[5]), "r"(dec_g[6]), "r"(dec_g[7]), "r"(_mapa_8) : "memory");
                        uint32_t _mapa_11;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_11) : "r"(sel_mins_addr + (unsigned int)(slot_g * 16)), "r"(target_t_1));
                        asm volatile(
                            "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                            :: "r"(_mapa_11), "r"(minimum_g), "r"(0), "r"(0), "r"(0), "r"(_mapa_8) : "memory");
                        int target_t_2 = 3;
                        if (rank_c2 <= 3) {
                            target_t_2 = 4;
                        }
                        uint32_t _mapa_12;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_12) : "r"(gather_full_addr), "r"(target_t_2));
                        uint32_t _mapa_13;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_13) : "r"(sel_lists_addr + (unsigned int)(slot_g * 8 * 4)), "r"(target_t_2));
                        asm volatile(
                            "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                            :: "r"(_mapa_13), "r"(dec_g[0]), "r"(dec_g[1]), "r"(dec_g[2]), "r"(dec_g[3]), "r"(_mapa_12) : "memory");
                        uint32_t _mapa_14;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_14) : "r"(sel_lists_addr + (unsigned int)((slot_g * 8 + 4) * 4)), "r"(target_t_2));
                        asm volatile(
                            "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                            :: "r"(_mapa_14), "r"(dec_g[4]), "r"(dec_g[5]), "r"(dec_g[6]), "r"(dec_g[7]), "r"(_mapa_12) : "memory");
                        uint32_t _mapa_15;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_15) : "r"(sel_mins_addr + (unsigned int)(slot_g * 16)), "r"(target_t_2));
                        asm volatile(
                            "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                            :: "r"(_mapa_15), "r"(minimum_g), "r"(0), "r"(0), "r"(0), "r"(_mapa_12) : "memory");
                        int target_t_3 = 4;
                        if (rank_c2 <= 4) {
                            target_t_3 = 5;
                        }
                        uint32_t _mapa_16;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_16) : "r"(gather_full_addr), "r"(target_t_3));
                        uint32_t _mapa_17;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_17) : "r"(sel_lists_addr + (unsigned int)(slot_g * 8 * 4)), "r"(target_t_3));
                        asm volatile(
                            "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                            :: "r"(_mapa_17), "r"(dec_g[0]), "r"(dec_g[1]), "r"(dec_g[2]), "r"(dec_g[3]), "r"(_mapa_16) : "memory");
                        uint32_t _mapa_18;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_18) : "r"(sel_lists_addr + (unsigned int)((slot_g * 8 + 4) * 4)), "r"(target_t_3));
                        asm volatile(
                            "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                            :: "r"(_mapa_18), "r"(dec_g[4]), "r"(dec_g[5]), "r"(dec_g[6]), "r"(dec_g[7]), "r"(_mapa_16) : "memory");
                        uint32_t _mapa_19;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_19) : "r"(sel_mins_addr + (unsigned int)(slot_g * 16)), "r"(target_t_3));
                        asm volatile(
                            "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                            :: "r"(_mapa_19), "r"(minimum_g), "r"(0), "r"(0), "r"(0), "r"(_mapa_16) : "memory");
                        int target_t_4 = 5;
                        if (rank_c2 <= 5) {
                            target_t_4 = 6;
                        }
                        uint32_t _mapa_20;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_20) : "r"(gather_full_addr), "r"(target_t_4));
                        uint32_t _mapa_21;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_21) : "r"(sel_lists_addr + (unsigned int)(slot_g * 8 * 4)), "r"(target_t_4));
                        asm volatile(
                            "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                            :: "r"(_mapa_21), "r"(dec_g[0]), "r"(dec_g[1]), "r"(dec_g[2]), "r"(dec_g[3]), "r"(_mapa_20) : "memory");
                        uint32_t _mapa_22;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_22) : "r"(sel_lists_addr + (unsigned int)((slot_g * 8 + 4) * 4)), "r"(target_t_4));
                        asm volatile(
                            "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                            :: "r"(_mapa_22), "r"(dec_g[4]), "r"(dec_g[5]), "r"(dec_g[6]), "r"(dec_g[7]), "r"(_mapa_20) : "memory");
                        uint32_t _mapa_23;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_23) : "r"(sel_mins_addr + (unsigned int)(slot_g * 16)), "r"(target_t_4));
                        asm volatile(
                            "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                            :: "r"(_mapa_23), "r"(minimum_g), "r"(0), "r"(0), "r"(0), "r"(_mapa_20) : "memory");
                        int target_t_5 = 6;
                        if (rank_c2 <= 6) {
                            target_t_5 = 7;
                        }
                        uint32_t _mapa_24;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_24) : "r"(gather_full_addr), "r"(target_t_5));
                        uint32_t _mapa_25;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_25) : "r"(sel_lists_addr + (unsigned int)(slot_g * 8 * 4)), "r"(target_t_5));
                        asm volatile(
                            "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                            :: "r"(_mapa_25), "r"(dec_g[0]), "r"(dec_g[1]), "r"(dec_g[2]), "r"(dec_g[3]), "r"(_mapa_24) : "memory");
                        uint32_t _mapa_26;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_26) : "r"(sel_lists_addr + (unsigned int)((slot_g * 8 + 4) * 4)), "r"(target_t_5));
                        asm volatile(
                            "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                            :: "r"(_mapa_26), "r"(dec_g[4]), "r"(dec_g[5]), "r"(dec_g[6]), "r"(dec_g[7]), "r"(_mapa_24) : "memory");
                        uint32_t _mapa_27;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_27) : "r"(sel_mins_addr + (unsigned int)(slot_g * 16)), "r"(target_t_5));
                        asm volatile(
                            "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                            :: "r"(_mapa_27), "r"(minimum_g), "r"(0), "r"(0), "r"(0), "r"(_mapa_24) : "memory");
                        int target_t_6 = 7;
                        if (rank_c2 <= 7) {
                            target_t_6 = 8;
                        }
                        uint32_t _mapa_28;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_28) : "r"(gather_full_addr), "r"(target_t_6));
                        uint32_t _mapa_29;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_29) : "r"(sel_lists_addr + (unsigned int)(slot_g * 8 * 4)), "r"(target_t_6));
                        asm volatile(
                            "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                            :: "r"(_mapa_29), "r"(dec_g[0]), "r"(dec_g[1]), "r"(dec_g[2]), "r"(dec_g[3]), "r"(_mapa_28) : "memory");
                        uint32_t _mapa_30;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_30) : "r"(sel_lists_addr + (unsigned int)((slot_g * 8 + 4) * 4)), "r"(target_t_6));
                        asm volatile(
                            "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                            :: "r"(_mapa_30), "r"(dec_g[4]), "r"(dec_g[5]), "r"(dec_g[6]), "r"(dec_g[7]), "r"(_mapa_28) : "memory");
                        uint32_t _mapa_31;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_31) : "r"(sel_mins_addr + (unsigned int)(slot_g * 16)), "r"(target_t_6));
                        asm volatile(
                            "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                            :: "r"(_mapa_31), "r"(minimum_g), "r"(0), "r"(0), "r"(0), "r"(_mapa_28) : "memory");
                        int target_t_7 = 8;
                        if (rank_c2 <= 8) {
                            target_t_7 = 9;
                        }
                        uint32_t _mapa_32;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_32) : "r"(gather_full_addr), "r"(target_t_7));
                        uint32_t _mapa_33;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_33) : "r"(sel_lists_addr + (unsigned int)(slot_g * 8 * 4)), "r"(target_t_7));
                        asm volatile(
                            "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                            :: "r"(_mapa_33), "r"(dec_g[0]), "r"(dec_g[1]), "r"(dec_g[2]), "r"(dec_g[3]), "r"(_mapa_32) : "memory");
                        uint32_t _mapa_34;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_34) : "r"(sel_lists_addr + (unsigned int)((slot_g * 8 + 4) * 4)), "r"(target_t_7));
                        asm volatile(
                            "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                            :: "r"(_mapa_34), "r"(dec_g[4]), "r"(dec_g[5]), "r"(dec_g[6]), "r"(dec_g[7]), "r"(_mapa_32) : "memory");
                        uint32_t _mapa_35;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_35) : "r"(sel_mins_addr + (unsigned int)(slot_g * 16)), "r"(target_t_7));
                        asm volatile(
                            "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                            :: "r"(_mapa_35), "r"(minimum_g), "r"(0), "r"(0), "r"(0), "r"(_mapa_32) : "memory");
                        int target_t_8 = 9;
                        if (rank_c2 <= 9) {
                            target_t_8 = 10;
                        }
                        uint32_t _mapa_36;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_36) : "r"(gather_full_addr), "r"(target_t_8));
                        uint32_t _mapa_37;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_37) : "r"(sel_lists_addr + (unsigned int)(slot_g * 8 * 4)), "r"(target_t_8));
                        asm volatile(
                            "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                            :: "r"(_mapa_37), "r"(dec_g[0]), "r"(dec_g[1]), "r"(dec_g[2]), "r"(dec_g[3]), "r"(_mapa_36) : "memory");
                        uint32_t _mapa_38;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_38) : "r"(sel_lists_addr + (unsigned int)((slot_g * 8 + 4) * 4)), "r"(target_t_8));
                        asm volatile(
                            "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                            :: "r"(_mapa_38), "r"(dec_g[4]), "r"(dec_g[5]), "r"(dec_g[6]), "r"(dec_g[7]), "r"(_mapa_36) : "memory");
                        uint32_t _mapa_39;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_39) : "r"(sel_mins_addr + (unsigned int)(slot_g * 16)), "r"(target_t_8));
                        asm volatile(
                            "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                            :: "r"(_mapa_39), "r"(minimum_g), "r"(0), "r"(0), "r"(0), "r"(_mapa_36) : "memory");
                        int target_t_9 = 10;
                        if (rank_c2 <= 10) {
                            target_t_9 = 11;
                        }
                        uint32_t _mapa_40;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_40) : "r"(gather_full_addr), "r"(target_t_9));
                        uint32_t _mapa_41;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_41) : "r"(sel_lists_addr + (unsigned int)(slot_g * 8 * 4)), "r"(target_t_9));
                        asm volatile(
                            "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                            :: "r"(_mapa_41), "r"(dec_g[0]), "r"(dec_g[1]), "r"(dec_g[2]), "r"(dec_g[3]), "r"(_mapa_40) : "memory");
                        uint32_t _mapa_42;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_42) : "r"(sel_lists_addr + (unsigned int)((slot_g * 8 + 4) * 4)), "r"(target_t_9));
                        asm volatile(
                            "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                            :: "r"(_mapa_42), "r"(dec_g[4]), "r"(dec_g[5]), "r"(dec_g[6]), "r"(dec_g[7]), "r"(_mapa_40) : "memory");
                        uint32_t _mapa_43;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_43) : "r"(sel_mins_addr + (unsigned int)(slot_g * 16)), "r"(target_t_9));
                        asm volatile(
                            "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                            :: "r"(_mapa_43), "r"(minimum_g), "r"(0), "r"(0), "r"(0), "r"(_mapa_40) : "memory");
                        int target_t_10 = 11;
                        if (rank_c2 <= 11) {
                            target_t_10 = 12;
                        }
                        uint32_t _mapa_44;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_44) : "r"(gather_full_addr), "r"(target_t_10));
                        uint32_t _mapa_45;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_45) : "r"(sel_lists_addr + (unsigned int)(slot_g * 8 * 4)), "r"(target_t_10));
                        asm volatile(
                            "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                            :: "r"(_mapa_45), "r"(dec_g[0]), "r"(dec_g[1]), "r"(dec_g[2]), "r"(dec_g[3]), "r"(_mapa_44) : "memory");
                        uint32_t _mapa_46;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_46) : "r"(sel_lists_addr + (unsigned int)((slot_g * 8 + 4) * 4)), "r"(target_t_10));
                        asm volatile(
                            "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                            :: "r"(_mapa_46), "r"(dec_g[4]), "r"(dec_g[5]), "r"(dec_g[6]), "r"(dec_g[7]), "r"(_mapa_44) : "memory");
                        uint32_t _mapa_47;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_47) : "r"(sel_mins_addr + (unsigned int)(slot_g * 16)), "r"(target_t_10));
                        asm volatile(
                            "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                            :: "r"(_mapa_47), "r"(minimum_g), "r"(0), "r"(0), "r"(0), "r"(_mapa_44) : "memory");
                        int target_t_11 = 12;
                        if (rank_c2 <= 12) {
                            target_t_11 = 13;
                        }
                        uint32_t _mapa_48;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_48) : "r"(gather_full_addr), "r"(target_t_11));
                        uint32_t _mapa_49;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_49) : "r"(sel_lists_addr + (unsigned int)(slot_g * 8 * 4)), "r"(target_t_11));
                        asm volatile(
                            "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                            :: "r"(_mapa_49), "r"(dec_g[0]), "r"(dec_g[1]), "r"(dec_g[2]), "r"(dec_g[3]), "r"(_mapa_48) : "memory");
                        uint32_t _mapa_50;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_50) : "r"(sel_lists_addr + (unsigned int)((slot_g * 8 + 4) * 4)), "r"(target_t_11));
                        asm volatile(
                            "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                            :: "r"(_mapa_50), "r"(dec_g[4]), "r"(dec_g[5]), "r"(dec_g[6]), "r"(dec_g[7]), "r"(_mapa_48) : "memory");
                        uint32_t _mapa_51;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_51) : "r"(sel_mins_addr + (unsigned int)(slot_g * 16)), "r"(target_t_11));
                        asm volatile(
                            "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                            :: "r"(_mapa_51), "r"(minimum_g), "r"(0), "r"(0), "r"(0), "r"(_mapa_48) : "memory");
                        int target_t_12 = 13;
                        if (rank_c2 <= 13) {
                            target_t_12 = 14;
                        }
                        uint32_t _mapa_52;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_52) : "r"(gather_full_addr), "r"(target_t_12));
                        uint32_t _mapa_53;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_53) : "r"(sel_lists_addr + (unsigned int)(slot_g * 8 * 4)), "r"(target_t_12));
                        asm volatile(
                            "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                            :: "r"(_mapa_53), "r"(dec_g[0]), "r"(dec_g[1]), "r"(dec_g[2]), "r"(dec_g[3]), "r"(_mapa_52) : "memory");
                        uint32_t _mapa_54;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_54) : "r"(sel_lists_addr + (unsigned int)((slot_g * 8 + 4) * 4)), "r"(target_t_12));
                        asm volatile(
                            "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                            :: "r"(_mapa_54), "r"(dec_g[4]), "r"(dec_g[5]), "r"(dec_g[6]), "r"(dec_g[7]), "r"(_mapa_52) : "memory");
                        uint32_t _mapa_55;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_55) : "r"(sel_mins_addr + (unsigned int)(slot_g * 16)), "r"(target_t_12));
                        asm volatile(
                            "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                            :: "r"(_mapa_55), "r"(minimum_g), "r"(0), "r"(0), "r"(0), "r"(_mapa_52) : "memory");
                        int target_t_13 = 14;
                        if (rank_c2 <= 14) {
                            target_t_13 = 15;
                        }
                        uint32_t _mapa_56;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_56) : "r"(gather_full_addr), "r"(target_t_13));
                        uint32_t _mapa_57;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_57) : "r"(sel_lists_addr + (unsigned int)(slot_g * 8 * 4)), "r"(target_t_13));
                        asm volatile(
                            "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                            :: "r"(_mapa_57), "r"(dec_g[0]), "r"(dec_g[1]), "r"(dec_g[2]), "r"(dec_g[3]), "r"(_mapa_56) : "memory");
                        uint32_t _mapa_58;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_58) : "r"(sel_lists_addr + (unsigned int)((slot_g * 8 + 4) * 4)), "r"(target_t_13));
                        asm volatile(
                            "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                            :: "r"(_mapa_58), "r"(dec_g[4]), "r"(dec_g[5]), "r"(dec_g[6]), "r"(dec_g[7]), "r"(_mapa_56) : "memory");
                        uint32_t _mapa_59;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_59) : "r"(sel_mins_addr + (unsigned int)(slot_g * 16)), "r"(target_t_13));
                        asm volatile(
                            "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                            :: "r"(_mapa_59), "r"(minimum_g), "r"(0), "r"(0), "r"(0), "r"(_mapa_56) : "memory");
                    }
                    __syncwarp();
                    if (elect_sync()) {
                        mbarrier_arrive_expect_tx(gather_full_addr, 12960);
                    }
                }
                mbarrier_wait(thr_full_addr, 0);
                int local_w = sel_ctl[2];
                float scale_w = __uint_as_float(sel_ctl_u[4]);
                float bias_w = __uint_as_float(sel_ctl_u[5]);
                unsigned int bound_w = sel_ctl_u[6];
                int short_w = 0;
                if (local_w + 1 <= 16) {
                    short_w = 1;
                }
                unsigned int mine_w = 0;
                unsigned int truncated_w = 0;
                int _min_144 = ((warp_c * 48 + lane_c) < (383) ? (warp_c * 48 + lane_c) : (383));
                int list_w = _min_144;
                int present_w = 0;
                if (lane_c < 48) {
                    present_w = 1;
                }
                int entry_w = list_w * 4 * 2;
                unsigned int key_e = sel_lists[entry_w];
                unsigned int idx_e = sel_lists[entry_w + 1];
                unsigned int q_e = 0;
                unsigned int pass_e = 0;
                if (present_w != 0 && key_e != 0) {
                    unsigned int bits_0 = key_e ^ 4294967295u;
                    if (key_e >= 2147483648u) {
                        bits_0 = key_e ^ 2147483648u;
                    }
                    float value = __uint_as_float(bits_0);
                    float _fma_132 = __fmaf_rn(value, scale_w, bias_w);
                    int _max_144 = (((int)_fma_132) > (0) ? ((int)_fma_132) : (0));
                    int _min_145 = ((_max_144) < (65535) ? (_max_144) : (65535));
                    int t = _min_145;
                    unsigned int q = (unsigned int)t;
                    q_e = q;
                    if (q_e >= bound_w) {
                        pass_e = 1;
                    }
                }
                mine_w = mine_w + pass_e;
                int entry_w_0 = (list_w * 4 + 1) * 2;
                unsigned int key_e_1 = sel_lists[entry_w_0];
                unsigned int idx_e_2 = sel_lists[entry_w_0 + 1];
                unsigned int q_e_3 = 0;
                unsigned int pass_e_4 = 0;
                if (present_w != 0 && key_e_1 != 0) {
                    unsigned int bits_0_1 = key_e_1 ^ 4294967295u;
                    if (key_e_1 >= 2147483648u) {
                        bits_0_1 = key_e_1 ^ 2147483648u;
                    }
                    float value_1 = __uint_as_float(bits_0_1);
                    float _fma_133 = __fmaf_rn(value_1, scale_w, bias_w);
                    int _max_145 = (((int)_fma_133) > (0) ? ((int)_fma_133) : (0));
                    int _min_146 = ((_max_145) < (65535) ? (_max_145) : (65535));
                    int t_1 = _min_146;
                    unsigned int q_1 = (unsigned int)t_1;
                    q_e_3 = q_1;
                    if (q_e_3 >= bound_w) {
                        pass_e_4 = 1;
                    }
                }
                mine_w = mine_w + pass_e_4;
                int entry_w_5 = (list_w * 4 + 2) * 2;
                unsigned int key_e_6 = sel_lists[entry_w_5];
                unsigned int idx_e_7 = sel_lists[entry_w_5 + 1];
                unsigned int q_e_8 = 0;
                unsigned int pass_e_9 = 0;
                if (present_w != 0 && key_e_6 != 0) {
                    unsigned int bits_0_2 = key_e_6 ^ 4294967295u;
                    if (key_e_6 >= 2147483648u) {
                        bits_0_2 = key_e_6 ^ 2147483648u;
                    }
                    float value_2 = __uint_as_float(bits_0_2);
                    float _fma_134 = __fmaf_rn(value_2, scale_w, bias_w);
                    int _max_146 = (((int)_fma_134) > (0) ? ((int)_fma_134) : (0));
                    int _min_147 = ((_max_146) < (65535) ? (_max_146) : (65535));
                    int t_2 = _min_147;
                    unsigned int q_2 = (unsigned int)t_2;
                    q_e_8 = q_2;
                    if (q_e_8 >= bound_w) {
                        pass_e_9 = 1;
                    }
                }
                mine_w = mine_w + pass_e_9;
                int entry_w_10 = (list_w * 4 + 3) * 2;
                unsigned int key_e_11 = sel_lists[entry_w_10];
                unsigned int idx_e_12 = sel_lists[entry_w_10 + 1];
                unsigned int q_e_13 = 0;
                unsigned int pass_e_14 = 0;
                if (present_w != 0 && key_e_11 != 0) {
                    unsigned int bits_0_3 = key_e_11 ^ 4294967295u;
                    if (key_e_11 >= 2147483648u) {
                        bits_0_3 = key_e_11 ^ 2147483648u;
                    }
                    float value_3 = __uint_as_float(bits_0_3);
                    float _fma_135 = __fmaf_rn(value_3, scale_w, bias_w);
                    int _max_147 = (((int)_fma_135) > (0) ? ((int)_fma_135) : (0));
                    int _min_148 = ((_max_147) < (65535) ? (_max_147) : (65535));
                    int t_3 = _min_148;
                    unsigned int q_3 = (unsigned int)t_3;
                    q_e_13 = q_3;
                    if (q_e_13 >= bound_w) {
                        pass_e_14 = 1;
                    }
                }
                mine_w = mine_w + pass_e_14;
                if (pass_e_14 != 0 && idx_e_12 >= 2147483648u) {
                    truncated_w = 1;
                }
                int _min_149 = ((warp_c * 48 + 32 + lane_c) < (383) ? (warp_c * 48 + 32 + lane_c) : (383));
                int list_w_15 = _min_149;
                int present_w_16 = 0;
                if (lane_c + 32 < 48) {
                    present_w_16 = 1;
                }
                int entry_w_17 = list_w_15 * 4 * 2;
                unsigned int key_e_18 = sel_lists[entry_w_17];
                unsigned int idx_e_19 = sel_lists[entry_w_17 + 1];
                unsigned int q_e_20 = 0;
                unsigned int pass_e_21 = 0;
                if (present_w_16 != 0 && key_e_18 != 0) {
                    unsigned int bits_0_4 = key_e_18 ^ 4294967295u;
                    if (key_e_18 >= 2147483648u) {
                        bits_0_4 = key_e_18 ^ 2147483648u;
                    }
                    float value_4 = __uint_as_float(bits_0_4);
                    float _fma_136 = __fmaf_rn(value_4, scale_w, bias_w);
                    int _max_148 = (((int)_fma_136) > (0) ? ((int)_fma_136) : (0));
                    int _min_150 = ((_max_148) < (65535) ? (_max_148) : (65535));
                    int t_4 = _min_150;
                    unsigned int q_4 = (unsigned int)t_4;
                    q_e_20 = q_4;
                    if (q_e_20 >= bound_w) {
                        pass_e_21 = 1;
                    }
                }
                mine_w = mine_w + pass_e_21;
                int entry_w_22 = (list_w_15 * 4 + 1) * 2;
                unsigned int key_e_23 = sel_lists[entry_w_22];
                unsigned int idx_e_24 = sel_lists[entry_w_22 + 1];
                unsigned int q_e_25 = 0;
                unsigned int pass_e_26 = 0;
                if (present_w_16 != 0 && key_e_23 != 0) {
                    unsigned int bits_0_5 = key_e_23 ^ 4294967295u;
                    if (key_e_23 >= 2147483648u) {
                        bits_0_5 = key_e_23 ^ 2147483648u;
                    }
                    float value_5 = __uint_as_float(bits_0_5);
                    float _fma_137 = __fmaf_rn(value_5, scale_w, bias_w);
                    int _max_149 = (((int)_fma_137) > (0) ? ((int)_fma_137) : (0));
                    int _min_151 = ((_max_149) < (65535) ? (_max_149) : (65535));
                    int t_5 = _min_151;
                    unsigned int q_5 = (unsigned int)t_5;
                    q_e_25 = q_5;
                    if (q_e_25 >= bound_w) {
                        pass_e_26 = 1;
                    }
                }
                mine_w = mine_w + pass_e_26;
                int entry_w_27 = (list_w_15 * 4 + 2) * 2;
                unsigned int key_e_28 = sel_lists[entry_w_27];
                unsigned int idx_e_29 = sel_lists[entry_w_27 + 1];
                unsigned int q_e_30 = 0;
                unsigned int pass_e_31 = 0;
                if (present_w_16 != 0 && key_e_28 != 0) {
                    unsigned int bits_0_6 = key_e_28 ^ 4294967295u;
                    if (key_e_28 >= 2147483648u) {
                        bits_0_6 = key_e_28 ^ 2147483648u;
                    }
                    float value_6 = __uint_as_float(bits_0_6);
                    float _fma_138 = __fmaf_rn(value_6, scale_w, bias_w);
                    int _max_150 = (((int)_fma_138) > (0) ? ((int)_fma_138) : (0));
                    int _min_152 = ((_max_150) < (65535) ? (_max_150) : (65535));
                    int t_6 = _min_152;
                    unsigned int q_6 = (unsigned int)t_6;
                    q_e_30 = q_6;
                    if (q_e_30 >= bound_w) {
                        pass_e_31 = 1;
                    }
                }
                mine_w = mine_w + pass_e_31;
                int entry_w_32 = (list_w_15 * 4 + 3) * 2;
                unsigned int key_e_33 = sel_lists[entry_w_32];
                unsigned int idx_e_34 = sel_lists[entry_w_32 + 1];
                unsigned int q_e_35 = 0;
                unsigned int pass_e_36 = 0;
                if (present_w_16 != 0 && key_e_33 != 0) {
                    unsigned int bits_0_7 = key_e_33 ^ 4294967295u;
                    if (key_e_33 >= 2147483648u) {
                        bits_0_7 = key_e_33 ^ 2147483648u;
                    }
                    float value_7 = __uint_as_float(bits_0_7);
                    float _fma_139 = __fmaf_rn(value_7, scale_w, bias_w);
                    int _max_151 = (((int)_fma_139) > (0) ? ((int)_fma_139) : (0));
                    int _min_153 = ((_max_151) < (65535) ? (_max_151) : (65535));
                    int t_7 = _min_153;
                    unsigned int q_7 = (unsigned int)t_7;
                    q_e_35 = q_7;
                    if (q_e_35 >= bound_w) {
                        pass_e_36 = 1;
                    }
                }
                mine_w = mine_w + pass_e_36;
                if (pass_e_36 != 0 && idx_e_34 >= 2147483648u) {
                    truncated_w = 1;
                }
                uint32_t _warp_scan_sum_u32_2 = mine_w;
                asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_2) : "r"(1));
                asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_2) : "r"(2));
                asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_2) : "r"(4));
                asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_2) : "r"(8));
                asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_2) : "r"(16));
                unsigned int inclusive_w = _warp_scan_sum_u32_2;
                unsigned int _shfl_99 = __shfl_sync(0xFFFFFFFF, inclusive_w, 31);
                unsigned int total_w = _shfl_99;
                unsigned int _warp_redux_u32_3;
                asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_3) : "r"(truncated_w));
                unsigned int any_w = _warp_redux_u32_3;
                if (lane_c == 0) {
                    sel_ctl_u[8 + warp_c] = total_w;
                    sel_ctl_u[16 + warp_c] = any_w;
                }
                asm volatile("barrier.sync 4, 256;" ::: "memory");
                unsigned int found_w = 0;
                unsigned int before_w = 0;
                unsigned int over_w = 0;
                unsigned int total_o = sel_ctl_u[8];
                if (warp_c > 0) {
                    before_w = before_w + total_o;
                }
                found_w = found_w + total_o;
                unsigned int _max_152 = ((over_w) > (sel_ctl_u[16]) ? (over_w) : (sel_ctl_u[16]));
                over_w = _max_152;
                unsigned int total_o_37 = sel_ctl_u[9];
                if (warp_c > 1) {
                    before_w = before_w + total_o_37;
                }
                found_w = found_w + total_o_37;
                unsigned int _max_153 = ((over_w) > (sel_ctl_u[17]) ? (over_w) : (sel_ctl_u[17]));
                over_w = _max_153;
                unsigned int total_o_38 = sel_ctl_u[10];
                if (warp_c > 2) {
                    before_w = before_w + total_o_38;
                }
                found_w = found_w + total_o_38;
                unsigned int _max_154 = ((over_w) > (sel_ctl_u[18]) ? (over_w) : (sel_ctl_u[18]));
                over_w = _max_154;
                unsigned int total_o_39 = sel_ctl_u[11];
                if (warp_c > 3) {
                    before_w = before_w + total_o_39;
                }
                found_w = found_w + total_o_39;
                unsigned int _max_155 = ((over_w) > (sel_ctl_u[19]) ? (over_w) : (sel_ctl_u[19]));
                over_w = _max_155;
                unsigned int total_o_40 = sel_ctl_u[12];
                if (warp_c > 4) {
                    before_w = before_w + total_o_40;
                }
                found_w = found_w + total_o_40;
                unsigned int _max_156 = ((over_w) > (sel_ctl_u[20]) ? (over_w) : (sel_ctl_u[20]));
                over_w = _max_156;
                unsigned int total_o_41 = sel_ctl_u[13];
                if (warp_c > 5) {
                    before_w = before_w + total_o_41;
                }
                found_w = found_w + total_o_41;
                unsigned int _max_157 = ((over_w) > (sel_ctl_u[21]) ? (over_w) : (sel_ctl_u[21]));
                over_w = _max_157;
                unsigned int total_o_42 = sel_ctl_u[14];
                if (warp_c > 6) {
                    before_w = before_w + total_o_42;
                }
                found_w = found_w + total_o_42;
                unsigned int _max_158 = ((over_w) > (sel_ctl_u[22]) ? (over_w) : (sel_ctl_u[22]));
                over_w = _max_158;
                unsigned int total_o_43 = sel_ctl_u[15];
                if (warp_c > 7) {
                    before_w = before_w + total_o_43;
                }
                found_w = found_w + total_o_43;
                unsigned int _max_159 = ((over_w) > (sel_ctl_u[23]) ? (over_w) : (sel_ctl_u[23]));
                over_w = _max_159;
                int fast_w = (int)(over_w == 0 && found_w <= 32);
                if (short_w != 0) {
                    fast_w = 1;
                }
                if (fast_w != 0 && short_w == 0) {
                    unsigned int slot_w = before_w + inclusive_w - mine_w;
                    if (pass_e != 0) {
                        surv_key[slot_w] = q_e;
                        surv_idx[slot_w] = idx_e & 2147483647;
                    }
                    slot_w = slot_w + pass_e;
                    if (pass_e_4 != 0) {
                        surv_key[slot_w] = q_e_3;
                        surv_idx[slot_w] = idx_e_2 & 2147483647;
                    }
                    slot_w = slot_w + pass_e_4;
                    if (pass_e_9 != 0) {
                        surv_key[slot_w] = q_e_8;
                        surv_idx[slot_w] = idx_e_7 & 2147483647;
                    }
                    slot_w = slot_w + pass_e_9;
                    if (pass_e_14 != 0) {
                        surv_key[slot_w] = q_e_13;
                        surv_idx[slot_w] = idx_e_12 & 2147483647;
                    }
                    slot_w = slot_w + pass_e_14;
                    if (pass_e_21 != 0) {
                        surv_key[slot_w] = q_e_20;
                        surv_idx[slot_w] = idx_e_19 & 2147483647;
                    }
                    slot_w = slot_w + pass_e_21;
                    if (pass_e_26 != 0) {
                        surv_key[slot_w] = q_e_25;
                        surv_idx[slot_w] = idx_e_24 & 2147483647;
                    }
                    slot_w = slot_w + pass_e_26;
                    if (pass_e_31 != 0) {
                        surv_key[slot_w] = q_e_30;
                        surv_idx[slot_w] = idx_e_29 & 2147483647;
                    }
                    slot_w = slot_w + pass_e_31;
                    if (pass_e_36 != 0) {
                        surv_key[slot_w] = q_e_35;
                        surv_idx[slot_w] = idx_e_34 & 2147483647;
                    }
                    slot_w = slot_w + pass_e_36;
                }
                asm volatile("barrier.sync 4, 256;" ::: "memory");
                if (warp_c == 0) {
                }
                if (fast_w != 0) {
                    if (short_w != 0) {
                        if (warp_c == 0 && lane_c < 16) {
                            int short_id = -1;
                            if (lane_c <= local_w) {
                                short_id = lane_c;
                            }
                            ids[lane_c] = short_id;
                        }
                    } else {
                        unsigned int key_j = 0;
                        unsigned int idx_j = 0;
                        if (found_w > (unsigned int)lane_c) {
                            key_j = surv_key[lane_c];
                            idx_j = surv_idx[lane_c];
                        }
                        int i_q = warp_c;
                        unsigned int _shfl_100 = __shfl_sync(0xFFFFFFFF, key_j, i_q);
                        unsigned int key_i = _shfl_100;
                        unsigned int _shfl_101 = __shfl_sync(0xFFFFFFFF, idx_j, i_q);
                        unsigned int idx_i = _shfl_101;
                        unsigned int _vote_6 = __ballot_sync(0xFFFFFFFF, found_w > (unsigned int)lane_c && (key_j > key_i || key_j == key_i && idx_j < idx_i));
                        unsigned int beats = (unsigned int)_vote_6;
                        int _popc_2 = __popc(beats);
                        int rank_q = _popc_2;
                        if (lane_c == 0 && found_w > (unsigned int)i_q && rank_q < 15) {
                            ids[rank_q] = (int)idx_i;
                        }
                        int i_q_0 = warp_c + 8;
                        unsigned int _shfl_102 = __shfl_sync(0xFFFFFFFF, key_j, i_q_0);
                        unsigned int key_i_1 = _shfl_102;
                        unsigned int _shfl_103 = __shfl_sync(0xFFFFFFFF, idx_j, i_q_0);
                        unsigned int idx_i_2 = _shfl_103;
                        unsigned int _vote_7 = __ballot_sync(0xFFFFFFFF, found_w > (unsigned int)lane_c && (key_j > key_i_1 || key_j == key_i_1 && idx_j < idx_i_2));
                        unsigned int beats_3 = (unsigned int)_vote_7;
                        int _popc_3 = __popc(beats_3);
                        int rank_q_4 = _popc_3;
                        if (lane_c == 0 && found_w > (unsigned int)i_q_0 && rank_q_4 < 15) {
                            ids[rank_q_4] = (int)idx_i_2;
                        }
                        int i_q_5 = warp_c + 16;
                        unsigned int _shfl_104 = __shfl_sync(0xFFFFFFFF, key_j, i_q_5);
                        unsigned int key_i_6 = _shfl_104;
                        unsigned int _shfl_105 = __shfl_sync(0xFFFFFFFF, idx_j, i_q_5);
                        unsigned int idx_i_7 = _shfl_105;
                        unsigned int _vote_8 = __ballot_sync(0xFFFFFFFF, found_w > (unsigned int)lane_c && (key_j > key_i_6 || key_j == key_i_6 && idx_j < idx_i_7));
                        unsigned int beats_8 = (unsigned int)_vote_8;
                        int _popc_4 = __popc(beats_8);
                        int rank_q_9 = _popc_4;
                        if (lane_c == 0 && found_w > (unsigned int)i_q_5 && rank_q_9 < 15) {
                            ids[rank_q_9] = (int)idx_i_7;
                        }
                        int i_q_10 = warp_c + 24;
                        unsigned int _shfl_106 = __shfl_sync(0xFFFFFFFF, key_j, i_q_10);
                        unsigned int key_i_11 = _shfl_106;
                        unsigned int _shfl_107 = __shfl_sync(0xFFFFFFFF, idx_j, i_q_10);
                        unsigned int idx_i_12 = _shfl_107;
                        unsigned int _vote_9 = __ballot_sync(0xFFFFFFFF, found_w > (unsigned int)lane_c && (key_j > key_i_11 || key_j == key_i_11 && idx_j < idx_i_12));
                        unsigned int beats_13 = (unsigned int)_vote_9;
                        int _popc_5 = __popc(beats_13);
                        int rank_q_14 = _popc_5;
                        if (lane_c == 0 && found_w > (unsigned int)i_q_10 && rank_q_14 < 15) {
                            ids[rank_q_14] = (int)idx_i_12;
                        }
                        if (warp_c == 0 && lane_c == 0) {
                            int last_w = -1;
                            if (local_w < pages) {
                                last_w = local_w;
                            }
                            ids[15] = last_w;
                        }
                    }
                }
                if (warp_c == 0 && lane_c == 0) {
                    sel_ctl[3] = fast_w;
                }
                if (warp_c == 0) {
                }
                asm volatile("barrier.sync 4, 256;" ::: "memory");
                if (warp_c == 0) {
                    if (elect_sync()) {
                        mbarrier_arrive(sel_full_addr);
                    }
                }
                if (warp == 0) {
                    if (elect_sync()) {
                        mbarrier_arrive_expect_tx(recv_full_addr, 2176);
                    }
                }
                if (warp_c < 4) {
                    int wq = warp_c;
                    int g = lane / 4;
                    int c = lane % 4;
                    int _vec_load_12[1];
                    {
                        uint32_t _scalar_bits_0;
                        asm volatile("ld.global.cg.b32 %0, [%1];"
                            : "=r"(_scalar_bits_0) : "l"((const void*)(Control + (0))) : "memory");
                        _vec_load_12[0] = (int32_t)_scalar_bits_0;
                    }
                    int p0_f = _vec_load_12[0];
                    asm volatile("griddepcontrol.wait;" ::: "memory");
                    mbarrier_wait(meta_full_addr, 0);
                    mbarrier_wait(q_full_addr, 0);
                    int slot_c = meta[rank_c2];
                    if (slot_c >= 0) {
                        int page = meta[16 + rank_c2];
                        mbarrier_wait(full_addr, 0);
                        if (warp_c == 0) {
                        }
                        unsigned int qa[32];
                        int q_row_f = g;
                        unsigned int qwords[16];
                        qwords[0] = 0;
                        qwords[1] = 0;
                        qwords[2] = 0;
                        qwords[3] = 0;
                        qwords[4] = 0;
                        qwords[5] = 0;
                        qwords[6] = 0;
                        qwords[7] = 0;
                        qwords[8] = 0;
                        qwords[9] = 0;
                        qwords[10] = 0;
                        qwords[11] = 0;
                        qwords[12] = 0;
                        qwords[13] = 0;
                        qwords[14] = 0;
                        qwords[15] = 0;
                        if (q_row_f < 4) {
                            unsigned int _qbuf32_reg_0[4];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(qbuf32);
                                #pragma unroll
                                for (int _lr = 0; _lr < 4; _lr++)
                                    _qbuf32_reg_0[_lr] = _smem_ptr[(q_row_f * 64 + 16 * c) + _lr];
                            }
                            qwords[0] = _qbuf32_reg_0[0];
                            qwords[1] = _qbuf32_reg_0[1];
                            qwords[2] = _qbuf32_reg_0[2];
                            qwords[3] = _qbuf32_reg_0[3];
                            unsigned int _qbuf32_reg_1[4];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(qbuf32);
                                #pragma unroll
                                for (int _lr = 0; _lr < 4; _lr++)
                                    _qbuf32_reg_1[_lr] = _smem_ptr[(q_row_f * 64 + 16 * c + 4) + _lr];
                            }
                            qwords[4] = _qbuf32_reg_1[0];
                            qwords[5] = _qbuf32_reg_1[1];
                            qwords[6] = _qbuf32_reg_1[2];
                            qwords[7] = _qbuf32_reg_1[3];
                            unsigned int _qbuf32_reg_2[4];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(qbuf32);
                                #pragma unroll
                                for (int _lr = 0; _lr < 4; _lr++)
                                    _qbuf32_reg_2[_lr] = _smem_ptr[(q_row_f * 64 + 16 * c + 8) + _lr];
                            }
                            qwords[8] = _qbuf32_reg_2[0];
                            qwords[9] = _qbuf32_reg_2[1];
                            qwords[10] = _qbuf32_reg_2[2];
                            qwords[11] = _qbuf32_reg_2[3];
                            unsigned int _qbuf32_reg_3[4];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(qbuf32);
                                #pragma unroll
                                for (int _lr = 0; _lr < 4; _lr++)
                                    _qbuf32_reg_3[_lr] = _smem_ptr[(q_row_f * 64 + 16 * c + 12) + _lr];
                            }
                            qwords[12] = _qbuf32_reg_3[0];
                            qwords[13] = _qbuf32_reg_3[1];
                            qwords[14] = _qbuf32_reg_3[2];
                            qwords[15] = _qbuf32_reg_3[3];
                        }
                        qa[0] = qwords[0];
                        qa[2] = qwords[1];
                        qa[4] = qwords[2];
                        qa[6] = qwords[3];
                        qa[8] = qwords[4];
                        qa[10] = qwords[5];
                        qa[12] = qwords[6];
                        qa[14] = qwords[7];
                        qa[16] = qwords[8];
                        qa[18] = qwords[9];
                        qa[20] = qwords[10];
                        qa[22] = qwords[11];
                        qa[24] = qwords[12];
                        qa[26] = qwords[13];
                        qa[28] = qwords[14];
                        qa[30] = qwords[15];
                        int q_row_f_0 = g + 8;
                        unsigned int qwords_1[16];
                        qwords_1[0] = 0;
                        qwords_1[1] = 0;
                        qwords_1[2] = 0;
                        qwords_1[3] = 0;
                        qwords_1[4] = 0;
                        qwords_1[5] = 0;
                        qwords_1[6] = 0;
                        qwords_1[7] = 0;
                        qwords_1[8] = 0;
                        qwords_1[9] = 0;
                        qwords_1[10] = 0;
                        qwords_1[11] = 0;
                        qwords_1[12] = 0;
                        qwords_1[13] = 0;
                        qwords_1[14] = 0;
                        qwords_1[15] = 0;
                        if (q_row_f_0 < 4) {
                            unsigned int _qbuf32_reg_4[4];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(qbuf32);
                                #pragma unroll
                                for (int _lr = 0; _lr < 4; _lr++)
                                    _qbuf32_reg_4[_lr] = _smem_ptr[(q_row_f_0 * 64 + 16 * c) + _lr];
                            }
                            qwords_1[0] = _qbuf32_reg_4[0];
                            qwords_1[1] = _qbuf32_reg_4[1];
                            qwords_1[2] = _qbuf32_reg_4[2];
                            qwords_1[3] = _qbuf32_reg_4[3];
                            unsigned int _qbuf32_reg_5[4];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(qbuf32);
                                #pragma unroll
                                for (int _lr = 0; _lr < 4; _lr++)
                                    _qbuf32_reg_5[_lr] = _smem_ptr[(q_row_f_0 * 64 + 16 * c + 4) + _lr];
                            }
                            qwords_1[4] = _qbuf32_reg_5[0];
                            qwords_1[5] = _qbuf32_reg_5[1];
                            qwords_1[6] = _qbuf32_reg_5[2];
                            qwords_1[7] = _qbuf32_reg_5[3];
                            unsigned int _qbuf32_reg_6[4];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(qbuf32);
                                #pragma unroll
                                for (int _lr = 0; _lr < 4; _lr++)
                                    _qbuf32_reg_6[_lr] = _smem_ptr[(q_row_f_0 * 64 + 16 * c + 8) + _lr];
                            }
                            qwords_1[8] = _qbuf32_reg_6[0];
                            qwords_1[9] = _qbuf32_reg_6[1];
                            qwords_1[10] = _qbuf32_reg_6[2];
                            qwords_1[11] = _qbuf32_reg_6[3];
                            unsigned int _qbuf32_reg_7[4];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(qbuf32);
                                #pragma unroll
                                for (int _lr = 0; _lr < 4; _lr++)
                                    _qbuf32_reg_7[_lr] = _smem_ptr[(q_row_f_0 * 64 + 16 * c + 12) + _lr];
                            }
                            qwords_1[12] = _qbuf32_reg_7[0];
                            qwords_1[13] = _qbuf32_reg_7[1];
                            qwords_1[14] = _qbuf32_reg_7[2];
                            qwords_1[15] = _qbuf32_reg_7[3];
                        }
                        qa[1] = qwords_1[0];
                        qa[3] = qwords_1[1];
                        qa[5] = qwords_1[2];
                        qa[7] = qwords_1[3];
                        qa[9] = qwords_1[4];
                        qa[11] = qwords_1[5];
                        qa[13] = qwords_1[6];
                        qa[15] = qwords_1[7];
                        qa[17] = qwords_1[8];
                        qa[19] = qwords_1[9];
                        qa[21] = qwords_1[10];
                        qa[23] = qwords_1[11];
                        qa[25] = qwords_1[12];
                        qa[27] = qwords_1[13];
                        qa[29] = qwords_1[14];
                        qa[31] = qwords_1[15];
                        float _fmax_0 = fmaxf(__uint_as_float(qa[0] << 16), -448.0f);
                        float low = _fmax_0;
                        float _fmax_1 = fmaxf(__uint_as_float(qa[0] & 4294901760u), -448.0f);
                        float high = _fmax_1;
                        uint16_t _e4m3x2_f32_0;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_0) : "f"(high), "f"(low));
                        uint32_t _bf16x2_from_e4m3x2_0;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_0) : "h"(_e4m3x2_f32_0));
                        qa[0] = _bf16x2_from_e4m3x2_0;
                        float _fmax_2 = fmaxf(__uint_as_float(qa[1] << 16), -448.0f);
                        float low_2 = _fmax_2;
                        float _fmax_3 = fmaxf(__uint_as_float(qa[1] & 4294901760u), -448.0f);
                        float high_3 = _fmax_3;
                        uint16_t _e4m3x2_f32_1;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_1) : "f"(high_3), "f"(low_2));
                        uint32_t _bf16x2_from_e4m3x2_1;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_1) : "h"(_e4m3x2_f32_1));
                        qa[1] = _bf16x2_from_e4m3x2_1;
                        float _fmax_4 = fmaxf(__uint_as_float(qa[2] << 16), -448.0f);
                        float low_4 = _fmax_4;
                        float _fmax_5 = fmaxf(__uint_as_float(qa[2] & 4294901760u), -448.0f);
                        float high_5 = _fmax_5;
                        uint16_t _e4m3x2_f32_2;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_2) : "f"(high_5), "f"(low_4));
                        uint32_t _bf16x2_from_e4m3x2_2;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_2) : "h"(_e4m3x2_f32_2));
                        qa[2] = _bf16x2_from_e4m3x2_2;
                        float _fmax_6 = fmaxf(__uint_as_float(qa[3] << 16), -448.0f);
                        float low_6 = _fmax_6;
                        float _fmax_7 = fmaxf(__uint_as_float(qa[3] & 4294901760u), -448.0f);
                        float high_7 = _fmax_7;
                        uint16_t _e4m3x2_f32_3;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_3) : "f"(high_7), "f"(low_6));
                        uint32_t _bf16x2_from_e4m3x2_3;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_3) : "h"(_e4m3x2_f32_3));
                        qa[3] = _bf16x2_from_e4m3x2_3;
                        float _fmax_8 = fmaxf(__uint_as_float(qa[4] << 16), -448.0f);
                        float low_8 = _fmax_8;
                        float _fmax_9 = fmaxf(__uint_as_float(qa[4] & 4294901760u), -448.0f);
                        float high_9 = _fmax_9;
                        uint16_t _e4m3x2_f32_4;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_4) : "f"(high_9), "f"(low_8));
                        uint32_t _bf16x2_from_e4m3x2_4;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_4) : "h"(_e4m3x2_f32_4));
                        qa[4] = _bf16x2_from_e4m3x2_4;
                        float _fmax_10 = fmaxf(__uint_as_float(qa[5] << 16), -448.0f);
                        float low_10 = _fmax_10;
                        float _fmax_11 = fmaxf(__uint_as_float(qa[5] & 4294901760u), -448.0f);
                        float high_11 = _fmax_11;
                        uint16_t _e4m3x2_f32_5;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_5) : "f"(high_11), "f"(low_10));
                        uint32_t _bf16x2_from_e4m3x2_5;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_5) : "h"(_e4m3x2_f32_5));
                        qa[5] = _bf16x2_from_e4m3x2_5;
                        float _fmax_12 = fmaxf(__uint_as_float(qa[6] << 16), -448.0f);
                        float low_12 = _fmax_12;
                        float _fmax_13 = fmaxf(__uint_as_float(qa[6] & 4294901760u), -448.0f);
                        float high_13 = _fmax_13;
                        uint16_t _e4m3x2_f32_6;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_6) : "f"(high_13), "f"(low_12));
                        uint32_t _bf16x2_from_e4m3x2_6;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_6) : "h"(_e4m3x2_f32_6));
                        qa[6] = _bf16x2_from_e4m3x2_6;
                        float _fmax_14 = fmaxf(__uint_as_float(qa[7] << 16), -448.0f);
                        float low_14 = _fmax_14;
                        float _fmax_15 = fmaxf(__uint_as_float(qa[7] & 4294901760u), -448.0f);
                        float high_15 = _fmax_15;
                        uint16_t _e4m3x2_f32_7;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_7) : "f"(high_15), "f"(low_14));
                        uint32_t _bf16x2_from_e4m3x2_7;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_7) : "h"(_e4m3x2_f32_7));
                        qa[7] = _bf16x2_from_e4m3x2_7;
                        float _fmax_16 = fmaxf(__uint_as_float(qa[8] << 16), -448.0f);
                        float low_16 = _fmax_16;
                        float _fmax_17 = fmaxf(__uint_as_float(qa[8] & 4294901760u), -448.0f);
                        float high_17 = _fmax_17;
                        uint16_t _e4m3x2_f32_8;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_8) : "f"(high_17), "f"(low_16));
                        uint32_t _bf16x2_from_e4m3x2_8;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_8) : "h"(_e4m3x2_f32_8));
                        qa[8] = _bf16x2_from_e4m3x2_8;
                        float _fmax_18 = fmaxf(__uint_as_float(qa[9] << 16), -448.0f);
                        float low_18 = _fmax_18;
                        float _fmax_19 = fmaxf(__uint_as_float(qa[9] & 4294901760u), -448.0f);
                        float high_19 = _fmax_19;
                        uint16_t _e4m3x2_f32_9;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_9) : "f"(high_19), "f"(low_18));
                        uint32_t _bf16x2_from_e4m3x2_9;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_9) : "h"(_e4m3x2_f32_9));
                        qa[9] = _bf16x2_from_e4m3x2_9;
                        float _fmax_20 = fmaxf(__uint_as_float(qa[10] << 16), -448.0f);
                        float low_20 = _fmax_20;
                        float _fmax_21 = fmaxf(__uint_as_float(qa[10] & 4294901760u), -448.0f);
                        float high_21 = _fmax_21;
                        uint16_t _e4m3x2_f32_10;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_10) : "f"(high_21), "f"(low_20));
                        uint32_t _bf16x2_from_e4m3x2_10;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_10) : "h"(_e4m3x2_f32_10));
                        qa[10] = _bf16x2_from_e4m3x2_10;
                        float _fmax_22 = fmaxf(__uint_as_float(qa[11] << 16), -448.0f);
                        float low_22 = _fmax_22;
                        float _fmax_23 = fmaxf(__uint_as_float(qa[11] & 4294901760u), -448.0f);
                        float high_23 = _fmax_23;
                        uint16_t _e4m3x2_f32_11;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_11) : "f"(high_23), "f"(low_22));
                        uint32_t _bf16x2_from_e4m3x2_11;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_11) : "h"(_e4m3x2_f32_11));
                        qa[11] = _bf16x2_from_e4m3x2_11;
                        float _fmax_24 = fmaxf(__uint_as_float(qa[12] << 16), -448.0f);
                        float low_24 = _fmax_24;
                        float _fmax_25 = fmaxf(__uint_as_float(qa[12] & 4294901760u), -448.0f);
                        float high_25 = _fmax_25;
                        uint16_t _e4m3x2_f32_12;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_12) : "f"(high_25), "f"(low_24));
                        uint32_t _bf16x2_from_e4m3x2_12;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_12) : "h"(_e4m3x2_f32_12));
                        qa[12] = _bf16x2_from_e4m3x2_12;
                        float _fmax_26 = fmaxf(__uint_as_float(qa[13] << 16), -448.0f);
                        float low_26 = _fmax_26;
                        float _fmax_27 = fmaxf(__uint_as_float(qa[13] & 4294901760u), -448.0f);
                        float high_27 = _fmax_27;
                        uint16_t _e4m3x2_f32_13;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_13) : "f"(high_27), "f"(low_26));
                        uint32_t _bf16x2_from_e4m3x2_13;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_13) : "h"(_e4m3x2_f32_13));
                        qa[13] = _bf16x2_from_e4m3x2_13;
                        float _fmax_28 = fmaxf(__uint_as_float(qa[14] << 16), -448.0f);
                        float low_28 = _fmax_28;
                        float _fmax_29 = fmaxf(__uint_as_float(qa[14] & 4294901760u), -448.0f);
                        float high_29 = _fmax_29;
                        uint16_t _e4m3x2_f32_14;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_14) : "f"(high_29), "f"(low_28));
                        uint32_t _bf16x2_from_e4m3x2_14;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_14) : "h"(_e4m3x2_f32_14));
                        qa[14] = _bf16x2_from_e4m3x2_14;
                        float _fmax_30 = fmaxf(__uint_as_float(qa[15] << 16), -448.0f);
                        float low_30 = _fmax_30;
                        float _fmax_31 = fmaxf(__uint_as_float(qa[15] & 4294901760u), -448.0f);
                        float high_31 = _fmax_31;
                        uint16_t _e4m3x2_f32_15;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_15) : "f"(high_31), "f"(low_30));
                        uint32_t _bf16x2_from_e4m3x2_15;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_15) : "h"(_e4m3x2_f32_15));
                        qa[15] = _bf16x2_from_e4m3x2_15;
                        float _fmax_32 = fmaxf(__uint_as_float(qa[16] << 16), -448.0f);
                        float low_32 = _fmax_32;
                        float _fmax_33 = fmaxf(__uint_as_float(qa[16] & 4294901760u), -448.0f);
                        float high_33 = _fmax_33;
                        uint16_t _e4m3x2_f32_16;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_16) : "f"(high_33), "f"(low_32));
                        uint32_t _bf16x2_from_e4m3x2_16;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_16) : "h"(_e4m3x2_f32_16));
                        qa[16] = _bf16x2_from_e4m3x2_16;
                        float _fmax_34 = fmaxf(__uint_as_float(qa[17] << 16), -448.0f);
                        float low_34 = _fmax_34;
                        float _fmax_35 = fmaxf(__uint_as_float(qa[17] & 4294901760u), -448.0f);
                        float high_35 = _fmax_35;
                        uint16_t _e4m3x2_f32_17;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_17) : "f"(high_35), "f"(low_34));
                        uint32_t _bf16x2_from_e4m3x2_17;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_17) : "h"(_e4m3x2_f32_17));
                        qa[17] = _bf16x2_from_e4m3x2_17;
                        float _fmax_36 = fmaxf(__uint_as_float(qa[18] << 16), -448.0f);
                        float low_36 = _fmax_36;
                        float _fmax_37 = fmaxf(__uint_as_float(qa[18] & 4294901760u), -448.0f);
                        float high_37 = _fmax_37;
                        uint16_t _e4m3x2_f32_18;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_18) : "f"(high_37), "f"(low_36));
                        uint32_t _bf16x2_from_e4m3x2_18;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_18) : "h"(_e4m3x2_f32_18));
                        qa[18] = _bf16x2_from_e4m3x2_18;
                        float _fmax_38 = fmaxf(__uint_as_float(qa[19] << 16), -448.0f);
                        float low_38 = _fmax_38;
                        float _fmax_39 = fmaxf(__uint_as_float(qa[19] & 4294901760u), -448.0f);
                        float high_39 = _fmax_39;
                        uint16_t _e4m3x2_f32_19;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_19) : "f"(high_39), "f"(low_38));
                        uint32_t _bf16x2_from_e4m3x2_19;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_19) : "h"(_e4m3x2_f32_19));
                        qa[19] = _bf16x2_from_e4m3x2_19;
                        float _fmax_40 = fmaxf(__uint_as_float(qa[20] << 16), -448.0f);
                        float low_40 = _fmax_40;
                        float _fmax_41 = fmaxf(__uint_as_float(qa[20] & 4294901760u), -448.0f);
                        float high_41 = _fmax_41;
                        uint16_t _e4m3x2_f32_20;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_20) : "f"(high_41), "f"(low_40));
                        uint32_t _bf16x2_from_e4m3x2_20;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_20) : "h"(_e4m3x2_f32_20));
                        qa[20] = _bf16x2_from_e4m3x2_20;
                        float _fmax_42 = fmaxf(__uint_as_float(qa[21] << 16), -448.0f);
                        float low_42 = _fmax_42;
                        float _fmax_43 = fmaxf(__uint_as_float(qa[21] & 4294901760u), -448.0f);
                        float high_43 = _fmax_43;
                        uint16_t _e4m3x2_f32_21;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_21) : "f"(high_43), "f"(low_42));
                        uint32_t _bf16x2_from_e4m3x2_21;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_21) : "h"(_e4m3x2_f32_21));
                        qa[21] = _bf16x2_from_e4m3x2_21;
                        float _fmax_44 = fmaxf(__uint_as_float(qa[22] << 16), -448.0f);
                        float low_44 = _fmax_44;
                        float _fmax_45 = fmaxf(__uint_as_float(qa[22] & 4294901760u), -448.0f);
                        float high_45 = _fmax_45;
                        uint16_t _e4m3x2_f32_22;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_22) : "f"(high_45), "f"(low_44));
                        uint32_t _bf16x2_from_e4m3x2_22;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_22) : "h"(_e4m3x2_f32_22));
                        qa[22] = _bf16x2_from_e4m3x2_22;
                        float _fmax_46 = fmaxf(__uint_as_float(qa[23] << 16), -448.0f);
                        float low_46 = _fmax_46;
                        float _fmax_47 = fmaxf(__uint_as_float(qa[23] & 4294901760u), -448.0f);
                        float high_47 = _fmax_47;
                        uint16_t _e4m3x2_f32_23;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_23) : "f"(high_47), "f"(low_46));
                        uint32_t _bf16x2_from_e4m3x2_23;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_23) : "h"(_e4m3x2_f32_23));
                        qa[23] = _bf16x2_from_e4m3x2_23;
                        float _fmax_48 = fmaxf(__uint_as_float(qa[24] << 16), -448.0f);
                        float low_48 = _fmax_48;
                        float _fmax_49 = fmaxf(__uint_as_float(qa[24] & 4294901760u), -448.0f);
                        float high_49 = _fmax_49;
                        uint16_t _e4m3x2_f32_24;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_24) : "f"(high_49), "f"(low_48));
                        uint32_t _bf16x2_from_e4m3x2_24;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_24) : "h"(_e4m3x2_f32_24));
                        qa[24] = _bf16x2_from_e4m3x2_24;
                        float _fmax_50 = fmaxf(__uint_as_float(qa[25] << 16), -448.0f);
                        float low_50 = _fmax_50;
                        float _fmax_51 = fmaxf(__uint_as_float(qa[25] & 4294901760u), -448.0f);
                        float high_51 = _fmax_51;
                        uint16_t _e4m3x2_f32_25;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_25) : "f"(high_51), "f"(low_50));
                        uint32_t _bf16x2_from_e4m3x2_25;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_25) : "h"(_e4m3x2_f32_25));
                        qa[25] = _bf16x2_from_e4m3x2_25;
                        float _fmax_52 = fmaxf(__uint_as_float(qa[26] << 16), -448.0f);
                        float low_52 = _fmax_52;
                        float _fmax_53 = fmaxf(__uint_as_float(qa[26] & 4294901760u), -448.0f);
                        float high_53 = _fmax_53;
                        uint16_t _e4m3x2_f32_26;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_26) : "f"(high_53), "f"(low_52));
                        uint32_t _bf16x2_from_e4m3x2_26;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_26) : "h"(_e4m3x2_f32_26));
                        qa[26] = _bf16x2_from_e4m3x2_26;
                        float _fmax_54 = fmaxf(__uint_as_float(qa[27] << 16), -448.0f);
                        float low_54 = _fmax_54;
                        float _fmax_55 = fmaxf(__uint_as_float(qa[27] & 4294901760u), -448.0f);
                        float high_55 = _fmax_55;
                        uint16_t _e4m3x2_f32_27;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_27) : "f"(high_55), "f"(low_54));
                        uint32_t _bf16x2_from_e4m3x2_27;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_27) : "h"(_e4m3x2_f32_27));
                        qa[27] = _bf16x2_from_e4m3x2_27;
                        float _fmax_56 = fmaxf(__uint_as_float(qa[28] << 16), -448.0f);
                        float low_56 = _fmax_56;
                        float _fmax_57 = fmaxf(__uint_as_float(qa[28] & 4294901760u), -448.0f);
                        float high_57 = _fmax_57;
                        uint16_t _e4m3x2_f32_28;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_28) : "f"(high_57), "f"(low_56));
                        uint32_t _bf16x2_from_e4m3x2_28;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_28) : "h"(_e4m3x2_f32_28));
                        qa[28] = _bf16x2_from_e4m3x2_28;
                        float _fmax_58 = fmaxf(__uint_as_float(qa[29] << 16), -448.0f);
                        float low_58 = _fmax_58;
                        float _fmax_59 = fmaxf(__uint_as_float(qa[29] & 4294901760u), -448.0f);
                        float high_59 = _fmax_59;
                        uint16_t _e4m3x2_f32_29;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_29) : "f"(high_59), "f"(low_58));
                        uint32_t _bf16x2_from_e4m3x2_29;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_29) : "h"(_e4m3x2_f32_29));
                        qa[29] = _bf16x2_from_e4m3x2_29;
                        float _fmax_60 = fmaxf(__uint_as_float(qa[30] << 16), -448.0f);
                        float low_60 = _fmax_60;
                        float _fmax_61 = fmaxf(__uint_as_float(qa[30] & 4294901760u), -448.0f);
                        float high_61 = _fmax_61;
                        uint16_t _e4m3x2_f32_30;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_30) : "f"(high_61), "f"(low_60));
                        uint32_t _bf16x2_from_e4m3x2_30;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_30) : "h"(_e4m3x2_f32_30));
                        qa[30] = _bf16x2_from_e4m3x2_30;
                        float _fmax_62 = fmaxf(__uint_as_float(qa[31] << 16), -448.0f);
                        float low_62 = _fmax_62;
                        float _fmax_63 = fmaxf(__uint_as_float(qa[31] & 4294901760u), -448.0f);
                        float high_63 = _fmax_63;
                        uint16_t _e4m3x2_f32_31;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_31) : "f"(high_63), "f"(low_62));
                        uint32_t _bf16x2_from_e4m3x2_31;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_31) : "h"(_e4m3x2_f32_31));
                        qa[31] = _bf16x2_from_e4m3x2_31;
                        int limit[2];
                        int chosen[2];
                        int q_row = g;
                        int _min_154 = ((q_row) < (3) ? (q_row) : (3));
                        int row_s = _min_154 / 4;
                        limit[0] = p0_f + row_c + row_s;
                        chosen[0] = 0;
                        if (meta[row_s * 16] == rank_c2) {
                            chosen[0] = 1;
                        }
                        if (meta[row_s * 16 + 1] == rank_c2) {
                            chosen[0] = 1;
                        }
                        if (meta[row_s * 16 + 2] == rank_c2) {
                            chosen[0] = 1;
                        }
                        if (meta[row_s * 16 + 3] == rank_c2) {
                            chosen[0] = 1;
                        }
                        if (meta[row_s * 16 + 4] == rank_c2) {
                            chosen[0] = 1;
                        }
                        if (meta[row_s * 16 + 5] == rank_c2) {
                            chosen[0] = 1;
                        }
                        if (meta[row_s * 16 + 6] == rank_c2) {
                            chosen[0] = 1;
                        }
                        if (meta[row_s * 16 + 7] == rank_c2) {
                            chosen[0] = 1;
                        }
                        if (meta[row_s * 16 + 8] == rank_c2) {
                            chosen[0] = 1;
                        }
                        if (meta[row_s * 16 + 9] == rank_c2) {
                            chosen[0] = 1;
                        }
                        if (meta[row_s * 16 + 10] == rank_c2) {
                            chosen[0] = 1;
                        }
                        if (meta[row_s * 16 + 11] == rank_c2) {
                            chosen[0] = 1;
                        }
                        if (meta[row_s * 16 + 12] == rank_c2) {
                            chosen[0] = 1;
                        }
                        if (meta[row_s * 16 + 13] == rank_c2) {
                            chosen[0] = 1;
                        }
                        if (meta[row_s * 16 + 14] == rank_c2) {
                            chosen[0] = 1;
                        }
                        if (meta[row_s * 16 + 15] == rank_c2) {
                            chosen[0] = 1;
                        }
                        int q_row_64 = g + 8;
                        int _min_155 = ((q_row_64) < (3) ? (q_row_64) : (3));
                        int row_s_65 = _min_155 / 4;
                        limit[1] = p0_f + row_c + row_s_65;
                        chosen[1] = 0;
                        if (meta[row_s_65 * 16] == rank_c2) {
                            chosen[1] = 1;
                        }
                        if (meta[row_s_65 * 16 + 1] == rank_c2) {
                            chosen[1] = 1;
                        }
                        if (meta[row_s_65 * 16 + 2] == rank_c2) {
                            chosen[1] = 1;
                        }
                        if (meta[row_s_65 * 16 + 3] == rank_c2) {
                            chosen[1] = 1;
                        }
                        if (meta[row_s_65 * 16 + 4] == rank_c2) {
                            chosen[1] = 1;
                        }
                        if (meta[row_s_65 * 16 + 5] == rank_c2) {
                            chosen[1] = 1;
                        }
                        if (meta[row_s_65 * 16 + 6] == rank_c2) {
                            chosen[1] = 1;
                        }
                        if (meta[row_s_65 * 16 + 7] == rank_c2) {
                            chosen[1] = 1;
                        }
                        if (meta[row_s_65 * 16 + 8] == rank_c2) {
                            chosen[1] = 1;
                        }
                        if (meta[row_s_65 * 16 + 9] == rank_c2) {
                            chosen[1] = 1;
                        }
                        if (meta[row_s_65 * 16 + 10] == rank_c2) {
                            chosen[1] = 1;
                        }
                        if (meta[row_s_65 * 16 + 11] == rank_c2) {
                            chosen[1] = 1;
                        }
                        if (meta[row_s_65 * 16 + 12] == rank_c2) {
                            chosen[1] = 1;
                        }
                        if (meta[row_s_65 * 16 + 13] == rank_c2) {
                            chosen[1] = 1;
                        }
                        if (meta[row_s_65 * 16 + 14] == rank_c2) {
                            chosen[1] = 1;
                        }
                        if (meta[row_s_65 * 16 + 15] == rank_c2) {
                            chosen[1] = 1;
                        }
                        float sacc[16];
                        float shi[16];
                        int token = 32 * wq + g;
                        unsigned int _ring32_reg_0[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring32_reg_0[_lr] = _smem_ptr[(token * 16 + 4 * c) + _lr];
                        }
                        unsigned int _ring32_reg_1[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _ring32_reg_1[_lr] = _smem_ptr[(2048 + 2 * token + c / 2) + _lr];
                        }
                        unsigned int scale_word = _ring32_reg_1[0];
                        unsigned int scale_pair = scale_word >> (unsigned int)(c % 2 * 16) & 65535;
                        uint32_t _bf16x2_from_e4m3x2_32;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_32) : "h"((uint16_t)(scale_pair & 255 | (scale_pair & 255) << 8)));
                        uint32_t _bf16x2_from_e4m3x2_33;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_33) : "h"((uint16_t)(scale_pair >> 8 | scale_pair >> 8 << 8)));
                        uint32_t _fp4_bf16x8_0[4];
                        {
                        #if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.bf16x2.e2m1x2 %0, b0;"
                            "cvt.rn.bf16x2.e2m1x2 %1, b1;"
                            "cvt.rn.bf16x2.e2m1x2 %2, b2;"
                            "cvt.rn.bf16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_0[0]), "=r"(_fp4_bf16x8_0[1]), "=r"(_fp4_bf16x8_0[2]), "=r"(_fp4_bf16x8_0[3]) : "r"((uint32_t)(_ring32_reg_0[0])));
                        #else
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.f16x2.e2m1x2 %0, b0;"
                            "cvt.rn.f16x2.e2m1x2 %1, b1;"
                            "cvt.rn.f16x2.e2m1x2 %2, b2;"
                            "cvt.rn.f16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_0[0]), "=r"(_fp4_bf16x8_0[1]), "=r"(_fp4_bf16x8_0[2]), "=r"(_fp4_bf16x8_0[3]) : "r"((uint32_t)(_ring32_reg_0[0])));
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_0[0], hi = (uint16_t)(_fp4_bf16x8_0[0] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_0[0]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_0[1], hi = (uint16_t)(_fp4_bf16x8_0[1] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_0[1]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_0[2], hi = (uint16_t)(_fp4_bf16x8_0[2] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_0[2]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_0[3], hi = (uint16_t)(_fp4_bf16x8_0[3] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_0[3]) : "f"(f1), "f"(f0));
                        }
                        #endif
                        }
                        unsigned int kbq[2];
                        uint32_t _bf16x2_mul_0;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_0) : "r"(_fp4_bf16x8_0[0]), "r"(_bf16x2_from_e4m3x2_32));
                        kbq[0] = _bf16x2_mul_0;
                        uint32_t _bf16x2_mul_1;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_1) : "r"(_fp4_bf16x8_0[1]), "r"(_bf16x2_from_e4m3x2_32));
                        kbq[1] = _bf16x2_mul_1;
                        uint16_t _e4m3x2_f32_32;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_32) : "f"(__uint_as_float(kbq[0] & 4294901760u)), "f"(__uint_as_float(kbq[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_34;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_34) : "h"(_e4m3x2_f32_32));
                        kbq[0] = _bf16x2_from_e4m3x2_34;
                        uint16_t _e4m3x2_f32_33;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_33) : "f"(__uint_as_float(kbq[1] & 4294901760u)), "f"(__uint_as_float(kbq[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_35;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_35) : "h"(_e4m3x2_f32_33));
                        kbq[1] = _bf16x2_from_e4m3x2_35;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                            : "=f"(sacc[0]), "=f"(sacc[1]), "=f"(sacc[2]), "=f"(sacc[3])
                            : "r"(qa[0]), "r"(qa[1]), "r"(qa[2]), "r"(qa[3]), "r"(kbq[0]), "r"(kbq[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                        unsigned int kbq_66[2];
                        uint32_t _bf16x2_mul_2;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_2) : "r"(_fp4_bf16x8_0[2]), "r"(_bf16x2_from_e4m3x2_32));
                        kbq_66[0] = _bf16x2_mul_2;
                        uint32_t _bf16x2_mul_3;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_3) : "r"(_fp4_bf16x8_0[3]), "r"(_bf16x2_from_e4m3x2_32));
                        kbq_66[1] = _bf16x2_mul_3;
                        uint16_t _e4m3x2_f32_34;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_34) : "f"(__uint_as_float(kbq_66[0] & 4294901760u)), "f"(__uint_as_float(kbq_66[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_36;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_36) : "h"(_e4m3x2_f32_34));
                        kbq_66[0] = _bf16x2_from_e4m3x2_36;
                        uint16_t _e4m3x2_f32_35;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_35) : "f"(__uint_as_float(kbq_66[1] & 4294901760u)), "f"(__uint_as_float(kbq_66[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_37;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_37) : "h"(_e4m3x2_f32_35));
                        kbq_66[1] = _bf16x2_from_e4m3x2_37;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                            : "=f"(shi[0]), "=f"(shi[1]), "=f"(shi[2]), "=f"(shi[3])
                            : "r"(qa[4]), "r"(qa[(4) + 1]), "r"(qa[(4) + 2]), "r"(qa[(4) + 3]), "r"(kbq_66[0]), "r"(kbq_66[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                        uint32_t _fp4_bf16x8_1[4];
                        {
                        #if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.bf16x2.e2m1x2 %0, b0;"
                            "cvt.rn.bf16x2.e2m1x2 %1, b1;"
                            "cvt.rn.bf16x2.e2m1x2 %2, b2;"
                            "cvt.rn.bf16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_1[0]), "=r"(_fp4_bf16x8_1[1]), "=r"(_fp4_bf16x8_1[2]), "=r"(_fp4_bf16x8_1[3]) : "r"((uint32_t)(_ring32_reg_0[1])));
                        #else
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.f16x2.e2m1x2 %0, b0;"
                            "cvt.rn.f16x2.e2m1x2 %1, b1;"
                            "cvt.rn.f16x2.e2m1x2 %2, b2;"
                            "cvt.rn.f16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_1[0]), "=r"(_fp4_bf16x8_1[1]), "=r"(_fp4_bf16x8_1[2]), "=r"(_fp4_bf16x8_1[3]) : "r"((uint32_t)(_ring32_reg_0[1])));
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_1[0], hi = (uint16_t)(_fp4_bf16x8_1[0] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_1[0]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_1[1], hi = (uint16_t)(_fp4_bf16x8_1[1] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_1[1]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_1[2], hi = (uint16_t)(_fp4_bf16x8_1[2] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_1[2]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_1[3], hi = (uint16_t)(_fp4_bf16x8_1[3] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_1[3]) : "f"(f1), "f"(f0));
                        }
                        #endif
                        }
                        unsigned int kbq_67[2];
                        uint32_t _bf16x2_mul_4;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_4) : "r"(_fp4_bf16x8_1[0]), "r"(_bf16x2_from_e4m3x2_32));
                        kbq_67[0] = _bf16x2_mul_4;
                        uint32_t _bf16x2_mul_5;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_5) : "r"(_fp4_bf16x8_1[1]), "r"(_bf16x2_from_e4m3x2_32));
                        kbq_67[1] = _bf16x2_mul_5;
                        uint16_t _e4m3x2_f32_36;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_36) : "f"(__uint_as_float(kbq_67[0] & 4294901760u)), "f"(__uint_as_float(kbq_67[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_38;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_38) : "h"(_e4m3x2_f32_36));
                        kbq_67[0] = _bf16x2_from_e4m3x2_38;
                        uint16_t _e4m3x2_f32_37;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_37) : "f"(__uint_as_float(kbq_67[1] & 4294901760u)), "f"(__uint_as_float(kbq_67[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_39;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_39) : "h"(_e4m3x2_f32_37));
                        kbq_67[1] = _bf16x2_from_e4m3x2_39;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(sacc[0]), "+f"(sacc[1]), "+f"(sacc[2]), "+f"(sacc[3])
                            : "r"(qa[8]), "r"(qa[(8) + 1]), "r"(qa[(8) + 2]), "r"(qa[(8) + 3]), "r"(kbq_67[0]), "r"(kbq_67[1]));
                        unsigned int kbq_68[2];
                        uint32_t _bf16x2_mul_6;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_6) : "r"(_fp4_bf16x8_1[2]), "r"(_bf16x2_from_e4m3x2_32));
                        kbq_68[0] = _bf16x2_mul_6;
                        uint32_t _bf16x2_mul_7;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_7) : "r"(_fp4_bf16x8_1[3]), "r"(_bf16x2_from_e4m3x2_32));
                        kbq_68[1] = _bf16x2_mul_7;
                        uint16_t _e4m3x2_f32_38;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_38) : "f"(__uint_as_float(kbq_68[0] & 4294901760u)), "f"(__uint_as_float(kbq_68[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_40;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_40) : "h"(_e4m3x2_f32_38));
                        kbq_68[0] = _bf16x2_from_e4m3x2_40;
                        uint16_t _e4m3x2_f32_39;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_39) : "f"(__uint_as_float(kbq_68[1] & 4294901760u)), "f"(__uint_as_float(kbq_68[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_41;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_41) : "h"(_e4m3x2_f32_39));
                        kbq_68[1] = _bf16x2_from_e4m3x2_41;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(shi[0]), "+f"(shi[1]), "+f"(shi[2]), "+f"(shi[3])
                            : "r"(qa[12]), "r"(qa[(12) + 1]), "r"(qa[(12) + 2]), "r"(qa[(12) + 3]), "r"(kbq_68[0]), "r"(kbq_68[1]));
                        uint32_t _fp4_bf16x8_2[4];
                        {
                        #if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.bf16x2.e2m1x2 %0, b0;"
                            "cvt.rn.bf16x2.e2m1x2 %1, b1;"
                            "cvt.rn.bf16x2.e2m1x2 %2, b2;"
                            "cvt.rn.bf16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_2[0]), "=r"(_fp4_bf16x8_2[1]), "=r"(_fp4_bf16x8_2[2]), "=r"(_fp4_bf16x8_2[3]) : "r"((uint32_t)(_ring32_reg_0[2])));
                        #else
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.f16x2.e2m1x2 %0, b0;"
                            "cvt.rn.f16x2.e2m1x2 %1, b1;"
                            "cvt.rn.f16x2.e2m1x2 %2, b2;"
                            "cvt.rn.f16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_2[0]), "=r"(_fp4_bf16x8_2[1]), "=r"(_fp4_bf16x8_2[2]), "=r"(_fp4_bf16x8_2[3]) : "r"((uint32_t)(_ring32_reg_0[2])));
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_2[0], hi = (uint16_t)(_fp4_bf16x8_2[0] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_2[0]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_2[1], hi = (uint16_t)(_fp4_bf16x8_2[1] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_2[1]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_2[2], hi = (uint16_t)(_fp4_bf16x8_2[2] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_2[2]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_2[3], hi = (uint16_t)(_fp4_bf16x8_2[3] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_2[3]) : "f"(f1), "f"(f0));
                        }
                        #endif
                        }
                        unsigned int kbq_69[2];
                        uint32_t _bf16x2_mul_8;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_8) : "r"(_fp4_bf16x8_2[0]), "r"(_bf16x2_from_e4m3x2_33));
                        kbq_69[0] = _bf16x2_mul_8;
                        uint32_t _bf16x2_mul_9;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_9) : "r"(_fp4_bf16x8_2[1]), "r"(_bf16x2_from_e4m3x2_33));
                        kbq_69[1] = _bf16x2_mul_9;
                        uint16_t _e4m3x2_f32_40;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_40) : "f"(__uint_as_float(kbq_69[0] & 4294901760u)), "f"(__uint_as_float(kbq_69[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_42;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_42) : "h"(_e4m3x2_f32_40));
                        kbq_69[0] = _bf16x2_from_e4m3x2_42;
                        uint16_t _e4m3x2_f32_41;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_41) : "f"(__uint_as_float(kbq_69[1] & 4294901760u)), "f"(__uint_as_float(kbq_69[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_43;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_43) : "h"(_e4m3x2_f32_41));
                        kbq_69[1] = _bf16x2_from_e4m3x2_43;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(sacc[0]), "+f"(sacc[1]), "+f"(sacc[2]), "+f"(sacc[3])
                            : "r"(qa[16]), "r"(qa[(16) + 1]), "r"(qa[(16) + 2]), "r"(qa[(16) + 3]), "r"(kbq_69[0]), "r"(kbq_69[1]));
                        unsigned int kbq_70[2];
                        uint32_t _bf16x2_mul_10;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_10) : "r"(_fp4_bf16x8_2[2]), "r"(_bf16x2_from_e4m3x2_33));
                        kbq_70[0] = _bf16x2_mul_10;
                        uint32_t _bf16x2_mul_11;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_11) : "r"(_fp4_bf16x8_2[3]), "r"(_bf16x2_from_e4m3x2_33));
                        kbq_70[1] = _bf16x2_mul_11;
                        uint16_t _e4m3x2_f32_42;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_42) : "f"(__uint_as_float(kbq_70[0] & 4294901760u)), "f"(__uint_as_float(kbq_70[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_44;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_44) : "h"(_e4m3x2_f32_42));
                        kbq_70[0] = _bf16x2_from_e4m3x2_44;
                        uint16_t _e4m3x2_f32_43;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_43) : "f"(__uint_as_float(kbq_70[1] & 4294901760u)), "f"(__uint_as_float(kbq_70[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_45;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_45) : "h"(_e4m3x2_f32_43));
                        kbq_70[1] = _bf16x2_from_e4m3x2_45;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(shi[0]), "+f"(shi[1]), "+f"(shi[2]), "+f"(shi[3])
                            : "r"(qa[20]), "r"(qa[(20) + 1]), "r"(qa[(20) + 2]), "r"(qa[(20) + 3]), "r"(kbq_70[0]), "r"(kbq_70[1]));
                        uint32_t _fp4_bf16x8_3[4];
                        {
                        #if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.bf16x2.e2m1x2 %0, b0;"
                            "cvt.rn.bf16x2.e2m1x2 %1, b1;"
                            "cvt.rn.bf16x2.e2m1x2 %2, b2;"
                            "cvt.rn.bf16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_3[0]), "=r"(_fp4_bf16x8_3[1]), "=r"(_fp4_bf16x8_3[2]), "=r"(_fp4_bf16x8_3[3]) : "r"((uint32_t)(_ring32_reg_0[3])));
                        #else
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.f16x2.e2m1x2 %0, b0;"
                            "cvt.rn.f16x2.e2m1x2 %1, b1;"
                            "cvt.rn.f16x2.e2m1x2 %2, b2;"
                            "cvt.rn.f16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_3[0]), "=r"(_fp4_bf16x8_3[1]), "=r"(_fp4_bf16x8_3[2]), "=r"(_fp4_bf16x8_3[3]) : "r"((uint32_t)(_ring32_reg_0[3])));
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_3[0], hi = (uint16_t)(_fp4_bf16x8_3[0] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_3[0]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_3[1], hi = (uint16_t)(_fp4_bf16x8_3[1] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_3[1]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_3[2], hi = (uint16_t)(_fp4_bf16x8_3[2] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_3[2]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_3[3], hi = (uint16_t)(_fp4_bf16x8_3[3] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_3[3]) : "f"(f1), "f"(f0));
                        }
                        #endif
                        }
                        unsigned int kbq_71[2];
                        uint32_t _bf16x2_mul_12;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_12) : "r"(_fp4_bf16x8_3[0]), "r"(_bf16x2_from_e4m3x2_33));
                        kbq_71[0] = _bf16x2_mul_12;
                        uint32_t _bf16x2_mul_13;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_13) : "r"(_fp4_bf16x8_3[1]), "r"(_bf16x2_from_e4m3x2_33));
                        kbq_71[1] = _bf16x2_mul_13;
                        uint16_t _e4m3x2_f32_44;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_44) : "f"(__uint_as_float(kbq_71[0] & 4294901760u)), "f"(__uint_as_float(kbq_71[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_46;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_46) : "h"(_e4m3x2_f32_44));
                        kbq_71[0] = _bf16x2_from_e4m3x2_46;
                        uint16_t _e4m3x2_f32_45;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_45) : "f"(__uint_as_float(kbq_71[1] & 4294901760u)), "f"(__uint_as_float(kbq_71[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_47;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_47) : "h"(_e4m3x2_f32_45));
                        kbq_71[1] = _bf16x2_from_e4m3x2_47;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(sacc[0]), "+f"(sacc[1]), "+f"(sacc[2]), "+f"(sacc[3])
                            : "r"(qa[24]), "r"(qa[(24) + 1]), "r"(qa[(24) + 2]), "r"(qa[(24) + 3]), "r"(kbq_71[0]), "r"(kbq_71[1]));
                        unsigned int kbq_72[2];
                        uint32_t _bf16x2_mul_14;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_14) : "r"(_fp4_bf16x8_3[2]), "r"(_bf16x2_from_e4m3x2_33));
                        kbq_72[0] = _bf16x2_mul_14;
                        uint32_t _bf16x2_mul_15;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_15) : "r"(_fp4_bf16x8_3[3]), "r"(_bf16x2_from_e4m3x2_33));
                        kbq_72[1] = _bf16x2_mul_15;
                        uint16_t _e4m3x2_f32_46;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_46) : "f"(__uint_as_float(kbq_72[0] & 4294901760u)), "f"(__uint_as_float(kbq_72[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_48;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_48) : "h"(_e4m3x2_f32_46));
                        kbq_72[0] = _bf16x2_from_e4m3x2_48;
                        uint16_t _e4m3x2_f32_47;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_47) : "f"(__uint_as_float(kbq_72[1] & 4294901760u)), "f"(__uint_as_float(kbq_72[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_49;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_49) : "h"(_e4m3x2_f32_47));
                        kbq_72[1] = _bf16x2_from_e4m3x2_49;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(shi[0]), "+f"(shi[1]), "+f"(shi[2]), "+f"(shi[3])
                            : "r"(qa[28]), "r"(qa[(28) + 1]), "r"(qa[(28) + 2]), "r"(qa[(28) + 3]), "r"(kbq_72[0]), "r"(kbq_72[1]));
                        int token_73 = 32 * wq + 8 + g;
                        unsigned int _ring32_reg_2[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring32_reg_2[_lr] = _smem_ptr[(token_73 * 16 + 4 * c) + _lr];
                        }
                        unsigned int _ring32_reg_3[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _ring32_reg_3[_lr] = _smem_ptr[(2048 + 2 * token_73 + c / 2) + _lr];
                        }
                        unsigned int scale_word_74 = _ring32_reg_3[0];
                        unsigned int scale_pair_75 = scale_word_74 >> (unsigned int)(c % 2 * 16) & 65535;
                        uint32_t _bf16x2_from_e4m3x2_50;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_50) : "h"((uint16_t)(scale_pair_75 & 255 | (scale_pair_75 & 255) << 8)));
                        uint32_t _bf16x2_from_e4m3x2_51;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_51) : "h"((uint16_t)(scale_pair_75 >> 8 | scale_pair_75 >> 8 << 8)));
                        uint32_t _fp4_bf16x8_4[4];
                        {
                        #if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.bf16x2.e2m1x2 %0, b0;"
                            "cvt.rn.bf16x2.e2m1x2 %1, b1;"
                            "cvt.rn.bf16x2.e2m1x2 %2, b2;"
                            "cvt.rn.bf16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_4[0]), "=r"(_fp4_bf16x8_4[1]), "=r"(_fp4_bf16x8_4[2]), "=r"(_fp4_bf16x8_4[3]) : "r"((uint32_t)(_ring32_reg_2[0])));
                        #else
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.f16x2.e2m1x2 %0, b0;"
                            "cvt.rn.f16x2.e2m1x2 %1, b1;"
                            "cvt.rn.f16x2.e2m1x2 %2, b2;"
                            "cvt.rn.f16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_4[0]), "=r"(_fp4_bf16x8_4[1]), "=r"(_fp4_bf16x8_4[2]), "=r"(_fp4_bf16x8_4[3]) : "r"((uint32_t)(_ring32_reg_2[0])));
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_4[0], hi = (uint16_t)(_fp4_bf16x8_4[0] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_4[0]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_4[1], hi = (uint16_t)(_fp4_bf16x8_4[1] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_4[1]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_4[2], hi = (uint16_t)(_fp4_bf16x8_4[2] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_4[2]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_4[3], hi = (uint16_t)(_fp4_bf16x8_4[3] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_4[3]) : "f"(f1), "f"(f0));
                        }
                        #endif
                        }
                        unsigned int kbq_76[2];
                        uint32_t _bf16x2_mul_16;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_16) : "r"(_fp4_bf16x8_4[0]), "r"(_bf16x2_from_e4m3x2_50));
                        kbq_76[0] = _bf16x2_mul_16;
                        uint32_t _bf16x2_mul_17;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_17) : "r"(_fp4_bf16x8_4[1]), "r"(_bf16x2_from_e4m3x2_50));
                        kbq_76[1] = _bf16x2_mul_17;
                        uint16_t _e4m3x2_f32_48;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_48) : "f"(__uint_as_float(kbq_76[0] & 4294901760u)), "f"(__uint_as_float(kbq_76[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_52;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_52) : "h"(_e4m3x2_f32_48));
                        kbq_76[0] = _bf16x2_from_e4m3x2_52;
                        uint16_t _e4m3x2_f32_49;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_49) : "f"(__uint_as_float(kbq_76[1] & 4294901760u)), "f"(__uint_as_float(kbq_76[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_53;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_53) : "h"(_e4m3x2_f32_49));
                        kbq_76[1] = _bf16x2_from_e4m3x2_53;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                            : "=f"(sacc[4]), "=f"(sacc[(4) + 1]), "=f"(sacc[(4) + 2]), "=f"(sacc[(4) + 3])
                            : "r"(qa[0]), "r"(qa[1]), "r"(qa[2]), "r"(qa[3]), "r"(kbq_76[0]), "r"(kbq_76[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                        unsigned int kbq_77[2];
                        uint32_t _bf16x2_mul_18;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_18) : "r"(_fp4_bf16x8_4[2]), "r"(_bf16x2_from_e4m3x2_50));
                        kbq_77[0] = _bf16x2_mul_18;
                        uint32_t _bf16x2_mul_19;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_19) : "r"(_fp4_bf16x8_4[3]), "r"(_bf16x2_from_e4m3x2_50));
                        kbq_77[1] = _bf16x2_mul_19;
                        uint16_t _e4m3x2_f32_50;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_50) : "f"(__uint_as_float(kbq_77[0] & 4294901760u)), "f"(__uint_as_float(kbq_77[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_54;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_54) : "h"(_e4m3x2_f32_50));
                        kbq_77[0] = _bf16x2_from_e4m3x2_54;
                        uint16_t _e4m3x2_f32_51;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_51) : "f"(__uint_as_float(kbq_77[1] & 4294901760u)), "f"(__uint_as_float(kbq_77[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_55;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_55) : "h"(_e4m3x2_f32_51));
                        kbq_77[1] = _bf16x2_from_e4m3x2_55;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                            : "=f"(shi[4]), "=f"(shi[(4) + 1]), "=f"(shi[(4) + 2]), "=f"(shi[(4) + 3])
                            : "r"(qa[4]), "r"(qa[(4) + 1]), "r"(qa[(4) + 2]), "r"(qa[(4) + 3]), "r"(kbq_77[0]), "r"(kbq_77[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                        uint32_t _fp4_bf16x8_5[4];
                        {
                        #if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.bf16x2.e2m1x2 %0, b0;"
                            "cvt.rn.bf16x2.e2m1x2 %1, b1;"
                            "cvt.rn.bf16x2.e2m1x2 %2, b2;"
                            "cvt.rn.bf16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_5[0]), "=r"(_fp4_bf16x8_5[1]), "=r"(_fp4_bf16x8_5[2]), "=r"(_fp4_bf16x8_5[3]) : "r"((uint32_t)(_ring32_reg_2[1])));
                        #else
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.f16x2.e2m1x2 %0, b0;"
                            "cvt.rn.f16x2.e2m1x2 %1, b1;"
                            "cvt.rn.f16x2.e2m1x2 %2, b2;"
                            "cvt.rn.f16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_5[0]), "=r"(_fp4_bf16x8_5[1]), "=r"(_fp4_bf16x8_5[2]), "=r"(_fp4_bf16x8_5[3]) : "r"((uint32_t)(_ring32_reg_2[1])));
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_5[0], hi = (uint16_t)(_fp4_bf16x8_5[0] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_5[0]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_5[1], hi = (uint16_t)(_fp4_bf16x8_5[1] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_5[1]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_5[2], hi = (uint16_t)(_fp4_bf16x8_5[2] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_5[2]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_5[3], hi = (uint16_t)(_fp4_bf16x8_5[3] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_5[3]) : "f"(f1), "f"(f0));
                        }
                        #endif
                        }
                        unsigned int kbq_78[2];
                        uint32_t _bf16x2_mul_20;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_20) : "r"(_fp4_bf16x8_5[0]), "r"(_bf16x2_from_e4m3x2_50));
                        kbq_78[0] = _bf16x2_mul_20;
                        uint32_t _bf16x2_mul_21;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_21) : "r"(_fp4_bf16x8_5[1]), "r"(_bf16x2_from_e4m3x2_50));
                        kbq_78[1] = _bf16x2_mul_21;
                        uint16_t _e4m3x2_f32_52;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_52) : "f"(__uint_as_float(kbq_78[0] & 4294901760u)), "f"(__uint_as_float(kbq_78[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_56;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_56) : "h"(_e4m3x2_f32_52));
                        kbq_78[0] = _bf16x2_from_e4m3x2_56;
                        uint16_t _e4m3x2_f32_53;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_53) : "f"(__uint_as_float(kbq_78[1] & 4294901760u)), "f"(__uint_as_float(kbq_78[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_57;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_57) : "h"(_e4m3x2_f32_53));
                        kbq_78[1] = _bf16x2_from_e4m3x2_57;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(sacc[4]), "+f"(sacc[(4) + 1]), "+f"(sacc[(4) + 2]), "+f"(sacc[(4) + 3])
                            : "r"(qa[8]), "r"(qa[(8) + 1]), "r"(qa[(8) + 2]), "r"(qa[(8) + 3]), "r"(kbq_78[0]), "r"(kbq_78[1]));
                        unsigned int kbq_79[2];
                        uint32_t _bf16x2_mul_22;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_22) : "r"(_fp4_bf16x8_5[2]), "r"(_bf16x2_from_e4m3x2_50));
                        kbq_79[0] = _bf16x2_mul_22;
                        uint32_t _bf16x2_mul_23;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_23) : "r"(_fp4_bf16x8_5[3]), "r"(_bf16x2_from_e4m3x2_50));
                        kbq_79[1] = _bf16x2_mul_23;
                        uint16_t _e4m3x2_f32_54;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_54) : "f"(__uint_as_float(kbq_79[0] & 4294901760u)), "f"(__uint_as_float(kbq_79[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_58;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_58) : "h"(_e4m3x2_f32_54));
                        kbq_79[0] = _bf16x2_from_e4m3x2_58;
                        uint16_t _e4m3x2_f32_55;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_55) : "f"(__uint_as_float(kbq_79[1] & 4294901760u)), "f"(__uint_as_float(kbq_79[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_59;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_59) : "h"(_e4m3x2_f32_55));
                        kbq_79[1] = _bf16x2_from_e4m3x2_59;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(shi[4]), "+f"(shi[(4) + 1]), "+f"(shi[(4) + 2]), "+f"(shi[(4) + 3])
                            : "r"(qa[12]), "r"(qa[(12) + 1]), "r"(qa[(12) + 2]), "r"(qa[(12) + 3]), "r"(kbq_79[0]), "r"(kbq_79[1]));
                        uint32_t _fp4_bf16x8_6[4];
                        {
                        #if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.bf16x2.e2m1x2 %0, b0;"
                            "cvt.rn.bf16x2.e2m1x2 %1, b1;"
                            "cvt.rn.bf16x2.e2m1x2 %2, b2;"
                            "cvt.rn.bf16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_6[0]), "=r"(_fp4_bf16x8_6[1]), "=r"(_fp4_bf16x8_6[2]), "=r"(_fp4_bf16x8_6[3]) : "r"((uint32_t)(_ring32_reg_2[2])));
                        #else
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.f16x2.e2m1x2 %0, b0;"
                            "cvt.rn.f16x2.e2m1x2 %1, b1;"
                            "cvt.rn.f16x2.e2m1x2 %2, b2;"
                            "cvt.rn.f16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_6[0]), "=r"(_fp4_bf16x8_6[1]), "=r"(_fp4_bf16x8_6[2]), "=r"(_fp4_bf16x8_6[3]) : "r"((uint32_t)(_ring32_reg_2[2])));
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_6[0], hi = (uint16_t)(_fp4_bf16x8_6[0] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_6[0]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_6[1], hi = (uint16_t)(_fp4_bf16x8_6[1] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_6[1]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_6[2], hi = (uint16_t)(_fp4_bf16x8_6[2] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_6[2]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_6[3], hi = (uint16_t)(_fp4_bf16x8_6[3] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_6[3]) : "f"(f1), "f"(f0));
                        }
                        #endif
                        }
                        unsigned int kbq_80[2];
                        uint32_t _bf16x2_mul_24;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_24) : "r"(_fp4_bf16x8_6[0]), "r"(_bf16x2_from_e4m3x2_51));
                        kbq_80[0] = _bf16x2_mul_24;
                        uint32_t _bf16x2_mul_25;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_25) : "r"(_fp4_bf16x8_6[1]), "r"(_bf16x2_from_e4m3x2_51));
                        kbq_80[1] = _bf16x2_mul_25;
                        uint16_t _e4m3x2_f32_56;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_56) : "f"(__uint_as_float(kbq_80[0] & 4294901760u)), "f"(__uint_as_float(kbq_80[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_60;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_60) : "h"(_e4m3x2_f32_56));
                        kbq_80[0] = _bf16x2_from_e4m3x2_60;
                        uint16_t _e4m3x2_f32_57;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_57) : "f"(__uint_as_float(kbq_80[1] & 4294901760u)), "f"(__uint_as_float(kbq_80[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_61;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_61) : "h"(_e4m3x2_f32_57));
                        kbq_80[1] = _bf16x2_from_e4m3x2_61;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(sacc[4]), "+f"(sacc[(4) + 1]), "+f"(sacc[(4) + 2]), "+f"(sacc[(4) + 3])
                            : "r"(qa[16]), "r"(qa[(16) + 1]), "r"(qa[(16) + 2]), "r"(qa[(16) + 3]), "r"(kbq_80[0]), "r"(kbq_80[1]));
                        unsigned int kbq_81[2];
                        uint32_t _bf16x2_mul_26;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_26) : "r"(_fp4_bf16x8_6[2]), "r"(_bf16x2_from_e4m3x2_51));
                        kbq_81[0] = _bf16x2_mul_26;
                        uint32_t _bf16x2_mul_27;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_27) : "r"(_fp4_bf16x8_6[3]), "r"(_bf16x2_from_e4m3x2_51));
                        kbq_81[1] = _bf16x2_mul_27;
                        uint16_t _e4m3x2_f32_58;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_58) : "f"(__uint_as_float(kbq_81[0] & 4294901760u)), "f"(__uint_as_float(kbq_81[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_62;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_62) : "h"(_e4m3x2_f32_58));
                        kbq_81[0] = _bf16x2_from_e4m3x2_62;
                        uint16_t _e4m3x2_f32_59;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_59) : "f"(__uint_as_float(kbq_81[1] & 4294901760u)), "f"(__uint_as_float(kbq_81[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_63;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_63) : "h"(_e4m3x2_f32_59));
                        kbq_81[1] = _bf16x2_from_e4m3x2_63;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(shi[4]), "+f"(shi[(4) + 1]), "+f"(shi[(4) + 2]), "+f"(shi[(4) + 3])
                            : "r"(qa[20]), "r"(qa[(20) + 1]), "r"(qa[(20) + 2]), "r"(qa[(20) + 3]), "r"(kbq_81[0]), "r"(kbq_81[1]));
                        uint32_t _fp4_bf16x8_7[4];
                        {
                        #if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.bf16x2.e2m1x2 %0, b0;"
                            "cvt.rn.bf16x2.e2m1x2 %1, b1;"
                            "cvt.rn.bf16x2.e2m1x2 %2, b2;"
                            "cvt.rn.bf16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_7[0]), "=r"(_fp4_bf16x8_7[1]), "=r"(_fp4_bf16x8_7[2]), "=r"(_fp4_bf16x8_7[3]) : "r"((uint32_t)(_ring32_reg_2[3])));
                        #else
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.f16x2.e2m1x2 %0, b0;"
                            "cvt.rn.f16x2.e2m1x2 %1, b1;"
                            "cvt.rn.f16x2.e2m1x2 %2, b2;"
                            "cvt.rn.f16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_7[0]), "=r"(_fp4_bf16x8_7[1]), "=r"(_fp4_bf16x8_7[2]), "=r"(_fp4_bf16x8_7[3]) : "r"((uint32_t)(_ring32_reg_2[3])));
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_7[0], hi = (uint16_t)(_fp4_bf16x8_7[0] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_7[0]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_7[1], hi = (uint16_t)(_fp4_bf16x8_7[1] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_7[1]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_7[2], hi = (uint16_t)(_fp4_bf16x8_7[2] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_7[2]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_7[3], hi = (uint16_t)(_fp4_bf16x8_7[3] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_7[3]) : "f"(f1), "f"(f0));
                        }
                        #endif
                        }
                        unsigned int kbq_82[2];
                        uint32_t _bf16x2_mul_28;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_28) : "r"(_fp4_bf16x8_7[0]), "r"(_bf16x2_from_e4m3x2_51));
                        kbq_82[0] = _bf16x2_mul_28;
                        uint32_t _bf16x2_mul_29;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_29) : "r"(_fp4_bf16x8_7[1]), "r"(_bf16x2_from_e4m3x2_51));
                        kbq_82[1] = _bf16x2_mul_29;
                        uint16_t _e4m3x2_f32_60;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_60) : "f"(__uint_as_float(kbq_82[0] & 4294901760u)), "f"(__uint_as_float(kbq_82[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_64;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_64) : "h"(_e4m3x2_f32_60));
                        kbq_82[0] = _bf16x2_from_e4m3x2_64;
                        uint16_t _e4m3x2_f32_61;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_61) : "f"(__uint_as_float(kbq_82[1] & 4294901760u)), "f"(__uint_as_float(kbq_82[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_65;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_65) : "h"(_e4m3x2_f32_61));
                        kbq_82[1] = _bf16x2_from_e4m3x2_65;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(sacc[4]), "+f"(sacc[(4) + 1]), "+f"(sacc[(4) + 2]), "+f"(sacc[(4) + 3])
                            : "r"(qa[24]), "r"(qa[(24) + 1]), "r"(qa[(24) + 2]), "r"(qa[(24) + 3]), "r"(kbq_82[0]), "r"(kbq_82[1]));
                        unsigned int kbq_83[2];
                        uint32_t _bf16x2_mul_30;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_30) : "r"(_fp4_bf16x8_7[2]), "r"(_bf16x2_from_e4m3x2_51));
                        kbq_83[0] = _bf16x2_mul_30;
                        uint32_t _bf16x2_mul_31;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_31) : "r"(_fp4_bf16x8_7[3]), "r"(_bf16x2_from_e4m3x2_51));
                        kbq_83[1] = _bf16x2_mul_31;
                        uint16_t _e4m3x2_f32_62;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_62) : "f"(__uint_as_float(kbq_83[0] & 4294901760u)), "f"(__uint_as_float(kbq_83[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_66;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_66) : "h"(_e4m3x2_f32_62));
                        kbq_83[0] = _bf16x2_from_e4m3x2_66;
                        uint16_t _e4m3x2_f32_63;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_63) : "f"(__uint_as_float(kbq_83[1] & 4294901760u)), "f"(__uint_as_float(kbq_83[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_67;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_67) : "h"(_e4m3x2_f32_63));
                        kbq_83[1] = _bf16x2_from_e4m3x2_67;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(shi[4]), "+f"(shi[(4) + 1]), "+f"(shi[(4) + 2]), "+f"(shi[(4) + 3])
                            : "r"(qa[28]), "r"(qa[(28) + 1]), "r"(qa[(28) + 2]), "r"(qa[(28) + 3]), "r"(kbq_83[0]), "r"(kbq_83[1]));
                        int token_84 = 32 * wq + 16 + g;
                        unsigned int _ring32_reg_4[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring32_reg_4[_lr] = _smem_ptr[(token_84 * 16 + 4 * c) + _lr];
                        }
                        unsigned int _ring32_reg_5[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _ring32_reg_5[_lr] = _smem_ptr[(2048 + 2 * token_84 + c / 2) + _lr];
                        }
                        unsigned int scale_word_85 = _ring32_reg_5[0];
                        unsigned int scale_pair_86 = scale_word_85 >> (unsigned int)(c % 2 * 16) & 65535;
                        uint32_t _bf16x2_from_e4m3x2_68;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_68) : "h"((uint16_t)(scale_pair_86 & 255 | (scale_pair_86 & 255) << 8)));
                        uint32_t _bf16x2_from_e4m3x2_69;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_69) : "h"((uint16_t)(scale_pair_86 >> 8 | scale_pair_86 >> 8 << 8)));
                        uint32_t _fp4_bf16x8_8[4];
                        {
                        #if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.bf16x2.e2m1x2 %0, b0;"
                            "cvt.rn.bf16x2.e2m1x2 %1, b1;"
                            "cvt.rn.bf16x2.e2m1x2 %2, b2;"
                            "cvt.rn.bf16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_8[0]), "=r"(_fp4_bf16x8_8[1]), "=r"(_fp4_bf16x8_8[2]), "=r"(_fp4_bf16x8_8[3]) : "r"((uint32_t)(_ring32_reg_4[0])));
                        #else
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.f16x2.e2m1x2 %0, b0;"
                            "cvt.rn.f16x2.e2m1x2 %1, b1;"
                            "cvt.rn.f16x2.e2m1x2 %2, b2;"
                            "cvt.rn.f16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_8[0]), "=r"(_fp4_bf16x8_8[1]), "=r"(_fp4_bf16x8_8[2]), "=r"(_fp4_bf16x8_8[3]) : "r"((uint32_t)(_ring32_reg_4[0])));
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_8[0], hi = (uint16_t)(_fp4_bf16x8_8[0] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_8[0]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_8[1], hi = (uint16_t)(_fp4_bf16x8_8[1] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_8[1]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_8[2], hi = (uint16_t)(_fp4_bf16x8_8[2] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_8[2]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_8[3], hi = (uint16_t)(_fp4_bf16x8_8[3] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_8[3]) : "f"(f1), "f"(f0));
                        }
                        #endif
                        }
                        unsigned int kbq_87[2];
                        uint32_t _bf16x2_mul_32;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_32) : "r"(_fp4_bf16x8_8[0]), "r"(_bf16x2_from_e4m3x2_68));
                        kbq_87[0] = _bf16x2_mul_32;
                        uint32_t _bf16x2_mul_33;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_33) : "r"(_fp4_bf16x8_8[1]), "r"(_bf16x2_from_e4m3x2_68));
                        kbq_87[1] = _bf16x2_mul_33;
                        uint16_t _e4m3x2_f32_64;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_64) : "f"(__uint_as_float(kbq_87[0] & 4294901760u)), "f"(__uint_as_float(kbq_87[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_70;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_70) : "h"(_e4m3x2_f32_64));
                        kbq_87[0] = _bf16x2_from_e4m3x2_70;
                        uint16_t _e4m3x2_f32_65;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_65) : "f"(__uint_as_float(kbq_87[1] & 4294901760u)), "f"(__uint_as_float(kbq_87[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_71;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_71) : "h"(_e4m3x2_f32_65));
                        kbq_87[1] = _bf16x2_from_e4m3x2_71;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                            : "=f"(sacc[8]), "=f"(sacc[(8) + 1]), "=f"(sacc[(8) + 2]), "=f"(sacc[(8) + 3])
                            : "r"(qa[0]), "r"(qa[1]), "r"(qa[2]), "r"(qa[3]), "r"(kbq_87[0]), "r"(kbq_87[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                        unsigned int kbq_88[2];
                        uint32_t _bf16x2_mul_34;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_34) : "r"(_fp4_bf16x8_8[2]), "r"(_bf16x2_from_e4m3x2_68));
                        kbq_88[0] = _bf16x2_mul_34;
                        uint32_t _bf16x2_mul_35;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_35) : "r"(_fp4_bf16x8_8[3]), "r"(_bf16x2_from_e4m3x2_68));
                        kbq_88[1] = _bf16x2_mul_35;
                        uint16_t _e4m3x2_f32_66;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_66) : "f"(__uint_as_float(kbq_88[0] & 4294901760u)), "f"(__uint_as_float(kbq_88[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_72;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_72) : "h"(_e4m3x2_f32_66));
                        kbq_88[0] = _bf16x2_from_e4m3x2_72;
                        uint16_t _e4m3x2_f32_67;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_67) : "f"(__uint_as_float(kbq_88[1] & 4294901760u)), "f"(__uint_as_float(kbq_88[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_73;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_73) : "h"(_e4m3x2_f32_67));
                        kbq_88[1] = _bf16x2_from_e4m3x2_73;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                            : "=f"(shi[8]), "=f"(shi[(8) + 1]), "=f"(shi[(8) + 2]), "=f"(shi[(8) + 3])
                            : "r"(qa[4]), "r"(qa[(4) + 1]), "r"(qa[(4) + 2]), "r"(qa[(4) + 3]), "r"(kbq_88[0]), "r"(kbq_88[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                        uint32_t _fp4_bf16x8_9[4];
                        {
                        #if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.bf16x2.e2m1x2 %0, b0;"
                            "cvt.rn.bf16x2.e2m1x2 %1, b1;"
                            "cvt.rn.bf16x2.e2m1x2 %2, b2;"
                            "cvt.rn.bf16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_9[0]), "=r"(_fp4_bf16x8_9[1]), "=r"(_fp4_bf16x8_9[2]), "=r"(_fp4_bf16x8_9[3]) : "r"((uint32_t)(_ring32_reg_4[1])));
                        #else
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.f16x2.e2m1x2 %0, b0;"
                            "cvt.rn.f16x2.e2m1x2 %1, b1;"
                            "cvt.rn.f16x2.e2m1x2 %2, b2;"
                            "cvt.rn.f16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_9[0]), "=r"(_fp4_bf16x8_9[1]), "=r"(_fp4_bf16x8_9[2]), "=r"(_fp4_bf16x8_9[3]) : "r"((uint32_t)(_ring32_reg_4[1])));
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_9[0], hi = (uint16_t)(_fp4_bf16x8_9[0] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_9[0]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_9[1], hi = (uint16_t)(_fp4_bf16x8_9[1] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_9[1]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_9[2], hi = (uint16_t)(_fp4_bf16x8_9[2] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_9[2]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_9[3], hi = (uint16_t)(_fp4_bf16x8_9[3] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_9[3]) : "f"(f1), "f"(f0));
                        }
                        #endif
                        }
                        unsigned int kbq_89[2];
                        uint32_t _bf16x2_mul_36;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_36) : "r"(_fp4_bf16x8_9[0]), "r"(_bf16x2_from_e4m3x2_68));
                        kbq_89[0] = _bf16x2_mul_36;
                        uint32_t _bf16x2_mul_37;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_37) : "r"(_fp4_bf16x8_9[1]), "r"(_bf16x2_from_e4m3x2_68));
                        kbq_89[1] = _bf16x2_mul_37;
                        uint16_t _e4m3x2_f32_68;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_68) : "f"(__uint_as_float(kbq_89[0] & 4294901760u)), "f"(__uint_as_float(kbq_89[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_74;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_74) : "h"(_e4m3x2_f32_68));
                        kbq_89[0] = _bf16x2_from_e4m3x2_74;
                        uint16_t _e4m3x2_f32_69;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_69) : "f"(__uint_as_float(kbq_89[1] & 4294901760u)), "f"(__uint_as_float(kbq_89[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_75;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_75) : "h"(_e4m3x2_f32_69));
                        kbq_89[1] = _bf16x2_from_e4m3x2_75;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(sacc[8]), "+f"(sacc[(8) + 1]), "+f"(sacc[(8) + 2]), "+f"(sacc[(8) + 3])
                            : "r"(qa[8]), "r"(qa[(8) + 1]), "r"(qa[(8) + 2]), "r"(qa[(8) + 3]), "r"(kbq_89[0]), "r"(kbq_89[1]));
                        unsigned int kbq_90[2];
                        uint32_t _bf16x2_mul_38;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_38) : "r"(_fp4_bf16x8_9[2]), "r"(_bf16x2_from_e4m3x2_68));
                        kbq_90[0] = _bf16x2_mul_38;
                        uint32_t _bf16x2_mul_39;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_39) : "r"(_fp4_bf16x8_9[3]), "r"(_bf16x2_from_e4m3x2_68));
                        kbq_90[1] = _bf16x2_mul_39;
                        uint16_t _e4m3x2_f32_70;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_70) : "f"(__uint_as_float(kbq_90[0] & 4294901760u)), "f"(__uint_as_float(kbq_90[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_76;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_76) : "h"(_e4m3x2_f32_70));
                        kbq_90[0] = _bf16x2_from_e4m3x2_76;
                        uint16_t _e4m3x2_f32_71;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_71) : "f"(__uint_as_float(kbq_90[1] & 4294901760u)), "f"(__uint_as_float(kbq_90[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_77;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_77) : "h"(_e4m3x2_f32_71));
                        kbq_90[1] = _bf16x2_from_e4m3x2_77;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(shi[8]), "+f"(shi[(8) + 1]), "+f"(shi[(8) + 2]), "+f"(shi[(8) + 3])
                            : "r"(qa[12]), "r"(qa[(12) + 1]), "r"(qa[(12) + 2]), "r"(qa[(12) + 3]), "r"(kbq_90[0]), "r"(kbq_90[1]));
                        uint32_t _fp4_bf16x8_10[4];
                        {
                        #if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.bf16x2.e2m1x2 %0, b0;"
                            "cvt.rn.bf16x2.e2m1x2 %1, b1;"
                            "cvt.rn.bf16x2.e2m1x2 %2, b2;"
                            "cvt.rn.bf16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_10[0]), "=r"(_fp4_bf16x8_10[1]), "=r"(_fp4_bf16x8_10[2]), "=r"(_fp4_bf16x8_10[3]) : "r"((uint32_t)(_ring32_reg_4[2])));
                        #else
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.f16x2.e2m1x2 %0, b0;"
                            "cvt.rn.f16x2.e2m1x2 %1, b1;"
                            "cvt.rn.f16x2.e2m1x2 %2, b2;"
                            "cvt.rn.f16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_10[0]), "=r"(_fp4_bf16x8_10[1]), "=r"(_fp4_bf16x8_10[2]), "=r"(_fp4_bf16x8_10[3]) : "r"((uint32_t)(_ring32_reg_4[2])));
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_10[0], hi = (uint16_t)(_fp4_bf16x8_10[0] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_10[0]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_10[1], hi = (uint16_t)(_fp4_bf16x8_10[1] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_10[1]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_10[2], hi = (uint16_t)(_fp4_bf16x8_10[2] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_10[2]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_10[3], hi = (uint16_t)(_fp4_bf16x8_10[3] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_10[3]) : "f"(f1), "f"(f0));
                        }
                        #endif
                        }
                        unsigned int kbq_91[2];
                        uint32_t _bf16x2_mul_40;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_40) : "r"(_fp4_bf16x8_10[0]), "r"(_bf16x2_from_e4m3x2_69));
                        kbq_91[0] = _bf16x2_mul_40;
                        uint32_t _bf16x2_mul_41;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_41) : "r"(_fp4_bf16x8_10[1]), "r"(_bf16x2_from_e4m3x2_69));
                        kbq_91[1] = _bf16x2_mul_41;
                        uint16_t _e4m3x2_f32_72;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_72) : "f"(__uint_as_float(kbq_91[0] & 4294901760u)), "f"(__uint_as_float(kbq_91[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_78;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_78) : "h"(_e4m3x2_f32_72));
                        kbq_91[0] = _bf16x2_from_e4m3x2_78;
                        uint16_t _e4m3x2_f32_73;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_73) : "f"(__uint_as_float(kbq_91[1] & 4294901760u)), "f"(__uint_as_float(kbq_91[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_79;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_79) : "h"(_e4m3x2_f32_73));
                        kbq_91[1] = _bf16x2_from_e4m3x2_79;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(sacc[8]), "+f"(sacc[(8) + 1]), "+f"(sacc[(8) + 2]), "+f"(sacc[(8) + 3])
                            : "r"(qa[16]), "r"(qa[(16) + 1]), "r"(qa[(16) + 2]), "r"(qa[(16) + 3]), "r"(kbq_91[0]), "r"(kbq_91[1]));
                        unsigned int kbq_92[2];
                        uint32_t _bf16x2_mul_42;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_42) : "r"(_fp4_bf16x8_10[2]), "r"(_bf16x2_from_e4m3x2_69));
                        kbq_92[0] = _bf16x2_mul_42;
                        uint32_t _bf16x2_mul_43;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_43) : "r"(_fp4_bf16x8_10[3]), "r"(_bf16x2_from_e4m3x2_69));
                        kbq_92[1] = _bf16x2_mul_43;
                        uint16_t _e4m3x2_f32_74;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_74) : "f"(__uint_as_float(kbq_92[0] & 4294901760u)), "f"(__uint_as_float(kbq_92[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_80;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_80) : "h"(_e4m3x2_f32_74));
                        kbq_92[0] = _bf16x2_from_e4m3x2_80;
                        uint16_t _e4m3x2_f32_75;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_75) : "f"(__uint_as_float(kbq_92[1] & 4294901760u)), "f"(__uint_as_float(kbq_92[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_81;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_81) : "h"(_e4m3x2_f32_75));
                        kbq_92[1] = _bf16x2_from_e4m3x2_81;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(shi[8]), "+f"(shi[(8) + 1]), "+f"(shi[(8) + 2]), "+f"(shi[(8) + 3])
                            : "r"(qa[20]), "r"(qa[(20) + 1]), "r"(qa[(20) + 2]), "r"(qa[(20) + 3]), "r"(kbq_92[0]), "r"(kbq_92[1]));
                        uint32_t _fp4_bf16x8_11[4];
                        {
                        #if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.bf16x2.e2m1x2 %0, b0;"
                            "cvt.rn.bf16x2.e2m1x2 %1, b1;"
                            "cvt.rn.bf16x2.e2m1x2 %2, b2;"
                            "cvt.rn.bf16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_11[0]), "=r"(_fp4_bf16x8_11[1]), "=r"(_fp4_bf16x8_11[2]), "=r"(_fp4_bf16x8_11[3]) : "r"((uint32_t)(_ring32_reg_4[3])));
                        #else
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.f16x2.e2m1x2 %0, b0;"
                            "cvt.rn.f16x2.e2m1x2 %1, b1;"
                            "cvt.rn.f16x2.e2m1x2 %2, b2;"
                            "cvt.rn.f16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_11[0]), "=r"(_fp4_bf16x8_11[1]), "=r"(_fp4_bf16x8_11[2]), "=r"(_fp4_bf16x8_11[3]) : "r"((uint32_t)(_ring32_reg_4[3])));
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_11[0], hi = (uint16_t)(_fp4_bf16x8_11[0] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_11[0]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_11[1], hi = (uint16_t)(_fp4_bf16x8_11[1] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_11[1]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_11[2], hi = (uint16_t)(_fp4_bf16x8_11[2] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_11[2]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_11[3], hi = (uint16_t)(_fp4_bf16x8_11[3] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_11[3]) : "f"(f1), "f"(f0));
                        }
                        #endif
                        }
                        unsigned int kbq_93[2];
                        uint32_t _bf16x2_mul_44;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_44) : "r"(_fp4_bf16x8_11[0]), "r"(_bf16x2_from_e4m3x2_69));
                        kbq_93[0] = _bf16x2_mul_44;
                        uint32_t _bf16x2_mul_45;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_45) : "r"(_fp4_bf16x8_11[1]), "r"(_bf16x2_from_e4m3x2_69));
                        kbq_93[1] = _bf16x2_mul_45;
                        uint16_t _e4m3x2_f32_76;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_76) : "f"(__uint_as_float(kbq_93[0] & 4294901760u)), "f"(__uint_as_float(kbq_93[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_82;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_82) : "h"(_e4m3x2_f32_76));
                        kbq_93[0] = _bf16x2_from_e4m3x2_82;
                        uint16_t _e4m3x2_f32_77;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_77) : "f"(__uint_as_float(kbq_93[1] & 4294901760u)), "f"(__uint_as_float(kbq_93[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_83;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_83) : "h"(_e4m3x2_f32_77));
                        kbq_93[1] = _bf16x2_from_e4m3x2_83;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(sacc[8]), "+f"(sacc[(8) + 1]), "+f"(sacc[(8) + 2]), "+f"(sacc[(8) + 3])
                            : "r"(qa[24]), "r"(qa[(24) + 1]), "r"(qa[(24) + 2]), "r"(qa[(24) + 3]), "r"(kbq_93[0]), "r"(kbq_93[1]));
                        unsigned int kbq_94[2];
                        uint32_t _bf16x2_mul_46;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_46) : "r"(_fp4_bf16x8_11[2]), "r"(_bf16x2_from_e4m3x2_69));
                        kbq_94[0] = _bf16x2_mul_46;
                        uint32_t _bf16x2_mul_47;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_47) : "r"(_fp4_bf16x8_11[3]), "r"(_bf16x2_from_e4m3x2_69));
                        kbq_94[1] = _bf16x2_mul_47;
                        uint16_t _e4m3x2_f32_78;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_78) : "f"(__uint_as_float(kbq_94[0] & 4294901760u)), "f"(__uint_as_float(kbq_94[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_84;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_84) : "h"(_e4m3x2_f32_78));
                        kbq_94[0] = _bf16x2_from_e4m3x2_84;
                        uint16_t _e4m3x2_f32_79;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_79) : "f"(__uint_as_float(kbq_94[1] & 4294901760u)), "f"(__uint_as_float(kbq_94[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_85;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_85) : "h"(_e4m3x2_f32_79));
                        kbq_94[1] = _bf16x2_from_e4m3x2_85;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(shi[8]), "+f"(shi[(8) + 1]), "+f"(shi[(8) + 2]), "+f"(shi[(8) + 3])
                            : "r"(qa[28]), "r"(qa[(28) + 1]), "r"(qa[(28) + 2]), "r"(qa[(28) + 3]), "r"(kbq_94[0]), "r"(kbq_94[1]));
                        int token_95 = 32 * wq + 24 + g;
                        unsigned int _ring32_reg_6[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring32_reg_6[_lr] = _smem_ptr[(token_95 * 16 + 4 * c) + _lr];
                        }
                        unsigned int _ring32_reg_7[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _ring32_reg_7[_lr] = _smem_ptr[(2048 + 2 * token_95 + c / 2) + _lr];
                        }
                        unsigned int scale_word_96 = _ring32_reg_7[0];
                        unsigned int scale_pair_97 = scale_word_96 >> (unsigned int)(c % 2 * 16) & 65535;
                        uint32_t _bf16x2_from_e4m3x2_86;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_86) : "h"((uint16_t)(scale_pair_97 & 255 | (scale_pair_97 & 255) << 8)));
                        uint32_t _bf16x2_from_e4m3x2_87;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_87) : "h"((uint16_t)(scale_pair_97 >> 8 | scale_pair_97 >> 8 << 8)));
                        uint32_t _fp4_bf16x8_12[4];
                        {
                        #if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.bf16x2.e2m1x2 %0, b0;"
                            "cvt.rn.bf16x2.e2m1x2 %1, b1;"
                            "cvt.rn.bf16x2.e2m1x2 %2, b2;"
                            "cvt.rn.bf16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_12[0]), "=r"(_fp4_bf16x8_12[1]), "=r"(_fp4_bf16x8_12[2]), "=r"(_fp4_bf16x8_12[3]) : "r"((uint32_t)(_ring32_reg_6[0])));
                        #else
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.f16x2.e2m1x2 %0, b0;"
                            "cvt.rn.f16x2.e2m1x2 %1, b1;"
                            "cvt.rn.f16x2.e2m1x2 %2, b2;"
                            "cvt.rn.f16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_12[0]), "=r"(_fp4_bf16x8_12[1]), "=r"(_fp4_bf16x8_12[2]), "=r"(_fp4_bf16x8_12[3]) : "r"((uint32_t)(_ring32_reg_6[0])));
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_12[0], hi = (uint16_t)(_fp4_bf16x8_12[0] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_12[0]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_12[1], hi = (uint16_t)(_fp4_bf16x8_12[1] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_12[1]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_12[2], hi = (uint16_t)(_fp4_bf16x8_12[2] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_12[2]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_12[3], hi = (uint16_t)(_fp4_bf16x8_12[3] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_12[3]) : "f"(f1), "f"(f0));
                        }
                        #endif
                        }
                        unsigned int kbq_98[2];
                        uint32_t _bf16x2_mul_48;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_48) : "r"(_fp4_bf16x8_12[0]), "r"(_bf16x2_from_e4m3x2_86));
                        kbq_98[0] = _bf16x2_mul_48;
                        uint32_t _bf16x2_mul_49;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_49) : "r"(_fp4_bf16x8_12[1]), "r"(_bf16x2_from_e4m3x2_86));
                        kbq_98[1] = _bf16x2_mul_49;
                        uint16_t _e4m3x2_f32_80;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_80) : "f"(__uint_as_float(kbq_98[0] & 4294901760u)), "f"(__uint_as_float(kbq_98[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_88;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_88) : "h"(_e4m3x2_f32_80));
                        kbq_98[0] = _bf16x2_from_e4m3x2_88;
                        uint16_t _e4m3x2_f32_81;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_81) : "f"(__uint_as_float(kbq_98[1] & 4294901760u)), "f"(__uint_as_float(kbq_98[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_89;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_89) : "h"(_e4m3x2_f32_81));
                        kbq_98[1] = _bf16x2_from_e4m3x2_89;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                            : "=f"(sacc[12]), "=f"(sacc[(12) + 1]), "=f"(sacc[(12) + 2]), "=f"(sacc[(12) + 3])
                            : "r"(qa[0]), "r"(qa[1]), "r"(qa[2]), "r"(qa[3]), "r"(kbq_98[0]), "r"(kbq_98[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                        unsigned int kbq_99[2];
                        uint32_t _bf16x2_mul_50;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_50) : "r"(_fp4_bf16x8_12[2]), "r"(_bf16x2_from_e4m3x2_86));
                        kbq_99[0] = _bf16x2_mul_50;
                        uint32_t _bf16x2_mul_51;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_51) : "r"(_fp4_bf16x8_12[3]), "r"(_bf16x2_from_e4m3x2_86));
                        kbq_99[1] = _bf16x2_mul_51;
                        uint16_t _e4m3x2_f32_82;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_82) : "f"(__uint_as_float(kbq_99[0] & 4294901760u)), "f"(__uint_as_float(kbq_99[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_90;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_90) : "h"(_e4m3x2_f32_82));
                        kbq_99[0] = _bf16x2_from_e4m3x2_90;
                        uint16_t _e4m3x2_f32_83;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_83) : "f"(__uint_as_float(kbq_99[1] & 4294901760u)), "f"(__uint_as_float(kbq_99[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_91;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_91) : "h"(_e4m3x2_f32_83));
                        kbq_99[1] = _bf16x2_from_e4m3x2_91;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                            : "=f"(shi[12]), "=f"(shi[(12) + 1]), "=f"(shi[(12) + 2]), "=f"(shi[(12) + 3])
                            : "r"(qa[4]), "r"(qa[(4) + 1]), "r"(qa[(4) + 2]), "r"(qa[(4) + 3]), "r"(kbq_99[0]), "r"(kbq_99[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                        uint32_t _fp4_bf16x8_13[4];
                        {
                        #if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.bf16x2.e2m1x2 %0, b0;"
                            "cvt.rn.bf16x2.e2m1x2 %1, b1;"
                            "cvt.rn.bf16x2.e2m1x2 %2, b2;"
                            "cvt.rn.bf16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_13[0]), "=r"(_fp4_bf16x8_13[1]), "=r"(_fp4_bf16x8_13[2]), "=r"(_fp4_bf16x8_13[3]) : "r"((uint32_t)(_ring32_reg_6[1])));
                        #else
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.f16x2.e2m1x2 %0, b0;"
                            "cvt.rn.f16x2.e2m1x2 %1, b1;"
                            "cvt.rn.f16x2.e2m1x2 %2, b2;"
                            "cvt.rn.f16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_13[0]), "=r"(_fp4_bf16x8_13[1]), "=r"(_fp4_bf16x8_13[2]), "=r"(_fp4_bf16x8_13[3]) : "r"((uint32_t)(_ring32_reg_6[1])));
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_13[0], hi = (uint16_t)(_fp4_bf16x8_13[0] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_13[0]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_13[1], hi = (uint16_t)(_fp4_bf16x8_13[1] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_13[1]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_13[2], hi = (uint16_t)(_fp4_bf16x8_13[2] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_13[2]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_13[3], hi = (uint16_t)(_fp4_bf16x8_13[3] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_13[3]) : "f"(f1), "f"(f0));
                        }
                        #endif
                        }
                        unsigned int kbq_100[2];
                        uint32_t _bf16x2_mul_52;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_52) : "r"(_fp4_bf16x8_13[0]), "r"(_bf16x2_from_e4m3x2_86));
                        kbq_100[0] = _bf16x2_mul_52;
                        uint32_t _bf16x2_mul_53;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_53) : "r"(_fp4_bf16x8_13[1]), "r"(_bf16x2_from_e4m3x2_86));
                        kbq_100[1] = _bf16x2_mul_53;
                        uint16_t _e4m3x2_f32_84;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_84) : "f"(__uint_as_float(kbq_100[0] & 4294901760u)), "f"(__uint_as_float(kbq_100[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_92;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_92) : "h"(_e4m3x2_f32_84));
                        kbq_100[0] = _bf16x2_from_e4m3x2_92;
                        uint16_t _e4m3x2_f32_85;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_85) : "f"(__uint_as_float(kbq_100[1] & 4294901760u)), "f"(__uint_as_float(kbq_100[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_93;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_93) : "h"(_e4m3x2_f32_85));
                        kbq_100[1] = _bf16x2_from_e4m3x2_93;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(sacc[12]), "+f"(sacc[(12) + 1]), "+f"(sacc[(12) + 2]), "+f"(sacc[(12) + 3])
                            : "r"(qa[8]), "r"(qa[(8) + 1]), "r"(qa[(8) + 2]), "r"(qa[(8) + 3]), "r"(kbq_100[0]), "r"(kbq_100[1]));
                        unsigned int kbq_101[2];
                        uint32_t _bf16x2_mul_54;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_54) : "r"(_fp4_bf16x8_13[2]), "r"(_bf16x2_from_e4m3x2_86));
                        kbq_101[0] = _bf16x2_mul_54;
                        uint32_t _bf16x2_mul_55;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_55) : "r"(_fp4_bf16x8_13[3]), "r"(_bf16x2_from_e4m3x2_86));
                        kbq_101[1] = _bf16x2_mul_55;
                        uint16_t _e4m3x2_f32_86;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_86) : "f"(__uint_as_float(kbq_101[0] & 4294901760u)), "f"(__uint_as_float(kbq_101[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_94;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_94) : "h"(_e4m3x2_f32_86));
                        kbq_101[0] = _bf16x2_from_e4m3x2_94;
                        uint16_t _e4m3x2_f32_87;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_87) : "f"(__uint_as_float(kbq_101[1] & 4294901760u)), "f"(__uint_as_float(kbq_101[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_95;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_95) : "h"(_e4m3x2_f32_87));
                        kbq_101[1] = _bf16x2_from_e4m3x2_95;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(shi[12]), "+f"(shi[(12) + 1]), "+f"(shi[(12) + 2]), "+f"(shi[(12) + 3])
                            : "r"(qa[12]), "r"(qa[(12) + 1]), "r"(qa[(12) + 2]), "r"(qa[(12) + 3]), "r"(kbq_101[0]), "r"(kbq_101[1]));
                        uint32_t _fp4_bf16x8_14[4];
                        {
                        #if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.bf16x2.e2m1x2 %0, b0;"
                            "cvt.rn.bf16x2.e2m1x2 %1, b1;"
                            "cvt.rn.bf16x2.e2m1x2 %2, b2;"
                            "cvt.rn.bf16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_14[0]), "=r"(_fp4_bf16x8_14[1]), "=r"(_fp4_bf16x8_14[2]), "=r"(_fp4_bf16x8_14[3]) : "r"((uint32_t)(_ring32_reg_6[2])));
                        #else
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.f16x2.e2m1x2 %0, b0;"
                            "cvt.rn.f16x2.e2m1x2 %1, b1;"
                            "cvt.rn.f16x2.e2m1x2 %2, b2;"
                            "cvt.rn.f16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_14[0]), "=r"(_fp4_bf16x8_14[1]), "=r"(_fp4_bf16x8_14[2]), "=r"(_fp4_bf16x8_14[3]) : "r"((uint32_t)(_ring32_reg_6[2])));
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_14[0], hi = (uint16_t)(_fp4_bf16x8_14[0] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_14[0]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_14[1], hi = (uint16_t)(_fp4_bf16x8_14[1] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_14[1]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_14[2], hi = (uint16_t)(_fp4_bf16x8_14[2] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_14[2]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_14[3], hi = (uint16_t)(_fp4_bf16x8_14[3] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_14[3]) : "f"(f1), "f"(f0));
                        }
                        #endif
                        }
                        unsigned int kbq_102[2];
                        uint32_t _bf16x2_mul_56;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_56) : "r"(_fp4_bf16x8_14[0]), "r"(_bf16x2_from_e4m3x2_87));
                        kbq_102[0] = _bf16x2_mul_56;
                        uint32_t _bf16x2_mul_57;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_57) : "r"(_fp4_bf16x8_14[1]), "r"(_bf16x2_from_e4m3x2_87));
                        kbq_102[1] = _bf16x2_mul_57;
                        uint16_t _e4m3x2_f32_88;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_88) : "f"(__uint_as_float(kbq_102[0] & 4294901760u)), "f"(__uint_as_float(kbq_102[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_96;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_96) : "h"(_e4m3x2_f32_88));
                        kbq_102[0] = _bf16x2_from_e4m3x2_96;
                        uint16_t _e4m3x2_f32_89;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_89) : "f"(__uint_as_float(kbq_102[1] & 4294901760u)), "f"(__uint_as_float(kbq_102[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_97;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_97) : "h"(_e4m3x2_f32_89));
                        kbq_102[1] = _bf16x2_from_e4m3x2_97;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(sacc[12]), "+f"(sacc[(12) + 1]), "+f"(sacc[(12) + 2]), "+f"(sacc[(12) + 3])
                            : "r"(qa[16]), "r"(qa[(16) + 1]), "r"(qa[(16) + 2]), "r"(qa[(16) + 3]), "r"(kbq_102[0]), "r"(kbq_102[1]));
                        unsigned int kbq_103[2];
                        uint32_t _bf16x2_mul_58;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_58) : "r"(_fp4_bf16x8_14[2]), "r"(_bf16x2_from_e4m3x2_87));
                        kbq_103[0] = _bf16x2_mul_58;
                        uint32_t _bf16x2_mul_59;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_59) : "r"(_fp4_bf16x8_14[3]), "r"(_bf16x2_from_e4m3x2_87));
                        kbq_103[1] = _bf16x2_mul_59;
                        uint16_t _e4m3x2_f32_90;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_90) : "f"(__uint_as_float(kbq_103[0] & 4294901760u)), "f"(__uint_as_float(kbq_103[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_98;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_98) : "h"(_e4m3x2_f32_90));
                        kbq_103[0] = _bf16x2_from_e4m3x2_98;
                        uint16_t _e4m3x2_f32_91;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_91) : "f"(__uint_as_float(kbq_103[1] & 4294901760u)), "f"(__uint_as_float(kbq_103[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_99;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_99) : "h"(_e4m3x2_f32_91));
                        kbq_103[1] = _bf16x2_from_e4m3x2_99;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(shi[12]), "+f"(shi[(12) + 1]), "+f"(shi[(12) + 2]), "+f"(shi[(12) + 3])
                            : "r"(qa[20]), "r"(qa[(20) + 1]), "r"(qa[(20) + 2]), "r"(qa[(20) + 3]), "r"(kbq_103[0]), "r"(kbq_103[1]));
                        uint32_t _fp4_bf16x8_15[4];
                        {
                        #if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.bf16x2.e2m1x2 %0, b0;"
                            "cvt.rn.bf16x2.e2m1x2 %1, b1;"
                            "cvt.rn.bf16x2.e2m1x2 %2, b2;"
                            "cvt.rn.bf16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_15[0]), "=r"(_fp4_bf16x8_15[1]), "=r"(_fp4_bf16x8_15[2]), "=r"(_fp4_bf16x8_15[3]) : "r"((uint32_t)(_ring32_reg_6[3])));
                        #else
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.f16x2.e2m1x2 %0, b0;"
                            "cvt.rn.f16x2.e2m1x2 %1, b1;"
                            "cvt.rn.f16x2.e2m1x2 %2, b2;"
                            "cvt.rn.f16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_15[0]), "=r"(_fp4_bf16x8_15[1]), "=r"(_fp4_bf16x8_15[2]), "=r"(_fp4_bf16x8_15[3]) : "r"((uint32_t)(_ring32_reg_6[3])));
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_15[0], hi = (uint16_t)(_fp4_bf16x8_15[0] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_15[0]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_15[1], hi = (uint16_t)(_fp4_bf16x8_15[1] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_15[1]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_15[2], hi = (uint16_t)(_fp4_bf16x8_15[2] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_15[2]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_15[3], hi = (uint16_t)(_fp4_bf16x8_15[3] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_15[3]) : "f"(f1), "f"(f0));
                        }
                        #endif
                        }
                        unsigned int kbq_104[2];
                        uint32_t _bf16x2_mul_60;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_60) : "r"(_fp4_bf16x8_15[0]), "r"(_bf16x2_from_e4m3x2_87));
                        kbq_104[0] = _bf16x2_mul_60;
                        uint32_t _bf16x2_mul_61;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_61) : "r"(_fp4_bf16x8_15[1]), "r"(_bf16x2_from_e4m3x2_87));
                        kbq_104[1] = _bf16x2_mul_61;
                        uint16_t _e4m3x2_f32_92;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_92) : "f"(__uint_as_float(kbq_104[0] & 4294901760u)), "f"(__uint_as_float(kbq_104[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_100;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_100) : "h"(_e4m3x2_f32_92));
                        kbq_104[0] = _bf16x2_from_e4m3x2_100;
                        uint16_t _e4m3x2_f32_93;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_93) : "f"(__uint_as_float(kbq_104[1] & 4294901760u)), "f"(__uint_as_float(kbq_104[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_101;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_101) : "h"(_e4m3x2_f32_93));
                        kbq_104[1] = _bf16x2_from_e4m3x2_101;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(sacc[12]), "+f"(sacc[(12) + 1]), "+f"(sacc[(12) + 2]), "+f"(sacc[(12) + 3])
                            : "r"(qa[24]), "r"(qa[(24) + 1]), "r"(qa[(24) + 2]), "r"(qa[(24) + 3]), "r"(kbq_104[0]), "r"(kbq_104[1]));
                        unsigned int kbq_105[2];
                        uint32_t _bf16x2_mul_62;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_62) : "r"(_fp4_bf16x8_15[2]), "r"(_bf16x2_from_e4m3x2_87));
                        kbq_105[0] = _bf16x2_mul_62;
                        uint32_t _bf16x2_mul_63;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_63) : "r"(_fp4_bf16x8_15[3]), "r"(_bf16x2_from_e4m3x2_87));
                        kbq_105[1] = _bf16x2_mul_63;
                        uint16_t _e4m3x2_f32_94;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_94) : "f"(__uint_as_float(kbq_105[0] & 4294901760u)), "f"(__uint_as_float(kbq_105[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_102;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_102) : "h"(_e4m3x2_f32_94));
                        kbq_105[0] = _bf16x2_from_e4m3x2_102;
                        uint16_t _e4m3x2_f32_95;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_95) : "f"(__uint_as_float(kbq_105[1] & 4294901760u)), "f"(__uint_as_float(kbq_105[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_103;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_103) : "h"(_e4m3x2_f32_95));
                        kbq_105[1] = _bf16x2_from_e4m3x2_103;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(shi[12]), "+f"(shi[(12) + 1]), "+f"(shi[(12) + 2]), "+f"(shi[(12) + 3])
                            : "r"(qa[28]), "r"(qa[(28) + 1]), "r"(qa[(28) + 2]), "r"(qa[(28) + 3]), "r"(kbq_105[0]), "r"(kbq_105[1]));
                        sacc[0] = (sacc[0] + shi[0]) * scale_log2;
                        sacc[1] = (sacc[1] + shi[1]) * scale_log2;
                        sacc[2] = (sacc[2] + shi[2]) * scale_log2;
                        sacc[3] = (sacc[3] + shi[3]) * scale_log2;
                        sacc[4] = (sacc[4] + shi[4]) * scale_log2;
                        sacc[5] = (sacc[5] + shi[5]) * scale_log2;
                        sacc[6] = (sacc[6] + shi[6]) * scale_log2;
                        sacc[7] = (sacc[7] + shi[7]) * scale_log2;
                        sacc[8] = (sacc[8] + shi[8]) * scale_log2;
                        sacc[9] = (sacc[9] + shi[9]) * scale_log2;
                        sacc[10] = (sacc[10] + shi[10]) * scale_log2;
                        sacc[11] = (sacc[11] + shi[11]) * scale_log2;
                        sacc[12] = (sacc[12] + shi[12]) * scale_log2;
                        sacc[13] = (sacc[13] + shi[13]) * scale_log2;
                        sacc[14] = (sacc[14] + shi[14]) * scale_log2;
                        sacc[15] = (sacc[15] + shi[15]) * scale_log2;
                        int token_106 = page * 128 + 32 * wq + 2 * c;
                        if (chosen[0] == 0 || token_106 > limit[0]) {
                            sacc[0] = -LOOM_INF;
                        }
                        int token_107 = page * 128 + 32 * wq + 2 * c + 1;
                        if (chosen[0] == 0 || token_107 > limit[0]) {
                            sacc[1] = -LOOM_INF;
                        }
                        int token_108 = page * 128 + 32 * wq + 2 * c;
                        if (chosen[1] == 0 || token_108 > limit[1]) {
                            sacc[2] = -LOOM_INF;
                        }
                        int token_109 = page * 128 + 32 * wq + 2 * c + 1;
                        if (chosen[1] == 0 || token_109 > limit[1]) {
                            sacc[3] = -LOOM_INF;
                        }
                        int token_110 = page * 128 + 32 * wq + 8 + 2 * c;
                        if (chosen[0] == 0 || token_110 > limit[0]) {
                            sacc[4] = -LOOM_INF;
                        }
                        int token_111 = page * 128 + 32 * wq + 8 + 2 * c + 1;
                        if (chosen[0] == 0 || token_111 > limit[0]) {
                            sacc[5] = -LOOM_INF;
                        }
                        int token_112 = page * 128 + 32 * wq + 8 + 2 * c;
                        if (chosen[1] == 0 || token_112 > limit[1]) {
                            sacc[6] = -LOOM_INF;
                        }
                        int token_113 = page * 128 + 32 * wq + 8 + 2 * c + 1;
                        if (chosen[1] == 0 || token_113 > limit[1]) {
                            sacc[7] = -LOOM_INF;
                        }
                        int token_114 = page * 128 + 32 * wq + 16 + 2 * c;
                        if (chosen[0] == 0 || token_114 > limit[0]) {
                            sacc[8] = -LOOM_INF;
                        }
                        int token_115 = page * 128 + 32 * wq + 16 + 2 * c + 1;
                        if (chosen[0] == 0 || token_115 > limit[0]) {
                            sacc[9] = -LOOM_INF;
                        }
                        int token_116 = page * 128 + 32 * wq + 16 + 2 * c;
                        if (chosen[1] == 0 || token_116 > limit[1]) {
                            sacc[10] = -LOOM_INF;
                        }
                        int token_117 = page * 128 + 32 * wq + 16 + 2 * c + 1;
                        if (chosen[1] == 0 || token_117 > limit[1]) {
                            sacc[11] = -LOOM_INF;
                        }
                        int token_118 = page * 128 + 32 * wq + 24 + 2 * c;
                        if (chosen[0] == 0 || token_118 > limit[0]) {
                            sacc[12] = -LOOM_INF;
                        }
                        int token_119 = page * 128 + 32 * wq + 24 + 2 * c + 1;
                        if (chosen[0] == 0 || token_119 > limit[0]) {
                            sacc[13] = -LOOM_INF;
                        }
                        int token_120 = page * 128 + 32 * wq + 24 + 2 * c;
                        if (chosen[1] == 0 || token_120 > limit[1]) {
                            sacc[14] = -LOOM_INF;
                        }
                        int token_121 = page * 128 + 32 * wq + 24 + 2 * c + 1;
                        if (chosen[1] == 0 || token_121 > limit[1]) {
                            sacc[15] = -LOOM_INF;
                        }
                        float _max_160 = max_noftz(sacc[0], sacc[1]);
                        float _max_161 = max_noftz(sacc[4], sacc[5]);
                        float _max_162 = max_noftz(_max_160, _max_161);
                        float mxq = _max_162;
                        float _max_163 = max_noftz(sacc[8], sacc[9]);
                        float _max_164 = max_noftz(sacc[12], sacc[13]);
                        float _max_165 = max_noftz(_max_163, _max_164);
                        float _max_166 = max_noftz(mxq, _max_165);
                        mxq = _max_166;
                        float _shfl_xor_10 = __shfl_xor_sync(0xFFFFFFFF, mxq, 1);
                        float _max_167 = max_noftz(mxq, _shfl_xor_10);
                        mxq = _max_167;
                        float _shfl_xor_11 = __shfl_xor_sync(0xFFFFFFFF, mxq, 2);
                        float _max_168 = max_noftz(mxq, _shfl_xor_11);
                        mxq = _max_168;
                        if (c == 0) {
                            xch[wq * 16 + g] = mxq;
                        }
                        float _max_169 = max_noftz(sacc[2], sacc[3]);
                        float _max_170 = max_noftz(sacc[6], sacc[7]);
                        float _max_171 = max_noftz(_max_169, _max_170);
                        float mxq_122 = _max_171;
                        float _max_172 = max_noftz(sacc[10], sacc[11]);
                        float _max_173 = max_noftz(sacc[14], sacc[15]);
                        float _max_174 = max_noftz(_max_172, _max_173);
                        float _max_175 = max_noftz(mxq_122, _max_174);
                        mxq_122 = _max_175;
                        float _shfl_xor_12 = __shfl_xor_sync(0xFFFFFFFF, mxq_122, 1);
                        float _max_176 = max_noftz(mxq_122, _shfl_xor_12);
                        mxq_122 = _max_176;
                        float _shfl_xor_13 = __shfl_xor_sync(0xFFFFFFFF, mxq_122, 2);
                        float _max_177 = max_noftz(mxq_122, _shfl_xor_13);
                        mxq_122 = _max_177;
                        if (c == 0) {
                            xch[wq * 16 + g + 8] = mxq_122;
                        }
                        asm volatile("barrier.sync 2, 128;" ::: "memory");
                        float mpage[2];
                        float mu[2];
                        int r_x = g;
                        float _max_178 = max_noftz(xch[r_x], xch[16 + r_x]);
                        float _max_179 = max_noftz(xch[32 + r_x], xch[48 + r_x]);
                        float _max_180 = max_noftz(_max_178, _max_179);
                        mpage[0] = _max_180;
                        mu[0] = LOOM_INF;
                        if (mpage[0] > -LOOM_INF) {
                            mu[0] = mpage[0];
                        }
                        int r_x_123 = g + 8;
                        float _max_181 = max_noftz(xch[r_x_123], xch[16 + r_x_123]);
                        float _max_182 = max_noftz(xch[32 + r_x_123], xch[48 + r_x_123]);
                        float _max_183 = max_noftz(_max_181, _max_182);
                        mpage[1] = _max_183;
                        mu[1] = LOOM_INF;
                        if (mpage[1] > -LOOM_INF) {
                            mu[1] = mpage[1];
                        }
                        float psum[2];
                        psum[0] = 0.0f;
                        psum[1] = 0.0f;
                        float _exp2_0 = approx_exp2(sacc[0] - mu[0]);
                        float pe_q = _exp2_0;
                        sacc[0] = pe_q;
                        psum[0] = psum[0] + pe_q;
                        float _exp2_1 = approx_exp2(sacc[1] - mu[0]);
                        float pe_q_124 = _exp2_1;
                        sacc[1] = pe_q_124;
                        psum[0] = psum[0] + pe_q_124;
                        float _exp2_2 = approx_exp2(sacc[2] - mu[1]);
                        float pe_q_125 = _exp2_2;
                        sacc[2] = pe_q_125;
                        psum[1] = psum[1] + pe_q_125;
                        float _exp2_3 = approx_exp2(sacc[3] - mu[1]);
                        float pe_q_126 = _exp2_3;
                        sacc[3] = pe_q_126;
                        psum[1] = psum[1] + pe_q_126;
                        float _exp2_4 = approx_exp2(sacc[4] - mu[0]);
                        float pe_q_127 = _exp2_4;
                        sacc[4] = pe_q_127;
                        psum[0] = psum[0] + pe_q_127;
                        float _exp2_5 = approx_exp2(sacc[5] - mu[0]);
                        float pe_q_128 = _exp2_5;
                        sacc[5] = pe_q_128;
                        psum[0] = psum[0] + pe_q_128;
                        float _exp2_6 = approx_exp2(sacc[6] - mu[1]);
                        float pe_q_129 = _exp2_6;
                        sacc[6] = pe_q_129;
                        psum[1] = psum[1] + pe_q_129;
                        float _exp2_7 = approx_exp2(sacc[7] - mu[1]);
                        float pe_q_130 = _exp2_7;
                        sacc[7] = pe_q_130;
                        psum[1] = psum[1] + pe_q_130;
                        float _exp2_8 = approx_exp2(sacc[8] - mu[0]);
                        float pe_q_131 = _exp2_8;
                        sacc[8] = pe_q_131;
                        psum[0] = psum[0] + pe_q_131;
                        float _exp2_9 = approx_exp2(sacc[9] - mu[0]);
                        float pe_q_132 = _exp2_9;
                        sacc[9] = pe_q_132;
                        psum[0] = psum[0] + pe_q_132;
                        float _exp2_10 = approx_exp2(sacc[10] - mu[1]);
                        float pe_q_133 = _exp2_10;
                        sacc[10] = pe_q_133;
                        psum[1] = psum[1] + pe_q_133;
                        float _exp2_11 = approx_exp2(sacc[11] - mu[1]);
                        float pe_q_134 = _exp2_11;
                        sacc[11] = pe_q_134;
                        psum[1] = psum[1] + pe_q_134;
                        float _exp2_12 = approx_exp2(sacc[12] - mu[0]);
                        float pe_q_135 = _exp2_12;
                        sacc[12] = pe_q_135;
                        psum[0] = psum[0] + pe_q_135;
                        float _exp2_13 = approx_exp2(sacc[13] - mu[0]);
                        float pe_q_136 = _exp2_13;
                        sacc[13] = pe_q_136;
                        psum[0] = psum[0] + pe_q_136;
                        float _exp2_14 = approx_exp2(sacc[14] - mu[1]);
                        float pe_q_137 = _exp2_14;
                        sacc[14] = pe_q_137;
                        psum[1] = psum[1] + pe_q_137;
                        float _exp2_15 = approx_exp2(sacc[15] - mu[1]);
                        float pe_q_138 = _exp2_15;
                        sacc[15] = pe_q_138;
                        psum[1] = psum[1] + pe_q_138;
                        unsigned int pq[8];
                        uint16_t _e4m3x2_f32_96;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_96) : "f"(sacc[1] * 448.0f), "f"(sacc[0] * 448.0f));
                        uint32_t _bf16x2_from_e4m3x2_104;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_104) : "h"(_e4m3x2_f32_96));
                        pq[0] = _bf16x2_from_e4m3x2_104;
                        uint16_t _e4m3x2_f32_97;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_97) : "f"(sacc[3] * 448.0f), "f"(sacc[2] * 448.0f));
                        uint32_t _bf16x2_from_e4m3x2_105;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_105) : "h"(_e4m3x2_f32_97));
                        pq[1] = _bf16x2_from_e4m3x2_105;
                        uint16_t _e4m3x2_f32_98;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_98) : "f"(sacc[5] * 448.0f), "f"(sacc[4] * 448.0f));
                        uint32_t _bf16x2_from_e4m3x2_106;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_106) : "h"(_e4m3x2_f32_98));
                        pq[2] = _bf16x2_from_e4m3x2_106;
                        uint16_t _e4m3x2_f32_99;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_99) : "f"(sacc[7] * 448.0f), "f"(sacc[6] * 448.0f));
                        uint32_t _bf16x2_from_e4m3x2_107;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_107) : "h"(_e4m3x2_f32_99));
                        pq[3] = _bf16x2_from_e4m3x2_107;
                        uint16_t _e4m3x2_f32_100;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_100) : "f"(sacc[9] * 448.0f), "f"(sacc[8] * 448.0f));
                        uint32_t _bf16x2_from_e4m3x2_108;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_108) : "h"(_e4m3x2_f32_100));
                        pq[4] = _bf16x2_from_e4m3x2_108;
                        uint16_t _e4m3x2_f32_101;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_101) : "f"(sacc[11] * 448.0f), "f"(sacc[10] * 448.0f));
                        uint32_t _bf16x2_from_e4m3x2_109;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_109) : "h"(_e4m3x2_f32_101));
                        pq[5] = _bf16x2_from_e4m3x2_109;
                        uint16_t _e4m3x2_f32_102;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_102) : "f"(sacc[13] * 448.0f), "f"(sacc[12] * 448.0f));
                        uint32_t _bf16x2_from_e4m3x2_110;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_110) : "h"(_e4m3x2_f32_102));
                        pq[6] = _bf16x2_from_e4m3x2_110;
                        uint16_t _e4m3x2_f32_103;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_103) : "f"(sacc[15] * 448.0f), "f"(sacc[14] * 448.0f));
                        uint32_t _bf16x2_from_e4m3x2_111;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_111) : "h"(_e4m3x2_f32_103));
                        pq[7] = _bf16x2_from_e4m3x2_111;
                        pb32[g * 68 + 16 * wq + c] = pq[0];
                        pb32[(g + 8) * 68 + 16 * wq + c] = pq[1];
                        pb32[g * 68 + 16 * wq + 4 + c] = pq[2];
                        pb32[(g + 8) * 68 + 16 * wq + 4 + c] = pq[3];
                        pb32[g * 68 + 16 * wq + 8 + c] = pq[4];
                        pb32[(g + 8) * 68 + 16 * wq + 8 + c] = pq[5];
                        pb32[g * 68 + 16 * wq + 12 + c] = pq[6];
                        pb32[(g + 8) * 68 + 16 * wq + 12 + c] = pq[7];
                        float ls_q = psum[0];
                        float _shfl_xor_14 = __shfl_xor_sync(0xFFFFFFFF, ls_q, 1);
                        ls_q = ls_q + _shfl_xor_14;
                        float _shfl_xor_15 = __shfl_xor_sync(0xFFFFFFFF, ls_q, 2);
                        ls_q = ls_q + _shfl_xor_15;
                        if (c == 0) {
                            xch[64 + wq * 16 + g] = ls_q;
                        }
                        float ls_q_139 = psum[1];
                        float _shfl_xor_16 = __shfl_xor_sync(0xFFFFFFFF, ls_q_139, 1);
                        ls_q_139 = ls_q_139 + _shfl_xor_16;
                        float _shfl_xor_17 = __shfl_xor_sync(0xFFFFFFFF, ls_q_139, 2);
                        ls_q_139 = ls_q_139 + _shfl_xor_17;
                        if (c == 0) {
                            xch[64 + wq * 16 + g + 8] = ls_q_139;
                        }
                        asm volatile("barrier.sync 2, 128;" ::: "memory");
                        float lpage[2];
                        int r_l = 64 + g;
                        lpage[0] = xch[r_l] + xch[r_l + 16] + xch[r_l + 32] + xch[r_l + 48];
                        float scaled = lpage[0] * 448.0f;
                        lpage[0] = scaled;
                        int r_l_140 = 64 + g + 8;
                        lpage[1] = xch[r_l_140] + xch[r_l_140 + 16] + xch[r_l_140 + 32] + xch[r_l_140 + 48];
                        float scaled_141 = lpage[1] * 448.0f;
                        lpage[1] = scaled_141;
                        float oacc[16];
                        int vbase = 2304;
                        int group = 2 * wq + g / 4;
                        float ohi[16];
                        oacc[0] = 0.0f;
                        ohi[0] = 0.0f;
                        oacc[1] = 0.0f;
                        ohi[1] = 0.0f;
                        oacc[2] = 0.0f;
                        ohi[2] = 0.0f;
                        oacc[3] = 0.0f;
                        ohi[3] = 0.0f;
                        oacc[4] = 0.0f;
                        ohi[4] = 0.0f;
                        oacc[5] = 0.0f;
                        ohi[5] = 0.0f;
                        oacc[6] = 0.0f;
                        ohi[6] = 0.0f;
                        oacc[7] = 0.0f;
                        ohi[7] = 0.0f;
                        oacc[8] = 0.0f;
                        ohi[8] = 0.0f;
                        oacc[9] = 0.0f;
                        ohi[9] = 0.0f;
                        oacc[10] = 0.0f;
                        ohi[10] = 0.0f;
                        oacc[11] = 0.0f;
                        ohi[11] = 0.0f;
                        oacc[12] = 0.0f;
                        ohi[12] = 0.0f;
                        oacc[13] = 0.0f;
                        ohi[13] = 0.0f;
                        oacc[14] = 0.0f;
                        ohi[14] = 0.0f;
                        oacc[15] = 0.0f;
                        ohi[15] = 0.0f;
                        unsigned int pfrag[4];
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(pfrag[0]), "=r"(pfrag[1]), "=r"(pfrag[2]), "=r"(pfrag[3])
                            : "r"(pb32_addr + (unsigned int)(lane % 16 * 272) + (unsigned int)(lane / 16 * 8 * 2))
                            : "memory");
                        int token_v = 2 * c;
                        unsigned int _ring32_reg_8[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _ring32_reg_8[_lr] = _smem_ptr[(vbase + token_v * 16 + 4 * wq + g / 2) + _lr];
                        }
                        unsigned int code_a = _ring32_reg_8[0];
                        unsigned int _ring32_reg_9[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _ring32_reg_9[_lr] = _smem_ptr[(vbase + (token_v + 1) * 16 + 4 * wq + g / 2) + _lr];
                        }
                        unsigned int code_b = _ring32_reg_9[0];
                        unsigned int shift_c = (unsigned int)(g % 2 * 16);
                        unsigned int both = code_a >> shift_c & 65535 | (code_b >> shift_c & 65535) << 16;
                        uint32_t _fp4_bf16x8_16[4];
                        {
                        #if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.bf16x2.e2m1x2 %0, b0;"
                            "cvt.rn.bf16x2.e2m1x2 %1, b1;"
                            "cvt.rn.bf16x2.e2m1x2 %2, b2;"
                            "cvt.rn.bf16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_16[0]), "=r"(_fp4_bf16x8_16[1]), "=r"(_fp4_bf16x8_16[2]), "=r"(_fp4_bf16x8_16[3]) : "r"((uint32_t)(both)));
                        #else
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.f16x2.e2m1x2 %0, b0;"
                            "cvt.rn.f16x2.e2m1x2 %1, b1;"
                            "cvt.rn.f16x2.e2m1x2 %2, b2;"
                            "cvt.rn.f16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_16[0]), "=r"(_fp4_bf16x8_16[1]), "=r"(_fp4_bf16x8_16[2]), "=r"(_fp4_bf16x8_16[3]) : "r"((uint32_t)(both)));
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_16[0], hi = (uint16_t)(_fp4_bf16x8_16[0] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_16[0]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_16[1], hi = (uint16_t)(_fp4_bf16x8_16[1] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_16[1]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_16[2], hi = (uint16_t)(_fp4_bf16x8_16[2] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_16[2]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_16[3], hi = (uint16_t)(_fp4_bf16x8_16[3] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_16[3]) : "f"(f1), "f"(f0));
                        }
                        #endif
                        }
                        int quad_word = vbase + 2048 + 2 * (token_v / 4 * 4 + group / 2) + group % 2;
                        unsigned int _ring32_reg_10[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _ring32_reg_10[_lr] = _smem_ptr[(quad_word) + _lr];
                        }
                        unsigned int scale_word_142 = _ring32_reg_10[0];
                        uint32_t _bf16x2_from_e4m3x2_112;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_112) : "h"((uint16_t)(scale_word_142 >> (unsigned int)(token_v % 4 * 8) & 65535)));
                        int token_v_143 = 8 + 2 * c;
                        unsigned int _ring32_reg_11[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _ring32_reg_11[_lr] = _smem_ptr[(vbase + token_v_143 * 16 + 4 * wq + g / 2) + _lr];
                        }
                        unsigned int code_a_144 = _ring32_reg_11[0];
                        unsigned int _ring32_reg_12[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _ring32_reg_12[_lr] = _smem_ptr[(vbase + (token_v_143 + 1) * 16 + 4 * wq + g / 2) + _lr];
                        }
                        unsigned int code_b_145 = _ring32_reg_12[0];
                        unsigned int shift_c_146 = (unsigned int)(g % 2 * 16);
                        unsigned int both_147 = code_a_144 >> shift_c_146 & 65535 | (code_b_145 >> shift_c_146 & 65535) << 16;
                        uint32_t _fp4_bf16x8_17[4];
                        {
                        #if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.bf16x2.e2m1x2 %0, b0;"
                            "cvt.rn.bf16x2.e2m1x2 %1, b1;"
                            "cvt.rn.bf16x2.e2m1x2 %2, b2;"
                            "cvt.rn.bf16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_17[0]), "=r"(_fp4_bf16x8_17[1]), "=r"(_fp4_bf16x8_17[2]), "=r"(_fp4_bf16x8_17[3]) : "r"((uint32_t)(both_147)));
                        #else
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.f16x2.e2m1x2 %0, b0;"
                            "cvt.rn.f16x2.e2m1x2 %1, b1;"
                            "cvt.rn.f16x2.e2m1x2 %2, b2;"
                            "cvt.rn.f16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_17[0]), "=r"(_fp4_bf16x8_17[1]), "=r"(_fp4_bf16x8_17[2]), "=r"(_fp4_bf16x8_17[3]) : "r"((uint32_t)(both_147)));
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_17[0], hi = (uint16_t)(_fp4_bf16x8_17[0] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_17[0]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_17[1], hi = (uint16_t)(_fp4_bf16x8_17[1] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_17[1]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_17[2], hi = (uint16_t)(_fp4_bf16x8_17[2] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_17[2]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_17[3], hi = (uint16_t)(_fp4_bf16x8_17[3] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_17[3]) : "f"(f1), "f"(f0));
                        }
                        #endif
                        }
                        int quad_word_148 = vbase + 2048 + 2 * (token_v_143 / 4 * 4 + group / 2) + group % 2;
                        unsigned int _ring32_reg_13[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _ring32_reg_13[_lr] = _smem_ptr[(quad_word_148) + _lr];
                        }
                        unsigned int scale_word_149 = _ring32_reg_13[0];
                        uint32_t _bf16x2_from_e4m3x2_113;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_113) : "h"((uint16_t)(scale_word_149 >> (unsigned int)(token_v_143 % 4 * 8) & 65535)));
                        unsigned int vbq[2];
                        uint32_t _prmt_b32_0;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_0) : "r"(_fp4_bf16x8_16[0]), "r"(_fp4_bf16x8_16[2]));
                        uint32_t _bf16x2_mul_64;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_64) : "r"(_prmt_b32_0), "r"(_bf16x2_from_e4m3x2_112));
                        vbq[0] = _bf16x2_mul_64;
                        uint16_t _e4m3x2_f32_104;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_104) : "f"(__uint_as_float(vbq[0] & 4294901760u)), "f"(__uint_as_float(vbq[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_114;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_114) : "h"(_e4m3x2_f32_104));
                        vbq[0] = _bf16x2_from_e4m3x2_114;
                        uint32_t _prmt_b32_1;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_1) : "r"(_fp4_bf16x8_17[0]), "r"(_fp4_bf16x8_17[2]));
                        uint32_t _bf16x2_mul_65;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_65) : "r"(_prmt_b32_1), "r"(_bf16x2_from_e4m3x2_113));
                        vbq[1] = _bf16x2_mul_65;
                        uint16_t _e4m3x2_f32_105;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_105) : "f"(__uint_as_float(vbq[1] & 4294901760u)), "f"(__uint_as_float(vbq[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_115;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_115) : "h"(_e4m3x2_f32_105));
                        vbq[1] = _bf16x2_from_e4m3x2_115;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(oacc[0]), "+f"(oacc[1]), "+f"(oacc[2]), "+f"(oacc[3])
                            : "r"(pfrag[0]), "r"(pfrag[1]), "r"(pfrag[2]), "r"(pfrag[3]), "r"(vbq[0]), "r"(vbq[1]));
                        unsigned int vbq_150[2];
                        uint32_t _prmt_b32_2;
                        asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_b32_2) : "r"(_fp4_bf16x8_16[0]), "r"(_fp4_bf16x8_16[2]));
                        uint32_t _bf16x2_mul_66;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_66) : "r"(_prmt_b32_2), "r"(_bf16x2_from_e4m3x2_112));
                        vbq_150[0] = _bf16x2_mul_66;
                        uint16_t _e4m3x2_f32_106;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_106) : "f"(__uint_as_float(vbq_150[0] & 4294901760u)), "f"(__uint_as_float(vbq_150[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_116;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_116) : "h"(_e4m3x2_f32_106));
                        vbq_150[0] = _bf16x2_from_e4m3x2_116;
                        uint32_t _prmt_b32_3;
                        asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_b32_3) : "r"(_fp4_bf16x8_17[0]), "r"(_fp4_bf16x8_17[2]));
                        uint32_t _bf16x2_mul_67;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_67) : "r"(_prmt_b32_3), "r"(_bf16x2_from_e4m3x2_113));
                        vbq_150[1] = _bf16x2_mul_67;
                        uint16_t _e4m3x2_f32_107;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_107) : "f"(__uint_as_float(vbq_150[1] & 4294901760u)), "f"(__uint_as_float(vbq_150[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_117;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_117) : "h"(_e4m3x2_f32_107));
                        vbq_150[1] = _bf16x2_from_e4m3x2_117;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(oacc[4]), "+f"(oacc[(4) + 1]), "+f"(oacc[(4) + 2]), "+f"(oacc[(4) + 3])
                            : "r"(pfrag[0]), "r"(pfrag[1]), "r"(pfrag[2]), "r"(pfrag[3]), "r"(vbq_150[0]), "r"(vbq_150[1]));
                        unsigned int vbq_151[2];
                        uint32_t _prmt_b32_4;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_4) : "r"(_fp4_bf16x8_16[1]), "r"(_fp4_bf16x8_16[3]));
                        uint32_t _bf16x2_mul_68;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_68) : "r"(_prmt_b32_4), "r"(_bf16x2_from_e4m3x2_112));
                        vbq_151[0] = _bf16x2_mul_68;
                        uint16_t _e4m3x2_f32_108;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_108) : "f"(__uint_as_float(vbq_151[0] & 4294901760u)), "f"(__uint_as_float(vbq_151[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_118;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_118) : "h"(_e4m3x2_f32_108));
                        vbq_151[0] = _bf16x2_from_e4m3x2_118;
                        uint32_t _prmt_b32_5;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_5) : "r"(_fp4_bf16x8_17[1]), "r"(_fp4_bf16x8_17[3]));
                        uint32_t _bf16x2_mul_69;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_69) : "r"(_prmt_b32_5), "r"(_bf16x2_from_e4m3x2_113));
                        vbq_151[1] = _bf16x2_mul_69;
                        uint16_t _e4m3x2_f32_109;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_109) : "f"(__uint_as_float(vbq_151[1] & 4294901760u)), "f"(__uint_as_float(vbq_151[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_119;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_119) : "h"(_e4m3x2_f32_109));
                        vbq_151[1] = _bf16x2_from_e4m3x2_119;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(oacc[8]), "+f"(oacc[(8) + 1]), "+f"(oacc[(8) + 2]), "+f"(oacc[(8) + 3])
                            : "r"(pfrag[0]), "r"(pfrag[1]), "r"(pfrag[2]), "r"(pfrag[3]), "r"(vbq_151[0]), "r"(vbq_151[1]));
                        unsigned int vbq_152[2];
                        uint32_t _prmt_b32_6;
                        asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_b32_6) : "r"(_fp4_bf16x8_16[1]), "r"(_fp4_bf16x8_16[3]));
                        uint32_t _bf16x2_mul_70;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_70) : "r"(_prmt_b32_6), "r"(_bf16x2_from_e4m3x2_112));
                        vbq_152[0] = _bf16x2_mul_70;
                        uint16_t _e4m3x2_f32_110;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_110) : "f"(__uint_as_float(vbq_152[0] & 4294901760u)), "f"(__uint_as_float(vbq_152[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_120;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_120) : "h"(_e4m3x2_f32_110));
                        vbq_152[0] = _bf16x2_from_e4m3x2_120;
                        uint32_t _prmt_b32_7;
                        asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_b32_7) : "r"(_fp4_bf16x8_17[1]), "r"(_fp4_bf16x8_17[3]));
                        uint32_t _bf16x2_mul_71;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_71) : "r"(_prmt_b32_7), "r"(_bf16x2_from_e4m3x2_113));
                        vbq_152[1] = _bf16x2_mul_71;
                        uint16_t _e4m3x2_f32_111;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_111) : "f"(__uint_as_float(vbq_152[1] & 4294901760u)), "f"(__uint_as_float(vbq_152[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_121;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_121) : "h"(_e4m3x2_f32_111));
                        vbq_152[1] = _bf16x2_from_e4m3x2_121;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(oacc[12]), "+f"(oacc[(12) + 1]), "+f"(oacc[(12) + 2]), "+f"(oacc[(12) + 3])
                            : "r"(pfrag[0]), "r"(pfrag[1]), "r"(pfrag[2]), "r"(pfrag[3]), "r"(vbq_152[0]), "r"(vbq_152[1]));
                        unsigned int pfrag_153[4];
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(pfrag_153[0]), "=r"(pfrag_153[1]), "=r"(pfrag_153[2]), "=r"(pfrag_153[3])
                            : "r"(pb32_addr + (unsigned int)(lane % 16 * 272) + (unsigned int)((16 + lane / 16 * 8) * 2))
                            : "memory");
                        int token_v_154 = 16 + 2 * c;
                        unsigned int _ring32_reg_14[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _ring32_reg_14[_lr] = _smem_ptr[(vbase + token_v_154 * 16 + 4 * wq + g / 2) + _lr];
                        }
                        unsigned int code_a_155 = _ring32_reg_14[0];
                        unsigned int _ring32_reg_15[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _ring32_reg_15[_lr] = _smem_ptr[(vbase + (token_v_154 + 1) * 16 + 4 * wq + g / 2) + _lr];
                        }
                        unsigned int code_b_156 = _ring32_reg_15[0];
                        unsigned int shift_c_157 = (unsigned int)(g % 2 * 16);
                        unsigned int both_158 = code_a_155 >> shift_c_157 & 65535 | (code_b_156 >> shift_c_157 & 65535) << 16;
                        uint32_t _fp4_bf16x8_18[4];
                        {
                        #if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.bf16x2.e2m1x2 %0, b0;"
                            "cvt.rn.bf16x2.e2m1x2 %1, b1;"
                            "cvt.rn.bf16x2.e2m1x2 %2, b2;"
                            "cvt.rn.bf16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_18[0]), "=r"(_fp4_bf16x8_18[1]), "=r"(_fp4_bf16x8_18[2]), "=r"(_fp4_bf16x8_18[3]) : "r"((uint32_t)(both_158)));
                        #else
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.f16x2.e2m1x2 %0, b0;"
                            "cvt.rn.f16x2.e2m1x2 %1, b1;"
                            "cvt.rn.f16x2.e2m1x2 %2, b2;"
                            "cvt.rn.f16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_18[0]), "=r"(_fp4_bf16x8_18[1]), "=r"(_fp4_bf16x8_18[2]), "=r"(_fp4_bf16x8_18[3]) : "r"((uint32_t)(both_158)));
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_18[0], hi = (uint16_t)(_fp4_bf16x8_18[0] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_18[0]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_18[1], hi = (uint16_t)(_fp4_bf16x8_18[1] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_18[1]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_18[2], hi = (uint16_t)(_fp4_bf16x8_18[2] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_18[2]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_18[3], hi = (uint16_t)(_fp4_bf16x8_18[3] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_18[3]) : "f"(f1), "f"(f0));
                        }
                        #endif
                        }
                        int quad_word_159 = vbase + 2048 + 2 * (token_v_154 / 4 * 4 + group / 2) + group % 2;
                        unsigned int _ring32_reg_16[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _ring32_reg_16[_lr] = _smem_ptr[(quad_word_159) + _lr];
                        }
                        unsigned int scale_word_160 = _ring32_reg_16[0];
                        uint32_t _bf16x2_from_e4m3x2_122;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_122) : "h"((uint16_t)(scale_word_160 >> (unsigned int)(token_v_154 % 4 * 8) & 65535)));
                        int token_v_161 = 24 + 2 * c;
                        unsigned int _ring32_reg_17[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _ring32_reg_17[_lr] = _smem_ptr[(vbase + token_v_161 * 16 + 4 * wq + g / 2) + _lr];
                        }
                        unsigned int code_a_162 = _ring32_reg_17[0];
                        unsigned int _ring32_reg_18[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _ring32_reg_18[_lr] = _smem_ptr[(vbase + (token_v_161 + 1) * 16 + 4 * wq + g / 2) + _lr];
                        }
                        unsigned int code_b_163 = _ring32_reg_18[0];
                        unsigned int shift_c_164 = (unsigned int)(g % 2 * 16);
                        unsigned int both_165 = code_a_162 >> shift_c_164 & 65535 | (code_b_163 >> shift_c_164 & 65535) << 16;
                        uint32_t _fp4_bf16x8_19[4];
                        {
                        #if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.bf16x2.e2m1x2 %0, b0;"
                            "cvt.rn.bf16x2.e2m1x2 %1, b1;"
                            "cvt.rn.bf16x2.e2m1x2 %2, b2;"
                            "cvt.rn.bf16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_19[0]), "=r"(_fp4_bf16x8_19[1]), "=r"(_fp4_bf16x8_19[2]), "=r"(_fp4_bf16x8_19[3]) : "r"((uint32_t)(both_165)));
                        #else
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.f16x2.e2m1x2 %0, b0;"
                            "cvt.rn.f16x2.e2m1x2 %1, b1;"
                            "cvt.rn.f16x2.e2m1x2 %2, b2;"
                            "cvt.rn.f16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_19[0]), "=r"(_fp4_bf16x8_19[1]), "=r"(_fp4_bf16x8_19[2]), "=r"(_fp4_bf16x8_19[3]) : "r"((uint32_t)(both_165)));
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_19[0], hi = (uint16_t)(_fp4_bf16x8_19[0] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_19[0]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_19[1], hi = (uint16_t)(_fp4_bf16x8_19[1] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_19[1]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_19[2], hi = (uint16_t)(_fp4_bf16x8_19[2] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_19[2]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_19[3], hi = (uint16_t)(_fp4_bf16x8_19[3] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_19[3]) : "f"(f1), "f"(f0));
                        }
                        #endif
                        }
                        int quad_word_166 = vbase + 2048 + 2 * (token_v_161 / 4 * 4 + group / 2) + group % 2;
                        unsigned int _ring32_reg_19[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _ring32_reg_19[_lr] = _smem_ptr[(quad_word_166) + _lr];
                        }
                        unsigned int scale_word_167 = _ring32_reg_19[0];
                        uint32_t _bf16x2_from_e4m3x2_123;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_123) : "h"((uint16_t)(scale_word_167 >> (unsigned int)(token_v_161 % 4 * 8) & 65535)));
                        unsigned int vbq_168[2];
                        uint32_t _prmt_b32_8;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_8) : "r"(_fp4_bf16x8_18[0]), "r"(_fp4_bf16x8_18[2]));
                        uint32_t _bf16x2_mul_72;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_72) : "r"(_prmt_b32_8), "r"(_bf16x2_from_e4m3x2_122));
                        vbq_168[0] = _bf16x2_mul_72;
                        uint16_t _e4m3x2_f32_112;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_112) : "f"(__uint_as_float(vbq_168[0] & 4294901760u)), "f"(__uint_as_float(vbq_168[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_124;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_124) : "h"(_e4m3x2_f32_112));
                        vbq_168[0] = _bf16x2_from_e4m3x2_124;
                        uint32_t _prmt_b32_9;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_9) : "r"(_fp4_bf16x8_19[0]), "r"(_fp4_bf16x8_19[2]));
                        uint32_t _bf16x2_mul_73;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_73) : "r"(_prmt_b32_9), "r"(_bf16x2_from_e4m3x2_123));
                        vbq_168[1] = _bf16x2_mul_73;
                        uint16_t _e4m3x2_f32_113;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_113) : "f"(__uint_as_float(vbq_168[1] & 4294901760u)), "f"(__uint_as_float(vbq_168[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_125;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_125) : "h"(_e4m3x2_f32_113));
                        vbq_168[1] = _bf16x2_from_e4m3x2_125;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(ohi[0]), "+f"(ohi[1]), "+f"(ohi[2]), "+f"(ohi[3])
                            : "r"(pfrag_153[0]), "r"(pfrag_153[1]), "r"(pfrag_153[2]), "r"(pfrag_153[3]), "r"(vbq_168[0]), "r"(vbq_168[1]));
                        unsigned int vbq_169[2];
                        uint32_t _prmt_b32_10;
                        asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_b32_10) : "r"(_fp4_bf16x8_18[0]), "r"(_fp4_bf16x8_18[2]));
                        uint32_t _bf16x2_mul_74;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_74) : "r"(_prmt_b32_10), "r"(_bf16x2_from_e4m3x2_122));
                        vbq_169[0] = _bf16x2_mul_74;
                        uint16_t _e4m3x2_f32_114;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_114) : "f"(__uint_as_float(vbq_169[0] & 4294901760u)), "f"(__uint_as_float(vbq_169[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_126;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_126) : "h"(_e4m3x2_f32_114));
                        vbq_169[0] = _bf16x2_from_e4m3x2_126;
                        uint32_t _prmt_b32_11;
                        asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_b32_11) : "r"(_fp4_bf16x8_19[0]), "r"(_fp4_bf16x8_19[2]));
                        uint32_t _bf16x2_mul_75;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_75) : "r"(_prmt_b32_11), "r"(_bf16x2_from_e4m3x2_123));
                        vbq_169[1] = _bf16x2_mul_75;
                        uint16_t _e4m3x2_f32_115;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_115) : "f"(__uint_as_float(vbq_169[1] & 4294901760u)), "f"(__uint_as_float(vbq_169[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_127;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_127) : "h"(_e4m3x2_f32_115));
                        vbq_169[1] = _bf16x2_from_e4m3x2_127;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(ohi[4]), "+f"(ohi[(4) + 1]), "+f"(ohi[(4) + 2]), "+f"(ohi[(4) + 3])
                            : "r"(pfrag_153[0]), "r"(pfrag_153[1]), "r"(pfrag_153[2]), "r"(pfrag_153[3]), "r"(vbq_169[0]), "r"(vbq_169[1]));
                        unsigned int vbq_170[2];
                        uint32_t _prmt_b32_12;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_12) : "r"(_fp4_bf16x8_18[1]), "r"(_fp4_bf16x8_18[3]));
                        uint32_t _bf16x2_mul_76;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_76) : "r"(_prmt_b32_12), "r"(_bf16x2_from_e4m3x2_122));
                        vbq_170[0] = _bf16x2_mul_76;
                        uint16_t _e4m3x2_f32_116;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_116) : "f"(__uint_as_float(vbq_170[0] & 4294901760u)), "f"(__uint_as_float(vbq_170[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_128;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_128) : "h"(_e4m3x2_f32_116));
                        vbq_170[0] = _bf16x2_from_e4m3x2_128;
                        uint32_t _prmt_b32_13;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_13) : "r"(_fp4_bf16x8_19[1]), "r"(_fp4_bf16x8_19[3]));
                        uint32_t _bf16x2_mul_77;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_77) : "r"(_prmt_b32_13), "r"(_bf16x2_from_e4m3x2_123));
                        vbq_170[1] = _bf16x2_mul_77;
                        uint16_t _e4m3x2_f32_117;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_117) : "f"(__uint_as_float(vbq_170[1] & 4294901760u)), "f"(__uint_as_float(vbq_170[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_129;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_129) : "h"(_e4m3x2_f32_117));
                        vbq_170[1] = _bf16x2_from_e4m3x2_129;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(ohi[8]), "+f"(ohi[(8) + 1]), "+f"(ohi[(8) + 2]), "+f"(ohi[(8) + 3])
                            : "r"(pfrag_153[0]), "r"(pfrag_153[1]), "r"(pfrag_153[2]), "r"(pfrag_153[3]), "r"(vbq_170[0]), "r"(vbq_170[1]));
                        unsigned int vbq_171[2];
                        uint32_t _prmt_b32_14;
                        asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_b32_14) : "r"(_fp4_bf16x8_18[1]), "r"(_fp4_bf16x8_18[3]));
                        uint32_t _bf16x2_mul_78;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_78) : "r"(_prmt_b32_14), "r"(_bf16x2_from_e4m3x2_122));
                        vbq_171[0] = _bf16x2_mul_78;
                        uint16_t _e4m3x2_f32_118;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_118) : "f"(__uint_as_float(vbq_171[0] & 4294901760u)), "f"(__uint_as_float(vbq_171[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_130;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_130) : "h"(_e4m3x2_f32_118));
                        vbq_171[0] = _bf16x2_from_e4m3x2_130;
                        uint32_t _prmt_b32_15;
                        asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_b32_15) : "r"(_fp4_bf16x8_19[1]), "r"(_fp4_bf16x8_19[3]));
                        uint32_t _bf16x2_mul_79;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_79) : "r"(_prmt_b32_15), "r"(_bf16x2_from_e4m3x2_123));
                        vbq_171[1] = _bf16x2_mul_79;
                        uint16_t _e4m3x2_f32_119;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_119) : "f"(__uint_as_float(vbq_171[1] & 4294901760u)), "f"(__uint_as_float(vbq_171[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_131;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_131) : "h"(_e4m3x2_f32_119));
                        vbq_171[1] = _bf16x2_from_e4m3x2_131;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(ohi[12]), "+f"(ohi[(12) + 1]), "+f"(ohi[(12) + 2]), "+f"(ohi[(12) + 3])
                            : "r"(pfrag_153[0]), "r"(pfrag_153[1]), "r"(pfrag_153[2]), "r"(pfrag_153[3]), "r"(vbq_171[0]), "r"(vbq_171[1]));
                        unsigned int pfrag_172[4];
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(pfrag_172[0]), "=r"(pfrag_172[1]), "=r"(pfrag_172[2]), "=r"(pfrag_172[3])
                            : "r"(pb32_addr + (unsigned int)(lane % 16 * 272) + (unsigned int)((32 + lane / 16 * 8) * 2))
                            : "memory");
                        int token_v_173 = 32 + 2 * c;
                        unsigned int _ring32_reg_20[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _ring32_reg_20[_lr] = _smem_ptr[(vbase + token_v_173 * 16 + 4 * wq + g / 2) + _lr];
                        }
                        unsigned int code_a_174 = _ring32_reg_20[0];
                        unsigned int _ring32_reg_21[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _ring32_reg_21[_lr] = _smem_ptr[(vbase + (token_v_173 + 1) * 16 + 4 * wq + g / 2) + _lr];
                        }
                        unsigned int code_b_175 = _ring32_reg_21[0];
                        unsigned int shift_c_176 = (unsigned int)(g % 2 * 16);
                        unsigned int both_177 = code_a_174 >> shift_c_176 & 65535 | (code_b_175 >> shift_c_176 & 65535) << 16;
                        uint32_t _fp4_bf16x8_20[4];
                        {
                        #if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.bf16x2.e2m1x2 %0, b0;"
                            "cvt.rn.bf16x2.e2m1x2 %1, b1;"
                            "cvt.rn.bf16x2.e2m1x2 %2, b2;"
                            "cvt.rn.bf16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_20[0]), "=r"(_fp4_bf16x8_20[1]), "=r"(_fp4_bf16x8_20[2]), "=r"(_fp4_bf16x8_20[3]) : "r"((uint32_t)(both_177)));
                        #else
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.f16x2.e2m1x2 %0, b0;"
                            "cvt.rn.f16x2.e2m1x2 %1, b1;"
                            "cvt.rn.f16x2.e2m1x2 %2, b2;"
                            "cvt.rn.f16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_20[0]), "=r"(_fp4_bf16x8_20[1]), "=r"(_fp4_bf16x8_20[2]), "=r"(_fp4_bf16x8_20[3]) : "r"((uint32_t)(both_177)));
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_20[0], hi = (uint16_t)(_fp4_bf16x8_20[0] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_20[0]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_20[1], hi = (uint16_t)(_fp4_bf16x8_20[1] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_20[1]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_20[2], hi = (uint16_t)(_fp4_bf16x8_20[2] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_20[2]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_20[3], hi = (uint16_t)(_fp4_bf16x8_20[3] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_20[3]) : "f"(f1), "f"(f0));
                        }
                        #endif
                        }
                        int quad_word_178 = vbase + 2048 + 2 * (token_v_173 / 4 * 4 + group / 2) + group % 2;
                        unsigned int _ring32_reg_22[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _ring32_reg_22[_lr] = _smem_ptr[(quad_word_178) + _lr];
                        }
                        unsigned int scale_word_179 = _ring32_reg_22[0];
                        uint32_t _bf16x2_from_e4m3x2_132;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_132) : "h"((uint16_t)(scale_word_179 >> (unsigned int)(token_v_173 % 4 * 8) & 65535)));
                        int token_v_180 = 40 + 2 * c;
                        unsigned int _ring32_reg_23[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _ring32_reg_23[_lr] = _smem_ptr[(vbase + token_v_180 * 16 + 4 * wq + g / 2) + _lr];
                        }
                        unsigned int code_a_181 = _ring32_reg_23[0];
                        unsigned int _ring32_reg_24[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _ring32_reg_24[_lr] = _smem_ptr[(vbase + (token_v_180 + 1) * 16 + 4 * wq + g / 2) + _lr];
                        }
                        unsigned int code_b_182 = _ring32_reg_24[0];
                        unsigned int shift_c_183 = (unsigned int)(g % 2 * 16);
                        unsigned int both_184 = code_a_181 >> shift_c_183 & 65535 | (code_b_182 >> shift_c_183 & 65535) << 16;
                        uint32_t _fp4_bf16x8_21[4];
                        {
                        #if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.bf16x2.e2m1x2 %0, b0;"
                            "cvt.rn.bf16x2.e2m1x2 %1, b1;"
                            "cvt.rn.bf16x2.e2m1x2 %2, b2;"
                            "cvt.rn.bf16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_21[0]), "=r"(_fp4_bf16x8_21[1]), "=r"(_fp4_bf16x8_21[2]), "=r"(_fp4_bf16x8_21[3]) : "r"((uint32_t)(both_184)));
                        #else
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.f16x2.e2m1x2 %0, b0;"
                            "cvt.rn.f16x2.e2m1x2 %1, b1;"
                            "cvt.rn.f16x2.e2m1x2 %2, b2;"
                            "cvt.rn.f16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_21[0]), "=r"(_fp4_bf16x8_21[1]), "=r"(_fp4_bf16x8_21[2]), "=r"(_fp4_bf16x8_21[3]) : "r"((uint32_t)(both_184)));
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_21[0], hi = (uint16_t)(_fp4_bf16x8_21[0] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_21[0]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_21[1], hi = (uint16_t)(_fp4_bf16x8_21[1] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_21[1]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_21[2], hi = (uint16_t)(_fp4_bf16x8_21[2] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_21[2]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_21[3], hi = (uint16_t)(_fp4_bf16x8_21[3] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_21[3]) : "f"(f1), "f"(f0));
                        }
                        #endif
                        }
                        int quad_word_185 = vbase + 2048 + 2 * (token_v_180 / 4 * 4 + group / 2) + group % 2;
                        unsigned int _ring32_reg_25[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _ring32_reg_25[_lr] = _smem_ptr[(quad_word_185) + _lr];
                        }
                        unsigned int scale_word_186 = _ring32_reg_25[0];
                        uint32_t _bf16x2_from_e4m3x2_133;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_133) : "h"((uint16_t)(scale_word_186 >> (unsigned int)(token_v_180 % 4 * 8) & 65535)));
                        unsigned int vbq_187[2];
                        uint32_t _prmt_b32_16;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_16) : "r"(_fp4_bf16x8_20[0]), "r"(_fp4_bf16x8_20[2]));
                        uint32_t _bf16x2_mul_80;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_80) : "r"(_prmt_b32_16), "r"(_bf16x2_from_e4m3x2_132));
                        vbq_187[0] = _bf16x2_mul_80;
                        uint16_t _e4m3x2_f32_120;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_120) : "f"(__uint_as_float(vbq_187[0] & 4294901760u)), "f"(__uint_as_float(vbq_187[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_134;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_134) : "h"(_e4m3x2_f32_120));
                        vbq_187[0] = _bf16x2_from_e4m3x2_134;
                        uint32_t _prmt_b32_17;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_17) : "r"(_fp4_bf16x8_21[0]), "r"(_fp4_bf16x8_21[2]));
                        uint32_t _bf16x2_mul_81;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_81) : "r"(_prmt_b32_17), "r"(_bf16x2_from_e4m3x2_133));
                        vbq_187[1] = _bf16x2_mul_81;
                        uint16_t _e4m3x2_f32_121;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_121) : "f"(__uint_as_float(vbq_187[1] & 4294901760u)), "f"(__uint_as_float(vbq_187[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_135;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_135) : "h"(_e4m3x2_f32_121));
                        vbq_187[1] = _bf16x2_from_e4m3x2_135;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(oacc[0]), "+f"(oacc[1]), "+f"(oacc[2]), "+f"(oacc[3])
                            : "r"(pfrag_172[0]), "r"(pfrag_172[1]), "r"(pfrag_172[2]), "r"(pfrag_172[3]), "r"(vbq_187[0]), "r"(vbq_187[1]));
                        unsigned int vbq_188[2];
                        uint32_t _prmt_b32_18;
                        asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_b32_18) : "r"(_fp4_bf16x8_20[0]), "r"(_fp4_bf16x8_20[2]));
                        uint32_t _bf16x2_mul_82;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_82) : "r"(_prmt_b32_18), "r"(_bf16x2_from_e4m3x2_132));
                        vbq_188[0] = _bf16x2_mul_82;
                        uint16_t _e4m3x2_f32_122;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_122) : "f"(__uint_as_float(vbq_188[0] & 4294901760u)), "f"(__uint_as_float(vbq_188[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_136;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_136) : "h"(_e4m3x2_f32_122));
                        vbq_188[0] = _bf16x2_from_e4m3x2_136;
                        uint32_t _prmt_b32_19;
                        asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_b32_19) : "r"(_fp4_bf16x8_21[0]), "r"(_fp4_bf16x8_21[2]));
                        uint32_t _bf16x2_mul_83;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_83) : "r"(_prmt_b32_19), "r"(_bf16x2_from_e4m3x2_133));
                        vbq_188[1] = _bf16x2_mul_83;
                        uint16_t _e4m3x2_f32_123;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_123) : "f"(__uint_as_float(vbq_188[1] & 4294901760u)), "f"(__uint_as_float(vbq_188[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_137;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_137) : "h"(_e4m3x2_f32_123));
                        vbq_188[1] = _bf16x2_from_e4m3x2_137;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(oacc[4]), "+f"(oacc[(4) + 1]), "+f"(oacc[(4) + 2]), "+f"(oacc[(4) + 3])
                            : "r"(pfrag_172[0]), "r"(pfrag_172[1]), "r"(pfrag_172[2]), "r"(pfrag_172[3]), "r"(vbq_188[0]), "r"(vbq_188[1]));
                        unsigned int vbq_189[2];
                        uint32_t _prmt_b32_20;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_20) : "r"(_fp4_bf16x8_20[1]), "r"(_fp4_bf16x8_20[3]));
                        uint32_t _bf16x2_mul_84;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_84) : "r"(_prmt_b32_20), "r"(_bf16x2_from_e4m3x2_132));
                        vbq_189[0] = _bf16x2_mul_84;
                        uint16_t _e4m3x2_f32_124;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_124) : "f"(__uint_as_float(vbq_189[0] & 4294901760u)), "f"(__uint_as_float(vbq_189[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_138;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_138) : "h"(_e4m3x2_f32_124));
                        vbq_189[0] = _bf16x2_from_e4m3x2_138;
                        uint32_t _prmt_b32_21;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_21) : "r"(_fp4_bf16x8_21[1]), "r"(_fp4_bf16x8_21[3]));
                        uint32_t _bf16x2_mul_85;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_85) : "r"(_prmt_b32_21), "r"(_bf16x2_from_e4m3x2_133));
                        vbq_189[1] = _bf16x2_mul_85;
                        uint16_t _e4m3x2_f32_125;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_125) : "f"(__uint_as_float(vbq_189[1] & 4294901760u)), "f"(__uint_as_float(vbq_189[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_139;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_139) : "h"(_e4m3x2_f32_125));
                        vbq_189[1] = _bf16x2_from_e4m3x2_139;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(oacc[8]), "+f"(oacc[(8) + 1]), "+f"(oacc[(8) + 2]), "+f"(oacc[(8) + 3])
                            : "r"(pfrag_172[0]), "r"(pfrag_172[1]), "r"(pfrag_172[2]), "r"(pfrag_172[3]), "r"(vbq_189[0]), "r"(vbq_189[1]));
                        unsigned int vbq_190[2];
                        uint32_t _prmt_b32_22;
                        asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_b32_22) : "r"(_fp4_bf16x8_20[1]), "r"(_fp4_bf16x8_20[3]));
                        uint32_t _bf16x2_mul_86;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_86) : "r"(_prmt_b32_22), "r"(_bf16x2_from_e4m3x2_132));
                        vbq_190[0] = _bf16x2_mul_86;
                        uint16_t _e4m3x2_f32_126;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_126) : "f"(__uint_as_float(vbq_190[0] & 4294901760u)), "f"(__uint_as_float(vbq_190[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_140;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_140) : "h"(_e4m3x2_f32_126));
                        vbq_190[0] = _bf16x2_from_e4m3x2_140;
                        uint32_t _prmt_b32_23;
                        asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_b32_23) : "r"(_fp4_bf16x8_21[1]), "r"(_fp4_bf16x8_21[3]));
                        uint32_t _bf16x2_mul_87;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_87) : "r"(_prmt_b32_23), "r"(_bf16x2_from_e4m3x2_133));
                        vbq_190[1] = _bf16x2_mul_87;
                        uint16_t _e4m3x2_f32_127;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_127) : "f"(__uint_as_float(vbq_190[1] & 4294901760u)), "f"(__uint_as_float(vbq_190[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_141;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_141) : "h"(_e4m3x2_f32_127));
                        vbq_190[1] = _bf16x2_from_e4m3x2_141;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(oacc[12]), "+f"(oacc[(12) + 1]), "+f"(oacc[(12) + 2]), "+f"(oacc[(12) + 3])
                            : "r"(pfrag_172[0]), "r"(pfrag_172[1]), "r"(pfrag_172[2]), "r"(pfrag_172[3]), "r"(vbq_190[0]), "r"(vbq_190[1]));
                        unsigned int pfrag_191[4];
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(pfrag_191[0]), "=r"(pfrag_191[1]), "=r"(pfrag_191[2]), "=r"(pfrag_191[3])
                            : "r"(pb32_addr + (unsigned int)(lane % 16 * 272) + (unsigned int)((48 + lane / 16 * 8) * 2))
                            : "memory");
                        int token_v_192 = 48 + 2 * c;
                        unsigned int _ring32_reg_26[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _ring32_reg_26[_lr] = _smem_ptr[(vbase + token_v_192 * 16 + 4 * wq + g / 2) + _lr];
                        }
                        unsigned int code_a_193 = _ring32_reg_26[0];
                        unsigned int _ring32_reg_27[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _ring32_reg_27[_lr] = _smem_ptr[(vbase + (token_v_192 + 1) * 16 + 4 * wq + g / 2) + _lr];
                        }
                        unsigned int code_b_194 = _ring32_reg_27[0];
                        unsigned int shift_c_195 = (unsigned int)(g % 2 * 16);
                        unsigned int both_196 = code_a_193 >> shift_c_195 & 65535 | (code_b_194 >> shift_c_195 & 65535) << 16;
                        uint32_t _fp4_bf16x8_22[4];
                        {
                        #if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.bf16x2.e2m1x2 %0, b0;"
                            "cvt.rn.bf16x2.e2m1x2 %1, b1;"
                            "cvt.rn.bf16x2.e2m1x2 %2, b2;"
                            "cvt.rn.bf16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_22[0]), "=r"(_fp4_bf16x8_22[1]), "=r"(_fp4_bf16x8_22[2]), "=r"(_fp4_bf16x8_22[3]) : "r"((uint32_t)(both_196)));
                        #else
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.f16x2.e2m1x2 %0, b0;"
                            "cvt.rn.f16x2.e2m1x2 %1, b1;"
                            "cvt.rn.f16x2.e2m1x2 %2, b2;"
                            "cvt.rn.f16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_22[0]), "=r"(_fp4_bf16x8_22[1]), "=r"(_fp4_bf16x8_22[2]), "=r"(_fp4_bf16x8_22[3]) : "r"((uint32_t)(both_196)));
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_22[0], hi = (uint16_t)(_fp4_bf16x8_22[0] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_22[0]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_22[1], hi = (uint16_t)(_fp4_bf16x8_22[1] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_22[1]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_22[2], hi = (uint16_t)(_fp4_bf16x8_22[2] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_22[2]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_22[3], hi = (uint16_t)(_fp4_bf16x8_22[3] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_22[3]) : "f"(f1), "f"(f0));
                        }
                        #endif
                        }
                        int quad_word_197 = vbase + 2048 + 2 * (token_v_192 / 4 * 4 + group / 2) + group % 2;
                        unsigned int _ring32_reg_28[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _ring32_reg_28[_lr] = _smem_ptr[(quad_word_197) + _lr];
                        }
                        unsigned int scale_word_198 = _ring32_reg_28[0];
                        uint32_t _bf16x2_from_e4m3x2_142;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_142) : "h"((uint16_t)(scale_word_198 >> (unsigned int)(token_v_192 % 4 * 8) & 65535)));
                        int token_v_199 = 56 + 2 * c;
                        unsigned int _ring32_reg_29[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _ring32_reg_29[_lr] = _smem_ptr[(vbase + token_v_199 * 16 + 4 * wq + g / 2) + _lr];
                        }
                        unsigned int code_a_200 = _ring32_reg_29[0];
                        unsigned int _ring32_reg_30[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _ring32_reg_30[_lr] = _smem_ptr[(vbase + (token_v_199 + 1) * 16 + 4 * wq + g / 2) + _lr];
                        }
                        unsigned int code_b_201 = _ring32_reg_30[0];
                        unsigned int shift_c_202 = (unsigned int)(g % 2 * 16);
                        unsigned int both_203 = code_a_200 >> shift_c_202 & 65535 | (code_b_201 >> shift_c_202 & 65535) << 16;
                        uint32_t _fp4_bf16x8_23[4];
                        {
                        #if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.bf16x2.e2m1x2 %0, b0;"
                            "cvt.rn.bf16x2.e2m1x2 %1, b1;"
                            "cvt.rn.bf16x2.e2m1x2 %2, b2;"
                            "cvt.rn.bf16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_23[0]), "=r"(_fp4_bf16x8_23[1]), "=r"(_fp4_bf16x8_23[2]), "=r"(_fp4_bf16x8_23[3]) : "r"((uint32_t)(both_203)));
                        #else
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.f16x2.e2m1x2 %0, b0;"
                            "cvt.rn.f16x2.e2m1x2 %1, b1;"
                            "cvt.rn.f16x2.e2m1x2 %2, b2;"
                            "cvt.rn.f16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_23[0]), "=r"(_fp4_bf16x8_23[1]), "=r"(_fp4_bf16x8_23[2]), "=r"(_fp4_bf16x8_23[3]) : "r"((uint32_t)(both_203)));
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_23[0], hi = (uint16_t)(_fp4_bf16x8_23[0] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_23[0]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_23[1], hi = (uint16_t)(_fp4_bf16x8_23[1] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_23[1]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_23[2], hi = (uint16_t)(_fp4_bf16x8_23[2] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_23[2]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_23[3], hi = (uint16_t)(_fp4_bf16x8_23[3] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_23[3]) : "f"(f1), "f"(f0));
                        }
                        #endif
                        }
                        int quad_word_204 = vbase + 2048 + 2 * (token_v_199 / 4 * 4 + group / 2) + group % 2;
                        unsigned int _ring32_reg_31[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _ring32_reg_31[_lr] = _smem_ptr[(quad_word_204) + _lr];
                        }
                        unsigned int scale_word_205 = _ring32_reg_31[0];
                        uint32_t _bf16x2_from_e4m3x2_143;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_143) : "h"((uint16_t)(scale_word_205 >> (unsigned int)(token_v_199 % 4 * 8) & 65535)));
                        unsigned int vbq_206[2];
                        uint32_t _prmt_b32_24;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_24) : "r"(_fp4_bf16x8_22[0]), "r"(_fp4_bf16x8_22[2]));
                        uint32_t _bf16x2_mul_88;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_88) : "r"(_prmt_b32_24), "r"(_bf16x2_from_e4m3x2_142));
                        vbq_206[0] = _bf16x2_mul_88;
                        uint16_t _e4m3x2_f32_128;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_128) : "f"(__uint_as_float(vbq_206[0] & 4294901760u)), "f"(__uint_as_float(vbq_206[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_144;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_144) : "h"(_e4m3x2_f32_128));
                        vbq_206[0] = _bf16x2_from_e4m3x2_144;
                        uint32_t _prmt_b32_25;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_25) : "r"(_fp4_bf16x8_23[0]), "r"(_fp4_bf16x8_23[2]));
                        uint32_t _bf16x2_mul_89;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_89) : "r"(_prmt_b32_25), "r"(_bf16x2_from_e4m3x2_143));
                        vbq_206[1] = _bf16x2_mul_89;
                        uint16_t _e4m3x2_f32_129;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_129) : "f"(__uint_as_float(vbq_206[1] & 4294901760u)), "f"(__uint_as_float(vbq_206[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_145;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_145) : "h"(_e4m3x2_f32_129));
                        vbq_206[1] = _bf16x2_from_e4m3x2_145;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(ohi[0]), "+f"(ohi[1]), "+f"(ohi[2]), "+f"(ohi[3])
                            : "r"(pfrag_191[0]), "r"(pfrag_191[1]), "r"(pfrag_191[2]), "r"(pfrag_191[3]), "r"(vbq_206[0]), "r"(vbq_206[1]));
                        unsigned int vbq_207[2];
                        uint32_t _prmt_b32_26;
                        asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_b32_26) : "r"(_fp4_bf16x8_22[0]), "r"(_fp4_bf16x8_22[2]));
                        uint32_t _bf16x2_mul_90;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_90) : "r"(_prmt_b32_26), "r"(_bf16x2_from_e4m3x2_142));
                        vbq_207[0] = _bf16x2_mul_90;
                        uint16_t _e4m3x2_f32_130;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_130) : "f"(__uint_as_float(vbq_207[0] & 4294901760u)), "f"(__uint_as_float(vbq_207[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_146;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_146) : "h"(_e4m3x2_f32_130));
                        vbq_207[0] = _bf16x2_from_e4m3x2_146;
                        uint32_t _prmt_b32_27;
                        asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_b32_27) : "r"(_fp4_bf16x8_23[0]), "r"(_fp4_bf16x8_23[2]));
                        uint32_t _bf16x2_mul_91;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_91) : "r"(_prmt_b32_27), "r"(_bf16x2_from_e4m3x2_143));
                        vbq_207[1] = _bf16x2_mul_91;
                        uint16_t _e4m3x2_f32_131;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_131) : "f"(__uint_as_float(vbq_207[1] & 4294901760u)), "f"(__uint_as_float(vbq_207[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_147;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_147) : "h"(_e4m3x2_f32_131));
                        vbq_207[1] = _bf16x2_from_e4m3x2_147;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(ohi[4]), "+f"(ohi[(4) + 1]), "+f"(ohi[(4) + 2]), "+f"(ohi[(4) + 3])
                            : "r"(pfrag_191[0]), "r"(pfrag_191[1]), "r"(pfrag_191[2]), "r"(pfrag_191[3]), "r"(vbq_207[0]), "r"(vbq_207[1]));
                        unsigned int vbq_208[2];
                        uint32_t _prmt_b32_28;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_28) : "r"(_fp4_bf16x8_22[1]), "r"(_fp4_bf16x8_22[3]));
                        uint32_t _bf16x2_mul_92;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_92) : "r"(_prmt_b32_28), "r"(_bf16x2_from_e4m3x2_142));
                        vbq_208[0] = _bf16x2_mul_92;
                        uint16_t _e4m3x2_f32_132;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_132) : "f"(__uint_as_float(vbq_208[0] & 4294901760u)), "f"(__uint_as_float(vbq_208[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_148;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_148) : "h"(_e4m3x2_f32_132));
                        vbq_208[0] = _bf16x2_from_e4m3x2_148;
                        uint32_t _prmt_b32_29;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_29) : "r"(_fp4_bf16x8_23[1]), "r"(_fp4_bf16x8_23[3]));
                        uint32_t _bf16x2_mul_93;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_93) : "r"(_prmt_b32_29), "r"(_bf16x2_from_e4m3x2_143));
                        vbq_208[1] = _bf16x2_mul_93;
                        uint16_t _e4m3x2_f32_133;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_133) : "f"(__uint_as_float(vbq_208[1] & 4294901760u)), "f"(__uint_as_float(vbq_208[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_149;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_149) : "h"(_e4m3x2_f32_133));
                        vbq_208[1] = _bf16x2_from_e4m3x2_149;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(ohi[8]), "+f"(ohi[(8) + 1]), "+f"(ohi[(8) + 2]), "+f"(ohi[(8) + 3])
                            : "r"(pfrag_191[0]), "r"(pfrag_191[1]), "r"(pfrag_191[2]), "r"(pfrag_191[3]), "r"(vbq_208[0]), "r"(vbq_208[1]));
                        unsigned int vbq_209[2];
                        uint32_t _prmt_b32_30;
                        asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_b32_30) : "r"(_fp4_bf16x8_22[1]), "r"(_fp4_bf16x8_22[3]));
                        uint32_t _bf16x2_mul_94;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_94) : "r"(_prmt_b32_30), "r"(_bf16x2_from_e4m3x2_142));
                        vbq_209[0] = _bf16x2_mul_94;
                        uint16_t _e4m3x2_f32_134;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_134) : "f"(__uint_as_float(vbq_209[0] & 4294901760u)), "f"(__uint_as_float(vbq_209[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_150;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_150) : "h"(_e4m3x2_f32_134));
                        vbq_209[0] = _bf16x2_from_e4m3x2_150;
                        uint32_t _prmt_b32_31;
                        asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_b32_31) : "r"(_fp4_bf16x8_23[1]), "r"(_fp4_bf16x8_23[3]));
                        uint32_t _bf16x2_mul_95;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_95) : "r"(_prmt_b32_31), "r"(_bf16x2_from_e4m3x2_143));
                        vbq_209[1] = _bf16x2_mul_95;
                        uint16_t _e4m3x2_f32_135;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_135) : "f"(__uint_as_float(vbq_209[1] & 4294901760u)), "f"(__uint_as_float(vbq_209[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_151;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_151) : "h"(_e4m3x2_f32_135));
                        vbq_209[1] = _bf16x2_from_e4m3x2_151;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(ohi[12]), "+f"(ohi[(12) + 1]), "+f"(ohi[(12) + 2]), "+f"(ohi[(12) + 3])
                            : "r"(pfrag_191[0]), "r"(pfrag_191[1]), "r"(pfrag_191[2]), "r"(pfrag_191[3]), "r"(vbq_209[0]), "r"(vbq_209[1]));
                        unsigned int pfrag_210[4];
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(pfrag_210[0]), "=r"(pfrag_210[1]), "=r"(pfrag_210[2]), "=r"(pfrag_210[3])
                            : "r"(pb32_addr + (unsigned int)(lane % 16 * 272) + (unsigned int)((64 + lane / 16 * 8) * 2))
                            : "memory");
                        int token_v_211 = 64 + 2 * c;
                        unsigned int _ring32_reg_32[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _ring32_reg_32[_lr] = _smem_ptr[(vbase + token_v_211 * 16 + 4 * wq + g / 2) + _lr];
                        }
                        unsigned int code_a_212 = _ring32_reg_32[0];
                        unsigned int _ring32_reg_33[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _ring32_reg_33[_lr] = _smem_ptr[(vbase + (token_v_211 + 1) * 16 + 4 * wq + g / 2) + _lr];
                        }
                        unsigned int code_b_213 = _ring32_reg_33[0];
                        unsigned int shift_c_214 = (unsigned int)(g % 2 * 16);
                        unsigned int both_215 = code_a_212 >> shift_c_214 & 65535 | (code_b_213 >> shift_c_214 & 65535) << 16;
                        uint32_t _fp4_bf16x8_24[4];
                        {
                        #if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.bf16x2.e2m1x2 %0, b0;"
                            "cvt.rn.bf16x2.e2m1x2 %1, b1;"
                            "cvt.rn.bf16x2.e2m1x2 %2, b2;"
                            "cvt.rn.bf16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_24[0]), "=r"(_fp4_bf16x8_24[1]), "=r"(_fp4_bf16x8_24[2]), "=r"(_fp4_bf16x8_24[3]) : "r"((uint32_t)(both_215)));
                        #else
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.f16x2.e2m1x2 %0, b0;"
                            "cvt.rn.f16x2.e2m1x2 %1, b1;"
                            "cvt.rn.f16x2.e2m1x2 %2, b2;"
                            "cvt.rn.f16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_24[0]), "=r"(_fp4_bf16x8_24[1]), "=r"(_fp4_bf16x8_24[2]), "=r"(_fp4_bf16x8_24[3]) : "r"((uint32_t)(both_215)));
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_24[0], hi = (uint16_t)(_fp4_bf16x8_24[0] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_24[0]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_24[1], hi = (uint16_t)(_fp4_bf16x8_24[1] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_24[1]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_24[2], hi = (uint16_t)(_fp4_bf16x8_24[2] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_24[2]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_24[3], hi = (uint16_t)(_fp4_bf16x8_24[3] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_24[3]) : "f"(f1), "f"(f0));
                        }
                        #endif
                        }
                        int quad_word_216 = vbase + 2048 + 2 * (token_v_211 / 4 * 4 + group / 2) + group % 2;
                        unsigned int _ring32_reg_34[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _ring32_reg_34[_lr] = _smem_ptr[(quad_word_216) + _lr];
                        }
                        unsigned int scale_word_217 = _ring32_reg_34[0];
                        uint32_t _bf16x2_from_e4m3x2_152;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_152) : "h"((uint16_t)(scale_word_217 >> (unsigned int)(token_v_211 % 4 * 8) & 65535)));
                        int token_v_218 = 72 + 2 * c;
                        unsigned int _ring32_reg_35[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _ring32_reg_35[_lr] = _smem_ptr[(vbase + token_v_218 * 16 + 4 * wq + g / 2) + _lr];
                        }
                        unsigned int code_a_219 = _ring32_reg_35[0];
                        unsigned int _ring32_reg_36[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _ring32_reg_36[_lr] = _smem_ptr[(vbase + (token_v_218 + 1) * 16 + 4 * wq + g / 2) + _lr];
                        }
                        unsigned int code_b_220 = _ring32_reg_36[0];
                        unsigned int shift_c_221 = (unsigned int)(g % 2 * 16);
                        unsigned int both_222 = code_a_219 >> shift_c_221 & 65535 | (code_b_220 >> shift_c_221 & 65535) << 16;
                        uint32_t _fp4_bf16x8_25[4];
                        {
                        #if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.bf16x2.e2m1x2 %0, b0;"
                            "cvt.rn.bf16x2.e2m1x2 %1, b1;"
                            "cvt.rn.bf16x2.e2m1x2 %2, b2;"
                            "cvt.rn.bf16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_25[0]), "=r"(_fp4_bf16x8_25[1]), "=r"(_fp4_bf16x8_25[2]), "=r"(_fp4_bf16x8_25[3]) : "r"((uint32_t)(both_222)));
                        #else
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.f16x2.e2m1x2 %0, b0;"
                            "cvt.rn.f16x2.e2m1x2 %1, b1;"
                            "cvt.rn.f16x2.e2m1x2 %2, b2;"
                            "cvt.rn.f16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_25[0]), "=r"(_fp4_bf16x8_25[1]), "=r"(_fp4_bf16x8_25[2]), "=r"(_fp4_bf16x8_25[3]) : "r"((uint32_t)(both_222)));
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_25[0], hi = (uint16_t)(_fp4_bf16x8_25[0] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_25[0]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_25[1], hi = (uint16_t)(_fp4_bf16x8_25[1] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_25[1]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_25[2], hi = (uint16_t)(_fp4_bf16x8_25[2] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_25[2]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_25[3], hi = (uint16_t)(_fp4_bf16x8_25[3] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_25[3]) : "f"(f1), "f"(f0));
                        }
                        #endif
                        }
                        int quad_word_223 = vbase + 2048 + 2 * (token_v_218 / 4 * 4 + group / 2) + group % 2;
                        unsigned int _ring32_reg_37[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _ring32_reg_37[_lr] = _smem_ptr[(quad_word_223) + _lr];
                        }
                        unsigned int scale_word_224 = _ring32_reg_37[0];
                        uint32_t _bf16x2_from_e4m3x2_153;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_153) : "h"((uint16_t)(scale_word_224 >> (unsigned int)(token_v_218 % 4 * 8) & 65535)));
                        unsigned int vbq_225[2];
                        uint32_t _prmt_b32_32;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_32) : "r"(_fp4_bf16x8_24[0]), "r"(_fp4_bf16x8_24[2]));
                        uint32_t _bf16x2_mul_96;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_96) : "r"(_prmt_b32_32), "r"(_bf16x2_from_e4m3x2_152));
                        vbq_225[0] = _bf16x2_mul_96;
                        uint16_t _e4m3x2_f32_136;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_136) : "f"(__uint_as_float(vbq_225[0] & 4294901760u)), "f"(__uint_as_float(vbq_225[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_154;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_154) : "h"(_e4m3x2_f32_136));
                        vbq_225[0] = _bf16x2_from_e4m3x2_154;
                        uint32_t _prmt_b32_33;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_33) : "r"(_fp4_bf16x8_25[0]), "r"(_fp4_bf16x8_25[2]));
                        uint32_t _bf16x2_mul_97;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_97) : "r"(_prmt_b32_33), "r"(_bf16x2_from_e4m3x2_153));
                        vbq_225[1] = _bf16x2_mul_97;
                        uint16_t _e4m3x2_f32_137;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_137) : "f"(__uint_as_float(vbq_225[1] & 4294901760u)), "f"(__uint_as_float(vbq_225[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_155;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_155) : "h"(_e4m3x2_f32_137));
                        vbq_225[1] = _bf16x2_from_e4m3x2_155;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(oacc[0]), "+f"(oacc[1]), "+f"(oacc[2]), "+f"(oacc[3])
                            : "r"(pfrag_210[0]), "r"(pfrag_210[1]), "r"(pfrag_210[2]), "r"(pfrag_210[3]), "r"(vbq_225[0]), "r"(vbq_225[1]));
                        unsigned int vbq_226[2];
                        uint32_t _prmt_b32_34;
                        asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_b32_34) : "r"(_fp4_bf16x8_24[0]), "r"(_fp4_bf16x8_24[2]));
                        uint32_t _bf16x2_mul_98;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_98) : "r"(_prmt_b32_34), "r"(_bf16x2_from_e4m3x2_152));
                        vbq_226[0] = _bf16x2_mul_98;
                        uint16_t _e4m3x2_f32_138;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_138) : "f"(__uint_as_float(vbq_226[0] & 4294901760u)), "f"(__uint_as_float(vbq_226[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_156;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_156) : "h"(_e4m3x2_f32_138));
                        vbq_226[0] = _bf16x2_from_e4m3x2_156;
                        uint32_t _prmt_b32_35;
                        asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_b32_35) : "r"(_fp4_bf16x8_25[0]), "r"(_fp4_bf16x8_25[2]));
                        uint32_t _bf16x2_mul_99;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_99) : "r"(_prmt_b32_35), "r"(_bf16x2_from_e4m3x2_153));
                        vbq_226[1] = _bf16x2_mul_99;
                        uint16_t _e4m3x2_f32_139;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_139) : "f"(__uint_as_float(vbq_226[1] & 4294901760u)), "f"(__uint_as_float(vbq_226[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_157;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_157) : "h"(_e4m3x2_f32_139));
                        vbq_226[1] = _bf16x2_from_e4m3x2_157;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(oacc[4]), "+f"(oacc[(4) + 1]), "+f"(oacc[(4) + 2]), "+f"(oacc[(4) + 3])
                            : "r"(pfrag_210[0]), "r"(pfrag_210[1]), "r"(pfrag_210[2]), "r"(pfrag_210[3]), "r"(vbq_226[0]), "r"(vbq_226[1]));
                        unsigned int vbq_227[2];
                        uint32_t _prmt_b32_36;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_36) : "r"(_fp4_bf16x8_24[1]), "r"(_fp4_bf16x8_24[3]));
                        uint32_t _bf16x2_mul_100;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_100) : "r"(_prmt_b32_36), "r"(_bf16x2_from_e4m3x2_152));
                        vbq_227[0] = _bf16x2_mul_100;
                        uint16_t _e4m3x2_f32_140;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_140) : "f"(__uint_as_float(vbq_227[0] & 4294901760u)), "f"(__uint_as_float(vbq_227[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_158;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_158) : "h"(_e4m3x2_f32_140));
                        vbq_227[0] = _bf16x2_from_e4m3x2_158;
                        uint32_t _prmt_b32_37;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_37) : "r"(_fp4_bf16x8_25[1]), "r"(_fp4_bf16x8_25[3]));
                        uint32_t _bf16x2_mul_101;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_101) : "r"(_prmt_b32_37), "r"(_bf16x2_from_e4m3x2_153));
                        vbq_227[1] = _bf16x2_mul_101;
                        uint16_t _e4m3x2_f32_141;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_141) : "f"(__uint_as_float(vbq_227[1] & 4294901760u)), "f"(__uint_as_float(vbq_227[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_159;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_159) : "h"(_e4m3x2_f32_141));
                        vbq_227[1] = _bf16x2_from_e4m3x2_159;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(oacc[8]), "+f"(oacc[(8) + 1]), "+f"(oacc[(8) + 2]), "+f"(oacc[(8) + 3])
                            : "r"(pfrag_210[0]), "r"(pfrag_210[1]), "r"(pfrag_210[2]), "r"(pfrag_210[3]), "r"(vbq_227[0]), "r"(vbq_227[1]));
                        unsigned int vbq_228[2];
                        uint32_t _prmt_b32_38;
                        asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_b32_38) : "r"(_fp4_bf16x8_24[1]), "r"(_fp4_bf16x8_24[3]));
                        uint32_t _bf16x2_mul_102;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_102) : "r"(_prmt_b32_38), "r"(_bf16x2_from_e4m3x2_152));
                        vbq_228[0] = _bf16x2_mul_102;
                        uint16_t _e4m3x2_f32_142;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_142) : "f"(__uint_as_float(vbq_228[0] & 4294901760u)), "f"(__uint_as_float(vbq_228[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_160;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_160) : "h"(_e4m3x2_f32_142));
                        vbq_228[0] = _bf16x2_from_e4m3x2_160;
                        uint32_t _prmt_b32_39;
                        asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_b32_39) : "r"(_fp4_bf16x8_25[1]), "r"(_fp4_bf16x8_25[3]));
                        uint32_t _bf16x2_mul_103;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_103) : "r"(_prmt_b32_39), "r"(_bf16x2_from_e4m3x2_153));
                        vbq_228[1] = _bf16x2_mul_103;
                        uint16_t _e4m3x2_f32_143;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_143) : "f"(__uint_as_float(vbq_228[1] & 4294901760u)), "f"(__uint_as_float(vbq_228[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_161;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_161) : "h"(_e4m3x2_f32_143));
                        vbq_228[1] = _bf16x2_from_e4m3x2_161;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(oacc[12]), "+f"(oacc[(12) + 1]), "+f"(oacc[(12) + 2]), "+f"(oacc[(12) + 3])
                            : "r"(pfrag_210[0]), "r"(pfrag_210[1]), "r"(pfrag_210[2]), "r"(pfrag_210[3]), "r"(vbq_228[0]), "r"(vbq_228[1]));
                        unsigned int pfrag_229[4];
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(pfrag_229[0]), "=r"(pfrag_229[1]), "=r"(pfrag_229[2]), "=r"(pfrag_229[3])
                            : "r"(pb32_addr + (unsigned int)(lane % 16 * 272) + (unsigned int)((80 + lane / 16 * 8) * 2))
                            : "memory");
                        int token_v_230 = 80 + 2 * c;
                        unsigned int _ring32_reg_38[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _ring32_reg_38[_lr] = _smem_ptr[(vbase + token_v_230 * 16 + 4 * wq + g / 2) + _lr];
                        }
                        unsigned int code_a_231 = _ring32_reg_38[0];
                        unsigned int _ring32_reg_39[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _ring32_reg_39[_lr] = _smem_ptr[(vbase + (token_v_230 + 1) * 16 + 4 * wq + g / 2) + _lr];
                        }
                        unsigned int code_b_232 = _ring32_reg_39[0];
                        unsigned int shift_c_233 = (unsigned int)(g % 2 * 16);
                        unsigned int both_234 = code_a_231 >> shift_c_233 & 65535 | (code_b_232 >> shift_c_233 & 65535) << 16;
                        uint32_t _fp4_bf16x8_26[4];
                        {
                        #if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.bf16x2.e2m1x2 %0, b0;"
                            "cvt.rn.bf16x2.e2m1x2 %1, b1;"
                            "cvt.rn.bf16x2.e2m1x2 %2, b2;"
                            "cvt.rn.bf16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_26[0]), "=r"(_fp4_bf16x8_26[1]), "=r"(_fp4_bf16x8_26[2]), "=r"(_fp4_bf16x8_26[3]) : "r"((uint32_t)(both_234)));
                        #else
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.f16x2.e2m1x2 %0, b0;"
                            "cvt.rn.f16x2.e2m1x2 %1, b1;"
                            "cvt.rn.f16x2.e2m1x2 %2, b2;"
                            "cvt.rn.f16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_26[0]), "=r"(_fp4_bf16x8_26[1]), "=r"(_fp4_bf16x8_26[2]), "=r"(_fp4_bf16x8_26[3]) : "r"((uint32_t)(both_234)));
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_26[0], hi = (uint16_t)(_fp4_bf16x8_26[0] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_26[0]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_26[1], hi = (uint16_t)(_fp4_bf16x8_26[1] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_26[1]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_26[2], hi = (uint16_t)(_fp4_bf16x8_26[2] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_26[2]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_26[3], hi = (uint16_t)(_fp4_bf16x8_26[3] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_26[3]) : "f"(f1), "f"(f0));
                        }
                        #endif
                        }
                        int quad_word_235 = vbase + 2048 + 2 * (token_v_230 / 4 * 4 + group / 2) + group % 2;
                        unsigned int _ring32_reg_40[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _ring32_reg_40[_lr] = _smem_ptr[(quad_word_235) + _lr];
                        }
                        unsigned int scale_word_236 = _ring32_reg_40[0];
                        uint32_t _bf16x2_from_e4m3x2_162;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_162) : "h"((uint16_t)(scale_word_236 >> (unsigned int)(token_v_230 % 4 * 8) & 65535)));
                        int token_v_237 = 88 + 2 * c;
                        unsigned int _ring32_reg_41[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _ring32_reg_41[_lr] = _smem_ptr[(vbase + token_v_237 * 16 + 4 * wq + g / 2) + _lr];
                        }
                        unsigned int code_a_238 = _ring32_reg_41[0];
                        unsigned int _ring32_reg_42[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _ring32_reg_42[_lr] = _smem_ptr[(vbase + (token_v_237 + 1) * 16 + 4 * wq + g / 2) + _lr];
                        }
                        unsigned int code_b_239 = _ring32_reg_42[0];
                        unsigned int shift_c_240 = (unsigned int)(g % 2 * 16);
                        unsigned int both_241 = code_a_238 >> shift_c_240 & 65535 | (code_b_239 >> shift_c_240 & 65535) << 16;
                        uint32_t _fp4_bf16x8_27[4];
                        {
                        #if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.bf16x2.e2m1x2 %0, b0;"
                            "cvt.rn.bf16x2.e2m1x2 %1, b1;"
                            "cvt.rn.bf16x2.e2m1x2 %2, b2;"
                            "cvt.rn.bf16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_27[0]), "=r"(_fp4_bf16x8_27[1]), "=r"(_fp4_bf16x8_27[2]), "=r"(_fp4_bf16x8_27[3]) : "r"((uint32_t)(both_241)));
                        #else
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.f16x2.e2m1x2 %0, b0;"
                            "cvt.rn.f16x2.e2m1x2 %1, b1;"
                            "cvt.rn.f16x2.e2m1x2 %2, b2;"
                            "cvt.rn.f16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_27[0]), "=r"(_fp4_bf16x8_27[1]), "=r"(_fp4_bf16x8_27[2]), "=r"(_fp4_bf16x8_27[3]) : "r"((uint32_t)(both_241)));
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_27[0], hi = (uint16_t)(_fp4_bf16x8_27[0] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_27[0]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_27[1], hi = (uint16_t)(_fp4_bf16x8_27[1] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_27[1]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_27[2], hi = (uint16_t)(_fp4_bf16x8_27[2] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_27[2]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_27[3], hi = (uint16_t)(_fp4_bf16x8_27[3] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_27[3]) : "f"(f1), "f"(f0));
                        }
                        #endif
                        }
                        int quad_word_242 = vbase + 2048 + 2 * (token_v_237 / 4 * 4 + group / 2) + group % 2;
                        unsigned int _ring32_reg_43[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _ring32_reg_43[_lr] = _smem_ptr[(quad_word_242) + _lr];
                        }
                        unsigned int scale_word_243 = _ring32_reg_43[0];
                        uint32_t _bf16x2_from_e4m3x2_163;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_163) : "h"((uint16_t)(scale_word_243 >> (unsigned int)(token_v_237 % 4 * 8) & 65535)));
                        unsigned int vbq_244[2];
                        uint32_t _prmt_b32_40;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_40) : "r"(_fp4_bf16x8_26[0]), "r"(_fp4_bf16x8_26[2]));
                        uint32_t _bf16x2_mul_104;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_104) : "r"(_prmt_b32_40), "r"(_bf16x2_from_e4m3x2_162));
                        vbq_244[0] = _bf16x2_mul_104;
                        uint16_t _e4m3x2_f32_144;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_144) : "f"(__uint_as_float(vbq_244[0] & 4294901760u)), "f"(__uint_as_float(vbq_244[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_164;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_164) : "h"(_e4m3x2_f32_144));
                        vbq_244[0] = _bf16x2_from_e4m3x2_164;
                        uint32_t _prmt_b32_41;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_41) : "r"(_fp4_bf16x8_27[0]), "r"(_fp4_bf16x8_27[2]));
                        uint32_t _bf16x2_mul_105;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_105) : "r"(_prmt_b32_41), "r"(_bf16x2_from_e4m3x2_163));
                        vbq_244[1] = _bf16x2_mul_105;
                        uint16_t _e4m3x2_f32_145;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_145) : "f"(__uint_as_float(vbq_244[1] & 4294901760u)), "f"(__uint_as_float(vbq_244[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_165;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_165) : "h"(_e4m3x2_f32_145));
                        vbq_244[1] = _bf16x2_from_e4m3x2_165;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(ohi[0]), "+f"(ohi[1]), "+f"(ohi[2]), "+f"(ohi[3])
                            : "r"(pfrag_229[0]), "r"(pfrag_229[1]), "r"(pfrag_229[2]), "r"(pfrag_229[3]), "r"(vbq_244[0]), "r"(vbq_244[1]));
                        unsigned int vbq_245[2];
                        uint32_t _prmt_b32_42;
                        asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_b32_42) : "r"(_fp4_bf16x8_26[0]), "r"(_fp4_bf16x8_26[2]));
                        uint32_t _bf16x2_mul_106;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_106) : "r"(_prmt_b32_42), "r"(_bf16x2_from_e4m3x2_162));
                        vbq_245[0] = _bf16x2_mul_106;
                        uint16_t _e4m3x2_f32_146;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_146) : "f"(__uint_as_float(vbq_245[0] & 4294901760u)), "f"(__uint_as_float(vbq_245[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_166;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_166) : "h"(_e4m3x2_f32_146));
                        vbq_245[0] = _bf16x2_from_e4m3x2_166;
                        uint32_t _prmt_b32_43;
                        asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_b32_43) : "r"(_fp4_bf16x8_27[0]), "r"(_fp4_bf16x8_27[2]));
                        uint32_t _bf16x2_mul_107;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_107) : "r"(_prmt_b32_43), "r"(_bf16x2_from_e4m3x2_163));
                        vbq_245[1] = _bf16x2_mul_107;
                        uint16_t _e4m3x2_f32_147;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_147) : "f"(__uint_as_float(vbq_245[1] & 4294901760u)), "f"(__uint_as_float(vbq_245[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_167;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_167) : "h"(_e4m3x2_f32_147));
                        vbq_245[1] = _bf16x2_from_e4m3x2_167;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(ohi[4]), "+f"(ohi[(4) + 1]), "+f"(ohi[(4) + 2]), "+f"(ohi[(4) + 3])
                            : "r"(pfrag_229[0]), "r"(pfrag_229[1]), "r"(pfrag_229[2]), "r"(pfrag_229[3]), "r"(vbq_245[0]), "r"(vbq_245[1]));
                        unsigned int vbq_246[2];
                        uint32_t _prmt_b32_44;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_44) : "r"(_fp4_bf16x8_26[1]), "r"(_fp4_bf16x8_26[3]));
                        uint32_t _bf16x2_mul_108;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_108) : "r"(_prmt_b32_44), "r"(_bf16x2_from_e4m3x2_162));
                        vbq_246[0] = _bf16x2_mul_108;
                        uint16_t _e4m3x2_f32_148;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_148) : "f"(__uint_as_float(vbq_246[0] & 4294901760u)), "f"(__uint_as_float(vbq_246[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_168;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_168) : "h"(_e4m3x2_f32_148));
                        vbq_246[0] = _bf16x2_from_e4m3x2_168;
                        uint32_t _prmt_b32_45;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_45) : "r"(_fp4_bf16x8_27[1]), "r"(_fp4_bf16x8_27[3]));
                        uint32_t _bf16x2_mul_109;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_109) : "r"(_prmt_b32_45), "r"(_bf16x2_from_e4m3x2_163));
                        vbq_246[1] = _bf16x2_mul_109;
                        uint16_t _e4m3x2_f32_149;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_149) : "f"(__uint_as_float(vbq_246[1] & 4294901760u)), "f"(__uint_as_float(vbq_246[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_169;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_169) : "h"(_e4m3x2_f32_149));
                        vbq_246[1] = _bf16x2_from_e4m3x2_169;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(ohi[8]), "+f"(ohi[(8) + 1]), "+f"(ohi[(8) + 2]), "+f"(ohi[(8) + 3])
                            : "r"(pfrag_229[0]), "r"(pfrag_229[1]), "r"(pfrag_229[2]), "r"(pfrag_229[3]), "r"(vbq_246[0]), "r"(vbq_246[1]));
                        unsigned int vbq_247[2];
                        uint32_t _prmt_b32_46;
                        asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_b32_46) : "r"(_fp4_bf16x8_26[1]), "r"(_fp4_bf16x8_26[3]));
                        uint32_t _bf16x2_mul_110;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_110) : "r"(_prmt_b32_46), "r"(_bf16x2_from_e4m3x2_162));
                        vbq_247[0] = _bf16x2_mul_110;
                        uint16_t _e4m3x2_f32_150;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_150) : "f"(__uint_as_float(vbq_247[0] & 4294901760u)), "f"(__uint_as_float(vbq_247[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_170;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_170) : "h"(_e4m3x2_f32_150));
                        vbq_247[0] = _bf16x2_from_e4m3x2_170;
                        uint32_t _prmt_b32_47;
                        asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_b32_47) : "r"(_fp4_bf16x8_27[1]), "r"(_fp4_bf16x8_27[3]));
                        uint32_t _bf16x2_mul_111;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_111) : "r"(_prmt_b32_47), "r"(_bf16x2_from_e4m3x2_163));
                        vbq_247[1] = _bf16x2_mul_111;
                        uint16_t _e4m3x2_f32_151;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_151) : "f"(__uint_as_float(vbq_247[1] & 4294901760u)), "f"(__uint_as_float(vbq_247[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_171;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_171) : "h"(_e4m3x2_f32_151));
                        vbq_247[1] = _bf16x2_from_e4m3x2_171;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(ohi[12]), "+f"(ohi[(12) + 1]), "+f"(ohi[(12) + 2]), "+f"(ohi[(12) + 3])
                            : "r"(pfrag_229[0]), "r"(pfrag_229[1]), "r"(pfrag_229[2]), "r"(pfrag_229[3]), "r"(vbq_247[0]), "r"(vbq_247[1]));
                        unsigned int pfrag_248[4];
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(pfrag_248[0]), "=r"(pfrag_248[1]), "=r"(pfrag_248[2]), "=r"(pfrag_248[3])
                            : "r"(pb32_addr + (unsigned int)(lane % 16 * 272) + (unsigned int)((96 + lane / 16 * 8) * 2))
                            : "memory");
                        int token_v_249 = 96 + 2 * c;
                        unsigned int _ring32_reg_44[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _ring32_reg_44[_lr] = _smem_ptr[(vbase + token_v_249 * 16 + 4 * wq + g / 2) + _lr];
                        }
                        unsigned int code_a_250 = _ring32_reg_44[0];
                        unsigned int _ring32_reg_45[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _ring32_reg_45[_lr] = _smem_ptr[(vbase + (token_v_249 + 1) * 16 + 4 * wq + g / 2) + _lr];
                        }
                        unsigned int code_b_251 = _ring32_reg_45[0];
                        unsigned int shift_c_252 = (unsigned int)(g % 2 * 16);
                        unsigned int both_253 = code_a_250 >> shift_c_252 & 65535 | (code_b_251 >> shift_c_252 & 65535) << 16;
                        uint32_t _fp4_bf16x8_28[4];
                        {
                        #if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.bf16x2.e2m1x2 %0, b0;"
                            "cvt.rn.bf16x2.e2m1x2 %1, b1;"
                            "cvt.rn.bf16x2.e2m1x2 %2, b2;"
                            "cvt.rn.bf16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_28[0]), "=r"(_fp4_bf16x8_28[1]), "=r"(_fp4_bf16x8_28[2]), "=r"(_fp4_bf16x8_28[3]) : "r"((uint32_t)(both_253)));
                        #else
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.f16x2.e2m1x2 %0, b0;"
                            "cvt.rn.f16x2.e2m1x2 %1, b1;"
                            "cvt.rn.f16x2.e2m1x2 %2, b2;"
                            "cvt.rn.f16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_28[0]), "=r"(_fp4_bf16x8_28[1]), "=r"(_fp4_bf16x8_28[2]), "=r"(_fp4_bf16x8_28[3]) : "r"((uint32_t)(both_253)));
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_28[0], hi = (uint16_t)(_fp4_bf16x8_28[0] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_28[0]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_28[1], hi = (uint16_t)(_fp4_bf16x8_28[1] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_28[1]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_28[2], hi = (uint16_t)(_fp4_bf16x8_28[2] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_28[2]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_28[3], hi = (uint16_t)(_fp4_bf16x8_28[3] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_28[3]) : "f"(f1), "f"(f0));
                        }
                        #endif
                        }
                        int quad_word_254 = vbase + 2048 + 2 * (token_v_249 / 4 * 4 + group / 2) + group % 2;
                        unsigned int _ring32_reg_46[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _ring32_reg_46[_lr] = _smem_ptr[(quad_word_254) + _lr];
                        }
                        unsigned int scale_word_255 = _ring32_reg_46[0];
                        uint32_t _bf16x2_from_e4m3x2_172;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_172) : "h"((uint16_t)(scale_word_255 >> (unsigned int)(token_v_249 % 4 * 8) & 65535)));
                        int token_v_256 = 104 + 2 * c;
                        unsigned int _ring32_reg_47[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _ring32_reg_47[_lr] = _smem_ptr[(vbase + token_v_256 * 16 + 4 * wq + g / 2) + _lr];
                        }
                        unsigned int code_a_257 = _ring32_reg_47[0];
                        unsigned int _ring32_reg_48[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _ring32_reg_48[_lr] = _smem_ptr[(vbase + (token_v_256 + 1) * 16 + 4 * wq + g / 2) + _lr];
                        }
                        unsigned int code_b_258 = _ring32_reg_48[0];
                        unsigned int shift_c_259 = (unsigned int)(g % 2 * 16);
                        unsigned int both_260 = code_a_257 >> shift_c_259 & 65535 | (code_b_258 >> shift_c_259 & 65535) << 16;
                        uint32_t _fp4_bf16x8_29[4];
                        {
                        #if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.bf16x2.e2m1x2 %0, b0;"
                            "cvt.rn.bf16x2.e2m1x2 %1, b1;"
                            "cvt.rn.bf16x2.e2m1x2 %2, b2;"
                            "cvt.rn.bf16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_29[0]), "=r"(_fp4_bf16x8_29[1]), "=r"(_fp4_bf16x8_29[2]), "=r"(_fp4_bf16x8_29[3]) : "r"((uint32_t)(both_260)));
                        #else
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.f16x2.e2m1x2 %0, b0;"
                            "cvt.rn.f16x2.e2m1x2 %1, b1;"
                            "cvt.rn.f16x2.e2m1x2 %2, b2;"
                            "cvt.rn.f16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_29[0]), "=r"(_fp4_bf16x8_29[1]), "=r"(_fp4_bf16x8_29[2]), "=r"(_fp4_bf16x8_29[3]) : "r"((uint32_t)(both_260)));
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_29[0], hi = (uint16_t)(_fp4_bf16x8_29[0] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_29[0]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_29[1], hi = (uint16_t)(_fp4_bf16x8_29[1] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_29[1]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_29[2], hi = (uint16_t)(_fp4_bf16x8_29[2] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_29[2]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_29[3], hi = (uint16_t)(_fp4_bf16x8_29[3] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_29[3]) : "f"(f1), "f"(f0));
                        }
                        #endif
                        }
                        int quad_word_261 = vbase + 2048 + 2 * (token_v_256 / 4 * 4 + group / 2) + group % 2;
                        unsigned int _ring32_reg_49[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _ring32_reg_49[_lr] = _smem_ptr[(quad_word_261) + _lr];
                        }
                        unsigned int scale_word_262 = _ring32_reg_49[0];
                        uint32_t _bf16x2_from_e4m3x2_173;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_173) : "h"((uint16_t)(scale_word_262 >> (unsigned int)(token_v_256 % 4 * 8) & 65535)));
                        unsigned int vbq_263[2];
                        uint32_t _prmt_b32_48;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_48) : "r"(_fp4_bf16x8_28[0]), "r"(_fp4_bf16x8_28[2]));
                        uint32_t _bf16x2_mul_112;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_112) : "r"(_prmt_b32_48), "r"(_bf16x2_from_e4m3x2_172));
                        vbq_263[0] = _bf16x2_mul_112;
                        uint16_t _e4m3x2_f32_152;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_152) : "f"(__uint_as_float(vbq_263[0] & 4294901760u)), "f"(__uint_as_float(vbq_263[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_174;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_174) : "h"(_e4m3x2_f32_152));
                        vbq_263[0] = _bf16x2_from_e4m3x2_174;
                        uint32_t _prmt_b32_49;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_49) : "r"(_fp4_bf16x8_29[0]), "r"(_fp4_bf16x8_29[2]));
                        uint32_t _bf16x2_mul_113;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_113) : "r"(_prmt_b32_49), "r"(_bf16x2_from_e4m3x2_173));
                        vbq_263[1] = _bf16x2_mul_113;
                        uint16_t _e4m3x2_f32_153;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_153) : "f"(__uint_as_float(vbq_263[1] & 4294901760u)), "f"(__uint_as_float(vbq_263[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_175;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_175) : "h"(_e4m3x2_f32_153));
                        vbq_263[1] = _bf16x2_from_e4m3x2_175;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(oacc[0]), "+f"(oacc[1]), "+f"(oacc[2]), "+f"(oacc[3])
                            : "r"(pfrag_248[0]), "r"(pfrag_248[1]), "r"(pfrag_248[2]), "r"(pfrag_248[3]), "r"(vbq_263[0]), "r"(vbq_263[1]));
                        unsigned int vbq_264[2];
                        uint32_t _prmt_b32_50;
                        asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_b32_50) : "r"(_fp4_bf16x8_28[0]), "r"(_fp4_bf16x8_28[2]));
                        uint32_t _bf16x2_mul_114;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_114) : "r"(_prmt_b32_50), "r"(_bf16x2_from_e4m3x2_172));
                        vbq_264[0] = _bf16x2_mul_114;
                        uint16_t _e4m3x2_f32_154;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_154) : "f"(__uint_as_float(vbq_264[0] & 4294901760u)), "f"(__uint_as_float(vbq_264[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_176;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_176) : "h"(_e4m3x2_f32_154));
                        vbq_264[0] = _bf16x2_from_e4m3x2_176;
                        uint32_t _prmt_b32_51;
                        asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_b32_51) : "r"(_fp4_bf16x8_29[0]), "r"(_fp4_bf16x8_29[2]));
                        uint32_t _bf16x2_mul_115;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_115) : "r"(_prmt_b32_51), "r"(_bf16x2_from_e4m3x2_173));
                        vbq_264[1] = _bf16x2_mul_115;
                        uint16_t _e4m3x2_f32_155;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_155) : "f"(__uint_as_float(vbq_264[1] & 4294901760u)), "f"(__uint_as_float(vbq_264[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_177;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_177) : "h"(_e4m3x2_f32_155));
                        vbq_264[1] = _bf16x2_from_e4m3x2_177;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(oacc[4]), "+f"(oacc[(4) + 1]), "+f"(oacc[(4) + 2]), "+f"(oacc[(4) + 3])
                            : "r"(pfrag_248[0]), "r"(pfrag_248[1]), "r"(pfrag_248[2]), "r"(pfrag_248[3]), "r"(vbq_264[0]), "r"(vbq_264[1]));
                        unsigned int vbq_265[2];
                        uint32_t _prmt_b32_52;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_52) : "r"(_fp4_bf16x8_28[1]), "r"(_fp4_bf16x8_28[3]));
                        uint32_t _bf16x2_mul_116;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_116) : "r"(_prmt_b32_52), "r"(_bf16x2_from_e4m3x2_172));
                        vbq_265[0] = _bf16x2_mul_116;
                        uint16_t _e4m3x2_f32_156;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_156) : "f"(__uint_as_float(vbq_265[0] & 4294901760u)), "f"(__uint_as_float(vbq_265[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_178;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_178) : "h"(_e4m3x2_f32_156));
                        vbq_265[0] = _bf16x2_from_e4m3x2_178;
                        uint32_t _prmt_b32_53;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_53) : "r"(_fp4_bf16x8_29[1]), "r"(_fp4_bf16x8_29[3]));
                        uint32_t _bf16x2_mul_117;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_117) : "r"(_prmt_b32_53), "r"(_bf16x2_from_e4m3x2_173));
                        vbq_265[1] = _bf16x2_mul_117;
                        uint16_t _e4m3x2_f32_157;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_157) : "f"(__uint_as_float(vbq_265[1] & 4294901760u)), "f"(__uint_as_float(vbq_265[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_179;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_179) : "h"(_e4m3x2_f32_157));
                        vbq_265[1] = _bf16x2_from_e4m3x2_179;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(oacc[8]), "+f"(oacc[(8) + 1]), "+f"(oacc[(8) + 2]), "+f"(oacc[(8) + 3])
                            : "r"(pfrag_248[0]), "r"(pfrag_248[1]), "r"(pfrag_248[2]), "r"(pfrag_248[3]), "r"(vbq_265[0]), "r"(vbq_265[1]));
                        unsigned int vbq_266[2];
                        uint32_t _prmt_b32_54;
                        asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_b32_54) : "r"(_fp4_bf16x8_28[1]), "r"(_fp4_bf16x8_28[3]));
                        uint32_t _bf16x2_mul_118;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_118) : "r"(_prmt_b32_54), "r"(_bf16x2_from_e4m3x2_172));
                        vbq_266[0] = _bf16x2_mul_118;
                        uint16_t _e4m3x2_f32_158;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_158) : "f"(__uint_as_float(vbq_266[0] & 4294901760u)), "f"(__uint_as_float(vbq_266[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_180;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_180) : "h"(_e4m3x2_f32_158));
                        vbq_266[0] = _bf16x2_from_e4m3x2_180;
                        uint32_t _prmt_b32_55;
                        asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_b32_55) : "r"(_fp4_bf16x8_29[1]), "r"(_fp4_bf16x8_29[3]));
                        uint32_t _bf16x2_mul_119;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_119) : "r"(_prmt_b32_55), "r"(_bf16x2_from_e4m3x2_173));
                        vbq_266[1] = _bf16x2_mul_119;
                        uint16_t _e4m3x2_f32_159;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_159) : "f"(__uint_as_float(vbq_266[1] & 4294901760u)), "f"(__uint_as_float(vbq_266[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_181;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_181) : "h"(_e4m3x2_f32_159));
                        vbq_266[1] = _bf16x2_from_e4m3x2_181;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(oacc[12]), "+f"(oacc[(12) + 1]), "+f"(oacc[(12) + 2]), "+f"(oacc[(12) + 3])
                            : "r"(pfrag_248[0]), "r"(pfrag_248[1]), "r"(pfrag_248[2]), "r"(pfrag_248[3]), "r"(vbq_266[0]), "r"(vbq_266[1]));
                        unsigned int pfrag_267[4];
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(pfrag_267[0]), "=r"(pfrag_267[1]), "=r"(pfrag_267[2]), "=r"(pfrag_267[3])
                            : "r"(pb32_addr + (unsigned int)(lane % 16 * 272) + (unsigned int)((112 + lane / 16 * 8) * 2))
                            : "memory");
                        int token_v_268 = 112 + 2 * c;
                        unsigned int _ring32_reg_50[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _ring32_reg_50[_lr] = _smem_ptr[(vbase + token_v_268 * 16 + 4 * wq + g / 2) + _lr];
                        }
                        unsigned int code_a_269 = _ring32_reg_50[0];
                        unsigned int _ring32_reg_51[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _ring32_reg_51[_lr] = _smem_ptr[(vbase + (token_v_268 + 1) * 16 + 4 * wq + g / 2) + _lr];
                        }
                        unsigned int code_b_270 = _ring32_reg_51[0];
                        unsigned int shift_c_271 = (unsigned int)(g % 2 * 16);
                        unsigned int both_272 = code_a_269 >> shift_c_271 & 65535 | (code_b_270 >> shift_c_271 & 65535) << 16;
                        uint32_t _fp4_bf16x8_30[4];
                        {
                        #if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.bf16x2.e2m1x2 %0, b0;"
                            "cvt.rn.bf16x2.e2m1x2 %1, b1;"
                            "cvt.rn.bf16x2.e2m1x2 %2, b2;"
                            "cvt.rn.bf16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_30[0]), "=r"(_fp4_bf16x8_30[1]), "=r"(_fp4_bf16x8_30[2]), "=r"(_fp4_bf16x8_30[3]) : "r"((uint32_t)(both_272)));
                        #else
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.f16x2.e2m1x2 %0, b0;"
                            "cvt.rn.f16x2.e2m1x2 %1, b1;"
                            "cvt.rn.f16x2.e2m1x2 %2, b2;"
                            "cvt.rn.f16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_30[0]), "=r"(_fp4_bf16x8_30[1]), "=r"(_fp4_bf16x8_30[2]), "=r"(_fp4_bf16x8_30[3]) : "r"((uint32_t)(both_272)));
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_30[0], hi = (uint16_t)(_fp4_bf16x8_30[0] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_30[0]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_30[1], hi = (uint16_t)(_fp4_bf16x8_30[1] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_30[1]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_30[2], hi = (uint16_t)(_fp4_bf16x8_30[2] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_30[2]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_30[3], hi = (uint16_t)(_fp4_bf16x8_30[3] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_30[3]) : "f"(f1), "f"(f0));
                        }
                        #endif
                        }
                        int quad_word_273 = vbase + 2048 + 2 * (token_v_268 / 4 * 4 + group / 2) + group % 2;
                        unsigned int _ring32_reg_52[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _ring32_reg_52[_lr] = _smem_ptr[(quad_word_273) + _lr];
                        }
                        unsigned int scale_word_274 = _ring32_reg_52[0];
                        uint32_t _bf16x2_from_e4m3x2_182;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_182) : "h"((uint16_t)(scale_word_274 >> (unsigned int)(token_v_268 % 4 * 8) & 65535)));
                        int token_v_275 = 120 + 2 * c;
                        unsigned int _ring32_reg_53[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _ring32_reg_53[_lr] = _smem_ptr[(vbase + token_v_275 * 16 + 4 * wq + g / 2) + _lr];
                        }
                        unsigned int code_a_276 = _ring32_reg_53[0];
                        unsigned int _ring32_reg_54[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _ring32_reg_54[_lr] = _smem_ptr[(vbase + (token_v_275 + 1) * 16 + 4 * wq + g / 2) + _lr];
                        }
                        unsigned int code_b_277 = _ring32_reg_54[0];
                        unsigned int shift_c_278 = (unsigned int)(g % 2 * 16);
                        unsigned int both_279 = code_a_276 >> shift_c_278 & 65535 | (code_b_277 >> shift_c_278 & 65535) << 16;
                        uint32_t _fp4_bf16x8_31[4];
                        {
                        #if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.bf16x2.e2m1x2 %0, b0;"
                            "cvt.rn.bf16x2.e2m1x2 %1, b1;"
                            "cvt.rn.bf16x2.e2m1x2 %2, b2;"
                            "cvt.rn.bf16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_31[0]), "=r"(_fp4_bf16x8_31[1]), "=r"(_fp4_bf16x8_31[2]), "=r"(_fp4_bf16x8_31[3]) : "r"((uint32_t)(both_279)));
                        #else
                        asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
                            "cvt.rn.f16x2.e2m1x2 %0, b0;"
                            "cvt.rn.f16x2.e2m1x2 %1, b1;"
                            "cvt.rn.f16x2.e2m1x2 %2, b2;"
                            "cvt.rn.f16x2.e2m1x2 %3, b3;"
                            "}"
                            : "=r"(_fp4_bf16x8_31[0]), "=r"(_fp4_bf16x8_31[1]), "=r"(_fp4_bf16x8_31[2]), "=r"(_fp4_bf16x8_31[3]) : "r"((uint32_t)(both_279)));
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_31[0], hi = (uint16_t)(_fp4_bf16x8_31[0] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_31[0]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_31[1], hi = (uint16_t)(_fp4_bf16x8_31[1] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_31[1]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_31[2], hi = (uint16_t)(_fp4_bf16x8_31[2] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_31[2]) : "f"(f1), "f"(f0));
                        }
                        {
                        uint16_t lo = (uint16_t)_fp4_bf16x8_31[3], hi = (uint16_t)(_fp4_bf16x8_31[3] >> 16);
                        float f0, f1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(_fp4_bf16x8_31[3]) : "f"(f1), "f"(f0));
                        }
                        #endif
                        }
                        int quad_word_280 = vbase + 2048 + 2 * (token_v_275 / 4 * 4 + group / 2) + group % 2;
                        unsigned int _ring32_reg_55[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _ring32_reg_55[_lr] = _smem_ptr[(quad_word_280) + _lr];
                        }
                        unsigned int scale_word_281 = _ring32_reg_55[0];
                        uint32_t _bf16x2_from_e4m3x2_183;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_183) : "h"((uint16_t)(scale_word_281 >> (unsigned int)(token_v_275 % 4 * 8) & 65535)));
                        unsigned int vbq_282[2];
                        uint32_t _prmt_b32_56;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_56) : "r"(_fp4_bf16x8_30[0]), "r"(_fp4_bf16x8_30[2]));
                        uint32_t _bf16x2_mul_120;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_120) : "r"(_prmt_b32_56), "r"(_bf16x2_from_e4m3x2_182));
                        vbq_282[0] = _bf16x2_mul_120;
                        uint16_t _e4m3x2_f32_160;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_160) : "f"(__uint_as_float(vbq_282[0] & 4294901760u)), "f"(__uint_as_float(vbq_282[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_184;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_184) : "h"(_e4m3x2_f32_160));
                        vbq_282[0] = _bf16x2_from_e4m3x2_184;
                        uint32_t _prmt_b32_57;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_57) : "r"(_fp4_bf16x8_31[0]), "r"(_fp4_bf16x8_31[2]));
                        uint32_t _bf16x2_mul_121;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_121) : "r"(_prmt_b32_57), "r"(_bf16x2_from_e4m3x2_183));
                        vbq_282[1] = _bf16x2_mul_121;
                        uint16_t _e4m3x2_f32_161;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_161) : "f"(__uint_as_float(vbq_282[1] & 4294901760u)), "f"(__uint_as_float(vbq_282[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_185;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_185) : "h"(_e4m3x2_f32_161));
                        vbq_282[1] = _bf16x2_from_e4m3x2_185;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(ohi[0]), "+f"(ohi[1]), "+f"(ohi[2]), "+f"(ohi[3])
                            : "r"(pfrag_267[0]), "r"(pfrag_267[1]), "r"(pfrag_267[2]), "r"(pfrag_267[3]), "r"(vbq_282[0]), "r"(vbq_282[1]));
                        unsigned int vbq_283[2];
                        uint32_t _prmt_b32_58;
                        asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_b32_58) : "r"(_fp4_bf16x8_30[0]), "r"(_fp4_bf16x8_30[2]));
                        uint32_t _bf16x2_mul_122;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_122) : "r"(_prmt_b32_58), "r"(_bf16x2_from_e4m3x2_182));
                        vbq_283[0] = _bf16x2_mul_122;
                        uint16_t _e4m3x2_f32_162;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_162) : "f"(__uint_as_float(vbq_283[0] & 4294901760u)), "f"(__uint_as_float(vbq_283[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_186;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_186) : "h"(_e4m3x2_f32_162));
                        vbq_283[0] = _bf16x2_from_e4m3x2_186;
                        uint32_t _prmt_b32_59;
                        asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_b32_59) : "r"(_fp4_bf16x8_31[0]), "r"(_fp4_bf16x8_31[2]));
                        uint32_t _bf16x2_mul_123;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_123) : "r"(_prmt_b32_59), "r"(_bf16x2_from_e4m3x2_183));
                        vbq_283[1] = _bf16x2_mul_123;
                        uint16_t _e4m3x2_f32_163;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_163) : "f"(__uint_as_float(vbq_283[1] & 4294901760u)), "f"(__uint_as_float(vbq_283[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_187;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_187) : "h"(_e4m3x2_f32_163));
                        vbq_283[1] = _bf16x2_from_e4m3x2_187;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(ohi[4]), "+f"(ohi[(4) + 1]), "+f"(ohi[(4) + 2]), "+f"(ohi[(4) + 3])
                            : "r"(pfrag_267[0]), "r"(pfrag_267[1]), "r"(pfrag_267[2]), "r"(pfrag_267[3]), "r"(vbq_283[0]), "r"(vbq_283[1]));
                        unsigned int vbq_284[2];
                        uint32_t _prmt_b32_60;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_60) : "r"(_fp4_bf16x8_30[1]), "r"(_fp4_bf16x8_30[3]));
                        uint32_t _bf16x2_mul_124;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_124) : "r"(_prmt_b32_60), "r"(_bf16x2_from_e4m3x2_182));
                        vbq_284[0] = _bf16x2_mul_124;
                        uint16_t _e4m3x2_f32_164;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_164) : "f"(__uint_as_float(vbq_284[0] & 4294901760u)), "f"(__uint_as_float(vbq_284[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_188;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_188) : "h"(_e4m3x2_f32_164));
                        vbq_284[0] = _bf16x2_from_e4m3x2_188;
                        uint32_t _prmt_b32_61;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_61) : "r"(_fp4_bf16x8_31[1]), "r"(_fp4_bf16x8_31[3]));
                        uint32_t _bf16x2_mul_125;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_125) : "r"(_prmt_b32_61), "r"(_bf16x2_from_e4m3x2_183));
                        vbq_284[1] = _bf16x2_mul_125;
                        uint16_t _e4m3x2_f32_165;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_165) : "f"(__uint_as_float(vbq_284[1] & 4294901760u)), "f"(__uint_as_float(vbq_284[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_189;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_189) : "h"(_e4m3x2_f32_165));
                        vbq_284[1] = _bf16x2_from_e4m3x2_189;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(ohi[8]), "+f"(ohi[(8) + 1]), "+f"(ohi[(8) + 2]), "+f"(ohi[(8) + 3])
                            : "r"(pfrag_267[0]), "r"(pfrag_267[1]), "r"(pfrag_267[2]), "r"(pfrag_267[3]), "r"(vbq_284[0]), "r"(vbq_284[1]));
                        unsigned int vbq_285[2];
                        uint32_t _prmt_b32_62;
                        asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_b32_62) : "r"(_fp4_bf16x8_30[1]), "r"(_fp4_bf16x8_30[3]));
                        uint32_t _bf16x2_mul_126;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_126) : "r"(_prmt_b32_62), "r"(_bf16x2_from_e4m3x2_182));
                        vbq_285[0] = _bf16x2_mul_126;
                        uint16_t _e4m3x2_f32_166;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_166) : "f"(__uint_as_float(vbq_285[0] & 4294901760u)), "f"(__uint_as_float(vbq_285[0] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_190;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_190) : "h"(_e4m3x2_f32_166));
                        vbq_285[0] = _bf16x2_from_e4m3x2_190;
                        uint32_t _prmt_b32_63;
                        asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_b32_63) : "r"(_fp4_bf16x8_31[1]), "r"(_fp4_bf16x8_31[3]));
                        uint32_t _bf16x2_mul_127;
                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(_bf16x2_mul_127) : "r"(_prmt_b32_63), "r"(_bf16x2_from_e4m3x2_183));
                        vbq_285[1] = _bf16x2_mul_127;
                        uint16_t _e4m3x2_f32_167;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_167) : "f"(__uint_as_float(vbq_285[1] & 4294901760u)), "f"(__uint_as_float(vbq_285[1] << 16)));
                        uint32_t _bf16x2_from_e4m3x2_191;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_191) : "h"(_e4m3x2_f32_167));
                        vbq_285[1] = _bf16x2_from_e4m3x2_191;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(ohi[12]), "+f"(ohi[(12) + 1]), "+f"(ohi[(12) + 2]), "+f"(ohi[(12) + 3])
                            : "r"(pfrag_267[0]), "r"(pfrag_267[1]), "r"(pfrag_267[2]), "r"(pfrag_267[3]), "r"(vbq_285[0]), "r"(vbq_285[1]));
                        oacc[0] = oacc[0] + ohi[0];
                        oacc[1] = oacc[1] + ohi[1];
                        oacc[2] = oacc[2] + ohi[2];
                        oacc[3] = oacc[3] + ohi[3];
                        oacc[4] = oacc[4] + ohi[4];
                        oacc[5] = oacc[5] + ohi[5];
                        oacc[6] = oacc[6] + ohi[6];
                        oacc[7] = oacc[7] + ohi[7];
                        oacc[8] = oacc[8] + ohi[8];
                        oacc[9] = oacc[9] + ohi[9];
                        oacc[10] = oacc[10] + ohi[10];
                        oacc[11] = oacc[11] + ohi[11];
                        oacc[12] = oacc[12] + ohi[12];
                        oacc[13] = oacc[13] + ohi[13];
                        oacc[14] = oacc[14] + ohi[14];
                        oacc[15] = oacc[15] + ohi[15];
                        int obase = 32 * wq + 8 * c;
                        int r_t = g;
                        asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(part_addr + (unsigned int)((obase + r_t * 128) * 4)), "f"(oacc[0]), "f"(oacc[4]), "f"(oacc[8]), "f"(oacc[12]) : "memory");
                        asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(part_addr + (unsigned int)((obase + r_t * 128 + 4) * 4)), "f"(oacc[1]), "f"(oacc[5]), "f"(oacc[9]), "f"(oacc[13]) : "memory");
                        if (wq == 0 && c == 0) {
                            pml[r_t * 2] = mpage[0];
                            pml[r_t * 2 + 1] = lpage[0];
                        }
                        int r_t_286 = g + 8;
                        asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(part_addr + (unsigned int)((obase + r_t_286 * 128) * 4)), "f"(oacc[2]), "f"(oacc[6]), "f"(oacc[10]), "f"(oacc[14]) : "memory");
                        asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(part_addr + (unsigned int)((obase + r_t_286 * 128 + 4) * 4)), "f"(oacc[3]), "f"(oacc[7]), "f"(oacc[11]), "f"(oacc[15]) : "memory");
                        if (wq == 0 && c == 0) {
                            pml[r_t_286 * 2] = mpage[1];
                            pml[r_t_286 * 2 + 1] = lpage[1];
                        }
                    }
                    if (warp_c == 0) {
                    }
                    asm volatile("barrier.sync 2, 128;" ::: "memory");
                    int i_p = tid_0;
                    if (i_p < 128) {
                        int owner_p = i_p * 4 / 32;
                        uint32_t _mapa_60;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_60) : "r"(recv_o_addr + (unsigned int)((rank_c2 * 32 + i_p * 4 % 32) * 4)), "r"(owner_p));
                        uint32_t _mapa_61;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_61) : "r"(recv_full_addr), "r"(owner_p));
                        asm volatile(
                            "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                            :: "r"(_mapa_60), "r"(__float_as_uint(part[i_p * 4])), "r"(__float_as_uint(part[i_p * 4 + 1])), "r"(__float_as_uint(part[i_p * 4 + 2])), "r"(__float_as_uint(part[i_p * 4 + 3])), "r"(_mapa_61) : "memory");
                    }
                    if (tid_0 < 16) {
                        int q_p = tid_0 * 32 / 128;
                        uint32_t _mapa_62;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_62) : "r"(recv_full_addr), "r"(tid_0));
                        uint32_t _mapa_63;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_63) : "r"(recv_ml_addr + (unsigned int)(rank_c2 * 2 * 4)), "r"(tid_0));
                        asm volatile(
                            "st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];"
                            :: "r"(_mapa_63), "f"(pml[q_p * 2]), "r"(_mapa_62) : "memory");
                        uint32_t _mapa_64;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_64) : "r"(recv_ml_addr + (unsigned int)((rank_c2 * 2 + 1) * 4)), "r"(tid_0));
                        asm volatile(
                            "st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];"
                            :: "r"(_mapa_64), "f"(pml[q_p * 2 + 1]), "r"(_mapa_62) : "memory");
                    }
                }
                if (warp_c < 4) {
                    int el = rank_c2 * 32 + tid_0;
                    if (tid_0 < 32 && el < 512) {
                        int _vec_load_13[1];
                        {
                            uint32_t _scalar_bits_1;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_1) : "l"((const void*)(Epoch + (0))) : "memory");
                            _vec_load_13[0] = (int32_t)_scalar_bits_1;
                        }
                        int epoch_o = _vec_load_13[0];
                        int ordinal_o = ordinal;
                        unsigned int tag_o = ((unsigned int)epoch_o & 67108863) << 6 | (unsigned int)ordinal_o;
                        mbarrier_wait_cluster_hint(recv_full_addr, 0, 10000000);
                        if (warp_c == 0) {
                        }
                        unsigned int mls[32];
                        unsigned int ovs[16];
                        mls[0] = __as_u32(-LOOM_INF);
                        mls[1] = 0;
                        ovs[0] = 0;
                        int u_s = meta[0];
                        if (u_s >= 0) {
                            mls[0] = recv_ml[0];
                            mls[1] = recv_ml[1];
                            ovs[0] = recv_o[tid_0];
                        }
                        mls[2] = __as_u32(-LOOM_INF);
                        mls[3] = 0;
                        ovs[1] = 0;
                        int u_s_0 = meta[1];
                        if (u_s_0 >= 0) {
                            mls[2] = recv_ml[2];
                            mls[3] = recv_ml[3];
                            ovs[1] = recv_o[32 + tid_0];
                        }
                        mls[4] = __as_u32(-LOOM_INF);
                        mls[5] = 0;
                        ovs[2] = 0;
                        int u_s_1 = meta[2];
                        if (u_s_1 >= 0) {
                            mls[4] = recv_ml[4];
                            mls[5] = recv_ml[5];
                            ovs[2] = recv_o[64 + tid_0];
                        }
                        mls[6] = __as_u32(-LOOM_INF);
                        mls[7] = 0;
                        ovs[3] = 0;
                        int u_s_2 = meta[3];
                        if (u_s_2 >= 0) {
                            mls[6] = recv_ml[6];
                            mls[7] = recv_ml[7];
                            ovs[3] = recv_o[96 + tid_0];
                        }
                        mls[8] = __as_u32(-LOOM_INF);
                        mls[9] = 0;
                        ovs[4] = 0;
                        int u_s_3 = meta[4];
                        if (u_s_3 >= 0) {
                            mls[8] = recv_ml[8];
                            mls[9] = recv_ml[9];
                            ovs[4] = recv_o[128 + tid_0];
                        }
                        mls[10] = __as_u32(-LOOM_INF);
                        mls[11] = 0;
                        ovs[5] = 0;
                        int u_s_4 = meta[5];
                        if (u_s_4 >= 0) {
                            mls[10] = recv_ml[10];
                            mls[11] = recv_ml[11];
                            ovs[5] = recv_o[160 + tid_0];
                        }
                        mls[12] = __as_u32(-LOOM_INF);
                        mls[13] = 0;
                        ovs[6] = 0;
                        int u_s_5 = meta[6];
                        if (u_s_5 >= 0) {
                            mls[12] = recv_ml[12];
                            mls[13] = recv_ml[13];
                            ovs[6] = recv_o[192 + tid_0];
                        }
                        mls[14] = __as_u32(-LOOM_INF);
                        mls[15] = 0;
                        ovs[7] = 0;
                        int u_s_6 = meta[7];
                        if (u_s_6 >= 0) {
                            mls[14] = recv_ml[14];
                            mls[15] = recv_ml[15];
                            ovs[7] = recv_o[224 + tid_0];
                        }
                        mls[16] = __as_u32(-LOOM_INF);
                        mls[17] = 0;
                        ovs[8] = 0;
                        int u_s_7 = meta[8];
                        if (u_s_7 >= 0) {
                            mls[16] = recv_ml[16];
                            mls[17] = recv_ml[17];
                            ovs[8] = recv_o[256 + tid_0];
                        }
                        mls[18] = __as_u32(-LOOM_INF);
                        mls[19] = 0;
                        ovs[9] = 0;
                        int u_s_8 = meta[9];
                        if (u_s_8 >= 0) {
                            mls[18] = recv_ml[18];
                            mls[19] = recv_ml[19];
                            ovs[9] = recv_o[288 + tid_0];
                        }
                        mls[20] = __as_u32(-LOOM_INF);
                        mls[21] = 0;
                        ovs[10] = 0;
                        int u_s_9 = meta[10];
                        if (u_s_9 >= 0) {
                            mls[20] = recv_ml[20];
                            mls[21] = recv_ml[21];
                            ovs[10] = recv_o[320 + tid_0];
                        }
                        mls[22] = __as_u32(-LOOM_INF);
                        mls[23] = 0;
                        ovs[11] = 0;
                        int u_s_10 = meta[11];
                        if (u_s_10 >= 0) {
                            mls[22] = recv_ml[22];
                            mls[23] = recv_ml[23];
                            ovs[11] = recv_o[352 + tid_0];
                        }
                        mls[24] = __as_u32(-LOOM_INF);
                        mls[25] = 0;
                        ovs[12] = 0;
                        int u_s_11 = meta[12];
                        if (u_s_11 >= 0) {
                            mls[24] = recv_ml[24];
                            mls[25] = recv_ml[25];
                            ovs[12] = recv_o[384 + tid_0];
                        }
                        mls[26] = __as_u32(-LOOM_INF);
                        mls[27] = 0;
                        ovs[13] = 0;
                        int u_s_12 = meta[13];
                        if (u_s_12 >= 0) {
                            mls[26] = recv_ml[26];
                            mls[27] = recv_ml[27];
                            ovs[13] = recv_o[416 + tid_0];
                        }
                        mls[28] = __as_u32(-LOOM_INF);
                        mls[29] = 0;
                        ovs[14] = 0;
                        int u_s_13 = meta[14];
                        if (u_s_13 >= 0) {
                            mls[28] = recv_ml[28];
                            mls[29] = recv_ml[29];
                            ovs[14] = recv_o[448 + tid_0];
                        }
                        mls[30] = __as_u32(-LOOM_INF);
                        mls[31] = 0;
                        ovs[15] = 0;
                        int u_s_14 = meta[15];
                        if (u_s_14 >= 0) {
                            mls[30] = recv_ml[30];
                            mls[31] = recv_ml[31];
                            ovs[15] = recv_o[480 + tid_0];
                        }
                        float mmax = -LOOM_INF;
                        float _max_184 = max_noftz(mmax, __uint_as_float(mls[0]));
                        mmax = _max_184;
                        float _max_185 = max_noftz(mmax, __uint_as_float(mls[2]));
                        mmax = _max_185;
                        float _max_186 = max_noftz(mmax, __uint_as_float(mls[4]));
                        mmax = _max_186;
                        float _max_187 = max_noftz(mmax, __uint_as_float(mls[6]));
                        mmax = _max_187;
                        float _max_188 = max_noftz(mmax, __uint_as_float(mls[8]));
                        mmax = _max_188;
                        float _max_189 = max_noftz(mmax, __uint_as_float(mls[10]));
                        mmax = _max_189;
                        float _max_190 = max_noftz(mmax, __uint_as_float(mls[12]));
                        mmax = _max_190;
                        float _max_191 = max_noftz(mmax, __uint_as_float(mls[14]));
                        mmax = _max_191;
                        float _max_192 = max_noftz(mmax, __uint_as_float(mls[16]));
                        mmax = _max_192;
                        float _max_193 = max_noftz(mmax, __uint_as_float(mls[18]));
                        mmax = _max_193;
                        float _max_194 = max_noftz(mmax, __uint_as_float(mls[20]));
                        mmax = _max_194;
                        float _max_195 = max_noftz(mmax, __uint_as_float(mls[22]));
                        mmax = _max_195;
                        float _max_196 = max_noftz(mmax, __uint_as_float(mls[24]));
                        mmax = _max_196;
                        float _max_197 = max_noftz(mmax, __uint_as_float(mls[26]));
                        mmax = _max_197;
                        float _max_198 = max_noftz(mmax, __uint_as_float(mls[28]));
                        mmax = _max_198;
                        float _max_199 = max_noftz(mmax, __uint_as_float(mls[30]));
                        mmax = _max_199;
                        float num = 0.0f;
                        float den = 0.0f;
                        if (mmax > -LOOM_INF) {
                            float m_s = __uint_as_float(mls[0]);
                            if (m_s > -LOOM_INF) {
                                float _exp2_16 = approx_exp2(m_s - mmax);
                                float w_s = _exp2_16;
                                num = num + __uint_as_float(ovs[0]) * w_s;
                                den = den + __uint_as_float(mls[1]) * w_s;
                            }
                            float m_s_0 = __uint_as_float(mls[2]);
                            if (m_s_0 > -LOOM_INF) {
                                float _exp2_17 = approx_exp2(m_s_0 - mmax);
                                float w_s_1 = _exp2_17;
                                num = num + __uint_as_float(ovs[1]) * w_s_1;
                                den = den + __uint_as_float(mls[3]) * w_s_1;
                            }
                            float m_s_1 = __uint_as_float(mls[4]);
                            if (m_s_1 > -LOOM_INF) {
                                float _exp2_18 = approx_exp2(m_s_1 - mmax);
                                float w_s_2 = _exp2_18;
                                num = num + __uint_as_float(ovs[2]) * w_s_2;
                                den = den + __uint_as_float(mls[5]) * w_s_2;
                            }
                            float m_s_2 = __uint_as_float(mls[6]);
                            if (m_s_2 > -LOOM_INF) {
                                float _exp2_19 = approx_exp2(m_s_2 - mmax);
                                float w_s_3 = _exp2_19;
                                num = num + __uint_as_float(ovs[3]) * w_s_3;
                                den = den + __uint_as_float(mls[7]) * w_s_3;
                            }
                            float m_s_3 = __uint_as_float(mls[8]);
                            if (m_s_3 > -LOOM_INF) {
                                float _exp2_20 = approx_exp2(m_s_3 - mmax);
                                float w_s_4 = _exp2_20;
                                num = num + __uint_as_float(ovs[4]) * w_s_4;
                                den = den + __uint_as_float(mls[9]) * w_s_4;
                            }
                            float m_s_4 = __uint_as_float(mls[10]);
                            if (m_s_4 > -LOOM_INF) {
                                float _exp2_21 = approx_exp2(m_s_4 - mmax);
                                float w_s_5 = _exp2_21;
                                num = num + __uint_as_float(ovs[5]) * w_s_5;
                                den = den + __uint_as_float(mls[11]) * w_s_5;
                            }
                            float m_s_5 = __uint_as_float(mls[12]);
                            if (m_s_5 > -LOOM_INF) {
                                float _exp2_22 = approx_exp2(m_s_5 - mmax);
                                float w_s_6 = _exp2_22;
                                num = num + __uint_as_float(ovs[6]) * w_s_6;
                                den = den + __uint_as_float(mls[13]) * w_s_6;
                            }
                            float m_s_6 = __uint_as_float(mls[14]);
                            if (m_s_6 > -LOOM_INF) {
                                float _exp2_23 = approx_exp2(m_s_6 - mmax);
                                float w_s_7 = _exp2_23;
                                num = num + __uint_as_float(ovs[7]) * w_s_7;
                                den = den + __uint_as_float(mls[15]) * w_s_7;
                            }
                            float m_s_7 = __uint_as_float(mls[16]);
                            if (m_s_7 > -LOOM_INF) {
                                float _exp2_24 = approx_exp2(m_s_7 - mmax);
                                float w_s_8 = _exp2_24;
                                num = num + __uint_as_float(ovs[8]) * w_s_8;
                                den = den + __uint_as_float(mls[17]) * w_s_8;
                            }
                            float m_s_8 = __uint_as_float(mls[18]);
                            if (m_s_8 > -LOOM_INF) {
                                float _exp2_25 = approx_exp2(m_s_8 - mmax);
                                float w_s_9 = _exp2_25;
                                num = num + __uint_as_float(ovs[9]) * w_s_9;
                                den = den + __uint_as_float(mls[19]) * w_s_9;
                            }
                            float m_s_9 = __uint_as_float(mls[20]);
                            if (m_s_9 > -LOOM_INF) {
                                float _exp2_26 = approx_exp2(m_s_9 - mmax);
                                float w_s_10 = _exp2_26;
                                num = num + __uint_as_float(ovs[10]) * w_s_10;
                                den = den + __uint_as_float(mls[21]) * w_s_10;
                            }
                            float m_s_10 = __uint_as_float(mls[22]);
                            if (m_s_10 > -LOOM_INF) {
                                float _exp2_27 = approx_exp2(m_s_10 - mmax);
                                float w_s_11 = _exp2_27;
                                num = num + __uint_as_float(ovs[11]) * w_s_11;
                                den = den + __uint_as_float(mls[23]) * w_s_11;
                            }
                            float m_s_11 = __uint_as_float(mls[24]);
                            if (m_s_11 > -LOOM_INF) {
                                float _exp2_28 = approx_exp2(m_s_11 - mmax);
                                float w_s_12 = _exp2_28;
                                num = num + __uint_as_float(ovs[12]) * w_s_12;
                                den = den + __uint_as_float(mls[25]) * w_s_12;
                            }
                            float m_s_12 = __uint_as_float(mls[26]);
                            if (m_s_12 > -LOOM_INF) {
                                float _exp2_29 = approx_exp2(m_s_12 - mmax);
                                float w_s_13 = _exp2_29;
                                num = num + __uint_as_float(ovs[13]) * w_s_13;
                                den = den + __uint_as_float(mls[27]) * w_s_13;
                            }
                            float m_s_13 = __uint_as_float(mls[28]);
                            if (m_s_13 > -LOOM_INF) {
                                float _exp2_30 = approx_exp2(m_s_13 - mmax);
                                float w_s_14 = _exp2_30;
                                num = num + __uint_as_float(ovs[14]) * w_s_14;
                                den = den + __uint_as_float(mls[29]) * w_s_14;
                            }
                            float m_s_14 = __uint_as_float(mls[30]);
                            if (m_s_14 > -LOOM_INF) {
                                float _exp2_31 = approx_exp2(m_s_14 - mmax);
                                float w_s_15 = _exp2_31;
                                num = num + __uint_as_float(ovs[15]) * w_s_15;
                                den = den + __uint_as_float(mls[31]) * w_s_15;
                            }
                        }
                        float res = 0.0f;
                        if (den > 0.0f) {
                            float _fdiv_rn_1 = __fdiv_rn(num, den);
                            res = _fdiv_rn_1;
                        }
                        int lane_m = lane;
                        float _shfl_108;
                        asm volatile("shfl.sync.idx.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=f"(_shfl_108) : "f"(res), "r"(lane_m + 1));
                        float res1 = _shfl_108;
                        float _shfl_109;
                        asm volatile("shfl.sync.idx.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=f"(_shfl_109) : "f"(res), "r"(lane_m + 2));
                        float res2 = _shfl_109;
                        float _shfl_110;
                        asm volatile("shfl.sync.idx.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=f"(_shfl_110) : "f"(res), "r"(lane_m + 3));
                        float res3 = _shfl_110;
                        if (lane_m % 4 == 0) {
                            unsigned long long high_m = (unsigned long long)tag_o << 32;
                            __nv_bfloat162 _bf16x2_0 = __float22bfloat162_rn(make_float2(res, res1));
                            unsigned int low_m = __as_u32(_bf16x2_0);
                            __nv_bfloat162 _bf16x2_1 = __float22bfloat162_rn(make_float2(res2, res3));
                            unsigned int up_m = __as_u32(_bf16x2_1);
                            asm volatile("st.relaxed.gpu.global.v2.u64 [%0], {%1, %2};" :: "l"((uint64_t)(OWords + ((row_c * 512 + el) / 2))), "l"((uint64_t)(high_m | (unsigned long long)low_m)), "l"((uint64_t)(high_m | (unsigned long long)up_m)) : "memory");
                        }
                    }
                    asm volatile("barrier.sync 2, 128;" ::: "memory");
                    if (warp_c == 0) {
                    }
                }
                if (warp_c < 4) {
                    asm volatile("barrier.arrive 5, 256;" ::: "memory");
                } else {
                    asm volatile("barrier.sync 5, 256;" ::: "memory");
                }
                if (blockIdx.x >= 64) {
                    int c_q = blockIdx.x - 64;
                    int v4 = tid_0;
                    if (v4 < 512) {
                        float _vec_load_14[4];
                        {
                            unsigned _v4_2_0;
                            unsigned _v4_2_1;
                            unsigned _v4_2_2;
                            unsigned _v4_2_3;
                            asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                                : "=r"(_v4_2_0), "=r"(_v4_2_1), "=r"(_v4_2_2), "=r"(_v4_2_3) : "l"((const void*)(RouteFold + (c_q * 2048 + v4 * 4))) : "memory");
                            _vec_load_14[0 + 0] = __uint_as_float(_v4_2_0);
                            _vec_load_14[0 + 1] = __uint_as_float(_v4_2_1);
                            _vec_load_14[0 + 2] = __uint_as_float(_v4_2_2);
                            _vec_load_14[0 + 3] = __uint_as_float(_v4_2_3);
                        }
                        asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(route_fold_addr + (unsigned int)(v4 * 16)), "f"(_vec_load_14[0]), "f"(_vec_load_14[1]), "f"(_vec_load_14[2]), "f"(_vec_load_14[3]) : "memory");
                    }
                    int v4_0 = tid_0 + 256;
                    if (v4_0 < 512) {
                        float _vec_load_15[4];
                        {
                            unsigned _v4_3_0;
                            unsigned _v4_3_1;
                            unsigned _v4_3_2;
                            unsigned _v4_3_3;
                            asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                                : "=r"(_v4_3_0), "=r"(_v4_3_1), "=r"(_v4_3_2), "=r"(_v4_3_3) : "l"((const void*)(RouteFold + (c_q * 2048 + v4_0 * 4))) : "memory");
                            _vec_load_15[0 + 0] = __uint_as_float(_v4_3_0);
                            _vec_load_15[0 + 1] = __uint_as_float(_v4_3_1);
                            _vec_load_15[0 + 2] = __uint_as_float(_v4_3_2);
                            _vec_load_15[0 + 3] = __uint_as_float(_v4_3_3);
                        }
                        asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(route_fold_addr + (unsigned int)(v4_0 * 16)), "f"(_vec_load_15[0]), "f"(_vec_load_15[1]), "f"(_vec_load_15[2]), "f"(_vec_load_15[3]) : "memory");
                    }
                    int lane_q = lane;
                    int pair_q = warp_c;
                    if (pair_q < 16) {
                        int j_q = pair_q % 4;
                        int e_q = pair_q / 4;
                        float x_lane[12];
                        float g_lane[12];
                        int element_q = j_q * 6144 + rank * 384 + lane_q;
                        unsigned int _vec_load_16[1];
                        {
                            uint32_t _scalar_bits_4;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_4) : "l"((const void*)(Residual + (element_q / 2))) : "memory");
                            _vec_load_16[0] = (unsigned int)_scalar_bits_4;
                        }
                        unsigned int bits_q = _vec_load_16[0] << 16;
                        if (lane_q % 2 != 0) {
                            bits_q = _vec_load_16[0] & 4294901760u;
                        }
                        x_lane[0] = __uint_as_float(bits_q);
                        float _vec_load_17[1];
                        {
                            uint32_t _scalar_bits_5;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_5) : "l"((const void*)(RouteGate + ((c_q * 4 + e_q) * 384 + lane_q))) : "memory");
                            _vec_load_17[0] = __uint_as_float(_scalar_bits_5);
                        }
                        g_lane[0] = _vec_load_17[0];
                        int element_q_0 = j_q * 6144 + rank * 384 + lane_q + 32;
                        unsigned int _vec_load_18[1];
                        {
                            uint32_t _scalar_bits_6;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_6) : "l"((const void*)(Residual + (element_q_0 / 2))) : "memory");
                            _vec_load_18[0] = (unsigned int)_scalar_bits_6;
                        }
                        unsigned int bits_q_1 = _vec_load_18[0] << 16;
                        if (lane_q % 2 != 0) {
                            bits_q_1 = _vec_load_18[0] & 4294901760u;
                        }
                        x_lane[1] = __uint_as_float(bits_q_1);
                        float _vec_load_19[1];
                        {
                            uint32_t _scalar_bits_7;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_7) : "l"((const void*)(RouteGate + ((c_q * 4 + e_q) * 384 + lane_q + 32))) : "memory");
                            _vec_load_19[0] = __uint_as_float(_scalar_bits_7);
                        }
                        g_lane[1] = _vec_load_19[0];
                        int element_q_2 = j_q * 6144 + rank * 384 + lane_q + 64;
                        unsigned int _vec_load_20[1];
                        {
                            uint32_t _scalar_bits_8;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_8) : "l"((const void*)(Residual + (element_q_2 / 2))) : "memory");
                            _vec_load_20[0] = (unsigned int)_scalar_bits_8;
                        }
                        unsigned int bits_q_3 = _vec_load_20[0] << 16;
                        if (lane_q % 2 != 0) {
                            bits_q_3 = _vec_load_20[0] & 4294901760u;
                        }
                        x_lane[2] = __uint_as_float(bits_q_3);
                        float _vec_load_21[1];
                        {
                            uint32_t _scalar_bits_9;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_9) : "l"((const void*)(RouteGate + ((c_q * 4 + e_q) * 384 + lane_q + 64))) : "memory");
                            _vec_load_21[0] = __uint_as_float(_scalar_bits_9);
                        }
                        g_lane[2] = _vec_load_21[0];
                        int element_q_4 = j_q * 6144 + rank * 384 + lane_q + 96;
                        unsigned int _vec_load_22[1];
                        {
                            uint32_t _scalar_bits_10;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_10) : "l"((const void*)(Residual + (element_q_4 / 2))) : "memory");
                            _vec_load_22[0] = (unsigned int)_scalar_bits_10;
                        }
                        unsigned int bits_q_5 = _vec_load_22[0] << 16;
                        if (lane_q % 2 != 0) {
                            bits_q_5 = _vec_load_22[0] & 4294901760u;
                        }
                        x_lane[3] = __uint_as_float(bits_q_5);
                        float _vec_load_23[1];
                        {
                            uint32_t _scalar_bits_11;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_11) : "l"((const void*)(RouteGate + ((c_q * 4 + e_q) * 384 + lane_q + 96))) : "memory");
                            _vec_load_23[0] = __uint_as_float(_scalar_bits_11);
                        }
                        g_lane[3] = _vec_load_23[0];
                        int element_q_6 = j_q * 6144 + rank * 384 + lane_q + 128;
                        unsigned int _vec_load_24[1];
                        {
                            uint32_t _scalar_bits_12;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_12) : "l"((const void*)(Residual + (element_q_6 / 2))) : "memory");
                            _vec_load_24[0] = (unsigned int)_scalar_bits_12;
                        }
                        unsigned int bits_q_7 = _vec_load_24[0] << 16;
                        if (lane_q % 2 != 0) {
                            bits_q_7 = _vec_load_24[0] & 4294901760u;
                        }
                        x_lane[4] = __uint_as_float(bits_q_7);
                        float _vec_load_25[1];
                        {
                            uint32_t _scalar_bits_13;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_13) : "l"((const void*)(RouteGate + ((c_q * 4 + e_q) * 384 + lane_q + 128))) : "memory");
                            _vec_load_25[0] = __uint_as_float(_scalar_bits_13);
                        }
                        g_lane[4] = _vec_load_25[0];
                        int element_q_8 = j_q * 6144 + rank * 384 + lane_q + 160;
                        unsigned int _vec_load_26[1];
                        {
                            uint32_t _scalar_bits_14;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_14) : "l"((const void*)(Residual + (element_q_8 / 2))) : "memory");
                            _vec_load_26[0] = (unsigned int)_scalar_bits_14;
                        }
                        unsigned int bits_q_9 = _vec_load_26[0] << 16;
                        if (lane_q % 2 != 0) {
                            bits_q_9 = _vec_load_26[0] & 4294901760u;
                        }
                        x_lane[5] = __uint_as_float(bits_q_9);
                        float _vec_load_27[1];
                        {
                            uint32_t _scalar_bits_15;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_15) : "l"((const void*)(RouteGate + ((c_q * 4 + e_q) * 384 + lane_q + 160))) : "memory");
                            _vec_load_27[0] = __uint_as_float(_scalar_bits_15);
                        }
                        g_lane[5] = _vec_load_27[0];
                        int element_q_10 = j_q * 6144 + rank * 384 + lane_q + 192;
                        unsigned int _vec_load_28[1];
                        {
                            uint32_t _scalar_bits_16;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_16) : "l"((const void*)(Residual + (element_q_10 / 2))) : "memory");
                            _vec_load_28[0] = (unsigned int)_scalar_bits_16;
                        }
                        unsigned int bits_q_11 = _vec_load_28[0] << 16;
                        if (lane_q % 2 != 0) {
                            bits_q_11 = _vec_load_28[0] & 4294901760u;
                        }
                        x_lane[6] = __uint_as_float(bits_q_11);
                        float _vec_load_29[1];
                        {
                            uint32_t _scalar_bits_17;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_17) : "l"((const void*)(RouteGate + ((c_q * 4 + e_q) * 384 + lane_q + 192))) : "memory");
                            _vec_load_29[0] = __uint_as_float(_scalar_bits_17);
                        }
                        g_lane[6] = _vec_load_29[0];
                        int element_q_12 = j_q * 6144 + rank * 384 + lane_q + 224;
                        unsigned int _vec_load_30[1];
                        {
                            uint32_t _scalar_bits_18;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_18) : "l"((const void*)(Residual + (element_q_12 / 2))) : "memory");
                            _vec_load_30[0] = (unsigned int)_scalar_bits_18;
                        }
                        unsigned int bits_q_13 = _vec_load_30[0] << 16;
                        if (lane_q % 2 != 0) {
                            bits_q_13 = _vec_load_30[0] & 4294901760u;
                        }
                        x_lane[7] = __uint_as_float(bits_q_13);
                        float _vec_load_31[1];
                        {
                            uint32_t _scalar_bits_19;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_19) : "l"((const void*)(RouteGate + ((c_q * 4 + e_q) * 384 + lane_q + 224))) : "memory");
                            _vec_load_31[0] = __uint_as_float(_scalar_bits_19);
                        }
                        g_lane[7] = _vec_load_31[0];
                        int element_q_14 = j_q * 6144 + rank * 384 + lane_q + 256;
                        unsigned int _vec_load_32[1];
                        {
                            uint32_t _scalar_bits_20;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_20) : "l"((const void*)(Residual + (element_q_14 / 2))) : "memory");
                            _vec_load_32[0] = (unsigned int)_scalar_bits_20;
                        }
                        unsigned int bits_q_15 = _vec_load_32[0] << 16;
                        if (lane_q % 2 != 0) {
                            bits_q_15 = _vec_load_32[0] & 4294901760u;
                        }
                        x_lane[8] = __uint_as_float(bits_q_15);
                        float _vec_load_33[1];
                        {
                            uint32_t _scalar_bits_21;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_21) : "l"((const void*)(RouteGate + ((c_q * 4 + e_q) * 384 + lane_q + 256))) : "memory");
                            _vec_load_33[0] = __uint_as_float(_scalar_bits_21);
                        }
                        g_lane[8] = _vec_load_33[0];
                        int element_q_16 = j_q * 6144 + rank * 384 + lane_q + 288;
                        unsigned int _vec_load_34[1];
                        {
                            uint32_t _scalar_bits_22;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_22) : "l"((const void*)(Residual + (element_q_16 / 2))) : "memory");
                            _vec_load_34[0] = (unsigned int)_scalar_bits_22;
                        }
                        unsigned int bits_q_17 = _vec_load_34[0] << 16;
                        if (lane_q % 2 != 0) {
                            bits_q_17 = _vec_load_34[0] & 4294901760u;
                        }
                        x_lane[9] = __uint_as_float(bits_q_17);
                        float _vec_load_35[1];
                        {
                            uint32_t _scalar_bits_23;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_23) : "l"((const void*)(RouteGate + ((c_q * 4 + e_q) * 384 + lane_q + 288))) : "memory");
                            _vec_load_35[0] = __uint_as_float(_scalar_bits_23);
                        }
                        g_lane[9] = _vec_load_35[0];
                        int element_q_18 = j_q * 6144 + rank * 384 + lane_q + 320;
                        unsigned int _vec_load_36[1];
                        {
                            uint32_t _scalar_bits_24;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_24) : "l"((const void*)(Residual + (element_q_18 / 2))) : "memory");
                            _vec_load_36[0] = (unsigned int)_scalar_bits_24;
                        }
                        unsigned int bits_q_19 = _vec_load_36[0] << 16;
                        if (lane_q % 2 != 0) {
                            bits_q_19 = _vec_load_36[0] & 4294901760u;
                        }
                        x_lane[10] = __uint_as_float(bits_q_19);
                        float _vec_load_37[1];
                        {
                            uint32_t _scalar_bits_25;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_25) : "l"((const void*)(RouteGate + ((c_q * 4 + e_q) * 384 + lane_q + 320))) : "memory");
                            _vec_load_37[0] = __uint_as_float(_scalar_bits_25);
                        }
                        g_lane[10] = _vec_load_37[0];
                        int element_q_20 = j_q * 6144 + rank * 384 + lane_q + 352;
                        unsigned int _vec_load_38[1];
                        {
                            uint32_t _scalar_bits_26;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_26) : "l"((const void*)(Residual + (element_q_20 / 2))) : "memory");
                            _vec_load_38[0] = (unsigned int)_scalar_bits_26;
                        }
                        unsigned int bits_q_21 = _vec_load_38[0] << 16;
                        if (lane_q % 2 != 0) {
                            bits_q_21 = _vec_load_38[0] & 4294901760u;
                        }
                        x_lane[11] = __uint_as_float(bits_q_21);
                        float _vec_load_39[1];
                        {
                            uint32_t _scalar_bits_27;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_27) : "l"((const void*)(RouteGate + ((c_q * 4 + e_q) * 384 + lane_q + 352))) : "memory");
                            _vec_load_39[0] = __uint_as_float(_scalar_bits_27);
                        }
                        g_lane[11] = _vec_load_39[0];
                        float acc = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 12; i++) {
                            float _fma_140 = __fmaf_rn(x_lane[i], g_lane[i], acc);
                            acc = _fma_140;
                        }
                        float _shfl_xor_18 = __shfl_xor_sync(0xFFFFFFFF, acc, 16);
                        acc = acc + _shfl_xor_18;
                        float _shfl_xor_19 = __shfl_xor_sync(0xFFFFFFFF, acc, 8);
                        acc = acc + _shfl_xor_19;
                        float _shfl_xor_20 = __shfl_xor_sync(0xFFFFFFFF, acc, 4);
                        acc = acc + _shfl_xor_20;
                        float _shfl_xor_21 = __shfl_xor_sync(0xFFFFFFFF, acc, 2);
                        acc = acc + _shfl_xor_21;
                        float _shfl_xor_22 = __shfl_xor_sync(0xFFFFFFFF, acc, 1);
                        acc = acc + _shfl_xor_22;
                        if (lane_q == 0) {
                            route_q[j_q * 4 + e_q] = acc;
                        }
                    }
                    int pair_q_1 = warp_c + 8;
                    if (pair_q_1 < 16) {
                        int j_q_1 = pair_q_1 % 4;
                        int e_q_1 = pair_q_1 / 4;
                        float x_lane_1[12];
                        float g_lane_1[12];
                        int element_q_1 = j_q_1 * 6144 + rank * 384 + lane_q;
                        unsigned int _vec_load_40[1];
                        {
                            uint32_t _scalar_bits_28;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_28) : "l"((const void*)(Residual + (element_q_1 / 2))) : "memory");
                            _vec_load_40[0] = (unsigned int)_scalar_bits_28;
                        }
                        unsigned int bits_q_2 = _vec_load_40[0] << 16;
                        if (lane_q % 2 != 0) {
                            bits_q_2 = _vec_load_40[0] & 4294901760u;
                        }
                        x_lane_1[0] = __uint_as_float(bits_q_2);
                        float _vec_load_41[1];
                        {
                            uint32_t _scalar_bits_29;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_29) : "l"((const void*)(RouteGate + ((c_q * 4 + e_q_1) * 384 + lane_q))) : "memory");
                            _vec_load_41[0] = __uint_as_float(_scalar_bits_29);
                        }
                        g_lane_1[0] = _vec_load_41[0];
                        int element_q_0_1 = j_q_1 * 6144 + rank * 384 + lane_q + 32;
                        unsigned int _vec_load_42[1];
                        {
                            uint32_t _scalar_bits_30;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_30) : "l"((const void*)(Residual + (element_q_0_1 / 2))) : "memory");
                            _vec_load_42[0] = (unsigned int)_scalar_bits_30;
                        }
                        unsigned int bits_q_1_1 = _vec_load_42[0] << 16;
                        if (lane_q % 2 != 0) {
                            bits_q_1_1 = _vec_load_42[0] & 4294901760u;
                        }
                        x_lane_1[1] = __uint_as_float(bits_q_1_1);
                        float _vec_load_43[1];
                        {
                            uint32_t _scalar_bits_31;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_31) : "l"((const void*)(RouteGate + ((c_q * 4 + e_q_1) * 384 + lane_q + 32))) : "memory");
                            _vec_load_43[0] = __uint_as_float(_scalar_bits_31);
                        }
                        g_lane_1[1] = _vec_load_43[0];
                        int element_q_2_1 = j_q_1 * 6144 + rank * 384 + lane_q + 64;
                        unsigned int _vec_load_44[1];
                        {
                            uint32_t _scalar_bits_32;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_32) : "l"((const void*)(Residual + (element_q_2_1 / 2))) : "memory");
                            _vec_load_44[0] = (unsigned int)_scalar_bits_32;
                        }
                        unsigned int bits_q_3_1 = _vec_load_44[0] << 16;
                        if (lane_q % 2 != 0) {
                            bits_q_3_1 = _vec_load_44[0] & 4294901760u;
                        }
                        x_lane_1[2] = __uint_as_float(bits_q_3_1);
                        float _vec_load_45[1];
                        {
                            uint32_t _scalar_bits_33;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_33) : "l"((const void*)(RouteGate + ((c_q * 4 + e_q_1) * 384 + lane_q + 64))) : "memory");
                            _vec_load_45[0] = __uint_as_float(_scalar_bits_33);
                        }
                        g_lane_1[2] = _vec_load_45[0];
                        int element_q_4_1 = j_q_1 * 6144 + rank * 384 + lane_q + 96;
                        unsigned int _vec_load_46[1];
                        {
                            uint32_t _scalar_bits_34;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_34) : "l"((const void*)(Residual + (element_q_4_1 / 2))) : "memory");
                            _vec_load_46[0] = (unsigned int)_scalar_bits_34;
                        }
                        unsigned int bits_q_5_1 = _vec_load_46[0] << 16;
                        if (lane_q % 2 != 0) {
                            bits_q_5_1 = _vec_load_46[0] & 4294901760u;
                        }
                        x_lane_1[3] = __uint_as_float(bits_q_5_1);
                        float _vec_load_47[1];
                        {
                            uint32_t _scalar_bits_35;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_35) : "l"((const void*)(RouteGate + ((c_q * 4 + e_q_1) * 384 + lane_q + 96))) : "memory");
                            _vec_load_47[0] = __uint_as_float(_scalar_bits_35);
                        }
                        g_lane_1[3] = _vec_load_47[0];
                        int element_q_6_1 = j_q_1 * 6144 + rank * 384 + lane_q + 128;
                        unsigned int _vec_load_48[1];
                        {
                            uint32_t _scalar_bits_36;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_36) : "l"((const void*)(Residual + (element_q_6_1 / 2))) : "memory");
                            _vec_load_48[0] = (unsigned int)_scalar_bits_36;
                        }
                        unsigned int bits_q_7_1 = _vec_load_48[0] << 16;
                        if (lane_q % 2 != 0) {
                            bits_q_7_1 = _vec_load_48[0] & 4294901760u;
                        }
                        x_lane_1[4] = __uint_as_float(bits_q_7_1);
                        float _vec_load_49[1];
                        {
                            uint32_t _scalar_bits_37;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_37) : "l"((const void*)(RouteGate + ((c_q * 4 + e_q_1) * 384 + lane_q + 128))) : "memory");
                            _vec_load_49[0] = __uint_as_float(_scalar_bits_37);
                        }
                        g_lane_1[4] = _vec_load_49[0];
                        int element_q_8_1 = j_q_1 * 6144 + rank * 384 + lane_q + 160;
                        unsigned int _vec_load_50[1];
                        {
                            uint32_t _scalar_bits_38;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_38) : "l"((const void*)(Residual + (element_q_8_1 / 2))) : "memory");
                            _vec_load_50[0] = (unsigned int)_scalar_bits_38;
                        }
                        unsigned int bits_q_9_1 = _vec_load_50[0] << 16;
                        if (lane_q % 2 != 0) {
                            bits_q_9_1 = _vec_load_50[0] & 4294901760u;
                        }
                        x_lane_1[5] = __uint_as_float(bits_q_9_1);
                        float _vec_load_51[1];
                        {
                            uint32_t _scalar_bits_39;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_39) : "l"((const void*)(RouteGate + ((c_q * 4 + e_q_1) * 384 + lane_q + 160))) : "memory");
                            _vec_load_51[0] = __uint_as_float(_scalar_bits_39);
                        }
                        g_lane_1[5] = _vec_load_51[0];
                        int element_q_10_1 = j_q_1 * 6144 + rank * 384 + lane_q + 192;
                        unsigned int _vec_load_52[1];
                        {
                            uint32_t _scalar_bits_40;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_40) : "l"((const void*)(Residual + (element_q_10_1 / 2))) : "memory");
                            _vec_load_52[0] = (unsigned int)_scalar_bits_40;
                        }
                        unsigned int bits_q_11_1 = _vec_load_52[0] << 16;
                        if (lane_q % 2 != 0) {
                            bits_q_11_1 = _vec_load_52[0] & 4294901760u;
                        }
                        x_lane_1[6] = __uint_as_float(bits_q_11_1);
                        float _vec_load_53[1];
                        {
                            uint32_t _scalar_bits_41;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_41) : "l"((const void*)(RouteGate + ((c_q * 4 + e_q_1) * 384 + lane_q + 192))) : "memory");
                            _vec_load_53[0] = __uint_as_float(_scalar_bits_41);
                        }
                        g_lane_1[6] = _vec_load_53[0];
                        int element_q_12_1 = j_q_1 * 6144 + rank * 384 + lane_q + 224;
                        unsigned int _vec_load_54[1];
                        {
                            uint32_t _scalar_bits_42;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_42) : "l"((const void*)(Residual + (element_q_12_1 / 2))) : "memory");
                            _vec_load_54[0] = (unsigned int)_scalar_bits_42;
                        }
                        unsigned int bits_q_13_1 = _vec_load_54[0] << 16;
                        if (lane_q % 2 != 0) {
                            bits_q_13_1 = _vec_load_54[0] & 4294901760u;
                        }
                        x_lane_1[7] = __uint_as_float(bits_q_13_1);
                        float _vec_load_55[1];
                        {
                            uint32_t _scalar_bits_43;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_43) : "l"((const void*)(RouteGate + ((c_q * 4 + e_q_1) * 384 + lane_q + 224))) : "memory");
                            _vec_load_55[0] = __uint_as_float(_scalar_bits_43);
                        }
                        g_lane_1[7] = _vec_load_55[0];
                        int element_q_14_1 = j_q_1 * 6144 + rank * 384 + lane_q + 256;
                        unsigned int _vec_load_56[1];
                        {
                            uint32_t _scalar_bits_44;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_44) : "l"((const void*)(Residual + (element_q_14_1 / 2))) : "memory");
                            _vec_load_56[0] = (unsigned int)_scalar_bits_44;
                        }
                        unsigned int bits_q_15_1 = _vec_load_56[0] << 16;
                        if (lane_q % 2 != 0) {
                            bits_q_15_1 = _vec_load_56[0] & 4294901760u;
                        }
                        x_lane_1[8] = __uint_as_float(bits_q_15_1);
                        float _vec_load_57[1];
                        {
                            uint32_t _scalar_bits_45;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_45) : "l"((const void*)(RouteGate + ((c_q * 4 + e_q_1) * 384 + lane_q + 256))) : "memory");
                            _vec_load_57[0] = __uint_as_float(_scalar_bits_45);
                        }
                        g_lane_1[8] = _vec_load_57[0];
                        int element_q_16_1 = j_q_1 * 6144 + rank * 384 + lane_q + 288;
                        unsigned int _vec_load_58[1];
                        {
                            uint32_t _scalar_bits_46;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_46) : "l"((const void*)(Residual + (element_q_16_1 / 2))) : "memory");
                            _vec_load_58[0] = (unsigned int)_scalar_bits_46;
                        }
                        unsigned int bits_q_17_1 = _vec_load_58[0] << 16;
                        if (lane_q % 2 != 0) {
                            bits_q_17_1 = _vec_load_58[0] & 4294901760u;
                        }
                        x_lane_1[9] = __uint_as_float(bits_q_17_1);
                        float _vec_load_59[1];
                        {
                            uint32_t _scalar_bits_47;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_47) : "l"((const void*)(RouteGate + ((c_q * 4 + e_q_1) * 384 + lane_q + 288))) : "memory");
                            _vec_load_59[0] = __uint_as_float(_scalar_bits_47);
                        }
                        g_lane_1[9] = _vec_load_59[0];
                        int element_q_18_1 = j_q_1 * 6144 + rank * 384 + lane_q + 320;
                        unsigned int _vec_load_60[1];
                        {
                            uint32_t _scalar_bits_48;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_48) : "l"((const void*)(Residual + (element_q_18_1 / 2))) : "memory");
                            _vec_load_60[0] = (unsigned int)_scalar_bits_48;
                        }
                        unsigned int bits_q_19_1 = _vec_load_60[0] << 16;
                        if (lane_q % 2 != 0) {
                            bits_q_19_1 = _vec_load_60[0] & 4294901760u;
                        }
                        x_lane_1[10] = __uint_as_float(bits_q_19_1);
                        float _vec_load_61[1];
                        {
                            uint32_t _scalar_bits_49;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_49) : "l"((const void*)(RouteGate + ((c_q * 4 + e_q_1) * 384 + lane_q + 320))) : "memory");
                            _vec_load_61[0] = __uint_as_float(_scalar_bits_49);
                        }
                        g_lane_1[10] = _vec_load_61[0];
                        int element_q_20_1 = j_q_1 * 6144 + rank * 384 + lane_q + 352;
                        unsigned int _vec_load_62[1];
                        {
                            uint32_t _scalar_bits_50;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_50) : "l"((const void*)(Residual + (element_q_20_1 / 2))) : "memory");
                            _vec_load_62[0] = (unsigned int)_scalar_bits_50;
                        }
                        unsigned int bits_q_21_1 = _vec_load_62[0] << 16;
                        if (lane_q % 2 != 0) {
                            bits_q_21_1 = _vec_load_62[0] & 4294901760u;
                        }
                        x_lane_1[11] = __uint_as_float(bits_q_21_1);
                        float _vec_load_63[1];
                        {
                            uint32_t _scalar_bits_51;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_51) : "l"((const void*)(RouteGate + ((c_q * 4 + e_q_1) * 384 + lane_q + 352))) : "memory");
                            _vec_load_63[0] = __uint_as_float(_scalar_bits_51);
                        }
                        g_lane_1[11] = _vec_load_63[0];
                        float acc_1 = 0.0f;
                        #pragma unroll
                        for (int i_1 = 0; i_1 < 12; i_1++) {
                            float _fma_141 = __fmaf_rn(x_lane_1[i_1], g_lane_1[i_1], acc_1);
                            acc_1 = _fma_141;
                        }
                        float _shfl_xor_23 = __shfl_xor_sync(0xFFFFFFFF, acc_1, 16);
                        acc_1 = acc_1 + _shfl_xor_23;
                        float _shfl_xor_24 = __shfl_xor_sync(0xFFFFFFFF, acc_1, 8);
                        acc_1 = acc_1 + _shfl_xor_24;
                        float _shfl_xor_25 = __shfl_xor_sync(0xFFFFFFFF, acc_1, 4);
                        acc_1 = acc_1 + _shfl_xor_25;
                        float _shfl_xor_26 = __shfl_xor_sync(0xFFFFFFFF, acc_1, 2);
                        acc_1 = acc_1 + _shfl_xor_26;
                        float _shfl_xor_27 = __shfl_xor_sync(0xFFFFFFFF, acc_1, 1);
                        acc_1 = acc_1 + _shfl_xor_27;
                        if (lane_q == 0) {
                            route_q[j_q_1 * 4 + e_q_1] = acc_1;
                        }
                    }
                }
                asm volatile("griddepcontrol.wait;" ::: "memory");
                asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
                if (warp_c == 0) {
                }
                int _vec_load_64[1];
                {
                    uint32_t _scalar_bits_52;
                    asm volatile("ld.global.cg.b32 %0, [%1];"
                        : "=r"(_scalar_bits_52) : "l"((const void*)(Epoch + (0))) : "memory");
                    _vec_load_64[0] = (int32_t)_scalar_bits_52;
                }
                int epoch_o_1 = _vec_load_64[0];
                int ordinal_o_1 = ordinal;
                unsigned int tag_o_1 = ((unsigned int)epoch_o_1 & 67108863) << 6 | (unsigned int)ordinal_o_1;
                int lane_44 = lane;
                int i_2 = tid_0;
                unsigned int words[4];
                words[0] = 0;
                words[1] = 0;
                words[2] = 0;
                words[3] = 0;
                int word_q = (i_2 / 64 * 512 + i_2 % 64 * 8) / 2;
                unsigned int pending_q = 0;
                if (i_2 < 256) {
                    pending_q = 3;
                }
                unsigned long long got_q[4];
                got_q[0] = 0;
                got_q[1] = 0;
                got_q[2] = 0;
                got_q[3] = 0;
                for (int _poll = 0; _poll < 1; _poll += 0) {
                    if ((pending_q & 1) != 0) {
                        uint64_t pair_load_0, pair_load_1;
                        asm volatile("ld.relaxed.gpu.global.v2.u64 {%0, %1}, [%2];" : "=l"(pair_load_0), "=l"(pair_load_1) : "l"((uint64_t)(OWords + word_q)) : "memory");
                        got_q[0] = pair_load_0;
                        got_q[1] = pair_load_1;
                    }
                    if ((pending_q & 2) != 0) {
                        uint64_t pair_load_0_1, pair_load_1_1;
                        asm volatile("ld.relaxed.gpu.global.v2.u64 {%0, %1}, [%2];" : "=l"(pair_load_0_1), "=l"(pair_load_1_1) : "l"((uint64_t)(OWords + (word_q + 2))) : "memory");
                        got_q[2] = pair_load_0_1;
                        got_q[3] = pair_load_1_1;
                    }
                    if ((pending_q & 1) != 0) {
                        if ((unsigned int)(got_q[0] >> 32) == tag_o_1 && (unsigned int)(got_q[1] >> 32) == tag_o_1) {
                            pending_q = pending_q ^ 1;
                        }
                    }
                    if ((pending_q & 2) != 0) {
                        if ((unsigned int)(got_q[2] >> 32) == tag_o_1 && (unsigned int)(got_q[3] >> 32) == tag_o_1) {
                            pending_q = pending_q ^ 2;
                        }
                    }
                    int _vote_10 = __any_sync(0xFFFFFFFF, pending_q != 0);
                    if (_vote_10 == 0) {
                        break;
                    }
                }
                words[0] = (unsigned int)got_q[0];
                words[1] = (unsigned int)got_q[1];
                words[2] = (unsigned int)got_q[2];
                words[3] = (unsigned int)got_q[3];
                float low_1 = __uint_as_float(words[0] << 16);
                float high_1 = __uint_as_float(words[0] & 4294901760u);
                float low_45 = __uint_as_float(words[1] << 16);
                float high_46 = __uint_as_float(words[1] & 4294901760u);
                float low_47 = __uint_as_float(words[2] << 16);
                float high_48 = __uint_as_float(words[2] & 4294901760u);
                float low_49 = __uint_as_float(words[3] << 16);
                float high_50 = __uint_as_float(words[3] & 4294901760u);
                float _fabs_0 = fabsf(low_1);
                float amax = _fabs_0;
                float _fabs_1 = fabsf(high_1);
                float _max_200 = max_noftz(amax, _fabs_1);
                amax = _max_200;
                float _fabs_2 = fabsf(low_45);
                float _max_201 = max_noftz(amax, _fabs_2);
                amax = _max_201;
                float _fabs_3 = fabsf(high_46);
                float _max_202 = max_noftz(amax, _fabs_3);
                amax = _max_202;
                float _fabs_4 = fabsf(low_47);
                float _max_203 = max_noftz(amax, _fabs_4);
                amax = _max_203;
                float _fabs_5 = fabsf(high_48);
                float _max_204 = max_noftz(amax, _fabs_5);
                amax = _max_204;
                float _fabs_6 = fabsf(low_49);
                float _max_205 = max_noftz(amax, _fabs_6);
                amax = _max_205;
                float _fabs_7 = fabsf(high_50);
                float _max_206 = max_noftz(amax, _fabs_7);
                amax = _max_206;
                float _shfl_xor_28 = __shfl_xor_sync(0xFFFFFFFF, amax, 1);
                float _max_207 = max_noftz(amax, _shfl_xor_28);
                amax = _max_207;
                float _shfl_xor_29 = __shfl_xor_sync(0xFFFFFFFF, amax, 2);
                float _max_208 = max_noftz(amax, _shfl_xor_29);
                amax = _max_208;
                unsigned int bits_51 = __as_u32(amax * 0.0022321429569274187f);
                unsigned int exponent = bits_51 >> 23 & 255;
                unsigned int mantissa = bits_51 & 8388607;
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
                float _min_156 = fminf(low_1 * inv, 448.0f);
                float _max_209 = max_noftz(_min_156, -448.0f);
                float sa = _max_209;
                float _min_157 = fminf(high_1 * inv, 448.0f);
                float _max_210 = max_noftz(_min_157, -448.0f);
                float sb = _max_210;
                uint16_t _e4m3x2_f32_168;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_168) : "f"(sb), "f"(sa));
                unsigned int word = (unsigned int)_e4m3x2_f32_168;
                float _min_158 = fminf(low_45 * inv, 448.0f);
                float _max_211 = max_noftz(_min_158, -448.0f);
                float sa_52 = _max_211;
                float _min_159 = fminf(high_46 * inv, 448.0f);
                float _max_212 = max_noftz(_min_159, -448.0f);
                float sb_53 = _max_212;
                uint16_t _e4m3x2_f32_169;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_169) : "f"(sb_53), "f"(sa_52));
                unsigned int word_54 = (unsigned int)_e4m3x2_f32_169;
                float _min_160 = fminf(low_47 * inv, 448.0f);
                float _max_213 = max_noftz(_min_160, -448.0f);
                float sa_55 = _max_213;
                float _min_161 = fminf(high_48 * inv, 448.0f);
                float _max_214 = max_noftz(_min_161, -448.0f);
                float sb_56 = _max_214;
                uint16_t _e4m3x2_f32_170;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_170) : "f"(sb_56), "f"(sa_55));
                unsigned int word_57 = (unsigned int)_e4m3x2_f32_170;
                float _min_162 = fminf(low_49 * inv, 448.0f);
                float _max_215 = max_noftz(_min_162, -448.0f);
                float sa_58 = _max_215;
                float _min_163 = fminf(high_50 * inv, 448.0f);
                float _max_216 = max_noftz(_min_163, -448.0f);
                float sb_59 = _max_216;
                uint16_t _e4m3x2_f32_171;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_171) : "f"(sb_59), "f"(sa_58));
                unsigned int word_60 = (unsigned int)_e4m3x2_f32_171;
                if (i_2 < 256) {
                    int row = i_2 / 64;
                    int group_1 = i_2 % 64;
                    int base = (row * 528 + group_1 * 8) / 4;
                    codes32[base] = word | word_54 << 16;
                    codes32[base + 1] = word_57 | word_60 << 16;
                    if (lane_44 % 4 == 0) {
                        unsigned int bits_0_8 = result << 23;
                        if (result == 0) {
                            bits_0_8 = 4194304;
                        }
                        float value_8 = __uint_as_float(bits_0_8);
                        x_scales[row * 16 + group_1 / 4] = value_8;
                    }
                }
                asm volatile("barrier.sync 3, 256;" ::: "memory");
                if (warp_c == 0) {
                }
                mbarrier_wait(weights_full_addr, 0);
                if (warp_c == 0) {
                }
                int lane_61 = lane;
                int g_1 = lane_61 / 4;
                int t_8 = lane_61 % 4;
                int matrix_row = lane_61 % 8 + 8 * (lane_61 / 8 % 2);
                int matrix_half = lane_61 / 16;
                float d[32];
                int tile = warp_c / 4;
                int column = 32 * (warp_c % 4) + 16 * matrix_half;
                int r = tile * 16 + matrix_row;
                unsigned int a[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                    : "r"(w_tiles_addr + (unsigned int)(column / 128 * 8192) + (unsigned int)(r * 128) + (unsigned int)((column % 128 / 16 ^ r % 8) * 16))
                    : "memory");
                unsigned int b[2];
                b[0] = 0;
                b[1] = 0;
                if (g_1 < 4) {
                    int word_0 = (g_1 * 528 + 32 * (warp_c % 4) + 4 * t_8) / 4;
                    b[0] = codes32[word_0];
                    b[1] = codes32[word_0 + 4];
                }
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                int column_62 = 32 * (warp_c % 4 + 4) + 16 * matrix_half;
                int r_63 = tile * 16 + matrix_row;
                unsigned int a_64[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a_64[0]), "=r"(a_64[1]), "=r"(a_64[2]), "=r"(a_64[3])
                    : "r"(w_tiles_addr + (unsigned int)(column_62 / 128 * 8192) + (unsigned int)(r_63 * 128) + (unsigned int)((column_62 % 128 / 16 ^ r_63 % 8) * 16))
                    : "memory");
                unsigned int b_65[2];
                b_65[0] = 0;
                b_65[1] = 0;
                if (g_1 < 4) {
                    int word_0_1 = (g_1 * 528 + 32 * (warp_c % 4 + 4) + 4 * t_8) / 4;
                    b_65[0] = codes32[word_0_1];
                    b_65[1] = codes32[word_0_1 + 4];
                }
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(d[4]), "=f"(d[(4) + 1]), "=f"(d[(4) + 2]), "=f"(d[(4) + 3])
                    : "r"(a_64[0]), "r"(a_64[1]), "r"(a_64[2]), "r"(a_64[3]), "r"(b_65[0]), "r"(b_65[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                int column_66 = 32 * (warp_c % 4 + 8) + 16 * matrix_half;
                int r_67 = tile * 16 + matrix_row;
                unsigned int a_68[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a_68[0]), "=r"(a_68[1]), "=r"(a_68[2]), "=r"(a_68[3])
                    : "r"(w_tiles_addr + (unsigned int)(column_66 / 128 * 8192) + (unsigned int)(r_67 * 128) + (unsigned int)((column_66 % 128 / 16 ^ r_67 % 8) * 16))
                    : "memory");
                unsigned int b_69[2];
                b_69[0] = 0;
                b_69[1] = 0;
                if (g_1 < 4) {
                    int word_0_2 = (g_1 * 528 + 32 * (warp_c % 4 + 8) + 4 * t_8) / 4;
                    b_69[0] = codes32[word_0_2];
                    b_69[1] = codes32[word_0_2 + 4];
                }
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(d[8]), "=f"(d[(8) + 1]), "=f"(d[(8) + 2]), "=f"(d[(8) + 3])
                    : "r"(a_68[0]), "r"(a_68[1]), "r"(a_68[2]), "r"(a_68[3]), "r"(b_69[0]), "r"(b_69[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                int column_70 = 32 * (warp_c % 4 + 12) + 16 * matrix_half;
                int r_71 = tile * 16 + matrix_row;
                unsigned int a_72[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a_72[0]), "=r"(a_72[1]), "=r"(a_72[2]), "=r"(a_72[3])
                    : "r"(w_tiles_addr + (unsigned int)(column_70 / 128 * 8192) + (unsigned int)(r_71 * 128) + (unsigned int)((column_70 % 128 / 16 ^ r_71 % 8) * 16))
                    : "memory");
                unsigned int b_73[2];
                b_73[0] = 0;
                b_73[1] = 0;
                if (g_1 < 4) {
                    int word_0_3 = (g_1 * 528 + 32 * (warp_c % 4 + 12) + 4 * t_8) / 4;
                    b_73[0] = codes32[word_0_3];
                    b_73[1] = codes32[word_0_3 + 4];
                }
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(d[12]), "=f"(d[(12) + 1]), "=f"(d[(12) + 2]), "=f"(d[(12) + 3])
                    : "r"(a_72[0]), "r"(a_72[1]), "r"(a_72[2]), "r"(a_72[3]), "r"(b_73[0]), "r"(b_73[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                int tile_74 = warp_c / 4 + 2;
                int column_75 = 32 * (warp_c % 4) + 16 * matrix_half;
                int r_76 = tile_74 * 16 + matrix_row;
                unsigned int a_77[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a_77[0]), "=r"(a_77[1]), "=r"(a_77[2]), "=r"(a_77[3])
                    : "r"(w_tiles_addr + (unsigned int)(column_75 / 128 * 8192) + (unsigned int)(r_76 * 128) + (unsigned int)((column_75 % 128 / 16 ^ r_76 % 8) * 16))
                    : "memory");
                unsigned int b_78[2];
                b_78[0] = 0;
                b_78[1] = 0;
                if (g_1 < 4) {
                    int word_0_4 = (g_1 * 528 + 32 * (warp_c % 4) + 4 * t_8) / 4;
                    b_78[0] = codes32[word_0_4];
                    b_78[1] = codes32[word_0_4 + 4];
                }
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(d[16]), "=f"(d[(16) + 1]), "=f"(d[(16) + 2]), "=f"(d[(16) + 3])
                    : "r"(a_77[0]), "r"(a_77[1]), "r"(a_77[2]), "r"(a_77[3]), "r"(b_78[0]), "r"(b_78[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                int column_79 = 32 * (warp_c % 4 + 4) + 16 * matrix_half;
                int r_80 = tile_74 * 16 + matrix_row;
                unsigned int a_81[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a_81[0]), "=r"(a_81[1]), "=r"(a_81[2]), "=r"(a_81[3])
                    : "r"(w_tiles_addr + (unsigned int)(column_79 / 128 * 8192) + (unsigned int)(r_80 * 128) + (unsigned int)((column_79 % 128 / 16 ^ r_80 % 8) * 16))
                    : "memory");
                unsigned int b_82[2];
                b_82[0] = 0;
                b_82[1] = 0;
                if (g_1 < 4) {
                    int word_0_5 = (g_1 * 528 + 32 * (warp_c % 4 + 4) + 4 * t_8) / 4;
                    b_82[0] = codes32[word_0_5];
                    b_82[1] = codes32[word_0_5 + 4];
                }
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(d[20]), "=f"(d[(20) + 1]), "=f"(d[(20) + 2]), "=f"(d[(20) + 3])
                    : "r"(a_81[0]), "r"(a_81[1]), "r"(a_81[2]), "r"(a_81[3]), "r"(b_82[0]), "r"(b_82[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                int column_83 = 32 * (warp_c % 4 + 8) + 16 * matrix_half;
                int r_84 = tile_74 * 16 + matrix_row;
                unsigned int a_85[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a_85[0]), "=r"(a_85[1]), "=r"(a_85[2]), "=r"(a_85[3])
                    : "r"(w_tiles_addr + (unsigned int)(column_83 / 128 * 8192) + (unsigned int)(r_84 * 128) + (unsigned int)((column_83 % 128 / 16 ^ r_84 % 8) * 16))
                    : "memory");
                unsigned int b_86[2];
                b_86[0] = 0;
                b_86[1] = 0;
                if (g_1 < 4) {
                    int word_0_6 = (g_1 * 528 + 32 * (warp_c % 4 + 8) + 4 * t_8) / 4;
                    b_86[0] = codes32[word_0_6];
                    b_86[1] = codes32[word_0_6 + 4];
                }
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(d[24]), "=f"(d[(24) + 1]), "=f"(d[(24) + 2]), "=f"(d[(24) + 3])
                    : "r"(a_85[0]), "r"(a_85[1]), "r"(a_85[2]), "r"(a_85[3]), "r"(b_86[0]), "r"(b_86[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                int column_87 = 32 * (warp_c % 4 + 12) + 16 * matrix_half;
                int r_88 = tile_74 * 16 + matrix_row;
                unsigned int a_89[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a_89[0]), "=r"(a_89[1]), "=r"(a_89[2]), "=r"(a_89[3])
                    : "r"(w_tiles_addr + (unsigned int)(column_87 / 128 * 8192) + (unsigned int)(r_88 * 128) + (unsigned int)((column_87 % 128 / 16 ^ r_88 % 8) * 16))
                    : "memory");
                unsigned int b_90[2];
                b_90[0] = 0;
                b_90[1] = 0;
                if (g_1 < 4) {
                    int word_0_7 = (g_1 * 528 + 32 * (warp_c % 4 + 12) + 4 * t_8) / 4;
                    b_90[0] = codes32[word_0_7];
                    b_90[1] = codes32[word_0_7 + 4];
                }
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(d[28]), "=f"(d[(28) + 1]), "=f"(d[(28) + 2]), "=f"(d[(28) + 3])
                    : "r"(a_89[0]), "r"(a_89[1]), "r"(a_89[2]), "r"(a_89[3]), "r"(b_90[0]), "r"(b_90[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                int tile2 = warp_c / 4;
                float acc_2[4];
                acc_2[0] = 0.0f;
                acc_2[1] = 0.0f;
                acc_2[2] = 0.0f;
                acc_2[3] = 0.0f;
                uint8_t byte_lo = w_scales[(tile2 * 16 + g_1) * 16 + warp_c % 4];
                uint8_t byte_hi = w_scales[(tile2 * 16 + g_1 + 8) * 16 + warp_c % 4];
                unsigned int bits_91 = (unsigned int)byte_lo << 23;
                if ((unsigned int)byte_lo == 0) {
                    bits_91 = 4194304;
                }
                float value_9 = __uint_as_float(bits_91);
                unsigned int bits_92 = (unsigned int)byte_hi << 23;
                if ((unsigned int)byte_hi == 0) {
                    bits_92 = 4194304;
                }
                float value_93 = __uint_as_float(bits_92);
                float x0 = 0.0f;
                float x1 = 0.0f;
                if (2 * t_8 < 4) {
                    x0 = x_scales[2 * t_8 * 16 + warp_c % 4];
                }
                if (2 * t_8 + 1 < 4) {
                    x1 = x_scales[(2 * t_8 + 1) * 16 + warp_c % 4];
                }
                float _fma_142 = __fmaf_rn(d[0], value_9 * x0, acc_2[0]);
                acc_2[0] = _fma_142;
                float _fma_143 = __fmaf_rn(d[1], value_9 * x1, acc_2[1]);
                acc_2[1] = _fma_143;
                float _fma_144 = __fmaf_rn(d[2], value_93 * x0, acc_2[2]);
                acc_2[2] = _fma_144;
                float _fma_145 = __fmaf_rn(d[3], value_93 * x1, acc_2[3]);
                acc_2[3] = _fma_145;
                uint8_t byte_lo_94 = w_scales[(tile2 * 16 + g_1) * 16 + (warp_c % 4 + 4)];
                uint8_t byte_hi_95 = w_scales[(tile2 * 16 + g_1 + 8) * 16 + (warp_c % 4 + 4)];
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
                if (2 * t_8 < 4) {
                    x0_100 = x_scales[2 * t_8 * 16 + (warp_c % 4 + 4)];
                }
                if (2 * t_8 + 1 < 4) {
                    x1_101 = x_scales[(2 * t_8 + 1) * 16 + (warp_c % 4 + 4)];
                }
                float _fma_146 = __fmaf_rn(d[4], value_97 * x0_100, acc_2[0]);
                acc_2[0] = _fma_146;
                float _fma_147 = __fmaf_rn(d[5], value_97 * x1_101, acc_2[1]);
                acc_2[1] = _fma_147;
                float _fma_148 = __fmaf_rn(d[6], value_99 * x0_100, acc_2[2]);
                acc_2[2] = _fma_148;
                float _fma_149 = __fmaf_rn(d[7], value_99 * x1_101, acc_2[3]);
                acc_2[3] = _fma_149;
                uint8_t byte_lo_102 = w_scales[(tile2 * 16 + g_1) * 16 + (warp_c % 4 + 8)];
                uint8_t byte_hi_103 = w_scales[(tile2 * 16 + g_1 + 8) * 16 + (warp_c % 4 + 8)];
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
                if (2 * t_8 < 4) {
                    x0_108 = x_scales[2 * t_8 * 16 + (warp_c % 4 + 8)];
                }
                if (2 * t_8 + 1 < 4) {
                    x1_109 = x_scales[(2 * t_8 + 1) * 16 + (warp_c % 4 + 8)];
                }
                float _fma_150 = __fmaf_rn(d[8], value_105 * x0_108, acc_2[0]);
                acc_2[0] = _fma_150;
                float _fma_151 = __fmaf_rn(d[9], value_105 * x1_109, acc_2[1]);
                acc_2[1] = _fma_151;
                float _fma_152 = __fmaf_rn(d[10], value_107 * x0_108, acc_2[2]);
                acc_2[2] = _fma_152;
                float _fma_153 = __fmaf_rn(d[11], value_107 * x1_109, acc_2[3]);
                acc_2[3] = _fma_153;
                uint8_t byte_lo_110 = w_scales[(tile2 * 16 + g_1) * 16 + (warp_c % 4 + 12)];
                uint8_t byte_hi_111 = w_scales[(tile2 * 16 + g_1 + 8) * 16 + (warp_c % 4 + 12)];
                unsigned int bits_112 = (unsigned int)byte_lo_110 << 23;
                if ((unsigned int)byte_lo_110 == 0) {
                    bits_112 = 4194304;
                }
                float value_113 = __uint_as_float(bits_112);
                unsigned int bits_114 = (unsigned int)byte_hi_111 << 23;
                if ((unsigned int)byte_hi_111 == 0) {
                    bits_114 = 4194304;
                }
                float value_115 = __uint_as_float(bits_114);
                float x0_116 = 0.0f;
                float x1_117 = 0.0f;
                if (2 * t_8 < 4) {
                    x0_116 = x_scales[2 * t_8 * 16 + (warp_c % 4 + 12)];
                }
                if (2 * t_8 + 1 < 4) {
                    x1_117 = x_scales[(2 * t_8 + 1) * 16 + (warp_c % 4 + 12)];
                }
                float _fma_154 = __fmaf_rn(d[12], value_113 * x0_116, acc_2[0]);
                acc_2[0] = _fma_154;
                float _fma_155 = __fmaf_rn(d[13], value_113 * x1_117, acc_2[1]);
                acc_2[1] = _fma_155;
                float _fma_156 = __fmaf_rn(d[14], value_115 * x0_116, acc_2[2]);
                acc_2[2] = _fma_156;
                float _fma_157 = __fmaf_rn(d[15], value_115 * x1_117, acc_2[3]);
                acc_2[3] = _fma_157;
                int base_1 = ((tile2 * 4 + warp_c % 4) * 32 + lane_61) * 4;
                partial[base_1] = acc_2[0];
                partial[base_1 + 1] = acc_2[1];
                partial[base_1 + 2] = acc_2[2];
                partial[base_1 + 3] = acc_2[3];
                int tile2_118 = warp_c / 4 + 2;
                float acc_119[4];
                acc_119[0] = 0.0f;
                acc_119[1] = 0.0f;
                acc_119[2] = 0.0f;
                acc_119[3] = 0.0f;
                uint8_t byte_lo_120 = w_scales[(tile2_118 * 16 + g_1) * 16 + warp_c % 4];
                uint8_t byte_hi_121 = w_scales[(tile2_118 * 16 + g_1 + 8) * 16 + warp_c % 4];
                unsigned int bits_122 = (unsigned int)byte_lo_120 << 23;
                if ((unsigned int)byte_lo_120 == 0) {
                    bits_122 = 4194304;
                }
                float value_123 = __uint_as_float(bits_122);
                unsigned int bits_124 = (unsigned int)byte_hi_121 << 23;
                if ((unsigned int)byte_hi_121 == 0) {
                    bits_124 = 4194304;
                }
                float value_125 = __uint_as_float(bits_124);
                float x0_126 = 0.0f;
                float x1_127 = 0.0f;
                if (2 * t_8 < 4) {
                    x0_126 = x_scales[2 * t_8 * 16 + warp_c % 4];
                }
                if (2 * t_8 + 1 < 4) {
                    x1_127 = x_scales[(2 * t_8 + 1) * 16 + warp_c % 4];
                }
                float _fma_158 = __fmaf_rn(d[16], value_123 * x0_126, acc_119[0]);
                acc_119[0] = _fma_158;
                float _fma_159 = __fmaf_rn(d[17], value_123 * x1_127, acc_119[1]);
                acc_119[1] = _fma_159;
                float _fma_160 = __fmaf_rn(d[18], value_125 * x0_126, acc_119[2]);
                acc_119[2] = _fma_160;
                float _fma_161 = __fmaf_rn(d[19], value_125 * x1_127, acc_119[3]);
                acc_119[3] = _fma_161;
                uint8_t byte_lo_128 = w_scales[(tile2_118 * 16 + g_1) * 16 + (warp_c % 4 + 4)];
                uint8_t byte_hi_129 = w_scales[(tile2_118 * 16 + g_1 + 8) * 16 + (warp_c % 4 + 4)];
                unsigned int bits_130 = (unsigned int)byte_lo_128 << 23;
                if ((unsigned int)byte_lo_128 == 0) {
                    bits_130 = 4194304;
                }
                float value_131 = __uint_as_float(bits_130);
                unsigned int bits_132 = (unsigned int)byte_hi_129 << 23;
                if ((unsigned int)byte_hi_129 == 0) {
                    bits_132 = 4194304;
                }
                float value_133 = __uint_as_float(bits_132);
                float x0_134 = 0.0f;
                float x1_135 = 0.0f;
                if (2 * t_8 < 4) {
                    x0_134 = x_scales[2 * t_8 * 16 + (warp_c % 4 + 4)];
                }
                if (2 * t_8 + 1 < 4) {
                    x1_135 = x_scales[(2 * t_8 + 1) * 16 + (warp_c % 4 + 4)];
                }
                float _fma_162 = __fmaf_rn(d[20], value_131 * x0_134, acc_119[0]);
                acc_119[0] = _fma_162;
                float _fma_163 = __fmaf_rn(d[21], value_131 * x1_135, acc_119[1]);
                acc_119[1] = _fma_163;
                float _fma_164 = __fmaf_rn(d[22], value_133 * x0_134, acc_119[2]);
                acc_119[2] = _fma_164;
                float _fma_165 = __fmaf_rn(d[23], value_133 * x1_135, acc_119[3]);
                acc_119[3] = _fma_165;
                uint8_t byte_lo_136 = w_scales[(tile2_118 * 16 + g_1) * 16 + (warp_c % 4 + 8)];
                uint8_t byte_hi_137 = w_scales[(tile2_118 * 16 + g_1 + 8) * 16 + (warp_c % 4 + 8)];
                unsigned int bits_138 = (unsigned int)byte_lo_136 << 23;
                if ((unsigned int)byte_lo_136 == 0) {
                    bits_138 = 4194304;
                }
                float value_139 = __uint_as_float(bits_138);
                unsigned int bits_140 = (unsigned int)byte_hi_137 << 23;
                if ((unsigned int)byte_hi_137 == 0) {
                    bits_140 = 4194304;
                }
                float value_141 = __uint_as_float(bits_140);
                float x0_142 = 0.0f;
                float x1_143 = 0.0f;
                if (2 * t_8 < 4) {
                    x0_142 = x_scales[2 * t_8 * 16 + (warp_c % 4 + 8)];
                }
                if (2 * t_8 + 1 < 4) {
                    x1_143 = x_scales[(2 * t_8 + 1) * 16 + (warp_c % 4 + 8)];
                }
                float _fma_166 = __fmaf_rn(d[24], value_139 * x0_142, acc_119[0]);
                acc_119[0] = _fma_166;
                float _fma_167 = __fmaf_rn(d[25], value_139 * x1_143, acc_119[1]);
                acc_119[1] = _fma_167;
                float _fma_168 = __fmaf_rn(d[26], value_141 * x0_142, acc_119[2]);
                acc_119[2] = _fma_168;
                float _fma_169 = __fmaf_rn(d[27], value_141 * x1_143, acc_119[3]);
                acc_119[3] = _fma_169;
                uint8_t byte_lo_144 = w_scales[(tile2_118 * 16 + g_1) * 16 + (warp_c % 4 + 12)];
                uint8_t byte_hi_145 = w_scales[(tile2_118 * 16 + g_1 + 8) * 16 + (warp_c % 4 + 12)];
                unsigned int bits_146 = (unsigned int)byte_lo_144 << 23;
                if ((unsigned int)byte_lo_144 == 0) {
                    bits_146 = 4194304;
                }
                float value_147 = __uint_as_float(bits_146);
                unsigned int bits_148 = (unsigned int)byte_hi_145 << 23;
                if ((unsigned int)byte_hi_145 == 0) {
                    bits_148 = 4194304;
                }
                float value_149 = __uint_as_float(bits_148);
                float x0_150 = 0.0f;
                float x1_151 = 0.0f;
                if (2 * t_8 < 4) {
                    x0_150 = x_scales[2 * t_8 * 16 + (warp_c % 4 + 12)];
                }
                if (2 * t_8 + 1 < 4) {
                    x1_151 = x_scales[(2 * t_8 + 1) * 16 + (warp_c % 4 + 12)];
                }
                float _fma_170 = __fmaf_rn(d[28], value_147 * x0_150, acc_119[0]);
                acc_119[0] = _fma_170;
                float _fma_171 = __fmaf_rn(d[29], value_147 * x1_151, acc_119[1]);
                acc_119[1] = _fma_171;
                float _fma_172 = __fmaf_rn(d[30], value_149 * x0_150, acc_119[2]);
                acc_119[2] = _fma_172;
                float _fma_173 = __fmaf_rn(d[31], value_149 * x1_151, acc_119[3]);
                acc_119[3] = _fma_173;
                int base_152 = ((tile2_118 * 4 + warp_c % 4) * 32 + lane_61) * 4;
                partial[base_152] = acc_119[0];
                partial[base_152 + 1] = acc_119[1];
                partial[base_152 + 2] = acc_119[2];
                partial[base_152 + 3] = acc_119[3];
                if (warp_c == 0) {
                }
                asm volatile("barrier.sync 3, 256;" ::: "memory");
                if (warp_c == 0) {
                }
                if (tid_0 < 32) {
                    int row_p = tid_0 / 8;
                    int record_p = tid_0 % 8;
                    unsigned int raw[4];
                    int column_0 = record_p * 8;
                    int lane_s = column_0 % 16 % 8 * 4 + row_p / 2;
                    int element = column_0 % 16 / 8 * 2 + row_p % 2;
                    float total = partial[(column_0 / 16 * 4 * 32 + lane_s) * 4 + element];
                    total = total + partial[((column_0 / 16 * 4 + 1) * 32 + lane_s) * 4 + element];
                    total = total + partial[((column_0 / 16 * 4 + 2) * 32 + lane_s) * 4 + element];
                    total = total + partial[((column_0 / 16 * 4 + 3) * 32 + lane_s) * 4 + element];
                    int lane_s_1 = (column_0 + 1) % 16 % 8 * 4 + row_p / 2;
                    int element_2 = (column_0 + 1) % 16 / 8 * 2 + row_p % 2;
                    float total_3 = partial[((column_0 + 1) / 16 * 4 * 32 + lane_s_1) * 4 + element_2];
                    total_3 = total_3 + partial[(((column_0 + 1) / 16 * 4 + 1) * 32 + lane_s_1) * 4 + element_2];
                    total_3 = total_3 + partial[(((column_0 + 1) / 16 * 4 + 2) * 32 + lane_s_1) * 4 + element_2];
                    total_3 = total_3 + partial[(((column_0 + 1) / 16 * 4 + 3) * 32 + lane_s_1) * 4 + element_2];
                    __nv_bfloat162 _bf16x2_2 = __float22bfloat162_rn(make_float2(total, total_3));
                    raw[0] = __as_u32(_bf16x2_2);
                    int column_4 = record_p * 8 + 2;
                    int lane_s_5 = column_4 % 16 % 8 * 4 + row_p / 2;
                    int element_6 = column_4 % 16 / 8 * 2 + row_p % 2;
                    float total_7 = partial[(column_4 / 16 * 4 * 32 + lane_s_5) * 4 + element_6];
                    total_7 = total_7 + partial[((column_4 / 16 * 4 + 1) * 32 + lane_s_5) * 4 + element_6];
                    total_7 = total_7 + partial[((column_4 / 16 * 4 + 2) * 32 + lane_s_5) * 4 + element_6];
                    total_7 = total_7 + partial[((column_4 / 16 * 4 + 3) * 32 + lane_s_5) * 4 + element_6];
                    int lane_s_8 = (column_4 + 1) % 16 % 8 * 4 + row_p / 2;
                    int element_9 = (column_4 + 1) % 16 / 8 * 2 + row_p % 2;
                    float total_10 = partial[((column_4 + 1) / 16 * 4 * 32 + lane_s_8) * 4 + element_9];
                    total_10 = total_10 + partial[(((column_4 + 1) / 16 * 4 + 1) * 32 + lane_s_8) * 4 + element_9];
                    total_10 = total_10 + partial[(((column_4 + 1) / 16 * 4 + 2) * 32 + lane_s_8) * 4 + element_9];
                    total_10 = total_10 + partial[(((column_4 + 1) / 16 * 4 + 3) * 32 + lane_s_8) * 4 + element_9];
                    __nv_bfloat162 _bf16x2_3 = __float22bfloat162_rn(make_float2(total_7, total_10));
                    raw[1] = __as_u32(_bf16x2_3);
                    int column_11 = record_p * 8 + 4;
                    int lane_s_12 = column_11 % 16 % 8 * 4 + row_p / 2;
                    int element_13 = column_11 % 16 / 8 * 2 + row_p % 2;
                    float total_14 = partial[(column_11 / 16 * 4 * 32 + lane_s_12) * 4 + element_13];
                    total_14 = total_14 + partial[((column_11 / 16 * 4 + 1) * 32 + lane_s_12) * 4 + element_13];
                    total_14 = total_14 + partial[((column_11 / 16 * 4 + 2) * 32 + lane_s_12) * 4 + element_13];
                    total_14 = total_14 + partial[((column_11 / 16 * 4 + 3) * 32 + lane_s_12) * 4 + element_13];
                    int lane_s_15 = (column_11 + 1) % 16 % 8 * 4 + row_p / 2;
                    int element_16 = (column_11 + 1) % 16 / 8 * 2 + row_p % 2;
                    float total_17 = partial[((column_11 + 1) / 16 * 4 * 32 + lane_s_15) * 4 + element_16];
                    total_17 = total_17 + partial[(((column_11 + 1) / 16 * 4 + 1) * 32 + lane_s_15) * 4 + element_16];
                    total_17 = total_17 + partial[(((column_11 + 1) / 16 * 4 + 2) * 32 + lane_s_15) * 4 + element_16];
                    total_17 = total_17 + partial[(((column_11 + 1) / 16 * 4 + 3) * 32 + lane_s_15) * 4 + element_16];
                    __nv_bfloat162 _bf16x2_4 = __float22bfloat162_rn(make_float2(total_14, total_17));
                    raw[2] = __as_u32(_bf16x2_4);
                    int column_18 = record_p * 8 + 6;
                    int lane_s_19 = column_18 % 16 % 8 * 4 + row_p / 2;
                    int element_20 = column_18 % 16 / 8 * 2 + row_p % 2;
                    float total_21 = partial[(column_18 / 16 * 4 * 32 + lane_s_19) * 4 + element_20];
                    total_21 = total_21 + partial[((column_18 / 16 * 4 + 1) * 32 + lane_s_19) * 4 + element_20];
                    total_21 = total_21 + partial[((column_18 / 16 * 4 + 2) * 32 + lane_s_19) * 4 + element_20];
                    total_21 = total_21 + partial[((column_18 / 16 * 4 + 3) * 32 + lane_s_19) * 4 + element_20];
                    int lane_s_22 = (column_18 + 1) % 16 % 8 * 4 + row_p / 2;
                    int element_23 = (column_18 + 1) % 16 / 8 * 2 + row_p % 2;
                    float total_24 = partial[((column_18 + 1) / 16 * 4 * 32 + lane_s_22) * 4 + element_23];
                    total_24 = total_24 + partial[(((column_18 + 1) / 16 * 4 + 1) * 32 + lane_s_22) * 4 + element_23];
                    total_24 = total_24 + partial[(((column_18 + 1) / 16 * 4 + 2) * 32 + lane_s_22) * 4 + element_23];
                    total_24 = total_24 + partial[(((column_18 + 1) / 16 * 4 + 3) * 32 + lane_s_22) * 4 + element_23];
                    __nv_bfloat162 _bf16x2_5 = __float22bfloat162_rn(make_float2(total_21, total_24));
                    raw[3] = __as_u32(_bf16x2_5);
                    unsigned int encoded[4];
                    #pragma unroll
                    for (int w = 0; w < 4; w++) {
                        unsigned int pair = raw[w];
                        unsigned int value_0 = pair ^ 2147516416u;
                        if ((pair & 32767) == 0) {
                            value_0 = value_0 & 4294901760u | 32768;
                        }
                        if ((pair & 2147418112) == 0) {
                            value_0 = value_0 & 65535 | 2147483648u;
                        }
                        encoded[w] = value_0;
                    }
                    int index_2 = ((publish_buffer * 16 + rank) * 4 + row_p) * 768 + (blockIdx.x * 8 + record_p);
                    unsigned long long offset = (unsigned long long)index_2 * 16;
                    unsigned long long offset_25 = offset;
                    unsigned long long base_26 = peers[0];
                    asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_26 + offset_25)), "r"((encoded)[0]), "r"((encoded)[1]), "r"((encoded)[2]), "r"((encoded)[3]) : "memory");
                    unsigned long long base_27 = peers[1];
                    asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_27 + offset_25)), "r"((encoded)[0]), "r"((encoded)[1]), "r"((encoded)[2]), "r"((encoded)[3]) : "memory");
                    unsigned long long base_28 = peers[2];
                    asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_28 + offset_25)), "r"((encoded)[0]), "r"((encoded)[1]), "r"((encoded)[2]), "r"((encoded)[3]) : "memory");
                    unsigned long long base_29 = peers[3];
                    asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_29 + offset_25)), "r"((encoded)[0]), "r"((encoded)[1]), "r"((encoded)[2]), "r"((encoded)[3]) : "memory");
                    unsigned long long base_30 = peers[4];
                    asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_30 + offset_25)), "r"((encoded)[0]), "r"((encoded)[1]), "r"((encoded)[2]), "r"((encoded)[3]) : "memory");
                    unsigned long long base_31 = peers[5];
                    asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_31 + offset_25)), "r"((encoded)[0]), "r"((encoded)[1]), "r"((encoded)[2]), "r"((encoded)[3]) : "memory");
                    unsigned long long base_32 = peers[6];
                    asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_32 + offset_25)), "r"((encoded)[0]), "r"((encoded)[1]), "r"((encoded)[2]), "r"((encoded)[3]) : "memory");
                    unsigned long long base_33 = peers[7];
                    asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_33 + offset_25)), "r"((encoded)[0]), "r"((encoded)[1]), "r"((encoded)[2]), "r"((encoded)[3]) : "memory");
                    unsigned long long base_34 = peers[8];
                    asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_34 + offset_25)), "r"((encoded)[0]), "r"((encoded)[1]), "r"((encoded)[2]), "r"((encoded)[3]) : "memory");
                    unsigned long long base_35 = peers[9];
                    asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_35 + offset_25)), "r"((encoded)[0]), "r"((encoded)[1]), "r"((encoded)[2]), "r"((encoded)[3]) : "memory");
                    unsigned long long base_36 = peers[10];
                    asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_36 + offset_25)), "r"((encoded)[0]), "r"((encoded)[1]), "r"((encoded)[2]), "r"((encoded)[3]) : "memory");
                    unsigned long long base_37 = peers[11];
                    asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_37 + offset_25)), "r"((encoded)[0]), "r"((encoded)[1]), "r"((encoded)[2]), "r"((encoded)[3]) : "memory");
                    unsigned long long base_38 = peers[12];
                    asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_38 + offset_25)), "r"((encoded)[0]), "r"((encoded)[1]), "r"((encoded)[2]), "r"((encoded)[3]) : "memory");
                    unsigned long long base_39 = peers[13];
                    asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_39 + offset_25)), "r"((encoded)[0]), "r"((encoded)[1]), "r"((encoded)[2]), "r"((encoded)[3]) : "memory");
                    unsigned long long base_40 = peers[14];
                    asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_40 + offset_25)), "r"((encoded)[0]), "r"((encoded)[1]), "r"((encoded)[2]), "r"((encoded)[3]) : "memory");
                    unsigned long long base_41 = peers[15];
                    asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_41 + offset_25)), "r"((encoded)[0]), "r"((encoded)[1]), "r"((encoded)[2]), "r"((encoded)[3]) : "memory");
                }
                if (blockIdx.x >= 64) {
                    int c_p = blockIdx.x - 64;
                    int lane_p = lane;
                    int pair_p = warp_c;
                    if (pair_p < 16) {
                        int j_p = pair_p % 4;
                        int e_p = pair_p / 4;
                        float a_lane[16];
                        float f_lane[16];
                        int kk = lane_p;
                        unsigned int code_word = codes32[(j_p * 528 + kk) / 4];
                        if (kk % 4 / 2 != 0) {
                            code_word = code_word >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_192;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_192) : "h"((uint16_t)code_word));
                        unsigned int code_pair = _bf16x2_from_e4m3x2_192;
                        unsigned int code_bits = code_pair << 16;
                        if (kk % 2 != 0) {
                            code_bits = code_pair & 4294901760u;
                        }
                        a_lane[0] = __uint_as_float(code_bits) * x_scales[j_p * 16];
                        f_lane[0] = route_fold[e_p * 512 + kk];
                        int kk_0 = lane_p + 32;
                        unsigned int code_word_1 = codes32[(j_p * 528 + kk_0) / 4];
                        if (kk_0 % 4 / 2 != 0) {
                            code_word_1 = code_word_1 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_193;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_193) : "h"((uint16_t)code_word_1));
                        unsigned int code_pair_2 = _bf16x2_from_e4m3x2_193;
                        unsigned int code_bits_3 = code_pair_2 << 16;
                        if (kk_0 % 2 != 0) {
                            code_bits_3 = code_pair_2 & 4294901760u;
                        }
                        a_lane[1] = __uint_as_float(code_bits_3) * x_scales[j_p * 16 + 1];
                        f_lane[1] = route_fold[e_p * 512 + kk_0];
                        int kk_4 = lane_p + 64;
                        unsigned int code_word_5 = codes32[(j_p * 528 + kk_4) / 4];
                        if (kk_4 % 4 / 2 != 0) {
                            code_word_5 = code_word_5 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_194;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_194) : "h"((uint16_t)code_word_5));
                        unsigned int code_pair_6 = _bf16x2_from_e4m3x2_194;
                        unsigned int code_bits_7 = code_pair_6 << 16;
                        if (kk_4 % 2 != 0) {
                            code_bits_7 = code_pair_6 & 4294901760u;
                        }
                        a_lane[2] = __uint_as_float(code_bits_7) * x_scales[j_p * 16 + 2];
                        f_lane[2] = route_fold[e_p * 512 + kk_4];
                        int kk_8 = lane_p + 96;
                        unsigned int code_word_9 = codes32[(j_p * 528 + kk_8) / 4];
                        if (kk_8 % 4 / 2 != 0) {
                            code_word_9 = code_word_9 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_195;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_195) : "h"((uint16_t)code_word_9));
                        unsigned int code_pair_10 = _bf16x2_from_e4m3x2_195;
                        unsigned int code_bits_11 = code_pair_10 << 16;
                        if (kk_8 % 2 != 0) {
                            code_bits_11 = code_pair_10 & 4294901760u;
                        }
                        a_lane[3] = __uint_as_float(code_bits_11) * x_scales[j_p * 16 + 3];
                        f_lane[3] = route_fold[e_p * 512 + kk_8];
                        int kk_12 = lane_p + 128;
                        unsigned int code_word_13 = codes32[(j_p * 528 + kk_12) / 4];
                        if (kk_12 % 4 / 2 != 0) {
                            code_word_13 = code_word_13 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_196;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_196) : "h"((uint16_t)code_word_13));
                        unsigned int code_pair_14 = _bf16x2_from_e4m3x2_196;
                        unsigned int code_bits_15 = code_pair_14 << 16;
                        if (kk_12 % 2 != 0) {
                            code_bits_15 = code_pair_14 & 4294901760u;
                        }
                        a_lane[4] = __uint_as_float(code_bits_15) * x_scales[j_p * 16 + 4];
                        f_lane[4] = route_fold[e_p * 512 + kk_12];
                        int kk_16 = lane_p + 160;
                        unsigned int code_word_17 = codes32[(j_p * 528 + kk_16) / 4];
                        if (kk_16 % 4 / 2 != 0) {
                            code_word_17 = code_word_17 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_197;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_197) : "h"((uint16_t)code_word_17));
                        unsigned int code_pair_18 = _bf16x2_from_e4m3x2_197;
                        unsigned int code_bits_19 = code_pair_18 << 16;
                        if (kk_16 % 2 != 0) {
                            code_bits_19 = code_pair_18 & 4294901760u;
                        }
                        a_lane[5] = __uint_as_float(code_bits_19) * x_scales[j_p * 16 + 5];
                        f_lane[5] = route_fold[e_p * 512 + kk_16];
                        int kk_20 = lane_p + 192;
                        unsigned int code_word_21 = codes32[(j_p * 528 + kk_20) / 4];
                        if (kk_20 % 4 / 2 != 0) {
                            code_word_21 = code_word_21 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_198;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_198) : "h"((uint16_t)code_word_21));
                        unsigned int code_pair_22 = _bf16x2_from_e4m3x2_198;
                        unsigned int code_bits_23 = code_pair_22 << 16;
                        if (kk_20 % 2 != 0) {
                            code_bits_23 = code_pair_22 & 4294901760u;
                        }
                        a_lane[6] = __uint_as_float(code_bits_23) * x_scales[j_p * 16 + 6];
                        f_lane[6] = route_fold[e_p * 512 + kk_20];
                        int kk_24 = lane_p + 224;
                        unsigned int code_word_25 = codes32[(j_p * 528 + kk_24) / 4];
                        if (kk_24 % 4 / 2 != 0) {
                            code_word_25 = code_word_25 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_199;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_199) : "h"((uint16_t)code_word_25));
                        unsigned int code_pair_26 = _bf16x2_from_e4m3x2_199;
                        unsigned int code_bits_27 = code_pair_26 << 16;
                        if (kk_24 % 2 != 0) {
                            code_bits_27 = code_pair_26 & 4294901760u;
                        }
                        a_lane[7] = __uint_as_float(code_bits_27) * x_scales[j_p * 16 + 7];
                        f_lane[7] = route_fold[e_p * 512 + kk_24];
                        int kk_28 = lane_p + 256;
                        unsigned int code_word_29 = codes32[(j_p * 528 + kk_28) / 4];
                        if (kk_28 % 4 / 2 != 0) {
                            code_word_29 = code_word_29 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_200;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_200) : "h"((uint16_t)code_word_29));
                        unsigned int code_pair_30 = _bf16x2_from_e4m3x2_200;
                        unsigned int code_bits_31 = code_pair_30 << 16;
                        if (kk_28 % 2 != 0) {
                            code_bits_31 = code_pair_30 & 4294901760u;
                        }
                        a_lane[8] = __uint_as_float(code_bits_31) * x_scales[j_p * 16 + 8];
                        f_lane[8] = route_fold[e_p * 512 + kk_28];
                        int kk_32 = lane_p + 288;
                        unsigned int code_word_33 = codes32[(j_p * 528 + kk_32) / 4];
                        if (kk_32 % 4 / 2 != 0) {
                            code_word_33 = code_word_33 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_201;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_201) : "h"((uint16_t)code_word_33));
                        unsigned int code_pair_34 = _bf16x2_from_e4m3x2_201;
                        unsigned int code_bits_35 = code_pair_34 << 16;
                        if (kk_32 % 2 != 0) {
                            code_bits_35 = code_pair_34 & 4294901760u;
                        }
                        a_lane[9] = __uint_as_float(code_bits_35) * x_scales[j_p * 16 + 9];
                        f_lane[9] = route_fold[e_p * 512 + kk_32];
                        int kk_36 = lane_p + 320;
                        unsigned int code_word_37 = codes32[(j_p * 528 + kk_36) / 4];
                        if (kk_36 % 4 / 2 != 0) {
                            code_word_37 = code_word_37 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_202;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_202) : "h"((uint16_t)code_word_37));
                        unsigned int code_pair_38 = _bf16x2_from_e4m3x2_202;
                        unsigned int code_bits_39 = code_pair_38 << 16;
                        if (kk_36 % 2 != 0) {
                            code_bits_39 = code_pair_38 & 4294901760u;
                        }
                        a_lane[10] = __uint_as_float(code_bits_39) * x_scales[j_p * 16 + 10];
                        f_lane[10] = route_fold[e_p * 512 + kk_36];
                        int kk_40 = lane_p + 352;
                        unsigned int code_word_41 = codes32[(j_p * 528 + kk_40) / 4];
                        if (kk_40 % 4 / 2 != 0) {
                            code_word_41 = code_word_41 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_203;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_203) : "h"((uint16_t)code_word_41));
                        unsigned int code_pair_42 = _bf16x2_from_e4m3x2_203;
                        unsigned int code_bits_43 = code_pair_42 << 16;
                        if (kk_40 % 2 != 0) {
                            code_bits_43 = code_pair_42 & 4294901760u;
                        }
                        a_lane[11] = __uint_as_float(code_bits_43) * x_scales[j_p * 16 + 11];
                        f_lane[11] = route_fold[e_p * 512 + kk_40];
                        int kk_44 = lane_p + 384;
                        unsigned int code_word_45 = codes32[(j_p * 528 + kk_44) / 4];
                        if (kk_44 % 4 / 2 != 0) {
                            code_word_45 = code_word_45 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_204;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_204) : "h"((uint16_t)code_word_45));
                        unsigned int code_pair_46 = _bf16x2_from_e4m3x2_204;
                        unsigned int code_bits_47 = code_pair_46 << 16;
                        if (kk_44 % 2 != 0) {
                            code_bits_47 = code_pair_46 & 4294901760u;
                        }
                        a_lane[12] = __uint_as_float(code_bits_47) * x_scales[j_p * 16 + 12];
                        f_lane[12] = route_fold[e_p * 512 + kk_44];
                        int kk_48 = lane_p + 416;
                        unsigned int code_word_49 = codes32[(j_p * 528 + kk_48) / 4];
                        if (kk_48 % 4 / 2 != 0) {
                            code_word_49 = code_word_49 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_205;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_205) : "h"((uint16_t)code_word_49));
                        unsigned int code_pair_50 = _bf16x2_from_e4m3x2_205;
                        unsigned int code_bits_51 = code_pair_50 << 16;
                        if (kk_48 % 2 != 0) {
                            code_bits_51 = code_pair_50 & 4294901760u;
                        }
                        a_lane[13] = __uint_as_float(code_bits_51) * x_scales[j_p * 16 + 13];
                        f_lane[13] = route_fold[e_p * 512 + kk_48];
                        int kk_52 = lane_p + 448;
                        unsigned int code_word_53 = codes32[(j_p * 528 + kk_52) / 4];
                        if (kk_52 % 4 / 2 != 0) {
                            code_word_53 = code_word_53 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_206;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_206) : "h"((uint16_t)code_word_53));
                        unsigned int code_pair_54 = _bf16x2_from_e4m3x2_206;
                        unsigned int code_bits_55 = code_pair_54 << 16;
                        if (kk_52 % 2 != 0) {
                            code_bits_55 = code_pair_54 & 4294901760u;
                        }
                        a_lane[14] = __uint_as_float(code_bits_55) * x_scales[j_p * 16 + 14];
                        f_lane[14] = route_fold[e_p * 512 + kk_52];
                        int kk_56 = lane_p + 480;
                        unsigned int code_word_57 = codes32[(j_p * 528 + kk_56) / 4];
                        if (kk_56 % 4 / 2 != 0) {
                            code_word_57 = code_word_57 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_207;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_207) : "h"((uint16_t)code_word_57));
                        unsigned int code_pair_58 = _bf16x2_from_e4m3x2_207;
                        unsigned int code_bits_59 = code_pair_58 << 16;
                        if (kk_56 % 2 != 0) {
                            code_bits_59 = code_pair_58 & 4294901760u;
                        }
                        a_lane[15] = __uint_as_float(code_bits_59) * x_scales[j_p * 16 + 15];
                        f_lane[15] = route_fold[e_p * 512 + kk_56];
                        float acc_60 = 0.0f;
                        #pragma unroll
                        for (int i_3 = 0; i_3 < 16; i_3++) {
                            float _fma_174 = __fmaf_rn(a_lane[i_3], f_lane[i_3], acc_60);
                            acc_60 = _fma_174;
                        }
                        float _shfl_xor_30 = __shfl_xor_sync(0xFFFFFFFF, acc_60, 16);
                        acc_60 = acc_60 + _shfl_xor_30;
                        float _shfl_xor_31 = __shfl_xor_sync(0xFFFFFFFF, acc_60, 8);
                        acc_60 = acc_60 + _shfl_xor_31;
                        float _shfl_xor_32 = __shfl_xor_sync(0xFFFFFFFF, acc_60, 4);
                        acc_60 = acc_60 + _shfl_xor_32;
                        float _shfl_xor_33 = __shfl_xor_sync(0xFFFFFFFF, acc_60, 2);
                        acc_60 = acc_60 + _shfl_xor_33;
                        float _shfl_xor_34 = __shfl_xor_sync(0xFFFFFFFF, acc_60, 1);
                        acc_60 = acc_60 + _shfl_xor_34;
                        if (lane_p == 0) {
                            route_out[j_p * 4 + e_p] = acc_60 + route_q[j_p * 4 + e_p];
                        }
                    }
                    int pair_p_0 = warp_c + 8;
                    if (pair_p_0 < 16) {
                        int j_p_1 = pair_p_0 % 4;
                        int e_p_1 = pair_p_0 / 4;
                        float a_lane_1[16];
                        float f_lane_1[16];
                        int kk_1 = lane_p;
                        unsigned int code_word_2 = codes32[(j_p_1 * 528 + kk_1) / 4];
                        if (kk_1 % 4 / 2 != 0) {
                            code_word_2 = code_word_2 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_208;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_208) : "h"((uint16_t)code_word_2));
                        unsigned int code_pair_1 = _bf16x2_from_e4m3x2_208;
                        unsigned int code_bits_1 = code_pair_1 << 16;
                        if (kk_1 % 2 != 0) {
                            code_bits_1 = code_pair_1 & 4294901760u;
                        }
                        a_lane_1[0] = __uint_as_float(code_bits_1) * x_scales[j_p_1 * 16];
                        f_lane_1[0] = route_fold[e_p_1 * 512 + kk_1];
                        int kk_0_1 = lane_p + 32;
                        unsigned int code_word_1_1 = codes32[(j_p_1 * 528 + kk_0_1) / 4];
                        if (kk_0_1 % 4 / 2 != 0) {
                            code_word_1_1 = code_word_1_1 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_209;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_209) : "h"((uint16_t)code_word_1_1));
                        unsigned int code_pair_2_1 = _bf16x2_from_e4m3x2_209;
                        unsigned int code_bits_3_1 = code_pair_2_1 << 16;
                        if (kk_0_1 % 2 != 0) {
                            code_bits_3_1 = code_pair_2_1 & 4294901760u;
                        }
                        a_lane_1[1] = __uint_as_float(code_bits_3_1) * x_scales[j_p_1 * 16 + 1];
                        f_lane_1[1] = route_fold[e_p_1 * 512 + kk_0_1];
                        int kk_4_1 = lane_p + 64;
                        unsigned int code_word_5_1 = codes32[(j_p_1 * 528 + kk_4_1) / 4];
                        if (kk_4_1 % 4 / 2 != 0) {
                            code_word_5_1 = code_word_5_1 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_210;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_210) : "h"((uint16_t)code_word_5_1));
                        unsigned int code_pair_6_1 = _bf16x2_from_e4m3x2_210;
                        unsigned int code_bits_7_1 = code_pair_6_1 << 16;
                        if (kk_4_1 % 2 != 0) {
                            code_bits_7_1 = code_pair_6_1 & 4294901760u;
                        }
                        a_lane_1[2] = __uint_as_float(code_bits_7_1) * x_scales[j_p_1 * 16 + 2];
                        f_lane_1[2] = route_fold[e_p_1 * 512 + kk_4_1];
                        int kk_8_1 = lane_p + 96;
                        unsigned int code_word_9_1 = codes32[(j_p_1 * 528 + kk_8_1) / 4];
                        if (kk_8_1 % 4 / 2 != 0) {
                            code_word_9_1 = code_word_9_1 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_211;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_211) : "h"((uint16_t)code_word_9_1));
                        unsigned int code_pair_10_1 = _bf16x2_from_e4m3x2_211;
                        unsigned int code_bits_11_1 = code_pair_10_1 << 16;
                        if (kk_8_1 % 2 != 0) {
                            code_bits_11_1 = code_pair_10_1 & 4294901760u;
                        }
                        a_lane_1[3] = __uint_as_float(code_bits_11_1) * x_scales[j_p_1 * 16 + 3];
                        f_lane_1[3] = route_fold[e_p_1 * 512 + kk_8_1];
                        int kk_12_1 = lane_p + 128;
                        unsigned int code_word_13_1 = codes32[(j_p_1 * 528 + kk_12_1) / 4];
                        if (kk_12_1 % 4 / 2 != 0) {
                            code_word_13_1 = code_word_13_1 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_212;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_212) : "h"((uint16_t)code_word_13_1));
                        unsigned int code_pair_14_1 = _bf16x2_from_e4m3x2_212;
                        unsigned int code_bits_15_1 = code_pair_14_1 << 16;
                        if (kk_12_1 % 2 != 0) {
                            code_bits_15_1 = code_pair_14_1 & 4294901760u;
                        }
                        a_lane_1[4] = __uint_as_float(code_bits_15_1) * x_scales[j_p_1 * 16 + 4];
                        f_lane_1[4] = route_fold[e_p_1 * 512 + kk_12_1];
                        int kk_16_1 = lane_p + 160;
                        unsigned int code_word_17_1 = codes32[(j_p_1 * 528 + kk_16_1) / 4];
                        if (kk_16_1 % 4 / 2 != 0) {
                            code_word_17_1 = code_word_17_1 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_213;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_213) : "h"((uint16_t)code_word_17_1));
                        unsigned int code_pair_18_1 = _bf16x2_from_e4m3x2_213;
                        unsigned int code_bits_19_1 = code_pair_18_1 << 16;
                        if (kk_16_1 % 2 != 0) {
                            code_bits_19_1 = code_pair_18_1 & 4294901760u;
                        }
                        a_lane_1[5] = __uint_as_float(code_bits_19_1) * x_scales[j_p_1 * 16 + 5];
                        f_lane_1[5] = route_fold[e_p_1 * 512 + kk_16_1];
                        int kk_20_1 = lane_p + 192;
                        unsigned int code_word_21_1 = codes32[(j_p_1 * 528 + kk_20_1) / 4];
                        if (kk_20_1 % 4 / 2 != 0) {
                            code_word_21_1 = code_word_21_1 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_214;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_214) : "h"((uint16_t)code_word_21_1));
                        unsigned int code_pair_22_1 = _bf16x2_from_e4m3x2_214;
                        unsigned int code_bits_23_1 = code_pair_22_1 << 16;
                        if (kk_20_1 % 2 != 0) {
                            code_bits_23_1 = code_pair_22_1 & 4294901760u;
                        }
                        a_lane_1[6] = __uint_as_float(code_bits_23_1) * x_scales[j_p_1 * 16 + 6];
                        f_lane_1[6] = route_fold[e_p_1 * 512 + kk_20_1];
                        int kk_24_1 = lane_p + 224;
                        unsigned int code_word_25_1 = codes32[(j_p_1 * 528 + kk_24_1) / 4];
                        if (kk_24_1 % 4 / 2 != 0) {
                            code_word_25_1 = code_word_25_1 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_215;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_215) : "h"((uint16_t)code_word_25_1));
                        unsigned int code_pair_26_1 = _bf16x2_from_e4m3x2_215;
                        unsigned int code_bits_27_1 = code_pair_26_1 << 16;
                        if (kk_24_1 % 2 != 0) {
                            code_bits_27_1 = code_pair_26_1 & 4294901760u;
                        }
                        a_lane_1[7] = __uint_as_float(code_bits_27_1) * x_scales[j_p_1 * 16 + 7];
                        f_lane_1[7] = route_fold[e_p_1 * 512 + kk_24_1];
                        int kk_28_1 = lane_p + 256;
                        unsigned int code_word_29_1 = codes32[(j_p_1 * 528 + kk_28_1) / 4];
                        if (kk_28_1 % 4 / 2 != 0) {
                            code_word_29_1 = code_word_29_1 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_216;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_216) : "h"((uint16_t)code_word_29_1));
                        unsigned int code_pair_30_1 = _bf16x2_from_e4m3x2_216;
                        unsigned int code_bits_31_1 = code_pair_30_1 << 16;
                        if (kk_28_1 % 2 != 0) {
                            code_bits_31_1 = code_pair_30_1 & 4294901760u;
                        }
                        a_lane_1[8] = __uint_as_float(code_bits_31_1) * x_scales[j_p_1 * 16 + 8];
                        f_lane_1[8] = route_fold[e_p_1 * 512 + kk_28_1];
                        int kk_32_1 = lane_p + 288;
                        unsigned int code_word_33_1 = codes32[(j_p_1 * 528 + kk_32_1) / 4];
                        if (kk_32_1 % 4 / 2 != 0) {
                            code_word_33_1 = code_word_33_1 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_217;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_217) : "h"((uint16_t)code_word_33_1));
                        unsigned int code_pair_34_1 = _bf16x2_from_e4m3x2_217;
                        unsigned int code_bits_35_1 = code_pair_34_1 << 16;
                        if (kk_32_1 % 2 != 0) {
                            code_bits_35_1 = code_pair_34_1 & 4294901760u;
                        }
                        a_lane_1[9] = __uint_as_float(code_bits_35_1) * x_scales[j_p_1 * 16 + 9];
                        f_lane_1[9] = route_fold[e_p_1 * 512 + kk_32_1];
                        int kk_36_1 = lane_p + 320;
                        unsigned int code_word_37_1 = codes32[(j_p_1 * 528 + kk_36_1) / 4];
                        if (kk_36_1 % 4 / 2 != 0) {
                            code_word_37_1 = code_word_37_1 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_218;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_218) : "h"((uint16_t)code_word_37_1));
                        unsigned int code_pair_38_1 = _bf16x2_from_e4m3x2_218;
                        unsigned int code_bits_39_1 = code_pair_38_1 << 16;
                        if (kk_36_1 % 2 != 0) {
                            code_bits_39_1 = code_pair_38_1 & 4294901760u;
                        }
                        a_lane_1[10] = __uint_as_float(code_bits_39_1) * x_scales[j_p_1 * 16 + 10];
                        f_lane_1[10] = route_fold[e_p_1 * 512 + kk_36_1];
                        int kk_40_1 = lane_p + 352;
                        unsigned int code_word_41_1 = codes32[(j_p_1 * 528 + kk_40_1) / 4];
                        if (kk_40_1 % 4 / 2 != 0) {
                            code_word_41_1 = code_word_41_1 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_219;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_219) : "h"((uint16_t)code_word_41_1));
                        unsigned int code_pair_42_1 = _bf16x2_from_e4m3x2_219;
                        unsigned int code_bits_43_1 = code_pair_42_1 << 16;
                        if (kk_40_1 % 2 != 0) {
                            code_bits_43_1 = code_pair_42_1 & 4294901760u;
                        }
                        a_lane_1[11] = __uint_as_float(code_bits_43_1) * x_scales[j_p_1 * 16 + 11];
                        f_lane_1[11] = route_fold[e_p_1 * 512 + kk_40_1];
                        int kk_44_1 = lane_p + 384;
                        unsigned int code_word_45_1 = codes32[(j_p_1 * 528 + kk_44_1) / 4];
                        if (kk_44_1 % 4 / 2 != 0) {
                            code_word_45_1 = code_word_45_1 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_220;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_220) : "h"((uint16_t)code_word_45_1));
                        unsigned int code_pair_46_1 = _bf16x2_from_e4m3x2_220;
                        unsigned int code_bits_47_1 = code_pair_46_1 << 16;
                        if (kk_44_1 % 2 != 0) {
                            code_bits_47_1 = code_pair_46_1 & 4294901760u;
                        }
                        a_lane_1[12] = __uint_as_float(code_bits_47_1) * x_scales[j_p_1 * 16 + 12];
                        f_lane_1[12] = route_fold[e_p_1 * 512 + kk_44_1];
                        int kk_48_1 = lane_p + 416;
                        unsigned int code_word_49_1 = codes32[(j_p_1 * 528 + kk_48_1) / 4];
                        if (kk_48_1 % 4 / 2 != 0) {
                            code_word_49_1 = code_word_49_1 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_221;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_221) : "h"((uint16_t)code_word_49_1));
                        unsigned int code_pair_50_1 = _bf16x2_from_e4m3x2_221;
                        unsigned int code_bits_51_1 = code_pair_50_1 << 16;
                        if (kk_48_1 % 2 != 0) {
                            code_bits_51_1 = code_pair_50_1 & 4294901760u;
                        }
                        a_lane_1[13] = __uint_as_float(code_bits_51_1) * x_scales[j_p_1 * 16 + 13];
                        f_lane_1[13] = route_fold[e_p_1 * 512 + kk_48_1];
                        int kk_52_1 = lane_p + 448;
                        unsigned int code_word_53_1 = codes32[(j_p_1 * 528 + kk_52_1) / 4];
                        if (kk_52_1 % 4 / 2 != 0) {
                            code_word_53_1 = code_word_53_1 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_222;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_222) : "h"((uint16_t)code_word_53_1));
                        unsigned int code_pair_54_1 = _bf16x2_from_e4m3x2_222;
                        unsigned int code_bits_55_1 = code_pair_54_1 << 16;
                        if (kk_52_1 % 2 != 0) {
                            code_bits_55_1 = code_pair_54_1 & 4294901760u;
                        }
                        a_lane_1[14] = __uint_as_float(code_bits_55_1) * x_scales[j_p_1 * 16 + 14];
                        f_lane_1[14] = route_fold[e_p_1 * 512 + kk_52_1];
                        int kk_56_1 = lane_p + 480;
                        unsigned int code_word_57_1 = codes32[(j_p_1 * 528 + kk_56_1) / 4];
                        if (kk_56_1 % 4 / 2 != 0) {
                            code_word_57_1 = code_word_57_1 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_223;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_223) : "h"((uint16_t)code_word_57_1));
                        unsigned int code_pair_58_1 = _bf16x2_from_e4m3x2_223;
                        unsigned int code_bits_59_1 = code_pair_58_1 << 16;
                        if (kk_56_1 % 2 != 0) {
                            code_bits_59_1 = code_pair_58_1 & 4294901760u;
                        }
                        a_lane_1[15] = __uint_as_float(code_bits_59_1) * x_scales[j_p_1 * 16 + 15];
                        f_lane_1[15] = route_fold[e_p_1 * 512 + kk_56_1];
                        float acc_60_1 = 0.0f;
                        #pragma unroll
                        for (int i_4 = 0; i_4 < 16; i_4++) {
                            float _fma_175 = __fmaf_rn(a_lane_1[i_4], f_lane_1[i_4], acc_60_1);
                            acc_60_1 = _fma_175;
                        }
                        float _shfl_xor_35 = __shfl_xor_sync(0xFFFFFFFF, acc_60_1, 16);
                        acc_60_1 = acc_60_1 + _shfl_xor_35;
                        float _shfl_xor_36 = __shfl_xor_sync(0xFFFFFFFF, acc_60_1, 8);
                        acc_60_1 = acc_60_1 + _shfl_xor_36;
                        float _shfl_xor_37 = __shfl_xor_sync(0xFFFFFFFF, acc_60_1, 4);
                        acc_60_1 = acc_60_1 + _shfl_xor_37;
                        float _shfl_xor_38 = __shfl_xor_sync(0xFFFFFFFF, acc_60_1, 2);
                        acc_60_1 = acc_60_1 + _shfl_xor_38;
                        float _shfl_xor_39 = __shfl_xor_sync(0xFFFFFFFF, acc_60_1, 1);
                        acc_60_1 = acc_60_1 + _shfl_xor_39;
                        if (lane_p == 0) {
                            route_out[j_p_1 * 4 + e_p_1] = acc_60_1 + route_q[j_p_1 * 4 + e_p_1];
                        }
                    }
                    asm volatile("barrier.sync 3, 256;" ::: "memory");
                    if (tid_0 < 4) {
                        float values_r[4];
                        values_r[0] = route_out[tid_0 * 4];
                        values_r[1] = route_out[tid_0 * 4 + 1];
                        values_r[2] = route_out[tid_0 * 4 + 2];
                        values_r[3] = route_out[tid_0 * 4 + 3];
                        unsigned int encoded_r[4];
                        #pragma unroll
                        for (int e = 0; e < 4; e++) {
                            unsigned int bits_0_9 = __as_u32(values_r[e]);
                            if (bits_0_9 == 2147483648u) {
                                bits_0_9 = 0;
                            }
                            encoded_r[e] = bits_0_9 ^ 2147483648u;
                        }
                        int index_4 = ((publish_buffer * 16 + rank) * 4 + tid_0) * 32 + c_p;
                        unsigned long long offset_1 = (unsigned long long)index_4 * 16;
                        unsigned long long offset_r = offset_1;
                        unsigned long long base_r = route_peers[0];
                        asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_r + offset_r)), "r"((encoded_r)[0]), "r"((encoded_r)[1]), "r"((encoded_r)[2]), "r"((encoded_r)[3]) : "memory");
                        unsigned long long base_r_0 = route_peers[1];
                        asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_r_0 + offset_r)), "r"((encoded_r)[0]), "r"((encoded_r)[1]), "r"((encoded_r)[2]), "r"((encoded_r)[3]) : "memory");
                        unsigned long long base_r_1 = route_peers[2];
                        asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_r_1 + offset_r)), "r"((encoded_r)[0]), "r"((encoded_r)[1]), "r"((encoded_r)[2]), "r"((encoded_r)[3]) : "memory");
                        unsigned long long base_r_2 = route_peers[3];
                        asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_r_2 + offset_r)), "r"((encoded_r)[0]), "r"((encoded_r)[1]), "r"((encoded_r)[2]), "r"((encoded_r)[3]) : "memory");
                        unsigned long long base_r_3 = route_peers[4];
                        asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_r_3 + offset_r)), "r"((encoded_r)[0]), "r"((encoded_r)[1]), "r"((encoded_r)[2]), "r"((encoded_r)[3]) : "memory");
                        unsigned long long base_r_4 = route_peers[5];
                        asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_r_4 + offset_r)), "r"((encoded_r)[0]), "r"((encoded_r)[1]), "r"((encoded_r)[2]), "r"((encoded_r)[3]) : "memory");
                        unsigned long long base_r_5 = route_peers[6];
                        asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_r_5 + offset_r)), "r"((encoded_r)[0]), "r"((encoded_r)[1]), "r"((encoded_r)[2]), "r"((encoded_r)[3]) : "memory");
                        unsigned long long base_r_6 = route_peers[7];
                        asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_r_6 + offset_r)), "r"((encoded_r)[0]), "r"((encoded_r)[1]), "r"((encoded_r)[2]), "r"((encoded_r)[3]) : "memory");
                        unsigned long long base_r_7 = route_peers[8];
                        asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_r_7 + offset_r)), "r"((encoded_r)[0]), "r"((encoded_r)[1]), "r"((encoded_r)[2]), "r"((encoded_r)[3]) : "memory");
                        unsigned long long base_r_8 = route_peers[9];
                        asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_r_8 + offset_r)), "r"((encoded_r)[0]), "r"((encoded_r)[1]), "r"((encoded_r)[2]), "r"((encoded_r)[3]) : "memory");
                        unsigned long long base_r_9 = route_peers[10];
                        asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_r_9 + offset_r)), "r"((encoded_r)[0]), "r"((encoded_r)[1]), "r"((encoded_r)[2]), "r"((encoded_r)[3]) : "memory");
                        unsigned long long base_r_10 = route_peers[11];
                        asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_r_10 + offset_r)), "r"((encoded_r)[0]), "r"((encoded_r)[1]), "r"((encoded_r)[2]), "r"((encoded_r)[3]) : "memory");
                        unsigned long long base_r_11 = route_peers[12];
                        asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_r_11 + offset_r)), "r"((encoded_r)[0]), "r"((encoded_r)[1]), "r"((encoded_r)[2]), "r"((encoded_r)[3]) : "memory");
                        unsigned long long base_r_12 = route_peers[13];
                        asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_r_12 + offset_r)), "r"((encoded_r)[0]), "r"((encoded_r)[1]), "r"((encoded_r)[2]), "r"((encoded_r)[3]) : "memory");
                        unsigned long long base_r_13 = route_peers[14];
                        asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_r_13 + offset_r)), "r"((encoded_r)[0]), "r"((encoded_r)[1]), "r"((encoded_r)[2]), "r"((encoded_r)[3]) : "memory");
                        unsigned long long base_r_14 = route_peers[15];
                        asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_r_14 + offset_r)), "r"((encoded_r)[0]), "r"((encoded_r)[1]), "r"((encoded_r)[2]), "r"((encoded_r)[3]) : "memory");
                    }
                }
                if (warp_c == 0) {
                }
                if (warp_c == 7) {
                    asm volatile("fence.release.gpu;" ::: "memory");
                }
            } else {
                if (blockIdx.x >= 64) {
                    int c_q_1 = blockIdx.x - 64;
                    int v4_1 = tid_0;
                    if (v4_1 < 512) {
                        float _vec_load_65[4];
                        {
                            unsigned _v4_53_0;
                            unsigned _v4_53_1;
                            unsigned _v4_53_2;
                            unsigned _v4_53_3;
                            asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                                : "=r"(_v4_53_0), "=r"(_v4_53_1), "=r"(_v4_53_2), "=r"(_v4_53_3) : "l"((const void*)(RouteFold + (c_q_1 * 2048 + v4_1 * 4))) : "memory");
                            _vec_load_65[0 + 0] = __uint_as_float(_v4_53_0);
                            _vec_load_65[0 + 1] = __uint_as_float(_v4_53_1);
                            _vec_load_65[0 + 2] = __uint_as_float(_v4_53_2);
                            _vec_load_65[0 + 3] = __uint_as_float(_v4_53_3);
                        }
                        asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(route_fold_addr + (unsigned int)(v4_1 * 16)), "f"(_vec_load_65[0]), "f"(_vec_load_65[1]), "f"(_vec_load_65[2]), "f"(_vec_load_65[3]) : "memory");
                    }
                    int v4_0_1 = tid_0 + 256;
                    if (v4_0_1 < 512) {
                        float _vec_load_66[4];
                        {
                            unsigned _v4_54_0;
                            unsigned _v4_54_1;
                            unsigned _v4_54_2;
                            unsigned _v4_54_3;
                            asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                                : "=r"(_v4_54_0), "=r"(_v4_54_1), "=r"(_v4_54_2), "=r"(_v4_54_3) : "l"((const void*)(RouteFold + (c_q_1 * 2048 + v4_0_1 * 4))) : "memory");
                            _vec_load_66[0 + 0] = __uint_as_float(_v4_54_0);
                            _vec_load_66[0 + 1] = __uint_as_float(_v4_54_1);
                            _vec_load_66[0 + 2] = __uint_as_float(_v4_54_2);
                            _vec_load_66[0 + 3] = __uint_as_float(_v4_54_3);
                        }
                        asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(route_fold_addr + (unsigned int)(v4_0_1 * 16)), "f"(_vec_load_66[0]), "f"(_vec_load_66[1]), "f"(_vec_load_66[2]), "f"(_vec_load_66[3]) : "memory");
                    }
                    int lane_q_1 = lane;
                    int pair_q_2 = warp_c;
                    if (pair_q_2 < 16) {
                        int j_q_2 = pair_q_2 % 4;
                        int e_q_2 = pair_q_2 / 4;
                        float x_lane_2[12];
                        float g_lane_2[12];
                        int element_q_3 = j_q_2 * 6144 + rank * 384 + lane_q_1;
                        unsigned int _vec_load_67[1];
                        {
                            uint32_t _scalar_bits_55;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_55) : "l"((const void*)(Residual + (element_q_3 / 2))) : "memory");
                            _vec_load_67[0] = (unsigned int)_scalar_bits_55;
                        }
                        unsigned int bits_q_4 = _vec_load_67[0] << 16;
                        if (lane_q_1 % 2 != 0) {
                            bits_q_4 = _vec_load_67[0] & 4294901760u;
                        }
                        x_lane_2[0] = __uint_as_float(bits_q_4);
                        float _vec_load_68[1];
                        {
                            uint32_t _scalar_bits_56;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_56) : "l"((const void*)(RouteGate + ((c_q_1 * 4 + e_q_2) * 384 + lane_q_1))) : "memory");
                            _vec_load_68[0] = __uint_as_float(_scalar_bits_56);
                        }
                        g_lane_2[0] = _vec_load_68[0];
                        int element_q_0_2 = j_q_2 * 6144 + rank * 384 + lane_q_1 + 32;
                        unsigned int _vec_load_69[1];
                        {
                            uint32_t _scalar_bits_57;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_57) : "l"((const void*)(Residual + (element_q_0_2 / 2))) : "memory");
                            _vec_load_69[0] = (unsigned int)_scalar_bits_57;
                        }
                        unsigned int bits_q_1_2 = _vec_load_69[0] << 16;
                        if (lane_q_1 % 2 != 0) {
                            bits_q_1_2 = _vec_load_69[0] & 4294901760u;
                        }
                        x_lane_2[1] = __uint_as_float(bits_q_1_2);
                        float _vec_load_70[1];
                        {
                            uint32_t _scalar_bits_58;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_58) : "l"((const void*)(RouteGate + ((c_q_1 * 4 + e_q_2) * 384 + lane_q_1 + 32))) : "memory");
                            _vec_load_70[0] = __uint_as_float(_scalar_bits_58);
                        }
                        g_lane_2[1] = _vec_load_70[0];
                        int element_q_2_2 = j_q_2 * 6144 + rank * 384 + lane_q_1 + 64;
                        unsigned int _vec_load_71[1];
                        {
                            uint32_t _scalar_bits_59;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_59) : "l"((const void*)(Residual + (element_q_2_2 / 2))) : "memory");
                            _vec_load_71[0] = (unsigned int)_scalar_bits_59;
                        }
                        unsigned int bits_q_3_2 = _vec_load_71[0] << 16;
                        if (lane_q_1 % 2 != 0) {
                            bits_q_3_2 = _vec_load_71[0] & 4294901760u;
                        }
                        x_lane_2[2] = __uint_as_float(bits_q_3_2);
                        float _vec_load_72[1];
                        {
                            uint32_t _scalar_bits_60;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_60) : "l"((const void*)(RouteGate + ((c_q_1 * 4 + e_q_2) * 384 + lane_q_1 + 64))) : "memory");
                            _vec_load_72[0] = __uint_as_float(_scalar_bits_60);
                        }
                        g_lane_2[2] = _vec_load_72[0];
                        int element_q_4_2 = j_q_2 * 6144 + rank * 384 + lane_q_1 + 96;
                        unsigned int _vec_load_73[1];
                        {
                            uint32_t _scalar_bits_61;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_61) : "l"((const void*)(Residual + (element_q_4_2 / 2))) : "memory");
                            _vec_load_73[0] = (unsigned int)_scalar_bits_61;
                        }
                        unsigned int bits_q_5_2 = _vec_load_73[0] << 16;
                        if (lane_q_1 % 2 != 0) {
                            bits_q_5_2 = _vec_load_73[0] & 4294901760u;
                        }
                        x_lane_2[3] = __uint_as_float(bits_q_5_2);
                        float _vec_load_74[1];
                        {
                            uint32_t _scalar_bits_62;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_62) : "l"((const void*)(RouteGate + ((c_q_1 * 4 + e_q_2) * 384 + lane_q_1 + 96))) : "memory");
                            _vec_load_74[0] = __uint_as_float(_scalar_bits_62);
                        }
                        g_lane_2[3] = _vec_load_74[0];
                        int element_q_6_2 = j_q_2 * 6144 + rank * 384 + lane_q_1 + 128;
                        unsigned int _vec_load_75[1];
                        {
                            uint32_t _scalar_bits_63;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_63) : "l"((const void*)(Residual + (element_q_6_2 / 2))) : "memory");
                            _vec_load_75[0] = (unsigned int)_scalar_bits_63;
                        }
                        unsigned int bits_q_7_2 = _vec_load_75[0] << 16;
                        if (lane_q_1 % 2 != 0) {
                            bits_q_7_2 = _vec_load_75[0] & 4294901760u;
                        }
                        x_lane_2[4] = __uint_as_float(bits_q_7_2);
                        float _vec_load_76[1];
                        {
                            uint32_t _scalar_bits_64;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_64) : "l"((const void*)(RouteGate + ((c_q_1 * 4 + e_q_2) * 384 + lane_q_1 + 128))) : "memory");
                            _vec_load_76[0] = __uint_as_float(_scalar_bits_64);
                        }
                        g_lane_2[4] = _vec_load_76[0];
                        int element_q_8_2 = j_q_2 * 6144 + rank * 384 + lane_q_1 + 160;
                        unsigned int _vec_load_77[1];
                        {
                            uint32_t _scalar_bits_65;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_65) : "l"((const void*)(Residual + (element_q_8_2 / 2))) : "memory");
                            _vec_load_77[0] = (unsigned int)_scalar_bits_65;
                        }
                        unsigned int bits_q_9_2 = _vec_load_77[0] << 16;
                        if (lane_q_1 % 2 != 0) {
                            bits_q_9_2 = _vec_load_77[0] & 4294901760u;
                        }
                        x_lane_2[5] = __uint_as_float(bits_q_9_2);
                        float _vec_load_78[1];
                        {
                            uint32_t _scalar_bits_66;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_66) : "l"((const void*)(RouteGate + ((c_q_1 * 4 + e_q_2) * 384 + lane_q_1 + 160))) : "memory");
                            _vec_load_78[0] = __uint_as_float(_scalar_bits_66);
                        }
                        g_lane_2[5] = _vec_load_78[0];
                        int element_q_10_2 = j_q_2 * 6144 + rank * 384 + lane_q_1 + 192;
                        unsigned int _vec_load_79[1];
                        {
                            uint32_t _scalar_bits_67;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_67) : "l"((const void*)(Residual + (element_q_10_2 / 2))) : "memory");
                            _vec_load_79[0] = (unsigned int)_scalar_bits_67;
                        }
                        unsigned int bits_q_11_2 = _vec_load_79[0] << 16;
                        if (lane_q_1 % 2 != 0) {
                            bits_q_11_2 = _vec_load_79[0] & 4294901760u;
                        }
                        x_lane_2[6] = __uint_as_float(bits_q_11_2);
                        float _vec_load_80[1];
                        {
                            uint32_t _scalar_bits_68;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_68) : "l"((const void*)(RouteGate + ((c_q_1 * 4 + e_q_2) * 384 + lane_q_1 + 192))) : "memory");
                            _vec_load_80[0] = __uint_as_float(_scalar_bits_68);
                        }
                        g_lane_2[6] = _vec_load_80[0];
                        int element_q_12_2 = j_q_2 * 6144 + rank * 384 + lane_q_1 + 224;
                        unsigned int _vec_load_81[1];
                        {
                            uint32_t _scalar_bits_69;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_69) : "l"((const void*)(Residual + (element_q_12_2 / 2))) : "memory");
                            _vec_load_81[0] = (unsigned int)_scalar_bits_69;
                        }
                        unsigned int bits_q_13_2 = _vec_load_81[0] << 16;
                        if (lane_q_1 % 2 != 0) {
                            bits_q_13_2 = _vec_load_81[0] & 4294901760u;
                        }
                        x_lane_2[7] = __uint_as_float(bits_q_13_2);
                        float _vec_load_82[1];
                        {
                            uint32_t _scalar_bits_70;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_70) : "l"((const void*)(RouteGate + ((c_q_1 * 4 + e_q_2) * 384 + lane_q_1 + 224))) : "memory");
                            _vec_load_82[0] = __uint_as_float(_scalar_bits_70);
                        }
                        g_lane_2[7] = _vec_load_82[0];
                        int element_q_14_2 = j_q_2 * 6144 + rank * 384 + lane_q_1 + 256;
                        unsigned int _vec_load_83[1];
                        {
                            uint32_t _scalar_bits_71;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_71) : "l"((const void*)(Residual + (element_q_14_2 / 2))) : "memory");
                            _vec_load_83[0] = (unsigned int)_scalar_bits_71;
                        }
                        unsigned int bits_q_15_2 = _vec_load_83[0] << 16;
                        if (lane_q_1 % 2 != 0) {
                            bits_q_15_2 = _vec_load_83[0] & 4294901760u;
                        }
                        x_lane_2[8] = __uint_as_float(bits_q_15_2);
                        float _vec_load_84[1];
                        {
                            uint32_t _scalar_bits_72;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_72) : "l"((const void*)(RouteGate + ((c_q_1 * 4 + e_q_2) * 384 + lane_q_1 + 256))) : "memory");
                            _vec_load_84[0] = __uint_as_float(_scalar_bits_72);
                        }
                        g_lane_2[8] = _vec_load_84[0];
                        int element_q_16_2 = j_q_2 * 6144 + rank * 384 + lane_q_1 + 288;
                        unsigned int _vec_load_85[1];
                        {
                            uint32_t _scalar_bits_73;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_73) : "l"((const void*)(Residual + (element_q_16_2 / 2))) : "memory");
                            _vec_load_85[0] = (unsigned int)_scalar_bits_73;
                        }
                        unsigned int bits_q_17_2 = _vec_load_85[0] << 16;
                        if (lane_q_1 % 2 != 0) {
                            bits_q_17_2 = _vec_load_85[0] & 4294901760u;
                        }
                        x_lane_2[9] = __uint_as_float(bits_q_17_2);
                        float _vec_load_86[1];
                        {
                            uint32_t _scalar_bits_74;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_74) : "l"((const void*)(RouteGate + ((c_q_1 * 4 + e_q_2) * 384 + lane_q_1 + 288))) : "memory");
                            _vec_load_86[0] = __uint_as_float(_scalar_bits_74);
                        }
                        g_lane_2[9] = _vec_load_86[0];
                        int element_q_18_2 = j_q_2 * 6144 + rank * 384 + lane_q_1 + 320;
                        unsigned int _vec_load_87[1];
                        {
                            uint32_t _scalar_bits_75;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_75) : "l"((const void*)(Residual + (element_q_18_2 / 2))) : "memory");
                            _vec_load_87[0] = (unsigned int)_scalar_bits_75;
                        }
                        unsigned int bits_q_19_2 = _vec_load_87[0] << 16;
                        if (lane_q_1 % 2 != 0) {
                            bits_q_19_2 = _vec_load_87[0] & 4294901760u;
                        }
                        x_lane_2[10] = __uint_as_float(bits_q_19_2);
                        float _vec_load_88[1];
                        {
                            uint32_t _scalar_bits_76;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_76) : "l"((const void*)(RouteGate + ((c_q_1 * 4 + e_q_2) * 384 + lane_q_1 + 320))) : "memory");
                            _vec_load_88[0] = __uint_as_float(_scalar_bits_76);
                        }
                        g_lane_2[10] = _vec_load_88[0];
                        int element_q_20_2 = j_q_2 * 6144 + rank * 384 + lane_q_1 + 352;
                        unsigned int _vec_load_89[1];
                        {
                            uint32_t _scalar_bits_77;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_77) : "l"((const void*)(Residual + (element_q_20_2 / 2))) : "memory");
                            _vec_load_89[0] = (unsigned int)_scalar_bits_77;
                        }
                        unsigned int bits_q_21_2 = _vec_load_89[0] << 16;
                        if (lane_q_1 % 2 != 0) {
                            bits_q_21_2 = _vec_load_89[0] & 4294901760u;
                        }
                        x_lane_2[11] = __uint_as_float(bits_q_21_2);
                        float _vec_load_90[1];
                        {
                            uint32_t _scalar_bits_78;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_78) : "l"((const void*)(RouteGate + ((c_q_1 * 4 + e_q_2) * 384 + lane_q_1 + 352))) : "memory");
                            _vec_load_90[0] = __uint_as_float(_scalar_bits_78);
                        }
                        g_lane_2[11] = _vec_load_90[0];
                        float acc_3 = 0.0f;
                        #pragma unroll
                        for (int i_5 = 0; i_5 < 12; i_5++) {
                            float _fma_176 = __fmaf_rn(x_lane_2[i_5], g_lane_2[i_5], acc_3);
                            acc_3 = _fma_176;
                        }
                        float _shfl_xor_40 = __shfl_xor_sync(0xFFFFFFFF, acc_3, 16);
                        acc_3 = acc_3 + _shfl_xor_40;
                        float _shfl_xor_41 = __shfl_xor_sync(0xFFFFFFFF, acc_3, 8);
                        acc_3 = acc_3 + _shfl_xor_41;
                        float _shfl_xor_42 = __shfl_xor_sync(0xFFFFFFFF, acc_3, 4);
                        acc_3 = acc_3 + _shfl_xor_42;
                        float _shfl_xor_43 = __shfl_xor_sync(0xFFFFFFFF, acc_3, 2);
                        acc_3 = acc_3 + _shfl_xor_43;
                        float _shfl_xor_44 = __shfl_xor_sync(0xFFFFFFFF, acc_3, 1);
                        acc_3 = acc_3 + _shfl_xor_44;
                        if (lane_q_1 == 0) {
                            route_q[j_q_2 * 4 + e_q_2] = acc_3;
                        }
                    }
                    int pair_q_1_1 = warp_c + 8;
                    if (pair_q_1_1 < 16) {
                        int j_q_3 = pair_q_1_1 % 4;
                        int e_q_3 = pair_q_1_1 / 4;
                        float x_lane_3[12];
                        float g_lane_3[12];
                        int element_q_5 = j_q_3 * 6144 + rank * 384 + lane_q_1;
                        unsigned int _vec_load_91[1];
                        {
                            uint32_t _scalar_bits_79;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_79) : "l"((const void*)(Residual + (element_q_5 / 2))) : "memory");
                            _vec_load_91[0] = (unsigned int)_scalar_bits_79;
                        }
                        unsigned int bits_q_6 = _vec_load_91[0] << 16;
                        if (lane_q_1 % 2 != 0) {
                            bits_q_6 = _vec_load_91[0] & 4294901760u;
                        }
                        x_lane_3[0] = __uint_as_float(bits_q_6);
                        float _vec_load_92[1];
                        {
                            uint32_t _scalar_bits_80;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_80) : "l"((const void*)(RouteGate + ((c_q_1 * 4 + e_q_3) * 384 + lane_q_1))) : "memory");
                            _vec_load_92[0] = __uint_as_float(_scalar_bits_80);
                        }
                        g_lane_3[0] = _vec_load_92[0];
                        int element_q_0_3 = j_q_3 * 6144 + rank * 384 + lane_q_1 + 32;
                        unsigned int _vec_load_93[1];
                        {
                            uint32_t _scalar_bits_81;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_81) : "l"((const void*)(Residual + (element_q_0_3 / 2))) : "memory");
                            _vec_load_93[0] = (unsigned int)_scalar_bits_81;
                        }
                        unsigned int bits_q_1_3 = _vec_load_93[0] << 16;
                        if (lane_q_1 % 2 != 0) {
                            bits_q_1_3 = _vec_load_93[0] & 4294901760u;
                        }
                        x_lane_3[1] = __uint_as_float(bits_q_1_3);
                        float _vec_load_94[1];
                        {
                            uint32_t _scalar_bits_82;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_82) : "l"((const void*)(RouteGate + ((c_q_1 * 4 + e_q_3) * 384 + lane_q_1 + 32))) : "memory");
                            _vec_load_94[0] = __uint_as_float(_scalar_bits_82);
                        }
                        g_lane_3[1] = _vec_load_94[0];
                        int element_q_2_3 = j_q_3 * 6144 + rank * 384 + lane_q_1 + 64;
                        unsigned int _vec_load_95[1];
                        {
                            uint32_t _scalar_bits_83;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_83) : "l"((const void*)(Residual + (element_q_2_3 / 2))) : "memory");
                            _vec_load_95[0] = (unsigned int)_scalar_bits_83;
                        }
                        unsigned int bits_q_3_3 = _vec_load_95[0] << 16;
                        if (lane_q_1 % 2 != 0) {
                            bits_q_3_3 = _vec_load_95[0] & 4294901760u;
                        }
                        x_lane_3[2] = __uint_as_float(bits_q_3_3);
                        float _vec_load_96[1];
                        {
                            uint32_t _scalar_bits_84;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_84) : "l"((const void*)(RouteGate + ((c_q_1 * 4 + e_q_3) * 384 + lane_q_1 + 64))) : "memory");
                            _vec_load_96[0] = __uint_as_float(_scalar_bits_84);
                        }
                        g_lane_3[2] = _vec_load_96[0];
                        int element_q_4_3 = j_q_3 * 6144 + rank * 384 + lane_q_1 + 96;
                        unsigned int _vec_load_97[1];
                        {
                            uint32_t _scalar_bits_85;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_85) : "l"((const void*)(Residual + (element_q_4_3 / 2))) : "memory");
                            _vec_load_97[0] = (unsigned int)_scalar_bits_85;
                        }
                        unsigned int bits_q_5_3 = _vec_load_97[0] << 16;
                        if (lane_q_1 % 2 != 0) {
                            bits_q_5_3 = _vec_load_97[0] & 4294901760u;
                        }
                        x_lane_3[3] = __uint_as_float(bits_q_5_3);
                        float _vec_load_98[1];
                        {
                            uint32_t _scalar_bits_86;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_86) : "l"((const void*)(RouteGate + ((c_q_1 * 4 + e_q_3) * 384 + lane_q_1 + 96))) : "memory");
                            _vec_load_98[0] = __uint_as_float(_scalar_bits_86);
                        }
                        g_lane_3[3] = _vec_load_98[0];
                        int element_q_6_3 = j_q_3 * 6144 + rank * 384 + lane_q_1 + 128;
                        unsigned int _vec_load_99[1];
                        {
                            uint32_t _scalar_bits_87;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_87) : "l"((const void*)(Residual + (element_q_6_3 / 2))) : "memory");
                            _vec_load_99[0] = (unsigned int)_scalar_bits_87;
                        }
                        unsigned int bits_q_7_3 = _vec_load_99[0] << 16;
                        if (lane_q_1 % 2 != 0) {
                            bits_q_7_3 = _vec_load_99[0] & 4294901760u;
                        }
                        x_lane_3[4] = __uint_as_float(bits_q_7_3);
                        float _vec_load_100[1];
                        {
                            uint32_t _scalar_bits_88;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_88) : "l"((const void*)(RouteGate + ((c_q_1 * 4 + e_q_3) * 384 + lane_q_1 + 128))) : "memory");
                            _vec_load_100[0] = __uint_as_float(_scalar_bits_88);
                        }
                        g_lane_3[4] = _vec_load_100[0];
                        int element_q_8_3 = j_q_3 * 6144 + rank * 384 + lane_q_1 + 160;
                        unsigned int _vec_load_101[1];
                        {
                            uint32_t _scalar_bits_89;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_89) : "l"((const void*)(Residual + (element_q_8_3 / 2))) : "memory");
                            _vec_load_101[0] = (unsigned int)_scalar_bits_89;
                        }
                        unsigned int bits_q_9_3 = _vec_load_101[0] << 16;
                        if (lane_q_1 % 2 != 0) {
                            bits_q_9_3 = _vec_load_101[0] & 4294901760u;
                        }
                        x_lane_3[5] = __uint_as_float(bits_q_9_3);
                        float _vec_load_102[1];
                        {
                            uint32_t _scalar_bits_90;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_90) : "l"((const void*)(RouteGate + ((c_q_1 * 4 + e_q_3) * 384 + lane_q_1 + 160))) : "memory");
                            _vec_load_102[0] = __uint_as_float(_scalar_bits_90);
                        }
                        g_lane_3[5] = _vec_load_102[0];
                        int element_q_10_3 = j_q_3 * 6144 + rank * 384 + lane_q_1 + 192;
                        unsigned int _vec_load_103[1];
                        {
                            uint32_t _scalar_bits_91;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_91) : "l"((const void*)(Residual + (element_q_10_3 / 2))) : "memory");
                            _vec_load_103[0] = (unsigned int)_scalar_bits_91;
                        }
                        unsigned int bits_q_11_3 = _vec_load_103[0] << 16;
                        if (lane_q_1 % 2 != 0) {
                            bits_q_11_3 = _vec_load_103[0] & 4294901760u;
                        }
                        x_lane_3[6] = __uint_as_float(bits_q_11_3);
                        float _vec_load_104[1];
                        {
                            uint32_t _scalar_bits_92;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_92) : "l"((const void*)(RouteGate + ((c_q_1 * 4 + e_q_3) * 384 + lane_q_1 + 192))) : "memory");
                            _vec_load_104[0] = __uint_as_float(_scalar_bits_92);
                        }
                        g_lane_3[6] = _vec_load_104[0];
                        int element_q_12_3 = j_q_3 * 6144 + rank * 384 + lane_q_1 + 224;
                        unsigned int _vec_load_105[1];
                        {
                            uint32_t _scalar_bits_93;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_93) : "l"((const void*)(Residual + (element_q_12_3 / 2))) : "memory");
                            _vec_load_105[0] = (unsigned int)_scalar_bits_93;
                        }
                        unsigned int bits_q_13_3 = _vec_load_105[0] << 16;
                        if (lane_q_1 % 2 != 0) {
                            bits_q_13_3 = _vec_load_105[0] & 4294901760u;
                        }
                        x_lane_3[7] = __uint_as_float(bits_q_13_3);
                        float _vec_load_106[1];
                        {
                            uint32_t _scalar_bits_94;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_94) : "l"((const void*)(RouteGate + ((c_q_1 * 4 + e_q_3) * 384 + lane_q_1 + 224))) : "memory");
                            _vec_load_106[0] = __uint_as_float(_scalar_bits_94);
                        }
                        g_lane_3[7] = _vec_load_106[0];
                        int element_q_14_3 = j_q_3 * 6144 + rank * 384 + lane_q_1 + 256;
                        unsigned int _vec_load_107[1];
                        {
                            uint32_t _scalar_bits_95;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_95) : "l"((const void*)(Residual + (element_q_14_3 / 2))) : "memory");
                            _vec_load_107[0] = (unsigned int)_scalar_bits_95;
                        }
                        unsigned int bits_q_15_3 = _vec_load_107[0] << 16;
                        if (lane_q_1 % 2 != 0) {
                            bits_q_15_3 = _vec_load_107[0] & 4294901760u;
                        }
                        x_lane_3[8] = __uint_as_float(bits_q_15_3);
                        float _vec_load_108[1];
                        {
                            uint32_t _scalar_bits_96;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_96) : "l"((const void*)(RouteGate + ((c_q_1 * 4 + e_q_3) * 384 + lane_q_1 + 256))) : "memory");
                            _vec_load_108[0] = __uint_as_float(_scalar_bits_96);
                        }
                        g_lane_3[8] = _vec_load_108[0];
                        int element_q_16_3 = j_q_3 * 6144 + rank * 384 + lane_q_1 + 288;
                        unsigned int _vec_load_109[1];
                        {
                            uint32_t _scalar_bits_97;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_97) : "l"((const void*)(Residual + (element_q_16_3 / 2))) : "memory");
                            _vec_load_109[0] = (unsigned int)_scalar_bits_97;
                        }
                        unsigned int bits_q_17_3 = _vec_load_109[0] << 16;
                        if (lane_q_1 % 2 != 0) {
                            bits_q_17_3 = _vec_load_109[0] & 4294901760u;
                        }
                        x_lane_3[9] = __uint_as_float(bits_q_17_3);
                        float _vec_load_110[1];
                        {
                            uint32_t _scalar_bits_98;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_98) : "l"((const void*)(RouteGate + ((c_q_1 * 4 + e_q_3) * 384 + lane_q_1 + 288))) : "memory");
                            _vec_load_110[0] = __uint_as_float(_scalar_bits_98);
                        }
                        g_lane_3[9] = _vec_load_110[0];
                        int element_q_18_3 = j_q_3 * 6144 + rank * 384 + lane_q_1 + 320;
                        unsigned int _vec_load_111[1];
                        {
                            uint32_t _scalar_bits_99;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_99) : "l"((const void*)(Residual + (element_q_18_3 / 2))) : "memory");
                            _vec_load_111[0] = (unsigned int)_scalar_bits_99;
                        }
                        unsigned int bits_q_19_3 = _vec_load_111[0] << 16;
                        if (lane_q_1 % 2 != 0) {
                            bits_q_19_3 = _vec_load_111[0] & 4294901760u;
                        }
                        x_lane_3[10] = __uint_as_float(bits_q_19_3);
                        float _vec_load_112[1];
                        {
                            uint32_t _scalar_bits_100;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_100) : "l"((const void*)(RouteGate + ((c_q_1 * 4 + e_q_3) * 384 + lane_q_1 + 320))) : "memory");
                            _vec_load_112[0] = __uint_as_float(_scalar_bits_100);
                        }
                        g_lane_3[10] = _vec_load_112[0];
                        int element_q_20_3 = j_q_3 * 6144 + rank * 384 + lane_q_1 + 352;
                        unsigned int _vec_load_113[1];
                        {
                            uint32_t _scalar_bits_101;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_101) : "l"((const void*)(Residual + (element_q_20_3 / 2))) : "memory");
                            _vec_load_113[0] = (unsigned int)_scalar_bits_101;
                        }
                        unsigned int bits_q_21_3 = _vec_load_113[0] << 16;
                        if (lane_q_1 % 2 != 0) {
                            bits_q_21_3 = _vec_load_113[0] & 4294901760u;
                        }
                        x_lane_3[11] = __uint_as_float(bits_q_21_3);
                        float _vec_load_114[1];
                        {
                            uint32_t _scalar_bits_102;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_102) : "l"((const void*)(RouteGate + ((c_q_1 * 4 + e_q_3) * 384 + lane_q_1 + 352))) : "memory");
                            _vec_load_114[0] = __uint_as_float(_scalar_bits_102);
                        }
                        g_lane_3[11] = _vec_load_114[0];
                        float acc_4 = 0.0f;
                        #pragma unroll
                        for (int i_6 = 0; i_6 < 12; i_6++) {
                            float _fma_177 = __fmaf_rn(x_lane_3[i_6], g_lane_3[i_6], acc_4);
                            acc_4 = _fma_177;
                        }
                        float _shfl_xor_45 = __shfl_xor_sync(0xFFFFFFFF, acc_4, 16);
                        acc_4 = acc_4 + _shfl_xor_45;
                        float _shfl_xor_46 = __shfl_xor_sync(0xFFFFFFFF, acc_4, 8);
                        acc_4 = acc_4 + _shfl_xor_46;
                        float _shfl_xor_47 = __shfl_xor_sync(0xFFFFFFFF, acc_4, 4);
                        acc_4 = acc_4 + _shfl_xor_47;
                        float _shfl_xor_48 = __shfl_xor_sync(0xFFFFFFFF, acc_4, 2);
                        acc_4 = acc_4 + _shfl_xor_48;
                        float _shfl_xor_49 = __shfl_xor_sync(0xFFFFFFFF, acc_4, 1);
                        acc_4 = acc_4 + _shfl_xor_49;
                        if (lane_q_1 == 0) {
                            route_q[j_q_3 * 4 + e_q_3] = acc_4;
                        }
                    }
                }
                asm volatile("griddepcontrol.wait;" ::: "memory");
                asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
                if (warp_c == 0) {
                }
                int _vec_load_115[1];
                {
                    uint32_t _scalar_bits_103;
                    asm volatile("ld.global.cg.b32 %0, [%1];"
                        : "=r"(_scalar_bits_103) : "l"((const void*)(Epoch + (0))) : "memory");
                    _vec_load_115[0] = (int32_t)_scalar_bits_103;
                }
                int epoch_o_2 = _vec_load_115[0];
                int ordinal_o_2 = ordinal;
                unsigned int tag_o_2 = ((unsigned int)epoch_o_2 & 67108863) << 6 | (unsigned int)ordinal_o_2;
                int lane_0 = lane;
                int i_7 = tid_0;
                unsigned int words_1[4];
                words_1[0] = 0;
                words_1[1] = 0;
                words_1[2] = 0;
                words_1[3] = 0;
                int word_q_1 = (i_7 / 64 * 512 + i_7 % 64 * 8) / 2;
                unsigned int pending_q_1 = 0;
                if (i_7 < 256) {
                    pending_q_1 = 3;
                }
                unsigned long long got_q_1[4];
                got_q_1[0] = 0;
                got_q_1[1] = 0;
                got_q_1[2] = 0;
                got_q_1[3] = 0;
                for (int _poll_1 = 0; _poll_1 < 1; _poll_1 += 0) {
                    if ((pending_q_1 & 1) != 0) {
                        uint64_t pair_load_0_2, pair_load_1_2;
                        asm volatile("ld.relaxed.gpu.global.v2.u64 {%0, %1}, [%2];" : "=l"(pair_load_0_2), "=l"(pair_load_1_2) : "l"((uint64_t)(OWords + word_q_1)) : "memory");
                        got_q_1[0] = pair_load_0_2;
                        got_q_1[1] = pair_load_1_2;
                    }
                    if ((pending_q_1 & 2) != 0) {
                        uint64_t pair_load_0_3, pair_load_1_3;
                        asm volatile("ld.relaxed.gpu.global.v2.u64 {%0, %1}, [%2];" : "=l"(pair_load_0_3), "=l"(pair_load_1_3) : "l"((uint64_t)(OWords + (word_q_1 + 2))) : "memory");
                        got_q_1[2] = pair_load_0_3;
                        got_q_1[3] = pair_load_1_3;
                    }
                    if ((pending_q_1 & 1) != 0) {
                        if ((unsigned int)(got_q_1[0] >> 32) == tag_o_2 && (unsigned int)(got_q_1[1] >> 32) == tag_o_2) {
                            pending_q_1 = pending_q_1 ^ 1;
                        }
                    }
                    if ((pending_q_1 & 2) != 0) {
                        if ((unsigned int)(got_q_1[2] >> 32) == tag_o_2 && (unsigned int)(got_q_1[3] >> 32) == tag_o_2) {
                            pending_q_1 = pending_q_1 ^ 2;
                        }
                    }
                    int _vote_11 = __any_sync(0xFFFFFFFF, pending_q_1 != 0);
                    if (_vote_11 == 0) {
                        break;
                    }
                }
                words_1[0] = (unsigned int)got_q_1[0];
                words_1[1] = (unsigned int)got_q_1[1];
                words_1[2] = (unsigned int)got_q_1[2];
                words_1[3] = (unsigned int)got_q_1[3];
                float low_3 = __uint_as_float(words_1[0] << 16);
                float high_2 = __uint_as_float(words_1[0] & 4294901760u);
                float low_1_1 = __uint_as_float(words_1[1] << 16);
                float high_2_1 = __uint_as_float(words_1[1] & 4294901760u);
                float low_3_1 = __uint_as_float(words_1[2] << 16);
                float high_4 = __uint_as_float(words_1[2] & 4294901760u);
                float low_5 = __uint_as_float(words_1[3] << 16);
                float high_6 = __uint_as_float(words_1[3] & 4294901760u);
                float _fabs_8 = fabsf(low_3);
                float amax_1 = _fabs_8;
                float _fabs_9 = fabsf(high_2);
                float _max_217 = max_noftz(amax_1, _fabs_9);
                amax_1 = _max_217;
                float _fabs_10 = fabsf(low_1_1);
                float _max_218 = max_noftz(amax_1, _fabs_10);
                amax_1 = _max_218;
                float _fabs_11 = fabsf(high_2_1);
                float _max_219 = max_noftz(amax_1, _fabs_11);
                amax_1 = _max_219;
                float _fabs_12 = fabsf(low_3_1);
                float _max_220 = max_noftz(amax_1, _fabs_12);
                amax_1 = _max_220;
                float _fabs_13 = fabsf(high_4);
                float _max_221 = max_noftz(amax_1, _fabs_13);
                amax_1 = _max_221;
                float _fabs_14 = fabsf(low_5);
                float _max_222 = max_noftz(amax_1, _fabs_14);
                amax_1 = _max_222;
                float _fabs_15 = fabsf(high_6);
                float _max_223 = max_noftz(amax_1, _fabs_15);
                amax_1 = _max_223;
                float _shfl_xor_50 = __shfl_xor_sync(0xFFFFFFFF, amax_1, 1);
                float _max_224 = max_noftz(amax_1, _shfl_xor_50);
                amax_1 = _max_224;
                float _shfl_xor_51 = __shfl_xor_sync(0xFFFFFFFF, amax_1, 2);
                float _max_225 = max_noftz(amax_1, _shfl_xor_51);
                amax_1 = _max_225;
                unsigned int bits_7 = __as_u32(amax_1 * 0.0022321429569274187f);
                unsigned int exponent_1 = bits_7 >> 23 & 255;
                unsigned int mantissa_1 = bits_7 & 8388607;
                unsigned int bump_1 = 0;
                if (mantissa_1 != 0) {
                    bump_1 = 1;
                }
                if (exponent_1 == 0 && mantissa_1 <= 4194304) {
                    bump_1 = 0;
                }
                unsigned int result_1 = exponent_1 + bump_1;
                if (result_1 > 254) {
                    result_1 = 254;
                }
                if (amax_1 * 0.0022321429569274187f <= 0.0f) {
                    result_1 = 0;
                }
                float inv_1 = 0.0f;
                if (result_1 != 0) {
                    int exponent_0_1 = 254 - (int)result_1;
                    if (exponent_0_1 < 0) {
                        exponent_0_1 = 0;
                    }
                    inv_1 = __uint_as_float((unsigned int)exponent_0_1 << 23);
                }
                float _min_164 = fminf(low_3 * inv_1, 448.0f);
                float _max_226 = max_noftz(_min_164, -448.0f);
                float sa_1 = _max_226;
                float _min_165 = fminf(high_2 * inv_1, 448.0f);
                float _max_227 = max_noftz(_min_165, -448.0f);
                float sb_1 = _max_227;
                uint16_t _e4m3x2_f32_172;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_172) : "f"(sb_1), "f"(sa_1));
                unsigned int word_1 = (unsigned int)_e4m3x2_f32_172;
                float _min_166 = fminf(low_1_1 * inv_1, 448.0f);
                float _max_228 = max_noftz(_min_166, -448.0f);
                float sa_8 = _max_228;
                float _min_167 = fminf(high_2_1 * inv_1, 448.0f);
                float _max_229 = max_noftz(_min_167, -448.0f);
                float sb_9 = _max_229;
                uint16_t _e4m3x2_f32_173;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_173) : "f"(sb_9), "f"(sa_8));
                unsigned int word_10 = (unsigned int)_e4m3x2_f32_173;
                float _min_168 = fminf(low_3_1 * inv_1, 448.0f);
                float _max_230 = max_noftz(_min_168, -448.0f);
                float sa_11 = _max_230;
                float _min_169 = fminf(high_4 * inv_1, 448.0f);
                float _max_231 = max_noftz(_min_169, -448.0f);
                float sb_12 = _max_231;
                uint16_t _e4m3x2_f32_174;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_174) : "f"(sb_12), "f"(sa_11));
                unsigned int word_13 = (unsigned int)_e4m3x2_f32_174;
                float _min_170 = fminf(low_5 * inv_1, 448.0f);
                float _max_232 = max_noftz(_min_170, -448.0f);
                float sa_14 = _max_232;
                float _min_171 = fminf(high_6 * inv_1, 448.0f);
                float _max_233 = max_noftz(_min_171, -448.0f);
                float sb_15 = _max_233;
                uint16_t _e4m3x2_f32_175;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_175) : "f"(sb_15), "f"(sa_14));
                unsigned int word_16 = (unsigned int)_e4m3x2_f32_175;
                if (i_7 < 256) {
                    int row_1 = i_7 / 64;
                    int group_2 = i_7 % 64;
                    int base_2 = (row_1 * 528 + group_2 * 8) / 4;
                    codes32[base_2] = word_1 | word_10 << 16;
                    codes32[base_2 + 1] = word_13 | word_16 << 16;
                    if (lane_0 % 4 == 0) {
                        unsigned int bits_0_10 = result_1 << 23;
                        if (result_1 == 0) {
                            bits_0_10 = 4194304;
                        }
                        float value_10 = __uint_as_float(bits_0_10);
                        x_scales[row_1 * 16 + group_2 / 4] = value_10;
                    }
                }
                asm volatile("barrier.sync 3, 256;" ::: "memory");
                if (warp_c == 0) {
                }
                mbarrier_wait(weights_full_addr, 0);
                if (warp_c == 0) {
                }
                int lane_17 = lane;
                int g_2 = lane_17 / 4;
                int t_9 = lane_17 % 4;
                int matrix_row_1 = lane_17 % 8 + 8 * (lane_17 / 8 % 2);
                int matrix_half_1 = lane_17 / 16;
                float d_1[32];
                int tile_1 = warp_c / 4;
                int column_1 = 32 * (warp_c % 4) + 16 * matrix_half_1;
                int r_1 = tile_1 * 16 + matrix_row_1;
                unsigned int a_1[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a_1[0]), "=r"(a_1[1]), "=r"(a_1[2]), "=r"(a_1[3])
                    : "r"(w_tiles_addr + (unsigned int)(column_1 / 128 * 8192) + (unsigned int)(r_1 * 128) + (unsigned int)((column_1 % 128 / 16 ^ r_1 % 8) * 16))
                    : "memory");
                unsigned int b_1[2];
                b_1[0] = 0;
                b_1[1] = 0;
                if (g_2 < 4) {
                    int word_0_8 = (g_2 * 528 + 32 * (warp_c % 4) + 4 * t_9) / 4;
                    b_1[0] = codes32[word_0_8];
                    b_1[1] = codes32[word_0_8 + 4];
                }
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(d_1[0]), "=f"(d_1[1]), "=f"(d_1[2]), "=f"(d_1[3])
                    : "r"(a_1[0]), "r"(a_1[1]), "r"(a_1[2]), "r"(a_1[3]), "r"(b_1[0]), "r"(b_1[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                int column_18_1 = 32 * (warp_c % 4 + 4) + 16 * matrix_half_1;
                int r_19 = tile_1 * 16 + matrix_row_1;
                unsigned int a_20[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a_20[0]), "=r"(a_20[1]), "=r"(a_20[2]), "=r"(a_20[3])
                    : "r"(w_tiles_addr + (unsigned int)(column_18_1 / 128 * 8192) + (unsigned int)(r_19 * 128) + (unsigned int)((column_18_1 % 128 / 16 ^ r_19 % 8) * 16))
                    : "memory");
                unsigned int b_21[2];
                b_21[0] = 0;
                b_21[1] = 0;
                if (g_2 < 4) {
                    int word_0_9 = (g_2 * 528 + 32 * (warp_c % 4 + 4) + 4 * t_9) / 4;
                    b_21[0] = codes32[word_0_9];
                    b_21[1] = codes32[word_0_9 + 4];
                }
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(d_1[4]), "=f"(d_1[(4) + 1]), "=f"(d_1[(4) + 2]), "=f"(d_1[(4) + 3])
                    : "r"(a_20[0]), "r"(a_20[1]), "r"(a_20[2]), "r"(a_20[3]), "r"(b_21[0]), "r"(b_21[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                int column_22 = 32 * (warp_c % 4 + 8) + 16 * matrix_half_1;
                int r_23 = tile_1 * 16 + matrix_row_1;
                unsigned int a_24[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a_24[0]), "=r"(a_24[1]), "=r"(a_24[2]), "=r"(a_24[3])
                    : "r"(w_tiles_addr + (unsigned int)(column_22 / 128 * 8192) + (unsigned int)(r_23 * 128) + (unsigned int)((column_22 % 128 / 16 ^ r_23 % 8) * 16))
                    : "memory");
                unsigned int b_25[2];
                b_25[0] = 0;
                b_25[1] = 0;
                if (g_2 < 4) {
                    int word_0_10 = (g_2 * 528 + 32 * (warp_c % 4 + 8) + 4 * t_9) / 4;
                    b_25[0] = codes32[word_0_10];
                    b_25[1] = codes32[word_0_10 + 4];
                }
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(d_1[8]), "=f"(d_1[(8) + 1]), "=f"(d_1[(8) + 2]), "=f"(d_1[(8) + 3])
                    : "r"(a_24[0]), "r"(a_24[1]), "r"(a_24[2]), "r"(a_24[3]), "r"(b_25[0]), "r"(b_25[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                int column_26 = 32 * (warp_c % 4 + 12) + 16 * matrix_half_1;
                int r_27 = tile_1 * 16 + matrix_row_1;
                unsigned int a_28[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a_28[0]), "=r"(a_28[1]), "=r"(a_28[2]), "=r"(a_28[3])
                    : "r"(w_tiles_addr + (unsigned int)(column_26 / 128 * 8192) + (unsigned int)(r_27 * 128) + (unsigned int)((column_26 % 128 / 16 ^ r_27 % 8) * 16))
                    : "memory");
                unsigned int b_29[2];
                b_29[0] = 0;
                b_29[1] = 0;
                if (g_2 < 4) {
                    int word_0_11 = (g_2 * 528 + 32 * (warp_c % 4 + 12) + 4 * t_9) / 4;
                    b_29[0] = codes32[word_0_11];
                    b_29[1] = codes32[word_0_11 + 4];
                }
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(d_1[12]), "=f"(d_1[(12) + 1]), "=f"(d_1[(12) + 2]), "=f"(d_1[(12) + 3])
                    : "r"(a_28[0]), "r"(a_28[1]), "r"(a_28[2]), "r"(a_28[3]), "r"(b_29[0]), "r"(b_29[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                int tile_30 = warp_c / 4 + 2;
                int column_31 = 32 * (warp_c % 4) + 16 * matrix_half_1;
                int r_32 = tile_30 * 16 + matrix_row_1;
                unsigned int a_33[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a_33[0]), "=r"(a_33[1]), "=r"(a_33[2]), "=r"(a_33[3])
                    : "r"(w_tiles_addr + (unsigned int)(column_31 / 128 * 8192) + (unsigned int)(r_32 * 128) + (unsigned int)((column_31 % 128 / 16 ^ r_32 % 8) * 16))
                    : "memory");
                unsigned int b_34[2];
                b_34[0] = 0;
                b_34[1] = 0;
                if (g_2 < 4) {
                    int word_0_12 = (g_2 * 528 + 32 * (warp_c % 4) + 4 * t_9) / 4;
                    b_34[0] = codes32[word_0_12];
                    b_34[1] = codes32[word_0_12 + 4];
                }
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(d_1[16]), "=f"(d_1[(16) + 1]), "=f"(d_1[(16) + 2]), "=f"(d_1[(16) + 3])
                    : "r"(a_33[0]), "r"(a_33[1]), "r"(a_33[2]), "r"(a_33[3]), "r"(b_34[0]), "r"(b_34[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                int column_35 = 32 * (warp_c % 4 + 4) + 16 * matrix_half_1;
                int r_36 = tile_30 * 16 + matrix_row_1;
                unsigned int a_37[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a_37[0]), "=r"(a_37[1]), "=r"(a_37[2]), "=r"(a_37[3])
                    : "r"(w_tiles_addr + (unsigned int)(column_35 / 128 * 8192) + (unsigned int)(r_36 * 128) + (unsigned int)((column_35 % 128 / 16 ^ r_36 % 8) * 16))
                    : "memory");
                unsigned int b_38[2];
                b_38[0] = 0;
                b_38[1] = 0;
                if (g_2 < 4) {
                    int word_0_13 = (g_2 * 528 + 32 * (warp_c % 4 + 4) + 4 * t_9) / 4;
                    b_38[0] = codes32[word_0_13];
                    b_38[1] = codes32[word_0_13 + 4];
                }
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(d_1[20]), "=f"(d_1[(20) + 1]), "=f"(d_1[(20) + 2]), "=f"(d_1[(20) + 3])
                    : "r"(a_37[0]), "r"(a_37[1]), "r"(a_37[2]), "r"(a_37[3]), "r"(b_38[0]), "r"(b_38[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                int column_39 = 32 * (warp_c % 4 + 8) + 16 * matrix_half_1;
                int r_40 = tile_30 * 16 + matrix_row_1;
                unsigned int a_41[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a_41[0]), "=r"(a_41[1]), "=r"(a_41[2]), "=r"(a_41[3])
                    : "r"(w_tiles_addr + (unsigned int)(column_39 / 128 * 8192) + (unsigned int)(r_40 * 128) + (unsigned int)((column_39 % 128 / 16 ^ r_40 % 8) * 16))
                    : "memory");
                unsigned int b_42[2];
                b_42[0] = 0;
                b_42[1] = 0;
                if (g_2 < 4) {
                    int word_0_14 = (g_2 * 528 + 32 * (warp_c % 4 + 8) + 4 * t_9) / 4;
                    b_42[0] = codes32[word_0_14];
                    b_42[1] = codes32[word_0_14 + 4];
                }
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(d_1[24]), "=f"(d_1[(24) + 1]), "=f"(d_1[(24) + 2]), "=f"(d_1[(24) + 3])
                    : "r"(a_41[0]), "r"(a_41[1]), "r"(a_41[2]), "r"(a_41[3]), "r"(b_42[0]), "r"(b_42[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                int column_43 = 32 * (warp_c % 4 + 12) + 16 * matrix_half_1;
                int r_44 = tile_30 * 16 + matrix_row_1;
                unsigned int a_45[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a_45[0]), "=r"(a_45[1]), "=r"(a_45[2]), "=r"(a_45[3])
                    : "r"(w_tiles_addr + (unsigned int)(column_43 / 128 * 8192) + (unsigned int)(r_44 * 128) + (unsigned int)((column_43 % 128 / 16 ^ r_44 % 8) * 16))
                    : "memory");
                unsigned int b_46[2];
                b_46[0] = 0;
                b_46[1] = 0;
                if (g_2 < 4) {
                    int word_0_15 = (g_2 * 528 + 32 * (warp_c % 4 + 12) + 4 * t_9) / 4;
                    b_46[0] = codes32[word_0_15];
                    b_46[1] = codes32[word_0_15 + 4];
                }
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(d_1[28]), "=f"(d_1[(28) + 1]), "=f"(d_1[(28) + 2]), "=f"(d_1[(28) + 3])
                    : "r"(a_45[0]), "r"(a_45[1]), "r"(a_45[2]), "r"(a_45[3]), "r"(b_46[0]), "r"(b_46[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                int tile2_1 = warp_c / 4;
                float acc_5[4];
                acc_5[0] = 0.0f;
                acc_5[1] = 0.0f;
                acc_5[2] = 0.0f;
                acc_5[3] = 0.0f;
                uint8_t byte_lo_1 = w_scales[(tile2_1 * 16 + g_2) * 16 + warp_c % 4];
                uint8_t byte_hi_1 = w_scales[(tile2_1 * 16 + g_2 + 8) * 16 + warp_c % 4];
                unsigned int bits_47 = (unsigned int)byte_lo_1 << 23;
                if ((unsigned int)byte_lo_1 == 0) {
                    bits_47 = 4194304;
                }
                float value_11 = __uint_as_float(bits_47);
                unsigned int bits_48 = (unsigned int)byte_hi_1 << 23;
                if ((unsigned int)byte_hi_1 == 0) {
                    bits_48 = 4194304;
                }
                float value_49 = __uint_as_float(bits_48);
                float x0_1 = 0.0f;
                float x1_1 = 0.0f;
                if (2 * t_9 < 4) {
                    x0_1 = x_scales[2 * t_9 * 16 + warp_c % 4];
                }
                if (2 * t_9 + 1 < 4) {
                    x1_1 = x_scales[(2 * t_9 + 1) * 16 + warp_c % 4];
                }
                float _fma_178 = __fmaf_rn(d_1[0], value_11 * x0_1, acc_5[0]);
                acc_5[0] = _fma_178;
                float _fma_179 = __fmaf_rn(d_1[1], value_11 * x1_1, acc_5[1]);
                acc_5[1] = _fma_179;
                float _fma_180 = __fmaf_rn(d_1[2], value_49 * x0_1, acc_5[2]);
                acc_5[2] = _fma_180;
                float _fma_181 = __fmaf_rn(d_1[3], value_49 * x1_1, acc_5[3]);
                acc_5[3] = _fma_181;
                uint8_t byte_lo_50 = w_scales[(tile2_1 * 16 + g_2) * 16 + (warp_c % 4 + 4)];
                uint8_t byte_hi_51 = w_scales[(tile2_1 * 16 + g_2 + 8) * 16 + (warp_c % 4 + 4)];
                unsigned int bits_52 = (unsigned int)byte_lo_50 << 23;
                if ((unsigned int)byte_lo_50 == 0) {
                    bits_52 = 4194304;
                }
                float value_53 = __uint_as_float(bits_52);
                unsigned int bits_54 = (unsigned int)byte_hi_51 << 23;
                if ((unsigned int)byte_hi_51 == 0) {
                    bits_54 = 4194304;
                }
                float value_55 = __uint_as_float(bits_54);
                float x0_56 = 0.0f;
                float x1_57 = 0.0f;
                if (2 * t_9 < 4) {
                    x0_56 = x_scales[2 * t_9 * 16 + (warp_c % 4 + 4)];
                }
                if (2 * t_9 + 1 < 4) {
                    x1_57 = x_scales[(2 * t_9 + 1) * 16 + (warp_c % 4 + 4)];
                }
                float _fma_182 = __fmaf_rn(d_1[4], value_53 * x0_56, acc_5[0]);
                acc_5[0] = _fma_182;
                float _fma_183 = __fmaf_rn(d_1[5], value_53 * x1_57, acc_5[1]);
                acc_5[1] = _fma_183;
                float _fma_184 = __fmaf_rn(d_1[6], value_55 * x0_56, acc_5[2]);
                acc_5[2] = _fma_184;
                float _fma_185 = __fmaf_rn(d_1[7], value_55 * x1_57, acc_5[3]);
                acc_5[3] = _fma_185;
                uint8_t byte_lo_58 = w_scales[(tile2_1 * 16 + g_2) * 16 + (warp_c % 4 + 8)];
                uint8_t byte_hi_59 = w_scales[(tile2_1 * 16 + g_2 + 8) * 16 + (warp_c % 4 + 8)];
                unsigned int bits_60 = (unsigned int)byte_lo_58 << 23;
                if ((unsigned int)byte_lo_58 == 0) {
                    bits_60 = 4194304;
                }
                float value_61 = __uint_as_float(bits_60);
                unsigned int bits_62 = (unsigned int)byte_hi_59 << 23;
                if ((unsigned int)byte_hi_59 == 0) {
                    bits_62 = 4194304;
                }
                float value_63 = __uint_as_float(bits_62);
                float x0_64 = 0.0f;
                float x1_65 = 0.0f;
                if (2 * t_9 < 4) {
                    x0_64 = x_scales[2 * t_9 * 16 + (warp_c % 4 + 8)];
                }
                if (2 * t_9 + 1 < 4) {
                    x1_65 = x_scales[(2 * t_9 + 1) * 16 + (warp_c % 4 + 8)];
                }
                float _fma_186 = __fmaf_rn(d_1[8], value_61 * x0_64, acc_5[0]);
                acc_5[0] = _fma_186;
                float _fma_187 = __fmaf_rn(d_1[9], value_61 * x1_65, acc_5[1]);
                acc_5[1] = _fma_187;
                float _fma_188 = __fmaf_rn(d_1[10], value_63 * x0_64, acc_5[2]);
                acc_5[2] = _fma_188;
                float _fma_189 = __fmaf_rn(d_1[11], value_63 * x1_65, acc_5[3]);
                acc_5[3] = _fma_189;
                uint8_t byte_lo_66 = w_scales[(tile2_1 * 16 + g_2) * 16 + (warp_c % 4 + 12)];
                uint8_t byte_hi_67 = w_scales[(tile2_1 * 16 + g_2 + 8) * 16 + (warp_c % 4 + 12)];
                unsigned int bits_68 = (unsigned int)byte_lo_66 << 23;
                if ((unsigned int)byte_lo_66 == 0) {
                    bits_68 = 4194304;
                }
                float value_69 = __uint_as_float(bits_68);
                unsigned int bits_70 = (unsigned int)byte_hi_67 << 23;
                if ((unsigned int)byte_hi_67 == 0) {
                    bits_70 = 4194304;
                }
                float value_71 = __uint_as_float(bits_70);
                float x0_72 = 0.0f;
                float x1_73 = 0.0f;
                if (2 * t_9 < 4) {
                    x0_72 = x_scales[2 * t_9 * 16 + (warp_c % 4 + 12)];
                }
                if (2 * t_9 + 1 < 4) {
                    x1_73 = x_scales[(2 * t_9 + 1) * 16 + (warp_c % 4 + 12)];
                }
                float _fma_190 = __fmaf_rn(d_1[12], value_69 * x0_72, acc_5[0]);
                acc_5[0] = _fma_190;
                float _fma_191 = __fmaf_rn(d_1[13], value_69 * x1_73, acc_5[1]);
                acc_5[1] = _fma_191;
                float _fma_192 = __fmaf_rn(d_1[14], value_71 * x0_72, acc_5[2]);
                acc_5[2] = _fma_192;
                float _fma_193 = __fmaf_rn(d_1[15], value_71 * x1_73, acc_5[3]);
                acc_5[3] = _fma_193;
                int base_3 = ((tile2_1 * 4 + warp_c % 4) * 32 + lane_17) * 4;
                partial[base_3] = acc_5[0];
                partial[base_3 + 1] = acc_5[1];
                partial[base_3 + 2] = acc_5[2];
                partial[base_3 + 3] = acc_5[3];
                int tile2_74 = warp_c / 4 + 2;
                float acc_75[4];
                acc_75[0] = 0.0f;
                acc_75[1] = 0.0f;
                acc_75[2] = 0.0f;
                acc_75[3] = 0.0f;
                uint8_t byte_lo_76 = w_scales[(tile2_74 * 16 + g_2) * 16 + warp_c % 4];
                uint8_t byte_hi_77 = w_scales[(tile2_74 * 16 + g_2 + 8) * 16 + warp_c % 4];
                unsigned int bits_78 = (unsigned int)byte_lo_76 << 23;
                if ((unsigned int)byte_lo_76 == 0) {
                    bits_78 = 4194304;
                }
                float value_79 = __uint_as_float(bits_78);
                unsigned int bits_80 = (unsigned int)byte_hi_77 << 23;
                if ((unsigned int)byte_hi_77 == 0) {
                    bits_80 = 4194304;
                }
                float value_81 = __uint_as_float(bits_80);
                float x0_82 = 0.0f;
                float x1_83 = 0.0f;
                if (2 * t_9 < 4) {
                    x0_82 = x_scales[2 * t_9 * 16 + warp_c % 4];
                }
                if (2 * t_9 + 1 < 4) {
                    x1_83 = x_scales[(2 * t_9 + 1) * 16 + warp_c % 4];
                }
                float _fma_194 = __fmaf_rn(d_1[16], value_79 * x0_82, acc_75[0]);
                acc_75[0] = _fma_194;
                float _fma_195 = __fmaf_rn(d_1[17], value_79 * x1_83, acc_75[1]);
                acc_75[1] = _fma_195;
                float _fma_196 = __fmaf_rn(d_1[18], value_81 * x0_82, acc_75[2]);
                acc_75[2] = _fma_196;
                float _fma_197 = __fmaf_rn(d_1[19], value_81 * x1_83, acc_75[3]);
                acc_75[3] = _fma_197;
                uint8_t byte_lo_84 = w_scales[(tile2_74 * 16 + g_2) * 16 + (warp_c % 4 + 4)];
                uint8_t byte_hi_85 = w_scales[(tile2_74 * 16 + g_2 + 8) * 16 + (warp_c % 4 + 4)];
                unsigned int bits_86 = (unsigned int)byte_lo_84 << 23;
                if ((unsigned int)byte_lo_84 == 0) {
                    bits_86 = 4194304;
                }
                float value_87 = __uint_as_float(bits_86);
                unsigned int bits_88 = (unsigned int)byte_hi_85 << 23;
                if ((unsigned int)byte_hi_85 == 0) {
                    bits_88 = 4194304;
                }
                float value_89 = __uint_as_float(bits_88);
                float x0_90 = 0.0f;
                float x1_91 = 0.0f;
                if (2 * t_9 < 4) {
                    x0_90 = x_scales[2 * t_9 * 16 + (warp_c % 4 + 4)];
                }
                if (2 * t_9 + 1 < 4) {
                    x1_91 = x_scales[(2 * t_9 + 1) * 16 + (warp_c % 4 + 4)];
                }
                float _fma_198 = __fmaf_rn(d_1[20], value_87 * x0_90, acc_75[0]);
                acc_75[0] = _fma_198;
                float _fma_199 = __fmaf_rn(d_1[21], value_87 * x1_91, acc_75[1]);
                acc_75[1] = _fma_199;
                float _fma_200 = __fmaf_rn(d_1[22], value_89 * x0_90, acc_75[2]);
                acc_75[2] = _fma_200;
                float _fma_201 = __fmaf_rn(d_1[23], value_89 * x1_91, acc_75[3]);
                acc_75[3] = _fma_201;
                uint8_t byte_lo_92 = w_scales[(tile2_74 * 16 + g_2) * 16 + (warp_c % 4 + 8)];
                uint8_t byte_hi_93 = w_scales[(tile2_74 * 16 + g_2 + 8) * 16 + (warp_c % 4 + 8)];
                unsigned int bits_94 = (unsigned int)byte_lo_92 << 23;
                if ((unsigned int)byte_lo_92 == 0) {
                    bits_94 = 4194304;
                }
                float value_95 = __uint_as_float(bits_94);
                unsigned int bits_96_1 = (unsigned int)byte_hi_93 << 23;
                if ((unsigned int)byte_hi_93 == 0) {
                    bits_96_1 = 4194304;
                }
                float value_97_1 = __uint_as_float(bits_96_1);
                float x0_98 = 0.0f;
                float x1_99 = 0.0f;
                if (2 * t_9 < 4) {
                    x0_98 = x_scales[2 * t_9 * 16 + (warp_c % 4 + 8)];
                }
                if (2 * t_9 + 1 < 4) {
                    x1_99 = x_scales[(2 * t_9 + 1) * 16 + (warp_c % 4 + 8)];
                }
                float _fma_202 = __fmaf_rn(d_1[24], value_95 * x0_98, acc_75[0]);
                acc_75[0] = _fma_202;
                float _fma_203 = __fmaf_rn(d_1[25], value_95 * x1_99, acc_75[1]);
                acc_75[1] = _fma_203;
                float _fma_204 = __fmaf_rn(d_1[26], value_97_1 * x0_98, acc_75[2]);
                acc_75[2] = _fma_204;
                float _fma_205 = __fmaf_rn(d_1[27], value_97_1 * x1_99, acc_75[3]);
                acc_75[3] = _fma_205;
                uint8_t byte_lo_100 = w_scales[(tile2_74 * 16 + g_2) * 16 + (warp_c % 4 + 12)];
                uint8_t byte_hi_101 = w_scales[(tile2_74 * 16 + g_2 + 8) * 16 + (warp_c % 4 + 12)];
                unsigned int bits_102 = (unsigned int)byte_lo_100 << 23;
                if ((unsigned int)byte_lo_100 == 0) {
                    bits_102 = 4194304;
                }
                float value_103 = __uint_as_float(bits_102);
                unsigned int bits_104_1 = (unsigned int)byte_hi_101 << 23;
                if ((unsigned int)byte_hi_101 == 0) {
                    bits_104_1 = 4194304;
                }
                float value_105_1 = __uint_as_float(bits_104_1);
                float x0_106 = 0.0f;
                float x1_107 = 0.0f;
                if (2 * t_9 < 4) {
                    x0_106 = x_scales[2 * t_9 * 16 + (warp_c % 4 + 12)];
                }
                if (2 * t_9 + 1 < 4) {
                    x1_107 = x_scales[(2 * t_9 + 1) * 16 + (warp_c % 4 + 12)];
                }
                float _fma_206 = __fmaf_rn(d_1[28], value_103 * x0_106, acc_75[0]);
                acc_75[0] = _fma_206;
                float _fma_207 = __fmaf_rn(d_1[29], value_103 * x1_107, acc_75[1]);
                acc_75[1] = _fma_207;
                float _fma_208 = __fmaf_rn(d_1[30], value_105_1 * x0_106, acc_75[2]);
                acc_75[2] = _fma_208;
                float _fma_209 = __fmaf_rn(d_1[31], value_105_1 * x1_107, acc_75[3]);
                acc_75[3] = _fma_209;
                int base_108 = ((tile2_74 * 4 + warp_c % 4) * 32 + lane_17) * 4;
                partial[base_108] = acc_75[0];
                partial[base_108 + 1] = acc_75[1];
                partial[base_108 + 2] = acc_75[2];
                partial[base_108 + 3] = acc_75[3];
                if (warp_c == 0) {
                }
                asm volatile("barrier.sync 3, 256;" ::: "memory");
                if (warp_c == 0) {
                }
                if (tid_0 < 32) {
                    int row_p_1 = tid_0 / 8;
                    int record_p_1 = tid_0 % 8;
                    unsigned int raw_1[4];
                    int column_0_1 = record_p_1 * 8;
                    int lane_s_2 = column_0_1 % 16 % 8 * 4 + row_p_1 / 2;
                    int element_1 = column_0_1 % 16 / 8 * 2 + row_p_1 % 2;
                    float total_1 = partial[(column_0_1 / 16 * 4 * 32 + lane_s_2) * 4 + element_1];
                    total_1 = total_1 + partial[((column_0_1 / 16 * 4 + 1) * 32 + lane_s_2) * 4 + element_1];
                    total_1 = total_1 + partial[((column_0_1 / 16 * 4 + 2) * 32 + lane_s_2) * 4 + element_1];
                    total_1 = total_1 + partial[((column_0_1 / 16 * 4 + 3) * 32 + lane_s_2) * 4 + element_1];
                    int lane_s_1_1 = (column_0_1 + 1) % 16 % 8 * 4 + row_p_1 / 2;
                    int element_2_1 = (column_0_1 + 1) % 16 / 8 * 2 + row_p_1 % 2;
                    float total_3_1 = partial[((column_0_1 + 1) / 16 * 4 * 32 + lane_s_1_1) * 4 + element_2_1];
                    total_3_1 = total_3_1 + partial[(((column_0_1 + 1) / 16 * 4 + 1) * 32 + lane_s_1_1) * 4 + element_2_1];
                    total_3_1 = total_3_1 + partial[(((column_0_1 + 1) / 16 * 4 + 2) * 32 + lane_s_1_1) * 4 + element_2_1];
                    total_3_1 = total_3_1 + partial[(((column_0_1 + 1) / 16 * 4 + 3) * 32 + lane_s_1_1) * 4 + element_2_1];
                    __nv_bfloat162 _bf16x2_6 = __float22bfloat162_rn(make_float2(total_1, total_3_1));
                    raw_1[0] = __as_u32(_bf16x2_6);
                    int column_4_1 = record_p_1 * 8 + 2;
                    int lane_s_5_1 = column_4_1 % 16 % 8 * 4 + row_p_1 / 2;
                    int element_6_1 = column_4_1 % 16 / 8 * 2 + row_p_1 % 2;
                    float total_7_1 = partial[(column_4_1 / 16 * 4 * 32 + lane_s_5_1) * 4 + element_6_1];
                    total_7_1 = total_7_1 + partial[((column_4_1 / 16 * 4 + 1) * 32 + lane_s_5_1) * 4 + element_6_1];
                    total_7_1 = total_7_1 + partial[((column_4_1 / 16 * 4 + 2) * 32 + lane_s_5_1) * 4 + element_6_1];
                    total_7_1 = total_7_1 + partial[((column_4_1 / 16 * 4 + 3) * 32 + lane_s_5_1) * 4 + element_6_1];
                    int lane_s_8_1 = (column_4_1 + 1) % 16 % 8 * 4 + row_p_1 / 2;
                    int element_9_1 = (column_4_1 + 1) % 16 / 8 * 2 + row_p_1 % 2;
                    float total_10_1 = partial[((column_4_1 + 1) / 16 * 4 * 32 + lane_s_8_1) * 4 + element_9_1];
                    total_10_1 = total_10_1 + partial[(((column_4_1 + 1) / 16 * 4 + 1) * 32 + lane_s_8_1) * 4 + element_9_1];
                    total_10_1 = total_10_1 + partial[(((column_4_1 + 1) / 16 * 4 + 2) * 32 + lane_s_8_1) * 4 + element_9_1];
                    total_10_1 = total_10_1 + partial[(((column_4_1 + 1) / 16 * 4 + 3) * 32 + lane_s_8_1) * 4 + element_9_1];
                    __nv_bfloat162 _bf16x2_7 = __float22bfloat162_rn(make_float2(total_7_1, total_10_1));
                    raw_1[1] = __as_u32(_bf16x2_7);
                    int column_11_1 = record_p_1 * 8 + 4;
                    int lane_s_12_1 = column_11_1 % 16 % 8 * 4 + row_p_1 / 2;
                    int element_13_1 = column_11_1 % 16 / 8 * 2 + row_p_1 % 2;
                    float total_14_1 = partial[(column_11_1 / 16 * 4 * 32 + lane_s_12_1) * 4 + element_13_1];
                    total_14_1 = total_14_1 + partial[((column_11_1 / 16 * 4 + 1) * 32 + lane_s_12_1) * 4 + element_13_1];
                    total_14_1 = total_14_1 + partial[((column_11_1 / 16 * 4 + 2) * 32 + lane_s_12_1) * 4 + element_13_1];
                    total_14_1 = total_14_1 + partial[((column_11_1 / 16 * 4 + 3) * 32 + lane_s_12_1) * 4 + element_13_1];
                    int lane_s_15_1 = (column_11_1 + 1) % 16 % 8 * 4 + row_p_1 / 2;
                    int element_16_1 = (column_11_1 + 1) % 16 / 8 * 2 + row_p_1 % 2;
                    float total_17_1 = partial[((column_11_1 + 1) / 16 * 4 * 32 + lane_s_15_1) * 4 + element_16_1];
                    total_17_1 = total_17_1 + partial[(((column_11_1 + 1) / 16 * 4 + 1) * 32 + lane_s_15_1) * 4 + element_16_1];
                    total_17_1 = total_17_1 + partial[(((column_11_1 + 1) / 16 * 4 + 2) * 32 + lane_s_15_1) * 4 + element_16_1];
                    total_17_1 = total_17_1 + partial[(((column_11_1 + 1) / 16 * 4 + 3) * 32 + lane_s_15_1) * 4 + element_16_1];
                    __nv_bfloat162 _bf16x2_8 = __float22bfloat162_rn(make_float2(total_14_1, total_17_1));
                    raw_1[2] = __as_u32(_bf16x2_8);
                    int column_19 = record_p_1 * 8 + 6;
                    int lane_s_20 = column_19 % 16 % 8 * 4 + row_p_1 / 2;
                    int element_21 = column_19 % 16 / 8 * 2 + row_p_1 % 2;
                    float total_22 = partial[(column_19 / 16 * 4 * 32 + lane_s_20) * 4 + element_21];
                    total_22 = total_22 + partial[((column_19 / 16 * 4 + 1) * 32 + lane_s_20) * 4 + element_21];
                    total_22 = total_22 + partial[((column_19 / 16 * 4 + 2) * 32 + lane_s_20) * 4 + element_21];
                    total_22 = total_22 + partial[((column_19 / 16 * 4 + 3) * 32 + lane_s_20) * 4 + element_21];
                    int lane_s_23 = (column_19 + 1) % 16 % 8 * 4 + row_p_1 / 2;
                    int element_24 = (column_19 + 1) % 16 / 8 * 2 + row_p_1 % 2;
                    float total_25 = partial[((column_19 + 1) / 16 * 4 * 32 + lane_s_23) * 4 + element_24];
                    total_25 = total_25 + partial[(((column_19 + 1) / 16 * 4 + 1) * 32 + lane_s_23) * 4 + element_24];
                    total_25 = total_25 + partial[(((column_19 + 1) / 16 * 4 + 2) * 32 + lane_s_23) * 4 + element_24];
                    total_25 = total_25 + partial[(((column_19 + 1) / 16 * 4 + 3) * 32 + lane_s_23) * 4 + element_24];
                    __nv_bfloat162 _bf16x2_9 = __float22bfloat162_rn(make_float2(total_22, total_25));
                    raw_1[3] = __as_u32(_bf16x2_9);
                    unsigned int encoded_1[4];
                    #pragma unroll
                    for (int w_1 = 0; w_1 < 4; w_1++) {
                        unsigned int pair_1 = raw_1[w_1];
                        unsigned int value_0_1 = pair_1 ^ 2147516416u;
                        if ((pair_1 & 32767) == 0) {
                            value_0_1 = value_0_1 & 4294901760u | 32768;
                        }
                        if ((pair_1 & 2147418112) == 0) {
                            value_0_1 = value_0_1 & 65535 | 2147483648u;
                        }
                        encoded_1[w_1] = value_0_1;
                    }
                    int index_6 = ((publish_buffer * 16 + rank) * 4 + row_p_1) * 768 + (blockIdx.x * 8 + record_p_1);
                    unsigned long long offset_2 = (unsigned long long)index_6 * 16;
                    unsigned long long offset_26 = offset_2;
                    unsigned long long base_27_1 = peers[0];
                    asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_27_1 + offset_26)), "r"((encoded_1)[0]), "r"((encoded_1)[1]), "r"((encoded_1)[2]), "r"((encoded_1)[3]) : "memory");
                    unsigned long long base_28_1 = peers[1];
                    asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_28_1 + offset_26)), "r"((encoded_1)[0]), "r"((encoded_1)[1]), "r"((encoded_1)[2]), "r"((encoded_1)[3]) : "memory");
                    unsigned long long base_29_1 = peers[2];
                    asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_29_1 + offset_26)), "r"((encoded_1)[0]), "r"((encoded_1)[1]), "r"((encoded_1)[2]), "r"((encoded_1)[3]) : "memory");
                    unsigned long long base_30_1 = peers[3];
                    asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_30_1 + offset_26)), "r"((encoded_1)[0]), "r"((encoded_1)[1]), "r"((encoded_1)[2]), "r"((encoded_1)[3]) : "memory");
                    unsigned long long base_31_1 = peers[4];
                    asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_31_1 + offset_26)), "r"((encoded_1)[0]), "r"((encoded_1)[1]), "r"((encoded_1)[2]), "r"((encoded_1)[3]) : "memory");
                    unsigned long long base_32_1 = peers[5];
                    asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_32_1 + offset_26)), "r"((encoded_1)[0]), "r"((encoded_1)[1]), "r"((encoded_1)[2]), "r"((encoded_1)[3]) : "memory");
                    unsigned long long base_33_1 = peers[6];
                    asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_33_1 + offset_26)), "r"((encoded_1)[0]), "r"((encoded_1)[1]), "r"((encoded_1)[2]), "r"((encoded_1)[3]) : "memory");
                    unsigned long long base_34_1 = peers[7];
                    asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_34_1 + offset_26)), "r"((encoded_1)[0]), "r"((encoded_1)[1]), "r"((encoded_1)[2]), "r"((encoded_1)[3]) : "memory");
                    unsigned long long base_35_1 = peers[8];
                    asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_35_1 + offset_26)), "r"((encoded_1)[0]), "r"((encoded_1)[1]), "r"((encoded_1)[2]), "r"((encoded_1)[3]) : "memory");
                    unsigned long long base_36_1 = peers[9];
                    asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_36_1 + offset_26)), "r"((encoded_1)[0]), "r"((encoded_1)[1]), "r"((encoded_1)[2]), "r"((encoded_1)[3]) : "memory");
                    unsigned long long base_37_1 = peers[10];
                    asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_37_1 + offset_26)), "r"((encoded_1)[0]), "r"((encoded_1)[1]), "r"((encoded_1)[2]), "r"((encoded_1)[3]) : "memory");
                    unsigned long long base_38_1 = peers[11];
                    asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_38_1 + offset_26)), "r"((encoded_1)[0]), "r"((encoded_1)[1]), "r"((encoded_1)[2]), "r"((encoded_1)[3]) : "memory");
                    unsigned long long base_39_1 = peers[12];
                    asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_39_1 + offset_26)), "r"((encoded_1)[0]), "r"((encoded_1)[1]), "r"((encoded_1)[2]), "r"((encoded_1)[3]) : "memory");
                    unsigned long long base_40_1 = peers[13];
                    asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_40_1 + offset_26)), "r"((encoded_1)[0]), "r"((encoded_1)[1]), "r"((encoded_1)[2]), "r"((encoded_1)[3]) : "memory");
                    unsigned long long base_41_1 = peers[14];
                    asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_41_1 + offset_26)), "r"((encoded_1)[0]), "r"((encoded_1)[1]), "r"((encoded_1)[2]), "r"((encoded_1)[3]) : "memory");
                    unsigned long long base_42 = peers[15];
                    asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_42 + offset_26)), "r"((encoded_1)[0]), "r"((encoded_1)[1]), "r"((encoded_1)[2]), "r"((encoded_1)[3]) : "memory");
                }
                if (blockIdx.x >= 64) {
                    int c_p_1 = blockIdx.x - 64;
                    int lane_p_1 = lane;
                    int pair_p_1 = warp_c;
                    if (pair_p_1 < 16) {
                        int j_p_2 = pair_p_1 % 4;
                        int e_p_2 = pair_p_1 / 4;
                        float a_lane_2[16];
                        float f_lane_2[16];
                        int kk_2 = lane_p_1;
                        unsigned int code_word_3 = codes32[(j_p_2 * 528 + kk_2) / 4];
                        if (kk_2 % 4 / 2 != 0) {
                            code_word_3 = code_word_3 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_224;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_224) : "h"((uint16_t)code_word_3));
                        unsigned int code_pair_3 = _bf16x2_from_e4m3x2_224;
                        unsigned int code_bits_2 = code_pair_3 << 16;
                        if (kk_2 % 2 != 0) {
                            code_bits_2 = code_pair_3 & 4294901760u;
                        }
                        a_lane_2[0] = __uint_as_float(code_bits_2) * x_scales[j_p_2 * 16];
                        f_lane_2[0] = route_fold[e_p_2 * 512 + kk_2];
                        int kk_0_2 = lane_p_1 + 32;
                        unsigned int code_word_1_2 = codes32[(j_p_2 * 528 + kk_0_2) / 4];
                        if (kk_0_2 % 4 / 2 != 0) {
                            code_word_1_2 = code_word_1_2 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_225;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_225) : "h"((uint16_t)code_word_1_2));
                        unsigned int code_pair_2_2 = _bf16x2_from_e4m3x2_225;
                        unsigned int code_bits_3_2 = code_pair_2_2 << 16;
                        if (kk_0_2 % 2 != 0) {
                            code_bits_3_2 = code_pair_2_2 & 4294901760u;
                        }
                        a_lane_2[1] = __uint_as_float(code_bits_3_2) * x_scales[j_p_2 * 16 + 1];
                        f_lane_2[1] = route_fold[e_p_2 * 512 + kk_0_2];
                        int kk_4_2 = lane_p_1 + 64;
                        unsigned int code_word_5_2 = codes32[(j_p_2 * 528 + kk_4_2) / 4];
                        if (kk_4_2 % 4 / 2 != 0) {
                            code_word_5_2 = code_word_5_2 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_226;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_226) : "h"((uint16_t)code_word_5_2));
                        unsigned int code_pair_6_2 = _bf16x2_from_e4m3x2_226;
                        unsigned int code_bits_7_2 = code_pair_6_2 << 16;
                        if (kk_4_2 % 2 != 0) {
                            code_bits_7_2 = code_pair_6_2 & 4294901760u;
                        }
                        a_lane_2[2] = __uint_as_float(code_bits_7_2) * x_scales[j_p_2 * 16 + 2];
                        f_lane_2[2] = route_fold[e_p_2 * 512 + kk_4_2];
                        int kk_8_2 = lane_p_1 + 96;
                        unsigned int code_word_9_2 = codes32[(j_p_2 * 528 + kk_8_2) / 4];
                        if (kk_8_2 % 4 / 2 != 0) {
                            code_word_9_2 = code_word_9_2 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_227;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_227) : "h"((uint16_t)code_word_9_2));
                        unsigned int code_pair_10_2 = _bf16x2_from_e4m3x2_227;
                        unsigned int code_bits_11_2 = code_pair_10_2 << 16;
                        if (kk_8_2 % 2 != 0) {
                            code_bits_11_2 = code_pair_10_2 & 4294901760u;
                        }
                        a_lane_2[3] = __uint_as_float(code_bits_11_2) * x_scales[j_p_2 * 16 + 3];
                        f_lane_2[3] = route_fold[e_p_2 * 512 + kk_8_2];
                        int kk_12_2 = lane_p_1 + 128;
                        unsigned int code_word_13_2 = codes32[(j_p_2 * 528 + kk_12_2) / 4];
                        if (kk_12_2 % 4 / 2 != 0) {
                            code_word_13_2 = code_word_13_2 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_228;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_228) : "h"((uint16_t)code_word_13_2));
                        unsigned int code_pair_14_2 = _bf16x2_from_e4m3x2_228;
                        unsigned int code_bits_15_2 = code_pair_14_2 << 16;
                        if (kk_12_2 % 2 != 0) {
                            code_bits_15_2 = code_pair_14_2 & 4294901760u;
                        }
                        a_lane_2[4] = __uint_as_float(code_bits_15_2) * x_scales[j_p_2 * 16 + 4];
                        f_lane_2[4] = route_fold[e_p_2 * 512 + kk_12_2];
                        int kk_16_2 = lane_p_1 + 160;
                        unsigned int code_word_17_2 = codes32[(j_p_2 * 528 + kk_16_2) / 4];
                        if (kk_16_2 % 4 / 2 != 0) {
                            code_word_17_2 = code_word_17_2 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_229;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_229) : "h"((uint16_t)code_word_17_2));
                        unsigned int code_pair_18_2 = _bf16x2_from_e4m3x2_229;
                        unsigned int code_bits_19_2 = code_pair_18_2 << 16;
                        if (kk_16_2 % 2 != 0) {
                            code_bits_19_2 = code_pair_18_2 & 4294901760u;
                        }
                        a_lane_2[5] = __uint_as_float(code_bits_19_2) * x_scales[j_p_2 * 16 + 5];
                        f_lane_2[5] = route_fold[e_p_2 * 512 + kk_16_2];
                        int kk_20_2 = lane_p_1 + 192;
                        unsigned int code_word_21_2 = codes32[(j_p_2 * 528 + kk_20_2) / 4];
                        if (kk_20_2 % 4 / 2 != 0) {
                            code_word_21_2 = code_word_21_2 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_230;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_230) : "h"((uint16_t)code_word_21_2));
                        unsigned int code_pair_22_2 = _bf16x2_from_e4m3x2_230;
                        unsigned int code_bits_23_2 = code_pair_22_2 << 16;
                        if (kk_20_2 % 2 != 0) {
                            code_bits_23_2 = code_pair_22_2 & 4294901760u;
                        }
                        a_lane_2[6] = __uint_as_float(code_bits_23_2) * x_scales[j_p_2 * 16 + 6];
                        f_lane_2[6] = route_fold[e_p_2 * 512 + kk_20_2];
                        int kk_24_2 = lane_p_1 + 224;
                        unsigned int code_word_25_2 = codes32[(j_p_2 * 528 + kk_24_2) / 4];
                        if (kk_24_2 % 4 / 2 != 0) {
                            code_word_25_2 = code_word_25_2 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_231;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_231) : "h"((uint16_t)code_word_25_2));
                        unsigned int code_pair_26_2 = _bf16x2_from_e4m3x2_231;
                        unsigned int code_bits_27_2 = code_pair_26_2 << 16;
                        if (kk_24_2 % 2 != 0) {
                            code_bits_27_2 = code_pair_26_2 & 4294901760u;
                        }
                        a_lane_2[7] = __uint_as_float(code_bits_27_2) * x_scales[j_p_2 * 16 + 7];
                        f_lane_2[7] = route_fold[e_p_2 * 512 + kk_24_2];
                        int kk_28_2 = lane_p_1 + 256;
                        unsigned int code_word_29_2 = codes32[(j_p_2 * 528 + kk_28_2) / 4];
                        if (kk_28_2 % 4 / 2 != 0) {
                            code_word_29_2 = code_word_29_2 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_232;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_232) : "h"((uint16_t)code_word_29_2));
                        unsigned int code_pair_30_2 = _bf16x2_from_e4m3x2_232;
                        unsigned int code_bits_31_2 = code_pair_30_2 << 16;
                        if (kk_28_2 % 2 != 0) {
                            code_bits_31_2 = code_pair_30_2 & 4294901760u;
                        }
                        a_lane_2[8] = __uint_as_float(code_bits_31_2) * x_scales[j_p_2 * 16 + 8];
                        f_lane_2[8] = route_fold[e_p_2 * 512 + kk_28_2];
                        int kk_32_2 = lane_p_1 + 288;
                        unsigned int code_word_33_2 = codes32[(j_p_2 * 528 + kk_32_2) / 4];
                        if (kk_32_2 % 4 / 2 != 0) {
                            code_word_33_2 = code_word_33_2 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_233;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_233) : "h"((uint16_t)code_word_33_2));
                        unsigned int code_pair_34_2 = _bf16x2_from_e4m3x2_233;
                        unsigned int code_bits_35_2 = code_pair_34_2 << 16;
                        if (kk_32_2 % 2 != 0) {
                            code_bits_35_2 = code_pair_34_2 & 4294901760u;
                        }
                        a_lane_2[9] = __uint_as_float(code_bits_35_2) * x_scales[j_p_2 * 16 + 9];
                        f_lane_2[9] = route_fold[e_p_2 * 512 + kk_32_2];
                        int kk_36_2 = lane_p_1 + 320;
                        unsigned int code_word_37_2 = codes32[(j_p_2 * 528 + kk_36_2) / 4];
                        if (kk_36_2 % 4 / 2 != 0) {
                            code_word_37_2 = code_word_37_2 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_234;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_234) : "h"((uint16_t)code_word_37_2));
                        unsigned int code_pair_38_2 = _bf16x2_from_e4m3x2_234;
                        unsigned int code_bits_39_2 = code_pair_38_2 << 16;
                        if (kk_36_2 % 2 != 0) {
                            code_bits_39_2 = code_pair_38_2 & 4294901760u;
                        }
                        a_lane_2[10] = __uint_as_float(code_bits_39_2) * x_scales[j_p_2 * 16 + 10];
                        f_lane_2[10] = route_fold[e_p_2 * 512 + kk_36_2];
                        int kk_40_2 = lane_p_1 + 352;
                        unsigned int code_word_41_2 = codes32[(j_p_2 * 528 + kk_40_2) / 4];
                        if (kk_40_2 % 4 / 2 != 0) {
                            code_word_41_2 = code_word_41_2 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_235;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_235) : "h"((uint16_t)code_word_41_2));
                        unsigned int code_pair_42_2 = _bf16x2_from_e4m3x2_235;
                        unsigned int code_bits_43_2 = code_pair_42_2 << 16;
                        if (kk_40_2 % 2 != 0) {
                            code_bits_43_2 = code_pair_42_2 & 4294901760u;
                        }
                        a_lane_2[11] = __uint_as_float(code_bits_43_2) * x_scales[j_p_2 * 16 + 11];
                        f_lane_2[11] = route_fold[e_p_2 * 512 + kk_40_2];
                        int kk_44_2 = lane_p_1 + 384;
                        unsigned int code_word_45_2 = codes32[(j_p_2 * 528 + kk_44_2) / 4];
                        if (kk_44_2 % 4 / 2 != 0) {
                            code_word_45_2 = code_word_45_2 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_236;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_236) : "h"((uint16_t)code_word_45_2));
                        unsigned int code_pair_46_2 = _bf16x2_from_e4m3x2_236;
                        unsigned int code_bits_47_2 = code_pair_46_2 << 16;
                        if (kk_44_2 % 2 != 0) {
                            code_bits_47_2 = code_pair_46_2 & 4294901760u;
                        }
                        a_lane_2[12] = __uint_as_float(code_bits_47_2) * x_scales[j_p_2 * 16 + 12];
                        f_lane_2[12] = route_fold[e_p_2 * 512 + kk_44_2];
                        int kk_48_2 = lane_p_1 + 416;
                        unsigned int code_word_49_2 = codes32[(j_p_2 * 528 + kk_48_2) / 4];
                        if (kk_48_2 % 4 / 2 != 0) {
                            code_word_49_2 = code_word_49_2 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_237;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_237) : "h"((uint16_t)code_word_49_2));
                        unsigned int code_pair_50_2 = _bf16x2_from_e4m3x2_237;
                        unsigned int code_bits_51_2 = code_pair_50_2 << 16;
                        if (kk_48_2 % 2 != 0) {
                            code_bits_51_2 = code_pair_50_2 & 4294901760u;
                        }
                        a_lane_2[13] = __uint_as_float(code_bits_51_2) * x_scales[j_p_2 * 16 + 13];
                        f_lane_2[13] = route_fold[e_p_2 * 512 + kk_48_2];
                        int kk_52_2 = lane_p_1 + 448;
                        unsigned int code_word_53_2 = codes32[(j_p_2 * 528 + kk_52_2) / 4];
                        if (kk_52_2 % 4 / 2 != 0) {
                            code_word_53_2 = code_word_53_2 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_238;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_238) : "h"((uint16_t)code_word_53_2));
                        unsigned int code_pair_54_2 = _bf16x2_from_e4m3x2_238;
                        unsigned int code_bits_55_2 = code_pair_54_2 << 16;
                        if (kk_52_2 % 2 != 0) {
                            code_bits_55_2 = code_pair_54_2 & 4294901760u;
                        }
                        a_lane_2[14] = __uint_as_float(code_bits_55_2) * x_scales[j_p_2 * 16 + 14];
                        f_lane_2[14] = route_fold[e_p_2 * 512 + kk_52_2];
                        int kk_56_2 = lane_p_1 + 480;
                        unsigned int code_word_57_2 = codes32[(j_p_2 * 528 + kk_56_2) / 4];
                        if (kk_56_2 % 4 / 2 != 0) {
                            code_word_57_2 = code_word_57_2 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_239;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_239) : "h"((uint16_t)code_word_57_2));
                        unsigned int code_pair_58_2 = _bf16x2_from_e4m3x2_239;
                        unsigned int code_bits_59_2 = code_pair_58_2 << 16;
                        if (kk_56_2 % 2 != 0) {
                            code_bits_59_2 = code_pair_58_2 & 4294901760u;
                        }
                        a_lane_2[15] = __uint_as_float(code_bits_59_2) * x_scales[j_p_2 * 16 + 15];
                        f_lane_2[15] = route_fold[e_p_2 * 512 + kk_56_2];
                        float acc_60_2 = 0.0f;
                        #pragma unroll
                        for (int i_8 = 0; i_8 < 16; i_8++) {
                            float _fma_210 = __fmaf_rn(a_lane_2[i_8], f_lane_2[i_8], acc_60_2);
                            acc_60_2 = _fma_210;
                        }
                        float _shfl_xor_52 = __shfl_xor_sync(0xFFFFFFFF, acc_60_2, 16);
                        acc_60_2 = acc_60_2 + _shfl_xor_52;
                        float _shfl_xor_53 = __shfl_xor_sync(0xFFFFFFFF, acc_60_2, 8);
                        acc_60_2 = acc_60_2 + _shfl_xor_53;
                        float _shfl_xor_54 = __shfl_xor_sync(0xFFFFFFFF, acc_60_2, 4);
                        acc_60_2 = acc_60_2 + _shfl_xor_54;
                        float _shfl_xor_55 = __shfl_xor_sync(0xFFFFFFFF, acc_60_2, 2);
                        acc_60_2 = acc_60_2 + _shfl_xor_55;
                        float _shfl_xor_56 = __shfl_xor_sync(0xFFFFFFFF, acc_60_2, 1);
                        acc_60_2 = acc_60_2 + _shfl_xor_56;
                        if (lane_p_1 == 0) {
                            route_out[j_p_2 * 4 + e_p_2] = acc_60_2 + route_q[j_p_2 * 4 + e_p_2];
                        }
                    }
                    int pair_p_0_1 = warp_c + 8;
                    if (pair_p_0_1 < 16) {
                        int j_p_3 = pair_p_0_1 % 4;
                        int e_p_3 = pair_p_0_1 / 4;
                        float a_lane_3[16];
                        float f_lane_3[16];
                        int kk_3 = lane_p_1;
                        unsigned int code_word_4 = codes32[(j_p_3 * 528 + kk_3) / 4];
                        if (kk_3 % 4 / 2 != 0) {
                            code_word_4 = code_word_4 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_240;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_240) : "h"((uint16_t)code_word_4));
                        unsigned int code_pair_4 = _bf16x2_from_e4m3x2_240;
                        unsigned int code_bits_4 = code_pair_4 << 16;
                        if (kk_3 % 2 != 0) {
                            code_bits_4 = code_pair_4 & 4294901760u;
                        }
                        a_lane_3[0] = __uint_as_float(code_bits_4) * x_scales[j_p_3 * 16];
                        f_lane_3[0] = route_fold[e_p_3 * 512 + kk_3];
                        int kk_0_3 = lane_p_1 + 32;
                        unsigned int code_word_1_3 = codes32[(j_p_3 * 528 + kk_0_3) / 4];
                        if (kk_0_3 % 4 / 2 != 0) {
                            code_word_1_3 = code_word_1_3 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_241;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_241) : "h"((uint16_t)code_word_1_3));
                        unsigned int code_pair_2_3 = _bf16x2_from_e4m3x2_241;
                        unsigned int code_bits_3_3 = code_pair_2_3 << 16;
                        if (kk_0_3 % 2 != 0) {
                            code_bits_3_3 = code_pair_2_3 & 4294901760u;
                        }
                        a_lane_3[1] = __uint_as_float(code_bits_3_3) * x_scales[j_p_3 * 16 + 1];
                        f_lane_3[1] = route_fold[e_p_3 * 512 + kk_0_3];
                        int kk_4_3 = lane_p_1 + 64;
                        unsigned int code_word_5_3 = codes32[(j_p_3 * 528 + kk_4_3) / 4];
                        if (kk_4_3 % 4 / 2 != 0) {
                            code_word_5_3 = code_word_5_3 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_242;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_242) : "h"((uint16_t)code_word_5_3));
                        unsigned int code_pair_6_3 = _bf16x2_from_e4m3x2_242;
                        unsigned int code_bits_7_3 = code_pair_6_3 << 16;
                        if (kk_4_3 % 2 != 0) {
                            code_bits_7_3 = code_pair_6_3 & 4294901760u;
                        }
                        a_lane_3[2] = __uint_as_float(code_bits_7_3) * x_scales[j_p_3 * 16 + 2];
                        f_lane_3[2] = route_fold[e_p_3 * 512 + kk_4_3];
                        int kk_8_3 = lane_p_1 + 96;
                        unsigned int code_word_9_3 = codes32[(j_p_3 * 528 + kk_8_3) / 4];
                        if (kk_8_3 % 4 / 2 != 0) {
                            code_word_9_3 = code_word_9_3 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_243;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_243) : "h"((uint16_t)code_word_9_3));
                        unsigned int code_pair_10_3 = _bf16x2_from_e4m3x2_243;
                        unsigned int code_bits_11_3 = code_pair_10_3 << 16;
                        if (kk_8_3 % 2 != 0) {
                            code_bits_11_3 = code_pair_10_3 & 4294901760u;
                        }
                        a_lane_3[3] = __uint_as_float(code_bits_11_3) * x_scales[j_p_3 * 16 + 3];
                        f_lane_3[3] = route_fold[e_p_3 * 512 + kk_8_3];
                        int kk_12_3 = lane_p_1 + 128;
                        unsigned int code_word_13_3 = codes32[(j_p_3 * 528 + kk_12_3) / 4];
                        if (kk_12_3 % 4 / 2 != 0) {
                            code_word_13_3 = code_word_13_3 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_244;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_244) : "h"((uint16_t)code_word_13_3));
                        unsigned int code_pair_14_3 = _bf16x2_from_e4m3x2_244;
                        unsigned int code_bits_15_3 = code_pair_14_3 << 16;
                        if (kk_12_3 % 2 != 0) {
                            code_bits_15_3 = code_pair_14_3 & 4294901760u;
                        }
                        a_lane_3[4] = __uint_as_float(code_bits_15_3) * x_scales[j_p_3 * 16 + 4];
                        f_lane_3[4] = route_fold[e_p_3 * 512 + kk_12_3];
                        int kk_16_3 = lane_p_1 + 160;
                        unsigned int code_word_17_3 = codes32[(j_p_3 * 528 + kk_16_3) / 4];
                        if (kk_16_3 % 4 / 2 != 0) {
                            code_word_17_3 = code_word_17_3 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_245;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_245) : "h"((uint16_t)code_word_17_3));
                        unsigned int code_pair_18_3 = _bf16x2_from_e4m3x2_245;
                        unsigned int code_bits_19_3 = code_pair_18_3 << 16;
                        if (kk_16_3 % 2 != 0) {
                            code_bits_19_3 = code_pair_18_3 & 4294901760u;
                        }
                        a_lane_3[5] = __uint_as_float(code_bits_19_3) * x_scales[j_p_3 * 16 + 5];
                        f_lane_3[5] = route_fold[e_p_3 * 512 + kk_16_3];
                        int kk_20_3 = lane_p_1 + 192;
                        unsigned int code_word_21_3 = codes32[(j_p_3 * 528 + kk_20_3) / 4];
                        if (kk_20_3 % 4 / 2 != 0) {
                            code_word_21_3 = code_word_21_3 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_246;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_246) : "h"((uint16_t)code_word_21_3));
                        unsigned int code_pair_22_3 = _bf16x2_from_e4m3x2_246;
                        unsigned int code_bits_23_3 = code_pair_22_3 << 16;
                        if (kk_20_3 % 2 != 0) {
                            code_bits_23_3 = code_pair_22_3 & 4294901760u;
                        }
                        a_lane_3[6] = __uint_as_float(code_bits_23_3) * x_scales[j_p_3 * 16 + 6];
                        f_lane_3[6] = route_fold[e_p_3 * 512 + kk_20_3];
                        int kk_24_3 = lane_p_1 + 224;
                        unsigned int code_word_25_3 = codes32[(j_p_3 * 528 + kk_24_3) / 4];
                        if (kk_24_3 % 4 / 2 != 0) {
                            code_word_25_3 = code_word_25_3 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_247;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_247) : "h"((uint16_t)code_word_25_3));
                        unsigned int code_pair_26_3 = _bf16x2_from_e4m3x2_247;
                        unsigned int code_bits_27_3 = code_pair_26_3 << 16;
                        if (kk_24_3 % 2 != 0) {
                            code_bits_27_3 = code_pair_26_3 & 4294901760u;
                        }
                        a_lane_3[7] = __uint_as_float(code_bits_27_3) * x_scales[j_p_3 * 16 + 7];
                        f_lane_3[7] = route_fold[e_p_3 * 512 + kk_24_3];
                        int kk_28_3 = lane_p_1 + 256;
                        unsigned int code_word_29_3 = codes32[(j_p_3 * 528 + kk_28_3) / 4];
                        if (kk_28_3 % 4 / 2 != 0) {
                            code_word_29_3 = code_word_29_3 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_248;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_248) : "h"((uint16_t)code_word_29_3));
                        unsigned int code_pair_30_3 = _bf16x2_from_e4m3x2_248;
                        unsigned int code_bits_31_3 = code_pair_30_3 << 16;
                        if (kk_28_3 % 2 != 0) {
                            code_bits_31_3 = code_pair_30_3 & 4294901760u;
                        }
                        a_lane_3[8] = __uint_as_float(code_bits_31_3) * x_scales[j_p_3 * 16 + 8];
                        f_lane_3[8] = route_fold[e_p_3 * 512 + kk_28_3];
                        int kk_32_3 = lane_p_1 + 288;
                        unsigned int code_word_33_3 = codes32[(j_p_3 * 528 + kk_32_3) / 4];
                        if (kk_32_3 % 4 / 2 != 0) {
                            code_word_33_3 = code_word_33_3 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_249;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_249) : "h"((uint16_t)code_word_33_3));
                        unsigned int code_pair_34_3 = _bf16x2_from_e4m3x2_249;
                        unsigned int code_bits_35_3 = code_pair_34_3 << 16;
                        if (kk_32_3 % 2 != 0) {
                            code_bits_35_3 = code_pair_34_3 & 4294901760u;
                        }
                        a_lane_3[9] = __uint_as_float(code_bits_35_3) * x_scales[j_p_3 * 16 + 9];
                        f_lane_3[9] = route_fold[e_p_3 * 512 + kk_32_3];
                        int kk_36_3 = lane_p_1 + 320;
                        unsigned int code_word_37_3 = codes32[(j_p_3 * 528 + kk_36_3) / 4];
                        if (kk_36_3 % 4 / 2 != 0) {
                            code_word_37_3 = code_word_37_3 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_250;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_250) : "h"((uint16_t)code_word_37_3));
                        unsigned int code_pair_38_3 = _bf16x2_from_e4m3x2_250;
                        unsigned int code_bits_39_3 = code_pair_38_3 << 16;
                        if (kk_36_3 % 2 != 0) {
                            code_bits_39_3 = code_pair_38_3 & 4294901760u;
                        }
                        a_lane_3[10] = __uint_as_float(code_bits_39_3) * x_scales[j_p_3 * 16 + 10];
                        f_lane_3[10] = route_fold[e_p_3 * 512 + kk_36_3];
                        int kk_40_3 = lane_p_1 + 352;
                        unsigned int code_word_41_3 = codes32[(j_p_3 * 528 + kk_40_3) / 4];
                        if (kk_40_3 % 4 / 2 != 0) {
                            code_word_41_3 = code_word_41_3 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_251;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_251) : "h"((uint16_t)code_word_41_3));
                        unsigned int code_pair_42_3 = _bf16x2_from_e4m3x2_251;
                        unsigned int code_bits_43_3 = code_pair_42_3 << 16;
                        if (kk_40_3 % 2 != 0) {
                            code_bits_43_3 = code_pair_42_3 & 4294901760u;
                        }
                        a_lane_3[11] = __uint_as_float(code_bits_43_3) * x_scales[j_p_3 * 16 + 11];
                        f_lane_3[11] = route_fold[e_p_3 * 512 + kk_40_3];
                        int kk_44_3 = lane_p_1 + 384;
                        unsigned int code_word_45_3 = codes32[(j_p_3 * 528 + kk_44_3) / 4];
                        if (kk_44_3 % 4 / 2 != 0) {
                            code_word_45_3 = code_word_45_3 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_252;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_252) : "h"((uint16_t)code_word_45_3));
                        unsigned int code_pair_46_3 = _bf16x2_from_e4m3x2_252;
                        unsigned int code_bits_47_3 = code_pair_46_3 << 16;
                        if (kk_44_3 % 2 != 0) {
                            code_bits_47_3 = code_pair_46_3 & 4294901760u;
                        }
                        a_lane_3[12] = __uint_as_float(code_bits_47_3) * x_scales[j_p_3 * 16 + 12];
                        f_lane_3[12] = route_fold[e_p_3 * 512 + kk_44_3];
                        int kk_48_3 = lane_p_1 + 416;
                        unsigned int code_word_49_3 = codes32[(j_p_3 * 528 + kk_48_3) / 4];
                        if (kk_48_3 % 4 / 2 != 0) {
                            code_word_49_3 = code_word_49_3 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_253;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_253) : "h"((uint16_t)code_word_49_3));
                        unsigned int code_pair_50_3 = _bf16x2_from_e4m3x2_253;
                        unsigned int code_bits_51_3 = code_pair_50_3 << 16;
                        if (kk_48_3 % 2 != 0) {
                            code_bits_51_3 = code_pair_50_3 & 4294901760u;
                        }
                        a_lane_3[13] = __uint_as_float(code_bits_51_3) * x_scales[j_p_3 * 16 + 13];
                        f_lane_3[13] = route_fold[e_p_3 * 512 + kk_48_3];
                        int kk_52_3 = lane_p_1 + 448;
                        unsigned int code_word_53_3 = codes32[(j_p_3 * 528 + kk_52_3) / 4];
                        if (kk_52_3 % 4 / 2 != 0) {
                            code_word_53_3 = code_word_53_3 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_254;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_254) : "h"((uint16_t)code_word_53_3));
                        unsigned int code_pair_54_3 = _bf16x2_from_e4m3x2_254;
                        unsigned int code_bits_55_3 = code_pair_54_3 << 16;
                        if (kk_52_3 % 2 != 0) {
                            code_bits_55_3 = code_pair_54_3 & 4294901760u;
                        }
                        a_lane_3[14] = __uint_as_float(code_bits_55_3) * x_scales[j_p_3 * 16 + 14];
                        f_lane_3[14] = route_fold[e_p_3 * 512 + kk_52_3];
                        int kk_56_3 = lane_p_1 + 480;
                        unsigned int code_word_57_3 = codes32[(j_p_3 * 528 + kk_56_3) / 4];
                        if (kk_56_3 % 4 / 2 != 0) {
                            code_word_57_3 = code_word_57_3 >> 16;
                        }
                        uint32_t _bf16x2_from_e4m3x2_255;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_255) : "h"((uint16_t)code_word_57_3));
                        unsigned int code_pair_58_3 = _bf16x2_from_e4m3x2_255;
                        unsigned int code_bits_59_3 = code_pair_58_3 << 16;
                        if (kk_56_3 % 2 != 0) {
                            code_bits_59_3 = code_pair_58_3 & 4294901760u;
                        }
                        a_lane_3[15] = __uint_as_float(code_bits_59_3) * x_scales[j_p_3 * 16 + 15];
                        f_lane_3[15] = route_fold[e_p_3 * 512 + kk_56_3];
                        float acc_60_3 = 0.0f;
                        #pragma unroll
                        for (int i_9 = 0; i_9 < 16; i_9++) {
                            float _fma_211 = __fmaf_rn(a_lane_3[i_9], f_lane_3[i_9], acc_60_3);
                            acc_60_3 = _fma_211;
                        }
                        float _shfl_xor_57 = __shfl_xor_sync(0xFFFFFFFF, acc_60_3, 16);
                        acc_60_3 = acc_60_3 + _shfl_xor_57;
                        float _shfl_xor_58 = __shfl_xor_sync(0xFFFFFFFF, acc_60_3, 8);
                        acc_60_3 = acc_60_3 + _shfl_xor_58;
                        float _shfl_xor_59 = __shfl_xor_sync(0xFFFFFFFF, acc_60_3, 4);
                        acc_60_3 = acc_60_3 + _shfl_xor_59;
                        float _shfl_xor_60 = __shfl_xor_sync(0xFFFFFFFF, acc_60_3, 2);
                        acc_60_3 = acc_60_3 + _shfl_xor_60;
                        float _shfl_xor_61 = __shfl_xor_sync(0xFFFFFFFF, acc_60_3, 1);
                        acc_60_3 = acc_60_3 + _shfl_xor_61;
                        if (lane_p_1 == 0) {
                            route_out[j_p_3 * 4 + e_p_3] = acc_60_3 + route_q[j_p_3 * 4 + e_p_3];
                        }
                    }
                    asm volatile("barrier.sync 3, 256;" ::: "memory");
                    if (tid_0 < 4) {
                        float values_r_1[4];
                        values_r_1[0] = route_out[tid_0 * 4];
                        values_r_1[1] = route_out[tid_0 * 4 + 1];
                        values_r_1[2] = route_out[tid_0 * 4 + 2];
                        values_r_1[3] = route_out[tid_0 * 4 + 3];
                        unsigned int encoded_r_1[4];
                        #pragma unroll
                        for (int e_1 = 0; e_1 < 4; e_1++) {
                            unsigned int bits_0_11 = __as_u32(values_r_1[e_1]);
                            if (bits_0_11 == 2147483648u) {
                                bits_0_11 = 0;
                            }
                            encoded_r_1[e_1] = bits_0_11 ^ 2147483648u;
                        }
                        int index_7 = ((publish_buffer * 16 + rank) * 4 + tid_0) * 32 + c_p_1;
                        unsigned long long offset_3 = (unsigned long long)index_7 * 16;
                        unsigned long long offset_r_1 = offset_3;
                        unsigned long long base_r_15 = route_peers[0];
                        asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_r_15 + offset_r_1)), "r"((encoded_r_1)[0]), "r"((encoded_r_1)[1]), "r"((encoded_r_1)[2]), "r"((encoded_r_1)[3]) : "memory");
                        unsigned long long base_r_0_1 = route_peers[1];
                        asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_r_0_1 + offset_r_1)), "r"((encoded_r_1)[0]), "r"((encoded_r_1)[1]), "r"((encoded_r_1)[2]), "r"((encoded_r_1)[3]) : "memory");
                        unsigned long long base_r_1_1 = route_peers[2];
                        asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_r_1_1 + offset_r_1)), "r"((encoded_r_1)[0]), "r"((encoded_r_1)[1]), "r"((encoded_r_1)[2]), "r"((encoded_r_1)[3]) : "memory");
                        unsigned long long base_r_2_1 = route_peers[3];
                        asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_r_2_1 + offset_r_1)), "r"((encoded_r_1)[0]), "r"((encoded_r_1)[1]), "r"((encoded_r_1)[2]), "r"((encoded_r_1)[3]) : "memory");
                        unsigned long long base_r_3_1 = route_peers[4];
                        asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_r_3_1 + offset_r_1)), "r"((encoded_r_1)[0]), "r"((encoded_r_1)[1]), "r"((encoded_r_1)[2]), "r"((encoded_r_1)[3]) : "memory");
                        unsigned long long base_r_4_1 = route_peers[5];
                        asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_r_4_1 + offset_r_1)), "r"((encoded_r_1)[0]), "r"((encoded_r_1)[1]), "r"((encoded_r_1)[2]), "r"((encoded_r_1)[3]) : "memory");
                        unsigned long long base_r_5_1 = route_peers[6];
                        asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_r_5_1 + offset_r_1)), "r"((encoded_r_1)[0]), "r"((encoded_r_1)[1]), "r"((encoded_r_1)[2]), "r"((encoded_r_1)[3]) : "memory");
                        unsigned long long base_r_6_1 = route_peers[7];
                        asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_r_6_1 + offset_r_1)), "r"((encoded_r_1)[0]), "r"((encoded_r_1)[1]), "r"((encoded_r_1)[2]), "r"((encoded_r_1)[3]) : "memory");
                        unsigned long long base_r_7_1 = route_peers[8];
                        asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_r_7_1 + offset_r_1)), "r"((encoded_r_1)[0]), "r"((encoded_r_1)[1]), "r"((encoded_r_1)[2]), "r"((encoded_r_1)[3]) : "memory");
                        unsigned long long base_r_8_1 = route_peers[9];
                        asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_r_8_1 + offset_r_1)), "r"((encoded_r_1)[0]), "r"((encoded_r_1)[1]), "r"((encoded_r_1)[2]), "r"((encoded_r_1)[3]) : "memory");
                        unsigned long long base_r_9_1 = route_peers[10];
                        asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_r_9_1 + offset_r_1)), "r"((encoded_r_1)[0]), "r"((encoded_r_1)[1]), "r"((encoded_r_1)[2]), "r"((encoded_r_1)[3]) : "memory");
                        unsigned long long base_r_10_1 = route_peers[11];
                        asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_r_10_1 + offset_r_1)), "r"((encoded_r_1)[0]), "r"((encoded_r_1)[1]), "r"((encoded_r_1)[2]), "r"((encoded_r_1)[3]) : "memory");
                        unsigned long long base_r_11_1 = route_peers[12];
                        asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_r_11_1 + offset_r_1)), "r"((encoded_r_1)[0]), "r"((encoded_r_1)[1]), "r"((encoded_r_1)[2]), "r"((encoded_r_1)[3]) : "memory");
                        unsigned long long base_r_12_1 = route_peers[13];
                        asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_r_12_1 + offset_r_1)), "r"((encoded_r_1)[0]), "r"((encoded_r_1)[1]), "r"((encoded_r_1)[2]), "r"((encoded_r_1)[3]) : "memory");
                        unsigned long long base_r_13_1 = route_peers[14];
                        asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_r_13_1 + offset_r_1)), "r"((encoded_r_1)[0]), "r"((encoded_r_1)[1]), "r"((encoded_r_1)[2]), "r"((encoded_r_1)[3]) : "memory");
                        unsigned long long base_r_14_1 = route_peers[15];
                        asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_r_14_1 + offset_r_1)), "r"((encoded_r_1)[0]), "r"((encoded_r_1)[1]), "r"((encoded_r_1)[2]), "r"((encoded_r_1)[3]) : "memory");
                    }
                }
                if (warp_c == 0) {
                }
            }
        }
    }
    // ---- Role: load ----
    if (warp == 8) {
        { // load_main
            int cluster_l = blockIdx.x / 16;
            int rank_l = blockIdx.x % 16;
            int lane_l = lane;
            if (cluster_l < 4) {
                int row_l = cluster_l;
                int _vec_load_0[1];
                {
                    uint32_t _scalar_bits_0;
                    asm volatile("ld.global.cg.b32 %0, [%1];"
                        : "=r"(_scalar_bits_0) : "l"((const void*)(Control + (0))) : "memory");
                    _vec_load_0[0] = (int32_t)_scalar_bits_0;
                }
                int p0_f_1 = _vec_load_0[0];
                asm volatile("griddepcontrol.wait;" ::: "memory");
                if (elect_sync()) {
                    mbarrier_arrive_expect_tx(q_full_addr, 1024);
                    cp_async_bulk_gmem2smem(qbuf_addr, reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(Q) + ((unsigned long long)(row_l * 512) * (unsigned long long)2)), 1024, q_full_addr);
                }
                int local = (p0_f_1 + row_l) / 128;
                int _min_0 = ((local) < (pages) ? (local) : (pages));
                int end = _min_0;
                int count = 0;
                if (end > 0) {
                    count = end + 1 - 1;
                }
                int count_l = count;
                int local_l = (p0_f_1 + row_l) / 128;
                int own_f = rank % 4;
                unsigned int _vec_load_1[4];
                {
                    uint32_t _uv4_1_0;
                    uint32_t _uv4_1_1;
                    uint32_t _uv4_1_2;
                    uint32_t _uv4_1_3;
                    asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                        : "=r"(_uv4_1_0), "=r"(_uv4_1_1), "=r"(_uv4_1_2), "=r"(_uv4_1_3) : "l"((const void*)(Lists + ((row_l * 152 + lane_l) * 4 * 2))) : "memory");
                    _vec_load_1[0 + 0] = _uv4_1_0;
                    _vec_load_1[0 + 1] = _uv4_1_1;
                    _vec_load_1[0 + 2] = _uv4_1_2;
                    _vec_load_1[0 + 3] = _uv4_1_3;
                }
                unsigned int _vec_load_2[4];
                {
                    uint32_t _uv4_2_0;
                    uint32_t _uv4_2_1;
                    uint32_t _uv4_2_2;
                    uint32_t _uv4_2_3;
                    asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                        : "=r"(_uv4_2_0), "=r"(_uv4_2_1), "=r"(_uv4_2_2), "=r"(_uv4_2_3) : "l"((const void*)(Lists + (((row_l * 152 + lane_l) * 4 + 2) * 2))) : "memory");
                    _vec_load_2[0 + 0] = _uv4_2_0;
                    _vec_load_2[0 + 1] = _uv4_2_1;
                    _vec_load_2[0 + 2] = _uv4_2_2;
                    _vec_load_2[0 + 3] = _uv4_2_3;
                }
                unsigned int _vec_load_3[4];
                {
                    uint32_t _uv4_3_0;
                    uint32_t _uv4_3_1;
                    uint32_t _uv4_3_2;
                    uint32_t _uv4_3_3;
                    asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                        : "=r"(_uv4_3_0), "=r"(_uv4_3_1), "=r"(_uv4_3_2), "=r"(_uv4_3_3) : "l"((const void*)(Lists + ((row_l * 152 + lane_l + 32) * 4 * 2))) : "memory");
                    _vec_load_3[0 + 0] = _uv4_3_0;
                    _vec_load_3[0 + 1] = _uv4_3_1;
                    _vec_load_3[0 + 2] = _uv4_3_2;
                    _vec_load_3[0 + 3] = _uv4_3_3;
                }
                unsigned int _vec_load_4[4];
                {
                    uint32_t _uv4_4_0;
                    uint32_t _uv4_4_1;
                    uint32_t _uv4_4_2;
                    uint32_t _uv4_4_3;
                    asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                        : "=r"(_uv4_4_0), "=r"(_uv4_4_1), "=r"(_uv4_4_2), "=r"(_uv4_4_3) : "l"((const void*)(Lists + (((row_l * 152 + lane_l + 32) * 4 + 2) * 2))) : "memory");
                    _vec_load_4[0 + 0] = _uv4_4_0;
                    _vec_load_4[0 + 1] = _uv4_4_1;
                    _vec_load_4[0 + 2] = _uv4_4_2;
                    _vec_load_4[0 + 3] = _uv4_4_3;
                }
                unsigned int _vec_load_5[4];
                {
                    uint32_t _uv4_5_0;
                    uint32_t _uv4_5_1;
                    uint32_t _uv4_5_2;
                    uint32_t _uv4_5_3;
                    asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                        : "=r"(_uv4_5_0), "=r"(_uv4_5_1), "=r"(_uv4_5_2), "=r"(_uv4_5_3) : "l"((const void*)(Lists + ((row_l * 152 + lane_l + 64) * 4 * 2))) : "memory");
                    _vec_load_5[0 + 0] = _uv4_5_0;
                    _vec_load_5[0 + 1] = _uv4_5_1;
                    _vec_load_5[0 + 2] = _uv4_5_2;
                    _vec_load_5[0 + 3] = _uv4_5_3;
                }
                unsigned int _vec_load_6[4];
                {
                    uint32_t _uv4_6_0;
                    uint32_t _uv4_6_1;
                    uint32_t _uv4_6_2;
                    uint32_t _uv4_6_3;
                    asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                        : "=r"(_uv4_6_0), "=r"(_uv4_6_1), "=r"(_uv4_6_2), "=r"(_uv4_6_3) : "l"((const void*)(Lists + (((row_l * 152 + lane_l + 64) * 4 + 2) * 2))) : "memory");
                    _vec_load_6[0 + 0] = _uv4_6_0;
                    _vec_load_6[0 + 1] = _uv4_6_1;
                    _vec_load_6[0 + 2] = _uv4_6_2;
                    _vec_load_6[0 + 3] = _uv4_6_3;
                }
                int slot_f = 4 * lane_l + own_f;
                unsigned int shard = _vec_load_1[1] & 2147483647;
                unsigned int page_1 = shard * 4 + (unsigned int)own_f;
                unsigned int out = page_1 | _vec_load_1[1] & 2147483648u;
                unsigned int shard_0 = _vec_load_1[3] & 2147483647;
                unsigned int page_1_1 = shard_0 * 4 + (unsigned int)own_f;
                unsigned int out_2 = page_1_1 | _vec_load_1[3] & 2147483648u;
                int word_f = slot_f * 8;
                sel_lists[word_f] = _vec_load_1[0];
                sel_lists[word_f + 1] = out;
                sel_lists[word_f + 2] = _vec_load_1[2];
                sel_lists[word_f + 3] = out_2;
                unsigned int shard_3 = _vec_load_2[1] & 2147483647;
                unsigned int page_4 = shard_3 * 4 + (unsigned int)own_f;
                unsigned int out_5 = page_4 | _vec_load_2[1] & 2147483648u;
                unsigned int shard_6 = _vec_load_2[3] & 2147483647;
                unsigned int page_7 = shard_6 * 4 + (unsigned int)own_f;
                unsigned int out_8 = page_7 | _vec_load_2[3] & 2147483648u;
                int word_f_9 = slot_f * 8 + 4;
                sel_lists[word_f_9] = _vec_load_2[0];
                sel_lists[word_f_9 + 1] = out_5;
                sel_lists[word_f_9 + 2] = _vec_load_2[2];
                sel_lists[word_f_9 + 3] = out_8;
                int slot_f_10 = 4 * (lane_l + 32) + own_f;
                unsigned int shard_11 = _vec_load_3[1] & 2147483647;
                unsigned int page_12 = shard_11 * 4 + (unsigned int)own_f;
                unsigned int out_13 = page_12 | _vec_load_3[1] & 2147483648u;
                unsigned int shard_14 = _vec_load_3[3] & 2147483647;
                unsigned int page_15 = shard_14 * 4 + (unsigned int)own_f;
                unsigned int out_16 = page_15 | _vec_load_3[3] & 2147483648u;
                int word_f_17 = slot_f_10 * 8;
                sel_lists[word_f_17] = _vec_load_3[0];
                sel_lists[word_f_17 + 1] = out_13;
                sel_lists[word_f_17 + 2] = _vec_load_3[2];
                sel_lists[word_f_17 + 3] = out_16;
                unsigned int shard_18 = _vec_load_4[1] & 2147483647;
                unsigned int page_19 = shard_18 * 4 + (unsigned int)own_f;
                unsigned int out_20 = page_19 | _vec_load_4[1] & 2147483648u;
                unsigned int shard_21 = _vec_load_4[3] & 2147483647;
                unsigned int page_22 = shard_21 * 4 + (unsigned int)own_f;
                unsigned int out_23 = page_22 | _vec_load_4[3] & 2147483648u;
                int word_f_24 = slot_f_10 * 8 + 4;
                sel_lists[word_f_24] = _vec_load_4[0];
                sel_lists[word_f_24 + 1] = out_20;
                sel_lists[word_f_24 + 2] = _vec_load_4[2];
                sel_lists[word_f_24 + 3] = out_23;
                int slot_f_25 = 4 * (lane_l + 64) + own_f;
                unsigned int shard_26 = _vec_load_5[1] & 2147483647;
                unsigned int page_27 = shard_26 * 4 + (unsigned int)own_f;
                unsigned int out_28 = page_27 | _vec_load_5[1] & 2147483648u;
                unsigned int shard_29 = _vec_load_5[3] & 2147483647;
                unsigned int page_30 = shard_29 * 4 + (unsigned int)own_f;
                unsigned int out_31 = page_30 | _vec_load_5[3] & 2147483648u;
                int word_f_32 = slot_f_25 * 8;
                sel_lists[word_f_32] = _vec_load_5[0];
                sel_lists[word_f_32 + 1] = out_28;
                sel_lists[word_f_32 + 2] = _vec_load_5[2];
                sel_lists[word_f_32 + 3] = out_31;
                unsigned int shard_33 = _vec_load_6[1] & 2147483647;
                unsigned int page_34 = shard_33 * 4 + (unsigned int)own_f;
                unsigned int out_35 = page_34 | _vec_load_6[1] & 2147483648u;
                unsigned int shard_36 = _vec_load_6[3] & 2147483647;
                unsigned int page_37 = shard_36 * 4 + (unsigned int)own_f;
                unsigned int out_38 = page_37 | _vec_load_6[3] & 2147483648u;
                int word_f_39 = slot_f_25 * 8 + 4;
                sel_lists[word_f_39] = _vec_load_6[0];
                sel_lists[word_f_39 + 1] = out_35;
                sel_lists[word_f_39 + 2] = _vec_load_6[2];
                sel_lists[word_f_39 + 3] = out_38;
                int cta_f = lane_l;
                unsigned int _vec_load_7[1];
                {
                    uint32_t _scalar_bits_7;
                    asm volatile("ld.global.cg.b32 %0, [%1];"
                        : "=r"(_scalar_bits_7) : "l"((const void*)(Lists + ((row_l * 152 * 4 + 384 + cta_f) * 2))) : "memory");
                    _vec_load_7[0] = (unsigned int)_scalar_bits_7;
                }
                sel_mins[(4 * cta_f + own_f) * 4] = _vec_load_7[0];
                int cta_f_40 = lane_l + 32;
                unsigned int _vec_load_8[1];
                {
                    uint32_t _scalar_bits_8;
                    asm volatile("ld.global.cg.b32 %0, [%1];"
                        : "=r"(_scalar_bits_8) : "l"((const void*)(Lists + ((row_l * 152 * 4 + 384 + cta_f_40) * 2))) : "memory");
                    _vec_load_8[0] = (unsigned int)_scalar_bits_8;
                }
                sel_mins[(4 * cta_f_40 + own_f) * 4] = _vec_load_8[0];
                int cta_f_41 = lane_l + 64;
                unsigned int _vec_load_9[1];
                {
                    uint32_t _scalar_bits_9;
                    asm volatile("ld.global.cg.b32 %0, [%1];"
                        : "=r"(_scalar_bits_9) : "l"((const void*)(Lists + ((row_l * 152 * 4 + 384 + cta_f_41) * 2))) : "memory");
                    _vec_load_9[0] = (unsigned int)_scalar_bits_9;
                }
                sel_mins[(4 * cta_f_41 + own_f) * 4] = _vec_load_9[0];
                __syncwarp();
                mbarrier_wait_cluster_hint(gather_full_addr, 0, 10000000);
                int lane_42 = lane;
                unsigned int threshold = 0;
                if (count_l > 32) {
                    unsigned int lane_best = 0;
                    #pragma unroll
                    for (int g_3 = 0; g_3 < 12; g_3++) {
                        int cta = lane_42 + 32 * g_3;
                        if (cta < 384) {
                            unsigned int head = sel_lists[cta * 4 * 2];
                            unsigned int _max_0 = ((lane_best) > (head) ? (lane_best) : (head));
                            lane_best = _max_0;
                        }
                    }
                    int rank_0 = 0;
                    unsigned int _shfl_0 = __shfl_sync(0xFFFFFFFF, lane_best, 0);
                    unsigned int other = _shfl_0;
                    if (other > lane_best || other == lane_best && lane_42 > 0) {
                        rank_0 = rank_0 + 1;
                    }
                    unsigned int _shfl_1 = __shfl_sync(0xFFFFFFFF, lane_best, 1);
                    unsigned int other_1 = _shfl_1;
                    if (other_1 > lane_best || other_1 == lane_best && lane_42 > 1) {
                        rank_0 = rank_0 + 1;
                    }
                    unsigned int _shfl_2 = __shfl_sync(0xFFFFFFFF, lane_best, 2);
                    unsigned int other_2 = _shfl_2;
                    if (other_2 > lane_best || other_2 == lane_best && lane_42 > 2) {
                        rank_0 = rank_0 + 1;
                    }
                    unsigned int _shfl_3 = __shfl_sync(0xFFFFFFFF, lane_best, 3);
                    unsigned int other_3 = _shfl_3;
                    if (other_3 > lane_best || other_3 == lane_best && lane_42 > 3) {
                        rank_0 = rank_0 + 1;
                    }
                    unsigned int _shfl_4 = __shfl_sync(0xFFFFFFFF, lane_best, 4);
                    unsigned int other_4 = _shfl_4;
                    if (other_4 > lane_best || other_4 == lane_best && lane_42 > 4) {
                        rank_0 = rank_0 + 1;
                    }
                    unsigned int _shfl_5 = __shfl_sync(0xFFFFFFFF, lane_best, 5);
                    unsigned int other_5 = _shfl_5;
                    if (other_5 > lane_best || other_5 == lane_best && lane_42 > 5) {
                        rank_0 = rank_0 + 1;
                    }
                    unsigned int _shfl_6 = __shfl_sync(0xFFFFFFFF, lane_best, 6);
                    unsigned int other_6 = _shfl_6;
                    if (other_6 > lane_best || other_6 == lane_best && lane_42 > 6) {
                        rank_0 = rank_0 + 1;
                    }
                    unsigned int _shfl_7 = __shfl_sync(0xFFFFFFFF, lane_best, 7);
                    unsigned int other_7 = _shfl_7;
                    if (other_7 > lane_best || other_7 == lane_best && lane_42 > 7) {
                        rank_0 = rank_0 + 1;
                    }
                    unsigned int _shfl_8 = __shfl_sync(0xFFFFFFFF, lane_best, 8);
                    unsigned int other_8 = _shfl_8;
                    if (other_8 > lane_best || other_8 == lane_best && lane_42 > 8) {
                        rank_0 = rank_0 + 1;
                    }
                    unsigned int _shfl_9 = __shfl_sync(0xFFFFFFFF, lane_best, 9);
                    unsigned int other_9 = _shfl_9;
                    if (other_9 > lane_best || other_9 == lane_best && lane_42 > 9) {
                        rank_0 = rank_0 + 1;
                    }
                    unsigned int _shfl_10 = __shfl_sync(0xFFFFFFFF, lane_best, 10);
                    unsigned int other_10 = _shfl_10;
                    if (other_10 > lane_best || other_10 == lane_best && lane_42 > 10) {
                        rank_0 = rank_0 + 1;
                    }
                    unsigned int _shfl_11 = __shfl_sync(0xFFFFFFFF, lane_best, 11);
                    unsigned int other_11 = _shfl_11;
                    if (other_11 > lane_best || other_11 == lane_best && lane_42 > 11) {
                        rank_0 = rank_0 + 1;
                    }
                    unsigned int _shfl_12 = __shfl_sync(0xFFFFFFFF, lane_best, 12);
                    unsigned int other_12 = _shfl_12;
                    if (other_12 > lane_best || other_12 == lane_best && lane_42 > 12) {
                        rank_0 = rank_0 + 1;
                    }
                    unsigned int _shfl_13 = __shfl_sync(0xFFFFFFFF, lane_best, 13);
                    unsigned int other_13 = _shfl_13;
                    if (other_13 > lane_best || other_13 == lane_best && lane_42 > 13) {
                        rank_0 = rank_0 + 1;
                    }
                    unsigned int _shfl_14 = __shfl_sync(0xFFFFFFFF, lane_best, 14);
                    unsigned int other_14 = _shfl_14;
                    if (other_14 > lane_best || other_14 == lane_best && lane_42 > 14) {
                        rank_0 = rank_0 + 1;
                    }
                    unsigned int _shfl_15 = __shfl_sync(0xFFFFFFFF, lane_best, 15);
                    unsigned int other_15 = _shfl_15;
                    if (other_15 > lane_best || other_15 == lane_best && lane_42 > 15) {
                        rank_0 = rank_0 + 1;
                    }
                    unsigned int _shfl_16 = __shfl_sync(0xFFFFFFFF, lane_best, 16);
                    unsigned int other_16 = _shfl_16;
                    if (other_16 > lane_best || other_16 == lane_best && lane_42 > 16) {
                        rank_0 = rank_0 + 1;
                    }
                    unsigned int _shfl_17 = __shfl_sync(0xFFFFFFFF, lane_best, 17);
                    unsigned int other_17 = _shfl_17;
                    if (other_17 > lane_best || other_17 == lane_best && lane_42 > 17) {
                        rank_0 = rank_0 + 1;
                    }
                    unsigned int _shfl_18 = __shfl_sync(0xFFFFFFFF, lane_best, 18);
                    unsigned int other_18 = _shfl_18;
                    if (other_18 > lane_best || other_18 == lane_best && lane_42 > 18) {
                        rank_0 = rank_0 + 1;
                    }
                    unsigned int _shfl_19 = __shfl_sync(0xFFFFFFFF, lane_best, 19);
                    unsigned int other_19 = _shfl_19;
                    if (other_19 > lane_best || other_19 == lane_best && lane_42 > 19) {
                        rank_0 = rank_0 + 1;
                    }
                    unsigned int _shfl_20 = __shfl_sync(0xFFFFFFFF, lane_best, 20);
                    unsigned int other_20 = _shfl_20;
                    if (other_20 > lane_best || other_20 == lane_best && lane_42 > 20) {
                        rank_0 = rank_0 + 1;
                    }
                    unsigned int _shfl_21 = __shfl_sync(0xFFFFFFFF, lane_best, 21);
                    unsigned int other_21 = _shfl_21;
                    if (other_21 > lane_best || other_21 == lane_best && lane_42 > 21) {
                        rank_0 = rank_0 + 1;
                    }
                    unsigned int _shfl_22 = __shfl_sync(0xFFFFFFFF, lane_best, 22);
                    unsigned int other_22 = _shfl_22;
                    if (other_22 > lane_best || other_22 == lane_best && lane_42 > 22) {
                        rank_0 = rank_0 + 1;
                    }
                    unsigned int _shfl_23 = __shfl_sync(0xFFFFFFFF, lane_best, 23);
                    unsigned int other_23 = _shfl_23;
                    if (other_23 > lane_best || other_23 == lane_best && lane_42 > 23) {
                        rank_0 = rank_0 + 1;
                    }
                    unsigned int _shfl_24 = __shfl_sync(0xFFFFFFFF, lane_best, 24);
                    unsigned int other_24 = _shfl_24;
                    if (other_24 > lane_best || other_24 == lane_best && lane_42 > 24) {
                        rank_0 = rank_0 + 1;
                    }
                    unsigned int _shfl_25 = __shfl_sync(0xFFFFFFFF, lane_best, 25);
                    unsigned int other_25 = _shfl_25;
                    if (other_25 > lane_best || other_25 == lane_best && lane_42 > 25) {
                        rank_0 = rank_0 + 1;
                    }
                    unsigned int _shfl_26 = __shfl_sync(0xFFFFFFFF, lane_best, 26);
                    unsigned int other_26 = _shfl_26;
                    if (other_26 > lane_best || other_26 == lane_best && lane_42 > 26) {
                        rank_0 = rank_0 + 1;
                    }
                    unsigned int _shfl_27 = __shfl_sync(0xFFFFFFFF, lane_best, 27);
                    unsigned int other_27 = _shfl_27;
                    if (other_27 > lane_best || other_27 == lane_best && lane_42 > 27) {
                        rank_0 = rank_0 + 1;
                    }
                    unsigned int _shfl_28 = __shfl_sync(0xFFFFFFFF, lane_best, 28);
                    unsigned int other_28 = _shfl_28;
                    if (other_28 > lane_best || other_28 == lane_best && lane_42 > 28) {
                        rank_0 = rank_0 + 1;
                    }
                    unsigned int _shfl_29 = __shfl_sync(0xFFFFFFFF, lane_best, 29);
                    unsigned int other_29 = _shfl_29;
                    if (other_29 > lane_best || other_29 == lane_best && lane_42 > 29) {
                        rank_0 = rank_0 + 1;
                    }
                    unsigned int _shfl_30 = __shfl_sync(0xFFFFFFFF, lane_best, 30);
                    unsigned int other_30 = _shfl_30;
                    if (other_30 > lane_best || other_30 == lane_best && lane_42 > 30) {
                        rank_0 = rank_0 + 1;
                    }
                    unsigned int _shfl_31 = __shfl_sync(0xFFFFFFFF, lane_best, 31);
                    unsigned int other_31 = _shfl_31;
                    if (other_31 > lane_best || other_31 == lane_best && lane_42 > 31) {
                        rank_0 = rank_0 + 1;
                    }
                    unsigned int _vote_0 = __ballot_sync(0xFFFFFFFF, rank_0 == 15);
                    unsigned int sixteenth = (unsigned int)_vote_0;
                    int _ffs_0 = __ffs(sixteenth);
                    unsigned int _shfl_32 = __shfl_sync(0xFFFFFFFF, lane_best, _ffs_0 - 1);
                    threshold = _shfl_32;
                }
                int lane_43 = lane;
                unsigned int hi_key = 0;
                unsigned int lo_key = 4294967295u;
                int index_8 = lane_43;
                if (index_8 < 384) {
                    unsigned int head_1 = sel_lists[index_8 * 4 * 2];
                    unsigned int _max_1 = ((hi_key) > (head_1) ? (hi_key) : (head_1));
                    hi_key = _max_1;
                    unsigned int low_7 = sel_mins[index_8 * 4];
                    if (low_7 != 0) {
                        unsigned int _min_1 = ((lo_key) < (low_7) ? (lo_key) : (low_7));
                        lo_key = _min_1;
                    }
                }
                int index_44 = lane_43 + 32;
                if (index_44 < 384) {
                    unsigned int head_2 = sel_lists[index_44 * 4 * 2];
                    unsigned int _max_2 = ((hi_key) > (head_2) ? (hi_key) : (head_2));
                    hi_key = _max_2;
                    unsigned int low_9 = sel_mins[index_44 * 4];
                    if (low_9 != 0) {
                        unsigned int _min_2 = ((lo_key) < (low_9) ? (lo_key) : (low_9));
                        lo_key = _min_2;
                    }
                }
                int index_45 = lane_43 + 64;
                if (index_45 < 384) {
                    unsigned int head_3 = sel_lists[index_45 * 4 * 2];
                    unsigned int _max_3 = ((hi_key) > (head_3) ? (hi_key) : (head_3));
                    hi_key = _max_3;
                    unsigned int low_11 = sel_mins[index_45 * 4];
                    if (low_11 != 0) {
                        unsigned int _min_3 = ((lo_key) < (low_11) ? (lo_key) : (low_11));
                        lo_key = _min_3;
                    }
                }
                int index_46 = lane_43 + 96;
                if (index_46 < 384) {
                    unsigned int head_4 = sel_lists[index_46 * 4 * 2];
                    unsigned int _max_4 = ((hi_key) > (head_4) ? (hi_key) : (head_4));
                    hi_key = _max_4;
                    unsigned int low_13 = sel_mins[index_46 * 4];
                    if (low_13 != 0) {
                        unsigned int _min_4 = ((lo_key) < (low_13) ? (lo_key) : (low_13));
                        lo_key = _min_4;
                    }
                }
                int index_47 = lane_43 + 128;
                if (index_47 < 384) {
                    unsigned int head_5 = sel_lists[index_47 * 4 * 2];
                    unsigned int _max_5 = ((hi_key) > (head_5) ? (hi_key) : (head_5));
                    hi_key = _max_5;
                    unsigned int low_15 = sel_mins[index_47 * 4];
                    if (low_15 != 0) {
                        unsigned int _min_5 = ((lo_key) < (low_15) ? (lo_key) : (low_15));
                        lo_key = _min_5;
                    }
                }
                int index_48 = lane_43 + 160;
                if (index_48 < 384) {
                    unsigned int head_6 = sel_lists[index_48 * 4 * 2];
                    unsigned int _max_6 = ((hi_key) > (head_6) ? (hi_key) : (head_6));
                    hi_key = _max_6;
                    unsigned int low_17 = sel_mins[index_48 * 4];
                    if (low_17 != 0) {
                        unsigned int _min_6 = ((lo_key) < (low_17) ? (lo_key) : (low_17));
                        lo_key = _min_6;
                    }
                }
                int index_49 = lane_43 + 192;
                if (index_49 < 384) {
                    unsigned int head_7 = sel_lists[index_49 * 4 * 2];
                    unsigned int _max_7 = ((hi_key) > (head_7) ? (hi_key) : (head_7));
                    hi_key = _max_7;
                    unsigned int low_19 = sel_mins[index_49 * 4];
                    if (low_19 != 0) {
                        unsigned int _min_7 = ((lo_key) < (low_19) ? (lo_key) : (low_19));
                        lo_key = _min_7;
                    }
                }
                int index_50 = lane_43 + 224;
                if (index_50 < 384) {
                    unsigned int head_8 = sel_lists[index_50 * 4 * 2];
                    unsigned int _max_8 = ((hi_key) > (head_8) ? (hi_key) : (head_8));
                    hi_key = _max_8;
                    unsigned int low_21 = sel_mins[index_50 * 4];
                    if (low_21 != 0) {
                        unsigned int _min_8 = ((lo_key) < (low_21) ? (lo_key) : (low_21));
                        lo_key = _min_8;
                    }
                }
                int index_51 = lane_43 + 256;
                if (index_51 < 384) {
                    unsigned int head_9 = sel_lists[index_51 * 4 * 2];
                    unsigned int _max_9 = ((hi_key) > (head_9) ? (hi_key) : (head_9));
                    hi_key = _max_9;
                    unsigned int low_23 = sel_mins[index_51 * 4];
                    if (low_23 != 0) {
                        unsigned int _min_9 = ((lo_key) < (low_23) ? (lo_key) : (low_23));
                        lo_key = _min_9;
                    }
                }
                int index_52 = lane_43 + 288;
                if (index_52 < 384) {
                    unsigned int head_10 = sel_lists[index_52 * 4 * 2];
                    unsigned int _max_10 = ((hi_key) > (head_10) ? (hi_key) : (head_10));
                    hi_key = _max_10;
                    unsigned int low_25 = sel_mins[index_52 * 4];
                    if (low_25 != 0) {
                        unsigned int _min_10 = ((lo_key) < (low_25) ? (lo_key) : (low_25));
                        lo_key = _min_10;
                    }
                }
                int index_53 = lane_43 + 320;
                if (index_53 < 384) {
                    unsigned int head_11 = sel_lists[index_53 * 4 * 2];
                    unsigned int _max_11 = ((hi_key) > (head_11) ? (hi_key) : (head_11));
                    hi_key = _max_11;
                    unsigned int low_27 = sel_mins[index_53 * 4];
                    if (low_27 != 0) {
                        unsigned int _min_11 = ((lo_key) < (low_27) ? (lo_key) : (low_27));
                        lo_key = _min_11;
                    }
                }
                int index_54 = lane_43 + 352;
                if (index_54 < 384) {
                    unsigned int head_12 = sel_lists[index_54 * 4 * 2];
                    unsigned int _max_12 = ((hi_key) > (head_12) ? (hi_key) : (head_12));
                    hi_key = _max_12;
                    unsigned int low_29 = sel_mins[index_54 * 4];
                    if (low_29 != 0) {
                        unsigned int _min_12 = ((lo_key) < (low_29) ? (lo_key) : (low_29));
                        lo_key = _min_12;
                    }
                }
                unsigned int _warp_redux_u32_0;
                asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_0) : "r"(hi_key));
                hi_key = _warp_redux_u32_0;
                unsigned int _warp_redux_u32_1;
                asm volatile("redux.sync.min.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_1) : "r"(lo_key));
                lo_key = _warp_redux_u32_1;
                unsigned int bits_55 = hi_key ^ 4294967295u;
                if (hi_key >= 2147483648u) {
                    bits_55 = hi_key ^ 2147483648u;
                }
                float value_12 = __uint_as_float(bits_55);
                float hi = value_12;
                float lo = LOOM_INF;
                if (lo_key != 4294967295u) {
                    unsigned int bits_0_12 = lo_key ^ 4294967295u;
                    if (lo_key >= 2147483648u) {
                        bits_0_12 = lo_key ^ 2147483648u;
                    }
                    float value_1_1 = __uint_as_float(bits_0_12);
                    lo = value_1_1;
                }
                float scale = 0.0f;
                if (hi > lo) {
                    float _fdiv_rn_0 = __fdiv_rn(65534.0f, hi - lo);
                    scale = _fdiv_rn_0;
                }
                float finite_lo = 0.0f;
                if (lo < LOOM_INF) {
                    finite_lo = lo;
                }
                float _fma_0 = __fmaf_rn(-finite_lo, scale, 1.5f);
                float bias = _fma_0;
                unsigned int bound_l = 0;
                if (threshold != 0) {
                    unsigned int bits_0_13 = threshold ^ 4294967295u;
                    if (threshold >= 2147483648u) {
                        bits_0_13 = threshold ^ 2147483648u;
                    }
                    float value_1_2 = __uint_as_float(bits_0_13);
                    float _fma_1 = __fmaf_rn(value_1_2, scale, bias);
                    int _max_13 = (((int)_fma_1) > (0) ? ((int)_fma_1) : (0));
                    int _min_13 = ((_max_13) < (65535) ? (_max_13) : (65535));
                    int t_10 = _min_13;
                    unsigned int q_8 = (unsigned int)t_10;
                    bound_l = q_8;
                }
                if (lane_l == 0) {
                    sel_ctl_u[4] = __as_u32(scale);
                    sel_ctl_u[5] = __as_u32(bias);
                    sel_ctl_u[6] = bound_l;
                }
                if (lane_l == 0) {
                    sel_ctl_u[0] = threshold;
                    sel_ctl[1] = count_l;
                    sel_ctl[2] = local_l;
                }
                __syncwarp();
                if (elect_sync()) {
                    mbarrier_arrive(thr_full_addr);
                }
                mbarrier_wait(sel_full_addr, 0);
                int fast_l = sel_ctl[3];
                if (fast_l == 0) {
                    float scale_s = __uint_as_float(sel_ctl_u[4]);
                    float bias_s = __uint_as_float(sel_ctl_u[5]);
                    unsigned int bound_s = sel_ctl_u[6];
                    int quarter_s = ((count_l + 4 - 1) / 4 + 3) / 4 * 4;
                    if (local_l + 1 <= 16) {
                        if (lane_l < 16) {
                            int short_s = -1;
                            if (lane_l <= local_l) {
                                short_s = lane_l;
                            }
                            ids[lane_l] = short_s;
                        }
                    } else {
                        unsigned int mine = 0;
                        unsigned int truncated = 0;
                        int entry_c = lane_l * 4 * 2;
                        unsigned int key_c = sel_lists[entry_c];
                        unsigned int pass_c = 0;
                        if (key_c != 0) {
                            unsigned int bits_0_14 = key_c ^ 4294967295u;
                            if (key_c >= 2147483648u) {
                                bits_0_14 = key_c ^ 2147483648u;
                            }
                            float value_1_3 = __uint_as_float(bits_0_14);
                            float _fma_2 = __fmaf_rn(value_1_3, scale_s, bias_s);
                            int _max_14 = (((int)_fma_2) > (0) ? ((int)_fma_2) : (0));
                            int _min_14 = ((_max_14) < (65535) ? (_max_14) : (65535));
                            int t_11 = _min_14;
                            unsigned int q_9 = (unsigned int)t_11;
                            unsigned int q_c = q_9;
                            if (q_c >= bound_s) {
                                pass_c = 1;
                            }
                        }
                        mine = mine + pass_c;
                        int entry_c_0 = (lane_l * 4 + 1) * 2;
                        unsigned int key_c_1 = sel_lists[entry_c_0];
                        unsigned int pass_c_2 = 0;
                        if (key_c_1 != 0) {
                            unsigned int bits_0_15 = key_c_1 ^ 4294967295u;
                            if (key_c_1 >= 2147483648u) {
                                bits_0_15 = key_c_1 ^ 2147483648u;
                            }
                            float value_1_4 = __uint_as_float(bits_0_15);
                            float _fma_3 = __fmaf_rn(value_1_4, scale_s, bias_s);
                            int _max_15 = (((int)_fma_3) > (0) ? ((int)_fma_3) : (0));
                            int _min_15 = ((_max_15) < (65535) ? (_max_15) : (65535));
                            int t_12 = _min_15;
                            unsigned int q_10 = (unsigned int)t_12;
                            unsigned int q_c_1 = q_10;
                            if (q_c_1 >= bound_s) {
                                pass_c_2 = 1;
                            }
                        }
                        mine = mine + pass_c_2;
                        int entry_c_3 = (lane_l * 4 + 2) * 2;
                        unsigned int key_c_4 = sel_lists[entry_c_3];
                        unsigned int pass_c_5 = 0;
                        if (key_c_4 != 0) {
                            unsigned int bits_0_16 = key_c_4 ^ 4294967295u;
                            if (key_c_4 >= 2147483648u) {
                                bits_0_16 = key_c_4 ^ 2147483648u;
                            }
                            float value_1_5 = __uint_as_float(bits_0_16);
                            float _fma_4 = __fmaf_rn(value_1_5, scale_s, bias_s);
                            int _max_16 = (((int)_fma_4) > (0) ? ((int)_fma_4) : (0));
                            int _min_16 = ((_max_16) < (65535) ? (_max_16) : (65535));
                            int t_13 = _min_16;
                            unsigned int q_11 = (unsigned int)t_13;
                            unsigned int q_c_2 = q_11;
                            if (q_c_2 >= bound_s) {
                                pass_c_5 = 1;
                            }
                        }
                        mine = mine + pass_c_5;
                        int entry_c_6 = (lane_l * 4 + 3) * 2;
                        unsigned int key_c_7 = sel_lists[entry_c_6];
                        unsigned int pass_c_8 = 0;
                        if (key_c_7 != 0) {
                            unsigned int bits_0_17 = key_c_7 ^ 4294967295u;
                            if (key_c_7 >= 2147483648u) {
                                bits_0_17 = key_c_7 ^ 2147483648u;
                            }
                            float value_1_6 = __uint_as_float(bits_0_17);
                            float _fma_5 = __fmaf_rn(value_1_6, scale_s, bias_s);
                            int _max_17 = (((int)_fma_5) > (0) ? ((int)_fma_5) : (0));
                            int _min_17 = ((_max_17) < (65535) ? (_max_17) : (65535));
                            int t_14 = _min_17;
                            unsigned int q_12 = (unsigned int)t_14;
                            unsigned int q_c_3 = q_12;
                            if (q_c_3 >= bound_s) {
                                pass_c_8 = 1;
                            }
                        }
                        mine = mine + pass_c_8;
                        {
                            unsigned int idx_c = sel_lists[entry_c_6 + 1];
                            if (pass_c_8 != 0 && idx_c >= 2147483648u) {
                                truncated = 1;
                            }
                        }
                        int entry_c_9 = (lane_l + 32) * 4 * 2;
                        unsigned int key_c_10 = sel_lists[entry_c_9];
                        unsigned int pass_c_11 = 0;
                        if (key_c_10 != 0) {
                            unsigned int bits_0_18 = key_c_10 ^ 4294967295u;
                            if (key_c_10 >= 2147483648u) {
                                bits_0_18 = key_c_10 ^ 2147483648u;
                            }
                            float value_1_7 = __uint_as_float(bits_0_18);
                            float _fma_6 = __fmaf_rn(value_1_7, scale_s, bias_s);
                            int _max_18 = (((int)_fma_6) > (0) ? ((int)_fma_6) : (0));
                            int _min_18 = ((_max_18) < (65535) ? (_max_18) : (65535));
                            int t_15 = _min_18;
                            unsigned int q_13 = (unsigned int)t_15;
                            unsigned int q_c_4 = q_13;
                            if (q_c_4 >= bound_s) {
                                pass_c_11 = 1;
                            }
                        }
                        mine = mine + pass_c_11;
                        int entry_c_12 = ((lane_l + 32) * 4 + 1) * 2;
                        unsigned int key_c_13 = sel_lists[entry_c_12];
                        unsigned int pass_c_14 = 0;
                        if (key_c_13 != 0) {
                            unsigned int bits_0_19 = key_c_13 ^ 4294967295u;
                            if (key_c_13 >= 2147483648u) {
                                bits_0_19 = key_c_13 ^ 2147483648u;
                            }
                            float value_1_8 = __uint_as_float(bits_0_19);
                            float _fma_7 = __fmaf_rn(value_1_8, scale_s, bias_s);
                            int _max_19 = (((int)_fma_7) > (0) ? ((int)_fma_7) : (0));
                            int _min_19 = ((_max_19) < (65535) ? (_max_19) : (65535));
                            int t_16 = _min_19;
                            unsigned int q_14 = (unsigned int)t_16;
                            unsigned int q_c_5 = q_14;
                            if (q_c_5 >= bound_s) {
                                pass_c_14 = 1;
                            }
                        }
                        mine = mine + pass_c_14;
                        int entry_c_15 = ((lane_l + 32) * 4 + 2) * 2;
                        unsigned int key_c_16 = sel_lists[entry_c_15];
                        unsigned int pass_c_17 = 0;
                        if (key_c_16 != 0) {
                            unsigned int bits_0_20 = key_c_16 ^ 4294967295u;
                            if (key_c_16 >= 2147483648u) {
                                bits_0_20 = key_c_16 ^ 2147483648u;
                            }
                            float value_1_9 = __uint_as_float(bits_0_20);
                            float _fma_8 = __fmaf_rn(value_1_9, scale_s, bias_s);
                            int _max_20 = (((int)_fma_8) > (0) ? ((int)_fma_8) : (0));
                            int _min_20 = ((_max_20) < (65535) ? (_max_20) : (65535));
                            int t_17 = _min_20;
                            unsigned int q_15 = (unsigned int)t_17;
                            unsigned int q_c_6 = q_15;
                            if (q_c_6 >= bound_s) {
                                pass_c_17 = 1;
                            }
                        }
                        mine = mine + pass_c_17;
                        int entry_c_18 = ((lane_l + 32) * 4 + 3) * 2;
                        unsigned int key_c_19 = sel_lists[entry_c_18];
                        unsigned int pass_c_20 = 0;
                        if (key_c_19 != 0) {
                            unsigned int bits_0_21 = key_c_19 ^ 4294967295u;
                            if (key_c_19 >= 2147483648u) {
                                bits_0_21 = key_c_19 ^ 2147483648u;
                            }
                            float value_1_10 = __uint_as_float(bits_0_21);
                            float _fma_9 = __fmaf_rn(value_1_10, scale_s, bias_s);
                            int _max_21 = (((int)_fma_9) > (0) ? ((int)_fma_9) : (0));
                            int _min_21 = ((_max_21) < (65535) ? (_max_21) : (65535));
                            int t_18 = _min_21;
                            unsigned int q_16 = (unsigned int)t_18;
                            unsigned int q_c_7 = q_16;
                            if (q_c_7 >= bound_s) {
                                pass_c_20 = 1;
                            }
                        }
                        mine = mine + pass_c_20;
                        {
                            unsigned int idx_c_1 = sel_lists[entry_c_18 + 1];
                            if (pass_c_20 != 0 && idx_c_1 >= 2147483648u) {
                                truncated = 1;
                            }
                        }
                        int entry_c_21 = (lane_l + 64) * 4 * 2;
                        unsigned int key_c_22 = sel_lists[entry_c_21];
                        unsigned int pass_c_23 = 0;
                        if (key_c_22 != 0) {
                            unsigned int bits_0_22 = key_c_22 ^ 4294967295u;
                            if (key_c_22 >= 2147483648u) {
                                bits_0_22 = key_c_22 ^ 2147483648u;
                            }
                            float value_1_11 = __uint_as_float(bits_0_22);
                            float _fma_10 = __fmaf_rn(value_1_11, scale_s, bias_s);
                            int _max_22 = (((int)_fma_10) > (0) ? ((int)_fma_10) : (0));
                            int _min_22 = ((_max_22) < (65535) ? (_max_22) : (65535));
                            int t_19 = _min_22;
                            unsigned int q_17 = (unsigned int)t_19;
                            unsigned int q_c_8 = q_17;
                            if (q_c_8 >= bound_s) {
                                pass_c_23 = 1;
                            }
                        }
                        mine = mine + pass_c_23;
                        int entry_c_24 = ((lane_l + 64) * 4 + 1) * 2;
                        unsigned int key_c_25 = sel_lists[entry_c_24];
                        unsigned int pass_c_26 = 0;
                        if (key_c_25 != 0) {
                            unsigned int bits_0_23 = key_c_25 ^ 4294967295u;
                            if (key_c_25 >= 2147483648u) {
                                bits_0_23 = key_c_25 ^ 2147483648u;
                            }
                            float value_1_12 = __uint_as_float(bits_0_23);
                            float _fma_11 = __fmaf_rn(value_1_12, scale_s, bias_s);
                            int _max_23 = (((int)_fma_11) > (0) ? ((int)_fma_11) : (0));
                            int _min_23 = ((_max_23) < (65535) ? (_max_23) : (65535));
                            int t_20 = _min_23;
                            unsigned int q_18 = (unsigned int)t_20;
                            unsigned int q_c_9 = q_18;
                            if (q_c_9 >= bound_s) {
                                pass_c_26 = 1;
                            }
                        }
                        mine = mine + pass_c_26;
                        int entry_c_27 = ((lane_l + 64) * 4 + 2) * 2;
                        unsigned int key_c_28 = sel_lists[entry_c_27];
                        unsigned int pass_c_29 = 0;
                        if (key_c_28 != 0) {
                            unsigned int bits_0_24 = key_c_28 ^ 4294967295u;
                            if (key_c_28 >= 2147483648u) {
                                bits_0_24 = key_c_28 ^ 2147483648u;
                            }
                            float value_1_13 = __uint_as_float(bits_0_24);
                            float _fma_12 = __fmaf_rn(value_1_13, scale_s, bias_s);
                            int _max_24 = (((int)_fma_12) > (0) ? ((int)_fma_12) : (0));
                            int _min_24 = ((_max_24) < (65535) ? (_max_24) : (65535));
                            int t_21 = _min_24;
                            unsigned int q_19 = (unsigned int)t_21;
                            unsigned int q_c_10 = q_19;
                            if (q_c_10 >= bound_s) {
                                pass_c_29 = 1;
                            }
                        }
                        mine = mine + pass_c_29;
                        int entry_c_30 = ((lane_l + 64) * 4 + 3) * 2;
                        unsigned int key_c_31 = sel_lists[entry_c_30];
                        unsigned int pass_c_32 = 0;
                        if (key_c_31 != 0) {
                            unsigned int bits_0_25 = key_c_31 ^ 4294967295u;
                            if (key_c_31 >= 2147483648u) {
                                bits_0_25 = key_c_31 ^ 2147483648u;
                            }
                            float value_1_14 = __uint_as_float(bits_0_25);
                            float _fma_13 = __fmaf_rn(value_1_14, scale_s, bias_s);
                            int _max_25 = (((int)_fma_13) > (0) ? ((int)_fma_13) : (0));
                            int _min_25 = ((_max_25) < (65535) ? (_max_25) : (65535));
                            int t_22 = _min_25;
                            unsigned int q_20 = (unsigned int)t_22;
                            unsigned int q_c_11 = q_20;
                            if (q_c_11 >= bound_s) {
                                pass_c_32 = 1;
                            }
                        }
                        mine = mine + pass_c_32;
                        {
                            unsigned int idx_c_2 = sel_lists[entry_c_30 + 1];
                            if (pass_c_32 != 0 && idx_c_2 >= 2147483648u) {
                                truncated = 1;
                            }
                        }
                        int entry_c_33 = (lane_l + 96) * 4 * 2;
                        unsigned int key_c_34 = sel_lists[entry_c_33];
                        unsigned int pass_c_35 = 0;
                        if (key_c_34 != 0) {
                            unsigned int bits_0_26 = key_c_34 ^ 4294967295u;
                            if (key_c_34 >= 2147483648u) {
                                bits_0_26 = key_c_34 ^ 2147483648u;
                            }
                            float value_1_15 = __uint_as_float(bits_0_26);
                            float _fma_14 = __fmaf_rn(value_1_15, scale_s, bias_s);
                            int _max_26 = (((int)_fma_14) > (0) ? ((int)_fma_14) : (0));
                            int _min_26 = ((_max_26) < (65535) ? (_max_26) : (65535));
                            int t_23 = _min_26;
                            unsigned int q_21 = (unsigned int)t_23;
                            unsigned int q_c_12 = q_21;
                            if (q_c_12 >= bound_s) {
                                pass_c_35 = 1;
                            }
                        }
                        mine = mine + pass_c_35;
                        int entry_c_36 = ((lane_l + 96) * 4 + 1) * 2;
                        unsigned int key_c_37 = sel_lists[entry_c_36];
                        unsigned int pass_c_38 = 0;
                        if (key_c_37 != 0) {
                            unsigned int bits_0_27 = key_c_37 ^ 4294967295u;
                            if (key_c_37 >= 2147483648u) {
                                bits_0_27 = key_c_37 ^ 2147483648u;
                            }
                            float value_1_16 = __uint_as_float(bits_0_27);
                            float _fma_15 = __fmaf_rn(value_1_16, scale_s, bias_s);
                            int _max_27 = (((int)_fma_15) > (0) ? ((int)_fma_15) : (0));
                            int _min_27 = ((_max_27) < (65535) ? (_max_27) : (65535));
                            int t_24 = _min_27;
                            unsigned int q_22 = (unsigned int)t_24;
                            unsigned int q_c_13 = q_22;
                            if (q_c_13 >= bound_s) {
                                pass_c_38 = 1;
                            }
                        }
                        mine = mine + pass_c_38;
                        int entry_c_39 = ((lane_l + 96) * 4 + 2) * 2;
                        unsigned int key_c_40 = sel_lists[entry_c_39];
                        unsigned int pass_c_41 = 0;
                        if (key_c_40 != 0) {
                            unsigned int bits_0_28 = key_c_40 ^ 4294967295u;
                            if (key_c_40 >= 2147483648u) {
                                bits_0_28 = key_c_40 ^ 2147483648u;
                            }
                            float value_1_17 = __uint_as_float(bits_0_28);
                            float _fma_16 = __fmaf_rn(value_1_17, scale_s, bias_s);
                            int _max_28 = (((int)_fma_16) > (0) ? ((int)_fma_16) : (0));
                            int _min_28 = ((_max_28) < (65535) ? (_max_28) : (65535));
                            int t_25 = _min_28;
                            unsigned int q_23 = (unsigned int)t_25;
                            unsigned int q_c_14 = q_23;
                            if (q_c_14 >= bound_s) {
                                pass_c_41 = 1;
                            }
                        }
                        mine = mine + pass_c_41;
                        int entry_c_42 = ((lane_l + 96) * 4 + 3) * 2;
                        unsigned int key_c_43 = sel_lists[entry_c_42];
                        unsigned int pass_c_44 = 0;
                        if (key_c_43 != 0) {
                            unsigned int bits_0_29 = key_c_43 ^ 4294967295u;
                            if (key_c_43 >= 2147483648u) {
                                bits_0_29 = key_c_43 ^ 2147483648u;
                            }
                            float value_1_18 = __uint_as_float(bits_0_29);
                            float _fma_17 = __fmaf_rn(value_1_18, scale_s, bias_s);
                            int _max_29 = (((int)_fma_17) > (0) ? ((int)_fma_17) : (0));
                            int _min_29 = ((_max_29) < (65535) ? (_max_29) : (65535));
                            int t_26 = _min_29;
                            unsigned int q_24 = (unsigned int)t_26;
                            unsigned int q_c_15 = q_24;
                            if (q_c_15 >= bound_s) {
                                pass_c_44 = 1;
                            }
                        }
                        mine = mine + pass_c_44;
                        {
                            unsigned int idx_c_3 = sel_lists[entry_c_42 + 1];
                            if (pass_c_44 != 0 && idx_c_3 >= 2147483648u) {
                                truncated = 1;
                            }
                        }
                        int entry_c_45 = (lane_l + 128) * 4 * 2;
                        unsigned int key_c_46 = sel_lists[entry_c_45];
                        unsigned int pass_c_47 = 0;
                        if (key_c_46 != 0) {
                            unsigned int bits_0_30 = key_c_46 ^ 4294967295u;
                            if (key_c_46 >= 2147483648u) {
                                bits_0_30 = key_c_46 ^ 2147483648u;
                            }
                            float value_1_19 = __uint_as_float(bits_0_30);
                            float _fma_18 = __fmaf_rn(value_1_19, scale_s, bias_s);
                            int _max_30 = (((int)_fma_18) > (0) ? ((int)_fma_18) : (0));
                            int _min_30 = ((_max_30) < (65535) ? (_max_30) : (65535));
                            int t_27 = _min_30;
                            unsigned int q_25 = (unsigned int)t_27;
                            unsigned int q_c_16 = q_25;
                            if (q_c_16 >= bound_s) {
                                pass_c_47 = 1;
                            }
                        }
                        mine = mine + pass_c_47;
                        int entry_c_48 = ((lane_l + 128) * 4 + 1) * 2;
                        unsigned int key_c_49 = sel_lists[entry_c_48];
                        unsigned int pass_c_50 = 0;
                        if (key_c_49 != 0) {
                            unsigned int bits_0_31 = key_c_49 ^ 4294967295u;
                            if (key_c_49 >= 2147483648u) {
                                bits_0_31 = key_c_49 ^ 2147483648u;
                            }
                            float value_1_20 = __uint_as_float(bits_0_31);
                            float _fma_19 = __fmaf_rn(value_1_20, scale_s, bias_s);
                            int _max_31 = (((int)_fma_19) > (0) ? ((int)_fma_19) : (0));
                            int _min_31 = ((_max_31) < (65535) ? (_max_31) : (65535));
                            int t_28 = _min_31;
                            unsigned int q_26 = (unsigned int)t_28;
                            unsigned int q_c_17 = q_26;
                            if (q_c_17 >= bound_s) {
                                pass_c_50 = 1;
                            }
                        }
                        mine = mine + pass_c_50;
                        int entry_c_51 = ((lane_l + 128) * 4 + 2) * 2;
                        unsigned int key_c_52 = sel_lists[entry_c_51];
                        unsigned int pass_c_53 = 0;
                        if (key_c_52 != 0) {
                            unsigned int bits_0_32 = key_c_52 ^ 4294967295u;
                            if (key_c_52 >= 2147483648u) {
                                bits_0_32 = key_c_52 ^ 2147483648u;
                            }
                            float value_1_21 = __uint_as_float(bits_0_32);
                            float _fma_20 = __fmaf_rn(value_1_21, scale_s, bias_s);
                            int _max_32 = (((int)_fma_20) > (0) ? ((int)_fma_20) : (0));
                            int _min_32 = ((_max_32) < (65535) ? (_max_32) : (65535));
                            int t_29 = _min_32;
                            unsigned int q_27 = (unsigned int)t_29;
                            unsigned int q_c_18 = q_27;
                            if (q_c_18 >= bound_s) {
                                pass_c_53 = 1;
                            }
                        }
                        mine = mine + pass_c_53;
                        int entry_c_54 = ((lane_l + 128) * 4 + 3) * 2;
                        unsigned int key_c_55 = sel_lists[entry_c_54];
                        unsigned int pass_c_56 = 0;
                        if (key_c_55 != 0) {
                            unsigned int bits_0_33 = key_c_55 ^ 4294967295u;
                            if (key_c_55 >= 2147483648u) {
                                bits_0_33 = key_c_55 ^ 2147483648u;
                            }
                            float value_1_22 = __uint_as_float(bits_0_33);
                            float _fma_21 = __fmaf_rn(value_1_22, scale_s, bias_s);
                            int _max_33 = (((int)_fma_21) > (0) ? ((int)_fma_21) : (0));
                            int _min_33 = ((_max_33) < (65535) ? (_max_33) : (65535));
                            int t_30 = _min_33;
                            unsigned int q_28 = (unsigned int)t_30;
                            unsigned int q_c_19 = q_28;
                            if (q_c_19 >= bound_s) {
                                pass_c_56 = 1;
                            }
                        }
                        mine = mine + pass_c_56;
                        {
                            unsigned int idx_c_4 = sel_lists[entry_c_54 + 1];
                            if (pass_c_56 != 0 && idx_c_4 >= 2147483648u) {
                                truncated = 1;
                            }
                        }
                        int entry_c_57 = (lane_l + 160) * 4 * 2;
                        unsigned int key_c_58 = sel_lists[entry_c_57];
                        unsigned int pass_c_59 = 0;
                        if (key_c_58 != 0) {
                            unsigned int bits_0_34 = key_c_58 ^ 4294967295u;
                            if (key_c_58 >= 2147483648u) {
                                bits_0_34 = key_c_58 ^ 2147483648u;
                            }
                            float value_1_23 = __uint_as_float(bits_0_34);
                            float _fma_22 = __fmaf_rn(value_1_23, scale_s, bias_s);
                            int _max_34 = (((int)_fma_22) > (0) ? ((int)_fma_22) : (0));
                            int _min_34 = ((_max_34) < (65535) ? (_max_34) : (65535));
                            int t_31 = _min_34;
                            unsigned int q_29 = (unsigned int)t_31;
                            unsigned int q_c_20 = q_29;
                            if (q_c_20 >= bound_s) {
                                pass_c_59 = 1;
                            }
                        }
                        mine = mine + pass_c_59;
                        int entry_c_60 = ((lane_l + 160) * 4 + 1) * 2;
                        unsigned int key_c_61 = sel_lists[entry_c_60];
                        unsigned int pass_c_62 = 0;
                        if (key_c_61 != 0) {
                            unsigned int bits_0_35 = key_c_61 ^ 4294967295u;
                            if (key_c_61 >= 2147483648u) {
                                bits_0_35 = key_c_61 ^ 2147483648u;
                            }
                            float value_1_24 = __uint_as_float(bits_0_35);
                            float _fma_23 = __fmaf_rn(value_1_24, scale_s, bias_s);
                            int _max_35 = (((int)_fma_23) > (0) ? ((int)_fma_23) : (0));
                            int _min_35 = ((_max_35) < (65535) ? (_max_35) : (65535));
                            int t_32 = _min_35;
                            unsigned int q_30 = (unsigned int)t_32;
                            unsigned int q_c_21 = q_30;
                            if (q_c_21 >= bound_s) {
                                pass_c_62 = 1;
                            }
                        }
                        mine = mine + pass_c_62;
                        int entry_c_63 = ((lane_l + 160) * 4 + 2) * 2;
                        unsigned int key_c_64 = sel_lists[entry_c_63];
                        unsigned int pass_c_65 = 0;
                        if (key_c_64 != 0) {
                            unsigned int bits_0_36 = key_c_64 ^ 4294967295u;
                            if (key_c_64 >= 2147483648u) {
                                bits_0_36 = key_c_64 ^ 2147483648u;
                            }
                            float value_1_25 = __uint_as_float(bits_0_36);
                            float _fma_24 = __fmaf_rn(value_1_25, scale_s, bias_s);
                            int _max_36 = (((int)_fma_24) > (0) ? ((int)_fma_24) : (0));
                            int _min_36 = ((_max_36) < (65535) ? (_max_36) : (65535));
                            int t_33 = _min_36;
                            unsigned int q_31 = (unsigned int)t_33;
                            unsigned int q_c_22 = q_31;
                            if (q_c_22 >= bound_s) {
                                pass_c_65 = 1;
                            }
                        }
                        mine = mine + pass_c_65;
                        int entry_c_66 = ((lane_l + 160) * 4 + 3) * 2;
                        unsigned int key_c_67 = sel_lists[entry_c_66];
                        unsigned int pass_c_68 = 0;
                        if (key_c_67 != 0) {
                            unsigned int bits_0_37 = key_c_67 ^ 4294967295u;
                            if (key_c_67 >= 2147483648u) {
                                bits_0_37 = key_c_67 ^ 2147483648u;
                            }
                            float value_1_26 = __uint_as_float(bits_0_37);
                            float _fma_25 = __fmaf_rn(value_1_26, scale_s, bias_s);
                            int _max_37 = (((int)_fma_25) > (0) ? ((int)_fma_25) : (0));
                            int _min_37 = ((_max_37) < (65535) ? (_max_37) : (65535));
                            int t_34 = _min_37;
                            unsigned int q_32 = (unsigned int)t_34;
                            unsigned int q_c_23 = q_32;
                            if (q_c_23 >= bound_s) {
                                pass_c_68 = 1;
                            }
                        }
                        mine = mine + pass_c_68;
                        {
                            unsigned int idx_c_5 = sel_lists[entry_c_66 + 1];
                            if (pass_c_68 != 0 && idx_c_5 >= 2147483648u) {
                                truncated = 1;
                            }
                        }
                        int entry_c_69 = (lane_l + 192) * 4 * 2;
                        unsigned int key_c_70 = sel_lists[entry_c_69];
                        unsigned int pass_c_71 = 0;
                        if (key_c_70 != 0) {
                            unsigned int bits_0_38 = key_c_70 ^ 4294967295u;
                            if (key_c_70 >= 2147483648u) {
                                bits_0_38 = key_c_70 ^ 2147483648u;
                            }
                            float value_1_27 = __uint_as_float(bits_0_38);
                            float _fma_26 = __fmaf_rn(value_1_27, scale_s, bias_s);
                            int _max_38 = (((int)_fma_26) > (0) ? ((int)_fma_26) : (0));
                            int _min_38 = ((_max_38) < (65535) ? (_max_38) : (65535));
                            int t_35 = _min_38;
                            unsigned int q_33 = (unsigned int)t_35;
                            unsigned int q_c_24 = q_33;
                            if (q_c_24 >= bound_s) {
                                pass_c_71 = 1;
                            }
                        }
                        mine = mine + pass_c_71;
                        int entry_c_72 = ((lane_l + 192) * 4 + 1) * 2;
                        unsigned int key_c_73 = sel_lists[entry_c_72];
                        unsigned int pass_c_74 = 0;
                        if (key_c_73 != 0) {
                            unsigned int bits_0_39 = key_c_73 ^ 4294967295u;
                            if (key_c_73 >= 2147483648u) {
                                bits_0_39 = key_c_73 ^ 2147483648u;
                            }
                            float value_1_28 = __uint_as_float(bits_0_39);
                            float _fma_27 = __fmaf_rn(value_1_28, scale_s, bias_s);
                            int _max_39 = (((int)_fma_27) > (0) ? ((int)_fma_27) : (0));
                            int _min_39 = ((_max_39) < (65535) ? (_max_39) : (65535));
                            int t_36 = _min_39;
                            unsigned int q_34 = (unsigned int)t_36;
                            unsigned int q_c_25 = q_34;
                            if (q_c_25 >= bound_s) {
                                pass_c_74 = 1;
                            }
                        }
                        mine = mine + pass_c_74;
                        int entry_c_75 = ((lane_l + 192) * 4 + 2) * 2;
                        unsigned int key_c_76 = sel_lists[entry_c_75];
                        unsigned int pass_c_77 = 0;
                        if (key_c_76 != 0) {
                            unsigned int bits_0_40 = key_c_76 ^ 4294967295u;
                            if (key_c_76 >= 2147483648u) {
                                bits_0_40 = key_c_76 ^ 2147483648u;
                            }
                            float value_1_29 = __uint_as_float(bits_0_40);
                            float _fma_28 = __fmaf_rn(value_1_29, scale_s, bias_s);
                            int _max_40 = (((int)_fma_28) > (0) ? ((int)_fma_28) : (0));
                            int _min_40 = ((_max_40) < (65535) ? (_max_40) : (65535));
                            int t_37 = _min_40;
                            unsigned int q_35 = (unsigned int)t_37;
                            unsigned int q_c_26 = q_35;
                            if (q_c_26 >= bound_s) {
                                pass_c_77 = 1;
                            }
                        }
                        mine = mine + pass_c_77;
                        int entry_c_78 = ((lane_l + 192) * 4 + 3) * 2;
                        unsigned int key_c_79 = sel_lists[entry_c_78];
                        unsigned int pass_c_80 = 0;
                        if (key_c_79 != 0) {
                            unsigned int bits_0_41 = key_c_79 ^ 4294967295u;
                            if (key_c_79 >= 2147483648u) {
                                bits_0_41 = key_c_79 ^ 2147483648u;
                            }
                            float value_1_30 = __uint_as_float(bits_0_41);
                            float _fma_29 = __fmaf_rn(value_1_30, scale_s, bias_s);
                            int _max_41 = (((int)_fma_29) > (0) ? ((int)_fma_29) : (0));
                            int _min_41 = ((_max_41) < (65535) ? (_max_41) : (65535));
                            int t_38 = _min_41;
                            unsigned int q_36 = (unsigned int)t_38;
                            unsigned int q_c_27 = q_36;
                            if (q_c_27 >= bound_s) {
                                pass_c_80 = 1;
                            }
                        }
                        mine = mine + pass_c_80;
                        {
                            unsigned int idx_c_6 = sel_lists[entry_c_78 + 1];
                            if (pass_c_80 != 0 && idx_c_6 >= 2147483648u) {
                                truncated = 1;
                            }
                        }
                        int entry_c_81 = (lane_l + 224) * 4 * 2;
                        unsigned int key_c_82 = sel_lists[entry_c_81];
                        unsigned int pass_c_83 = 0;
                        if (key_c_82 != 0) {
                            unsigned int bits_0_42 = key_c_82 ^ 4294967295u;
                            if (key_c_82 >= 2147483648u) {
                                bits_0_42 = key_c_82 ^ 2147483648u;
                            }
                            float value_1_31 = __uint_as_float(bits_0_42);
                            float _fma_30 = __fmaf_rn(value_1_31, scale_s, bias_s);
                            int _max_42 = (((int)_fma_30) > (0) ? ((int)_fma_30) : (0));
                            int _min_42 = ((_max_42) < (65535) ? (_max_42) : (65535));
                            int t_39 = _min_42;
                            unsigned int q_37 = (unsigned int)t_39;
                            unsigned int q_c_28 = q_37;
                            if (q_c_28 >= bound_s) {
                                pass_c_83 = 1;
                            }
                        }
                        mine = mine + pass_c_83;
                        int entry_c_84 = ((lane_l + 224) * 4 + 1) * 2;
                        unsigned int key_c_85 = sel_lists[entry_c_84];
                        unsigned int pass_c_86 = 0;
                        if (key_c_85 != 0) {
                            unsigned int bits_0_43 = key_c_85 ^ 4294967295u;
                            if (key_c_85 >= 2147483648u) {
                                bits_0_43 = key_c_85 ^ 2147483648u;
                            }
                            float value_1_32 = __uint_as_float(bits_0_43);
                            float _fma_31 = __fmaf_rn(value_1_32, scale_s, bias_s);
                            int _max_43 = (((int)_fma_31) > (0) ? ((int)_fma_31) : (0));
                            int _min_43 = ((_max_43) < (65535) ? (_max_43) : (65535));
                            int t_40 = _min_43;
                            unsigned int q_38 = (unsigned int)t_40;
                            unsigned int q_c_29 = q_38;
                            if (q_c_29 >= bound_s) {
                                pass_c_86 = 1;
                            }
                        }
                        mine = mine + pass_c_86;
                        int entry_c_87 = ((lane_l + 224) * 4 + 2) * 2;
                        unsigned int key_c_88 = sel_lists[entry_c_87];
                        unsigned int pass_c_89 = 0;
                        if (key_c_88 != 0) {
                            unsigned int bits_0_44 = key_c_88 ^ 4294967295u;
                            if (key_c_88 >= 2147483648u) {
                                bits_0_44 = key_c_88 ^ 2147483648u;
                            }
                            float value_1_33 = __uint_as_float(bits_0_44);
                            float _fma_32 = __fmaf_rn(value_1_33, scale_s, bias_s);
                            int _max_44 = (((int)_fma_32) > (0) ? ((int)_fma_32) : (0));
                            int _min_44 = ((_max_44) < (65535) ? (_max_44) : (65535));
                            int t_41 = _min_44;
                            unsigned int q_39 = (unsigned int)t_41;
                            unsigned int q_c_30 = q_39;
                            if (q_c_30 >= bound_s) {
                                pass_c_89 = 1;
                            }
                        }
                        mine = mine + pass_c_89;
                        int entry_c_90 = ((lane_l + 224) * 4 + 3) * 2;
                        unsigned int key_c_91 = sel_lists[entry_c_90];
                        unsigned int pass_c_92 = 0;
                        if (key_c_91 != 0) {
                            unsigned int bits_0_45 = key_c_91 ^ 4294967295u;
                            if (key_c_91 >= 2147483648u) {
                                bits_0_45 = key_c_91 ^ 2147483648u;
                            }
                            float value_1_34 = __uint_as_float(bits_0_45);
                            float _fma_33 = __fmaf_rn(value_1_34, scale_s, bias_s);
                            int _max_45 = (((int)_fma_33) > (0) ? ((int)_fma_33) : (0));
                            int _min_45 = ((_max_45) < (65535) ? (_max_45) : (65535));
                            int t_42 = _min_45;
                            unsigned int q_40 = (unsigned int)t_42;
                            unsigned int q_c_31 = q_40;
                            if (q_c_31 >= bound_s) {
                                pass_c_92 = 1;
                            }
                        }
                        mine = mine + pass_c_92;
                        {
                            unsigned int idx_c_7 = sel_lists[entry_c_90 + 1];
                            if (pass_c_92 != 0 && idx_c_7 >= 2147483648u) {
                                truncated = 1;
                            }
                        }
                        int entry_c_93 = (lane_l + 256) * 4 * 2;
                        unsigned int key_c_94 = sel_lists[entry_c_93];
                        unsigned int pass_c_95 = 0;
                        if (key_c_94 != 0) {
                            unsigned int bits_0_46 = key_c_94 ^ 4294967295u;
                            if (key_c_94 >= 2147483648u) {
                                bits_0_46 = key_c_94 ^ 2147483648u;
                            }
                            float value_1_35 = __uint_as_float(bits_0_46);
                            float _fma_34 = __fmaf_rn(value_1_35, scale_s, bias_s);
                            int _max_46 = (((int)_fma_34) > (0) ? ((int)_fma_34) : (0));
                            int _min_46 = ((_max_46) < (65535) ? (_max_46) : (65535));
                            int t_43 = _min_46;
                            unsigned int q_41 = (unsigned int)t_43;
                            unsigned int q_c_32 = q_41;
                            if (q_c_32 >= bound_s) {
                                pass_c_95 = 1;
                            }
                        }
                        mine = mine + pass_c_95;
                        int entry_c_96 = ((lane_l + 256) * 4 + 1) * 2;
                        unsigned int key_c_97 = sel_lists[entry_c_96];
                        unsigned int pass_c_98 = 0;
                        if (key_c_97 != 0) {
                            unsigned int bits_0_47 = key_c_97 ^ 4294967295u;
                            if (key_c_97 >= 2147483648u) {
                                bits_0_47 = key_c_97 ^ 2147483648u;
                            }
                            float value_1_36 = __uint_as_float(bits_0_47);
                            float _fma_35 = __fmaf_rn(value_1_36, scale_s, bias_s);
                            int _max_47 = (((int)_fma_35) > (0) ? ((int)_fma_35) : (0));
                            int _min_47 = ((_max_47) < (65535) ? (_max_47) : (65535));
                            int t_44 = _min_47;
                            unsigned int q_42 = (unsigned int)t_44;
                            unsigned int q_c_33 = q_42;
                            if (q_c_33 >= bound_s) {
                                pass_c_98 = 1;
                            }
                        }
                        mine = mine + pass_c_98;
                        int entry_c_99 = ((lane_l + 256) * 4 + 2) * 2;
                        unsigned int key_c_100 = sel_lists[entry_c_99];
                        unsigned int pass_c_101 = 0;
                        if (key_c_100 != 0) {
                            unsigned int bits_0_48 = key_c_100 ^ 4294967295u;
                            if (key_c_100 >= 2147483648u) {
                                bits_0_48 = key_c_100 ^ 2147483648u;
                            }
                            float value_1_37 = __uint_as_float(bits_0_48);
                            float _fma_36 = __fmaf_rn(value_1_37, scale_s, bias_s);
                            int _max_48 = (((int)_fma_36) > (0) ? ((int)_fma_36) : (0));
                            int _min_48 = ((_max_48) < (65535) ? (_max_48) : (65535));
                            int t_45 = _min_48;
                            unsigned int q_43 = (unsigned int)t_45;
                            unsigned int q_c_34 = q_43;
                            if (q_c_34 >= bound_s) {
                                pass_c_101 = 1;
                            }
                        }
                        mine = mine + pass_c_101;
                        int entry_c_102 = ((lane_l + 256) * 4 + 3) * 2;
                        unsigned int key_c_103 = sel_lists[entry_c_102];
                        unsigned int pass_c_104 = 0;
                        if (key_c_103 != 0) {
                            unsigned int bits_0_49 = key_c_103 ^ 4294967295u;
                            if (key_c_103 >= 2147483648u) {
                                bits_0_49 = key_c_103 ^ 2147483648u;
                            }
                            float value_1_38 = __uint_as_float(bits_0_49);
                            float _fma_37 = __fmaf_rn(value_1_38, scale_s, bias_s);
                            int _max_49 = (((int)_fma_37) > (0) ? ((int)_fma_37) : (0));
                            int _min_49 = ((_max_49) < (65535) ? (_max_49) : (65535));
                            int t_46 = _min_49;
                            unsigned int q_44 = (unsigned int)t_46;
                            unsigned int q_c_35 = q_44;
                            if (q_c_35 >= bound_s) {
                                pass_c_104 = 1;
                            }
                        }
                        mine = mine + pass_c_104;
                        {
                            unsigned int idx_c_8 = sel_lists[entry_c_102 + 1];
                            if (pass_c_104 != 0 && idx_c_8 >= 2147483648u) {
                                truncated = 1;
                            }
                        }
                        int entry_c_105 = (lane_l + 288) * 4 * 2;
                        unsigned int key_c_106 = sel_lists[entry_c_105];
                        unsigned int pass_c_107 = 0;
                        if (key_c_106 != 0) {
                            unsigned int bits_0_50 = key_c_106 ^ 4294967295u;
                            if (key_c_106 >= 2147483648u) {
                                bits_0_50 = key_c_106 ^ 2147483648u;
                            }
                            float value_1_39 = __uint_as_float(bits_0_50);
                            float _fma_38 = __fmaf_rn(value_1_39, scale_s, bias_s);
                            int _max_50 = (((int)_fma_38) > (0) ? ((int)_fma_38) : (0));
                            int _min_50 = ((_max_50) < (65535) ? (_max_50) : (65535));
                            int t_47 = _min_50;
                            unsigned int q_45 = (unsigned int)t_47;
                            unsigned int q_c_36 = q_45;
                            if (q_c_36 >= bound_s) {
                                pass_c_107 = 1;
                            }
                        }
                        mine = mine + pass_c_107;
                        int entry_c_108 = ((lane_l + 288) * 4 + 1) * 2;
                        unsigned int key_c_109 = sel_lists[entry_c_108];
                        unsigned int pass_c_110 = 0;
                        if (key_c_109 != 0) {
                            unsigned int bits_0_51 = key_c_109 ^ 4294967295u;
                            if (key_c_109 >= 2147483648u) {
                                bits_0_51 = key_c_109 ^ 2147483648u;
                            }
                            float value_1_40 = __uint_as_float(bits_0_51);
                            float _fma_39 = __fmaf_rn(value_1_40, scale_s, bias_s);
                            int _max_51 = (((int)_fma_39) > (0) ? ((int)_fma_39) : (0));
                            int _min_51 = ((_max_51) < (65535) ? (_max_51) : (65535));
                            int t_48 = _min_51;
                            unsigned int q_46 = (unsigned int)t_48;
                            unsigned int q_c_37 = q_46;
                            if (q_c_37 >= bound_s) {
                                pass_c_110 = 1;
                            }
                        }
                        mine = mine + pass_c_110;
                        int entry_c_111 = ((lane_l + 288) * 4 + 2) * 2;
                        unsigned int key_c_112 = sel_lists[entry_c_111];
                        unsigned int pass_c_113 = 0;
                        if (key_c_112 != 0) {
                            unsigned int bits_0_52 = key_c_112 ^ 4294967295u;
                            if (key_c_112 >= 2147483648u) {
                                bits_0_52 = key_c_112 ^ 2147483648u;
                            }
                            float value_1_41 = __uint_as_float(bits_0_52);
                            float _fma_40 = __fmaf_rn(value_1_41, scale_s, bias_s);
                            int _max_52 = (((int)_fma_40) > (0) ? ((int)_fma_40) : (0));
                            int _min_52 = ((_max_52) < (65535) ? (_max_52) : (65535));
                            int t_49 = _min_52;
                            unsigned int q_47 = (unsigned int)t_49;
                            unsigned int q_c_38 = q_47;
                            if (q_c_38 >= bound_s) {
                                pass_c_113 = 1;
                            }
                        }
                        mine = mine + pass_c_113;
                        int entry_c_114 = ((lane_l + 288) * 4 + 3) * 2;
                        unsigned int key_c_115 = sel_lists[entry_c_114];
                        unsigned int pass_c_116 = 0;
                        if (key_c_115 != 0) {
                            unsigned int bits_0_53 = key_c_115 ^ 4294967295u;
                            if (key_c_115 >= 2147483648u) {
                                bits_0_53 = key_c_115 ^ 2147483648u;
                            }
                            float value_1_42 = __uint_as_float(bits_0_53);
                            float _fma_41 = __fmaf_rn(value_1_42, scale_s, bias_s);
                            int _max_53 = (((int)_fma_41) > (0) ? ((int)_fma_41) : (0));
                            int _min_53 = ((_max_53) < (65535) ? (_max_53) : (65535));
                            int t_50 = _min_53;
                            unsigned int q_48 = (unsigned int)t_50;
                            unsigned int q_c_39 = q_48;
                            if (q_c_39 >= bound_s) {
                                pass_c_116 = 1;
                            }
                        }
                        mine = mine + pass_c_116;
                        {
                            unsigned int idx_c_9 = sel_lists[entry_c_114 + 1];
                            if (pass_c_116 != 0 && idx_c_9 >= 2147483648u) {
                                truncated = 1;
                            }
                        }
                        int entry_c_117 = (lane_l + 320) * 4 * 2;
                        unsigned int key_c_118 = sel_lists[entry_c_117];
                        unsigned int pass_c_119 = 0;
                        if (key_c_118 != 0) {
                            unsigned int bits_0_54 = key_c_118 ^ 4294967295u;
                            if (key_c_118 >= 2147483648u) {
                                bits_0_54 = key_c_118 ^ 2147483648u;
                            }
                            float value_1_43 = __uint_as_float(bits_0_54);
                            float _fma_42 = __fmaf_rn(value_1_43, scale_s, bias_s);
                            int _max_54 = (((int)_fma_42) > (0) ? ((int)_fma_42) : (0));
                            int _min_54 = ((_max_54) < (65535) ? (_max_54) : (65535));
                            int t_51 = _min_54;
                            unsigned int q_49 = (unsigned int)t_51;
                            unsigned int q_c_40 = q_49;
                            if (q_c_40 >= bound_s) {
                                pass_c_119 = 1;
                            }
                        }
                        mine = mine + pass_c_119;
                        int entry_c_120 = ((lane_l + 320) * 4 + 1) * 2;
                        unsigned int key_c_121 = sel_lists[entry_c_120];
                        unsigned int pass_c_122 = 0;
                        if (key_c_121 != 0) {
                            unsigned int bits_0_55 = key_c_121 ^ 4294967295u;
                            if (key_c_121 >= 2147483648u) {
                                bits_0_55 = key_c_121 ^ 2147483648u;
                            }
                            float value_1_44 = __uint_as_float(bits_0_55);
                            float _fma_43 = __fmaf_rn(value_1_44, scale_s, bias_s);
                            int _max_55 = (((int)_fma_43) > (0) ? ((int)_fma_43) : (0));
                            int _min_55 = ((_max_55) < (65535) ? (_max_55) : (65535));
                            int t_52 = _min_55;
                            unsigned int q_50 = (unsigned int)t_52;
                            unsigned int q_c_41 = q_50;
                            if (q_c_41 >= bound_s) {
                                pass_c_122 = 1;
                            }
                        }
                        mine = mine + pass_c_122;
                        int entry_c_123 = ((lane_l + 320) * 4 + 2) * 2;
                        unsigned int key_c_124 = sel_lists[entry_c_123];
                        unsigned int pass_c_125 = 0;
                        if (key_c_124 != 0) {
                            unsigned int bits_0_56 = key_c_124 ^ 4294967295u;
                            if (key_c_124 >= 2147483648u) {
                                bits_0_56 = key_c_124 ^ 2147483648u;
                            }
                            float value_1_45 = __uint_as_float(bits_0_56);
                            float _fma_44 = __fmaf_rn(value_1_45, scale_s, bias_s);
                            int _max_56 = (((int)_fma_44) > (0) ? ((int)_fma_44) : (0));
                            int _min_56 = ((_max_56) < (65535) ? (_max_56) : (65535));
                            int t_53 = _min_56;
                            unsigned int q_51 = (unsigned int)t_53;
                            unsigned int q_c_42 = q_51;
                            if (q_c_42 >= bound_s) {
                                pass_c_125 = 1;
                            }
                        }
                        mine = mine + pass_c_125;
                        int entry_c_126 = ((lane_l + 320) * 4 + 3) * 2;
                        unsigned int key_c_127 = sel_lists[entry_c_126];
                        unsigned int pass_c_128 = 0;
                        if (key_c_127 != 0) {
                            unsigned int bits_0_57 = key_c_127 ^ 4294967295u;
                            if (key_c_127 >= 2147483648u) {
                                bits_0_57 = key_c_127 ^ 2147483648u;
                            }
                            float value_1_46 = __uint_as_float(bits_0_57);
                            float _fma_45 = __fmaf_rn(value_1_46, scale_s, bias_s);
                            int _max_57 = (((int)_fma_45) > (0) ? ((int)_fma_45) : (0));
                            int _min_57 = ((_max_57) < (65535) ? (_max_57) : (65535));
                            int t_54 = _min_57;
                            unsigned int q_52 = (unsigned int)t_54;
                            unsigned int q_c_43 = q_52;
                            if (q_c_43 >= bound_s) {
                                pass_c_128 = 1;
                            }
                        }
                        mine = mine + pass_c_128;
                        {
                            unsigned int idx_c_10 = sel_lists[entry_c_126 + 1];
                            if (pass_c_128 != 0 && idx_c_10 >= 2147483648u) {
                                truncated = 1;
                            }
                        }
                        int entry_c_129 = (lane_l + 352) * 4 * 2;
                        unsigned int key_c_130 = sel_lists[entry_c_129];
                        unsigned int pass_c_131 = 0;
                        if (key_c_130 != 0) {
                            unsigned int bits_0_58 = key_c_130 ^ 4294967295u;
                            if (key_c_130 >= 2147483648u) {
                                bits_0_58 = key_c_130 ^ 2147483648u;
                            }
                            float value_1_47 = __uint_as_float(bits_0_58);
                            float _fma_46 = __fmaf_rn(value_1_47, scale_s, bias_s);
                            int _max_58 = (((int)_fma_46) > (0) ? ((int)_fma_46) : (0));
                            int _min_58 = ((_max_58) < (65535) ? (_max_58) : (65535));
                            int t_55 = _min_58;
                            unsigned int q_53 = (unsigned int)t_55;
                            unsigned int q_c_44 = q_53;
                            if (q_c_44 >= bound_s) {
                                pass_c_131 = 1;
                            }
                        }
                        mine = mine + pass_c_131;
                        int entry_c_132 = ((lane_l + 352) * 4 + 1) * 2;
                        unsigned int key_c_133 = sel_lists[entry_c_132];
                        unsigned int pass_c_134 = 0;
                        if (key_c_133 != 0) {
                            unsigned int bits_0_59 = key_c_133 ^ 4294967295u;
                            if (key_c_133 >= 2147483648u) {
                                bits_0_59 = key_c_133 ^ 2147483648u;
                            }
                            float value_1_48 = __uint_as_float(bits_0_59);
                            float _fma_47 = __fmaf_rn(value_1_48, scale_s, bias_s);
                            int _max_59 = (((int)_fma_47) > (0) ? ((int)_fma_47) : (0));
                            int _min_59 = ((_max_59) < (65535) ? (_max_59) : (65535));
                            int t_56 = _min_59;
                            unsigned int q_54 = (unsigned int)t_56;
                            unsigned int q_c_45 = q_54;
                            if (q_c_45 >= bound_s) {
                                pass_c_134 = 1;
                            }
                        }
                        mine = mine + pass_c_134;
                        int entry_c_135 = ((lane_l + 352) * 4 + 2) * 2;
                        unsigned int key_c_136 = sel_lists[entry_c_135];
                        unsigned int pass_c_137 = 0;
                        if (key_c_136 != 0) {
                            unsigned int bits_0_60 = key_c_136 ^ 4294967295u;
                            if (key_c_136 >= 2147483648u) {
                                bits_0_60 = key_c_136 ^ 2147483648u;
                            }
                            float value_1_49 = __uint_as_float(bits_0_60);
                            float _fma_48 = __fmaf_rn(value_1_49, scale_s, bias_s);
                            int _max_60 = (((int)_fma_48) > (0) ? ((int)_fma_48) : (0));
                            int _min_60 = ((_max_60) < (65535) ? (_max_60) : (65535));
                            int t_57 = _min_60;
                            unsigned int q_55 = (unsigned int)t_57;
                            unsigned int q_c_46 = q_55;
                            if (q_c_46 >= bound_s) {
                                pass_c_137 = 1;
                            }
                        }
                        mine = mine + pass_c_137;
                        int entry_c_138 = ((lane_l + 352) * 4 + 3) * 2;
                        unsigned int key_c_139 = sel_lists[entry_c_138];
                        unsigned int pass_c_140 = 0;
                        if (key_c_139 != 0) {
                            unsigned int bits_0_61 = key_c_139 ^ 4294967295u;
                            if (key_c_139 >= 2147483648u) {
                                bits_0_61 = key_c_139 ^ 2147483648u;
                            }
                            float value_1_50 = __uint_as_float(bits_0_61);
                            float _fma_49 = __fmaf_rn(value_1_50, scale_s, bias_s);
                            int _max_61 = (((int)_fma_49) > (0) ? ((int)_fma_49) : (0));
                            int _min_61 = ((_max_61) < (65535) ? (_max_61) : (65535));
                            int t_58 = _min_61;
                            unsigned int q_56 = (unsigned int)t_58;
                            unsigned int q_c_47 = q_56;
                            if (q_c_47 >= bound_s) {
                                pass_c_140 = 1;
                            }
                        }
                        mine = mine + pass_c_140;
                        {
                            unsigned int idx_c_11 = sel_lists[entry_c_138 + 1];
                            if (pass_c_140 != 0 && idx_c_11 >= 2147483648u) {
                                truncated = 1;
                            }
                        }
                        uint32_t _warp_scan_sum_u32_0 = mine;
                        asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_0) : "r"(1));
                        asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_0) : "r"(2));
                        asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_0) : "r"(4));
                        asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_0) : "r"(8));
                        asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_0) : "r"(16));
                        unsigned int inclusive = _warp_scan_sum_u32_0;
                        unsigned int _shfl_33 = __shfl_sync(0xFFFFFFFF, inclusive, 31);
                        unsigned int found = _shfl_33;
                        unsigned int slot = inclusive - mine;
                        unsigned int _warp_redux_u32_2;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_2) : "r"(truncated));
                        unsigned int overflow = _warp_redux_u32_2;
                        if (found > 256) {
                            overflow = 1;
                        }
                        if (overflow == 0) {
                            int entry_w_1 = lane_l * 4 * 2;
                            unsigned int key_w = sel_lists[entry_w_1];
                            unsigned int idx_w = sel_lists[entry_w_1 + 1];
                            if (key_w != 0) {
                                unsigned int bits_0_62 = key_w ^ 4294967295u;
                                if (key_w >= 2147483648u) {
                                    bits_0_62 = key_w ^ 2147483648u;
                                }
                                float value_1_51 = __uint_as_float(bits_0_62);
                                float _fma_50 = __fmaf_rn(value_1_51, scale_s, bias_s);
                                int _max_62 = (((int)_fma_50) > (0) ? ((int)_fma_50) : (0));
                                int _min_62 = ((_max_62) < (65535) ? (_max_62) : (65535));
                                int t_59 = _min_62;
                                unsigned int q_57 = (unsigned int)t_59;
                                unsigned int q_w = q_57;
                                if (q_w >= bound_s) {
                                    surv_key[slot] = q_w;
                                    surv_idx[slot] = idx_w & 2147483647;
                                    slot = slot + 1;
                                }
                            }
                            int entry_w_0_1 = (lane_l * 4 + 1) * 2;
                            unsigned int key_w_1 = sel_lists[entry_w_0_1];
                            unsigned int idx_w_2 = sel_lists[entry_w_0_1 + 1];
                            if (key_w_1 != 0) {
                                unsigned int bits_0_63 = key_w_1 ^ 4294967295u;
                                if (key_w_1 >= 2147483648u) {
                                    bits_0_63 = key_w_1 ^ 2147483648u;
                                }
                                float value_1_52 = __uint_as_float(bits_0_63);
                                float _fma_51 = __fmaf_rn(value_1_52, scale_s, bias_s);
                                int _max_63 = (((int)_fma_51) > (0) ? ((int)_fma_51) : (0));
                                int _min_63 = ((_max_63) < (65535) ? (_max_63) : (65535));
                                int t_60 = _min_63;
                                unsigned int q_58 = (unsigned int)t_60;
                                unsigned int q_w_1 = q_58;
                                if (q_w_1 >= bound_s) {
                                    surv_key[slot] = q_w_1;
                                    surv_idx[slot] = idx_w_2 & 2147483647;
                                    slot = slot + 1;
                                }
                            }
                            int entry_w_3 = (lane_l * 4 + 2) * 2;
                            unsigned int key_w_4 = sel_lists[entry_w_3];
                            unsigned int idx_w_5 = sel_lists[entry_w_3 + 1];
                            if (key_w_4 != 0) {
                                unsigned int bits_0_64 = key_w_4 ^ 4294967295u;
                                if (key_w_4 >= 2147483648u) {
                                    bits_0_64 = key_w_4 ^ 2147483648u;
                                }
                                float value_1_53 = __uint_as_float(bits_0_64);
                                float _fma_52 = __fmaf_rn(value_1_53, scale_s, bias_s);
                                int _max_64 = (((int)_fma_52) > (0) ? ((int)_fma_52) : (0));
                                int _min_64 = ((_max_64) < (65535) ? (_max_64) : (65535));
                                int t_61 = _min_64;
                                unsigned int q_59 = (unsigned int)t_61;
                                unsigned int q_w_2 = q_59;
                                if (q_w_2 >= bound_s) {
                                    surv_key[slot] = q_w_2;
                                    surv_idx[slot] = idx_w_5 & 2147483647;
                                    slot = slot + 1;
                                }
                            }
                            int entry_w_6 = (lane_l * 4 + 3) * 2;
                            unsigned int key_w_7 = sel_lists[entry_w_6];
                            unsigned int idx_w_8 = sel_lists[entry_w_6 + 1];
                            if (key_w_7 != 0) {
                                unsigned int bits_0_65 = key_w_7 ^ 4294967295u;
                                if (key_w_7 >= 2147483648u) {
                                    bits_0_65 = key_w_7 ^ 2147483648u;
                                }
                                float value_1_54 = __uint_as_float(bits_0_65);
                                float _fma_53 = __fmaf_rn(value_1_54, scale_s, bias_s);
                                int _max_65 = (((int)_fma_53) > (0) ? ((int)_fma_53) : (0));
                                int _min_65 = ((_max_65) < (65535) ? (_max_65) : (65535));
                                int t_62 = _min_65;
                                unsigned int q_60 = (unsigned int)t_62;
                                unsigned int q_w_3 = q_60;
                                if (q_w_3 >= bound_s) {
                                    surv_key[slot] = q_w_3;
                                    surv_idx[slot] = idx_w_8 & 2147483647;
                                    slot = slot + 1;
                                }
                            }
                            int entry_w_9 = (lane_l + 32) * 4 * 2;
                            unsigned int key_w_10 = sel_lists[entry_w_9];
                            unsigned int idx_w_11 = sel_lists[entry_w_9 + 1];
                            if (key_w_10 != 0) {
                                unsigned int bits_0_66 = key_w_10 ^ 4294967295u;
                                if (key_w_10 >= 2147483648u) {
                                    bits_0_66 = key_w_10 ^ 2147483648u;
                                }
                                float value_1_55 = __uint_as_float(bits_0_66);
                                float _fma_54 = __fmaf_rn(value_1_55, scale_s, bias_s);
                                int _max_66 = (((int)_fma_54) > (0) ? ((int)_fma_54) : (0));
                                int _min_66 = ((_max_66) < (65535) ? (_max_66) : (65535));
                                int t_63 = _min_66;
                                unsigned int q_61 = (unsigned int)t_63;
                                unsigned int q_w_4 = q_61;
                                if (q_w_4 >= bound_s) {
                                    surv_key[slot] = q_w_4;
                                    surv_idx[slot] = idx_w_11 & 2147483647;
                                    slot = slot + 1;
                                }
                            }
                            int entry_w_12 = ((lane_l + 32) * 4 + 1) * 2;
                            unsigned int key_w_13 = sel_lists[entry_w_12];
                            unsigned int idx_w_14 = sel_lists[entry_w_12 + 1];
                            if (key_w_13 != 0) {
                                unsigned int bits_0_67 = key_w_13 ^ 4294967295u;
                                if (key_w_13 >= 2147483648u) {
                                    bits_0_67 = key_w_13 ^ 2147483648u;
                                }
                                float value_1_56 = __uint_as_float(bits_0_67);
                                float _fma_55 = __fmaf_rn(value_1_56, scale_s, bias_s);
                                int _max_67 = (((int)_fma_55) > (0) ? ((int)_fma_55) : (0));
                                int _min_67 = ((_max_67) < (65535) ? (_max_67) : (65535));
                                int t_64 = _min_67;
                                unsigned int q_62 = (unsigned int)t_64;
                                unsigned int q_w_5 = q_62;
                                if (q_w_5 >= bound_s) {
                                    surv_key[slot] = q_w_5;
                                    surv_idx[slot] = idx_w_14 & 2147483647;
                                    slot = slot + 1;
                                }
                            }
                            int entry_w_15 = ((lane_l + 32) * 4 + 2) * 2;
                            unsigned int key_w_16 = sel_lists[entry_w_15];
                            unsigned int idx_w_17 = sel_lists[entry_w_15 + 1];
                            if (key_w_16 != 0) {
                                unsigned int bits_0_68 = key_w_16 ^ 4294967295u;
                                if (key_w_16 >= 2147483648u) {
                                    bits_0_68 = key_w_16 ^ 2147483648u;
                                }
                                float value_1_57 = __uint_as_float(bits_0_68);
                                float _fma_56 = __fmaf_rn(value_1_57, scale_s, bias_s);
                                int _max_68 = (((int)_fma_56) > (0) ? ((int)_fma_56) : (0));
                                int _min_68 = ((_max_68) < (65535) ? (_max_68) : (65535));
                                int t_65 = _min_68;
                                unsigned int q_63 = (unsigned int)t_65;
                                unsigned int q_w_6 = q_63;
                                if (q_w_6 >= bound_s) {
                                    surv_key[slot] = q_w_6;
                                    surv_idx[slot] = idx_w_17 & 2147483647;
                                    slot = slot + 1;
                                }
                            }
                            int entry_w_18 = ((lane_l + 32) * 4 + 3) * 2;
                            unsigned int key_w_19 = sel_lists[entry_w_18];
                            unsigned int idx_w_20 = sel_lists[entry_w_18 + 1];
                            if (key_w_19 != 0) {
                                unsigned int bits_0_69 = key_w_19 ^ 4294967295u;
                                if (key_w_19 >= 2147483648u) {
                                    bits_0_69 = key_w_19 ^ 2147483648u;
                                }
                                float value_1_58 = __uint_as_float(bits_0_69);
                                float _fma_57 = __fmaf_rn(value_1_58, scale_s, bias_s);
                                int _max_69 = (((int)_fma_57) > (0) ? ((int)_fma_57) : (0));
                                int _min_69 = ((_max_69) < (65535) ? (_max_69) : (65535));
                                int t_66 = _min_69;
                                unsigned int q_64 = (unsigned int)t_66;
                                unsigned int q_w_7 = q_64;
                                if (q_w_7 >= bound_s) {
                                    surv_key[slot] = q_w_7;
                                    surv_idx[slot] = idx_w_20 & 2147483647;
                                    slot = slot + 1;
                                }
                            }
                            int entry_w_21 = (lane_l + 64) * 4 * 2;
                            unsigned int key_w_22 = sel_lists[entry_w_21];
                            unsigned int idx_w_23 = sel_lists[entry_w_21 + 1];
                            if (key_w_22 != 0) {
                                unsigned int bits_0_70 = key_w_22 ^ 4294967295u;
                                if (key_w_22 >= 2147483648u) {
                                    bits_0_70 = key_w_22 ^ 2147483648u;
                                }
                                float value_1_59 = __uint_as_float(bits_0_70);
                                float _fma_58 = __fmaf_rn(value_1_59, scale_s, bias_s);
                                int _max_70 = (((int)_fma_58) > (0) ? ((int)_fma_58) : (0));
                                int _min_70 = ((_max_70) < (65535) ? (_max_70) : (65535));
                                int t_67 = _min_70;
                                unsigned int q_65 = (unsigned int)t_67;
                                unsigned int q_w_8 = q_65;
                                if (q_w_8 >= bound_s) {
                                    surv_key[slot] = q_w_8;
                                    surv_idx[slot] = idx_w_23 & 2147483647;
                                    slot = slot + 1;
                                }
                            }
                            int entry_w_24 = ((lane_l + 64) * 4 + 1) * 2;
                            unsigned int key_w_25 = sel_lists[entry_w_24];
                            unsigned int idx_w_26 = sel_lists[entry_w_24 + 1];
                            if (key_w_25 != 0) {
                                unsigned int bits_0_71 = key_w_25 ^ 4294967295u;
                                if (key_w_25 >= 2147483648u) {
                                    bits_0_71 = key_w_25 ^ 2147483648u;
                                }
                                float value_1_60 = __uint_as_float(bits_0_71);
                                float _fma_59 = __fmaf_rn(value_1_60, scale_s, bias_s);
                                int _max_71 = (((int)_fma_59) > (0) ? ((int)_fma_59) : (0));
                                int _min_71 = ((_max_71) < (65535) ? (_max_71) : (65535));
                                int t_68 = _min_71;
                                unsigned int q_66 = (unsigned int)t_68;
                                unsigned int q_w_9 = q_66;
                                if (q_w_9 >= bound_s) {
                                    surv_key[slot] = q_w_9;
                                    surv_idx[slot] = idx_w_26 & 2147483647;
                                    slot = slot + 1;
                                }
                            }
                            int entry_w_27_1 = ((lane_l + 64) * 4 + 2) * 2;
                            unsigned int key_w_28 = sel_lists[entry_w_27_1];
                            unsigned int idx_w_29 = sel_lists[entry_w_27_1 + 1];
                            if (key_w_28 != 0) {
                                unsigned int bits_0_72 = key_w_28 ^ 4294967295u;
                                if (key_w_28 >= 2147483648u) {
                                    bits_0_72 = key_w_28 ^ 2147483648u;
                                }
                                float value_1_61 = __uint_as_float(bits_0_72);
                                float _fma_60 = __fmaf_rn(value_1_61, scale_s, bias_s);
                                int _max_72 = (((int)_fma_60) > (0) ? ((int)_fma_60) : (0));
                                int _min_72 = ((_max_72) < (65535) ? (_max_72) : (65535));
                                int t_69 = _min_72;
                                unsigned int q_67 = (unsigned int)t_69;
                                unsigned int q_w_10 = q_67;
                                if (q_w_10 >= bound_s) {
                                    surv_key[slot] = q_w_10;
                                    surv_idx[slot] = idx_w_29 & 2147483647;
                                    slot = slot + 1;
                                }
                            }
                            int entry_w_30 = ((lane_l + 64) * 4 + 3) * 2;
                            unsigned int key_w_31 = sel_lists[entry_w_30];
                            unsigned int idx_w_32 = sel_lists[entry_w_30 + 1];
                            if (key_w_31 != 0) {
                                unsigned int bits_0_73 = key_w_31 ^ 4294967295u;
                                if (key_w_31 >= 2147483648u) {
                                    bits_0_73 = key_w_31 ^ 2147483648u;
                                }
                                float value_1_62 = __uint_as_float(bits_0_73);
                                float _fma_61 = __fmaf_rn(value_1_62, scale_s, bias_s);
                                int _max_73 = (((int)_fma_61) > (0) ? ((int)_fma_61) : (0));
                                int _min_73 = ((_max_73) < (65535) ? (_max_73) : (65535));
                                int t_70 = _min_73;
                                unsigned int q_68 = (unsigned int)t_70;
                                unsigned int q_w_11 = q_68;
                                if (q_w_11 >= bound_s) {
                                    surv_key[slot] = q_w_11;
                                    surv_idx[slot] = idx_w_32 & 2147483647;
                                    slot = slot + 1;
                                }
                            }
                            int entry_w_33 = (lane_l + 96) * 4 * 2;
                            unsigned int key_w_34 = sel_lists[entry_w_33];
                            unsigned int idx_w_35 = sel_lists[entry_w_33 + 1];
                            if (key_w_34 != 0) {
                                unsigned int bits_0_74 = key_w_34 ^ 4294967295u;
                                if (key_w_34 >= 2147483648u) {
                                    bits_0_74 = key_w_34 ^ 2147483648u;
                                }
                                float value_1_63 = __uint_as_float(bits_0_74);
                                float _fma_62 = __fmaf_rn(value_1_63, scale_s, bias_s);
                                int _max_74 = (((int)_fma_62) > (0) ? ((int)_fma_62) : (0));
                                int _min_74 = ((_max_74) < (65535) ? (_max_74) : (65535));
                                int t_71 = _min_74;
                                unsigned int q_69 = (unsigned int)t_71;
                                unsigned int q_w_12 = q_69;
                                if (q_w_12 >= bound_s) {
                                    surv_key[slot] = q_w_12;
                                    surv_idx[slot] = idx_w_35 & 2147483647;
                                    slot = slot + 1;
                                }
                            }
                            int entry_w_36 = ((lane_l + 96) * 4 + 1) * 2;
                            unsigned int key_w_37 = sel_lists[entry_w_36];
                            unsigned int idx_w_38 = sel_lists[entry_w_36 + 1];
                            if (key_w_37 != 0) {
                                unsigned int bits_0_75 = key_w_37 ^ 4294967295u;
                                if (key_w_37 >= 2147483648u) {
                                    bits_0_75 = key_w_37 ^ 2147483648u;
                                }
                                float value_1_64 = __uint_as_float(bits_0_75);
                                float _fma_63 = __fmaf_rn(value_1_64, scale_s, bias_s);
                                int _max_75 = (((int)_fma_63) > (0) ? ((int)_fma_63) : (0));
                                int _min_75 = ((_max_75) < (65535) ? (_max_75) : (65535));
                                int t_72 = _min_75;
                                unsigned int q_70 = (unsigned int)t_72;
                                unsigned int q_w_13 = q_70;
                                if (q_w_13 >= bound_s) {
                                    surv_key[slot] = q_w_13;
                                    surv_idx[slot] = idx_w_38 & 2147483647;
                                    slot = slot + 1;
                                }
                            }
                            int entry_w_39 = ((lane_l + 96) * 4 + 2) * 2;
                            unsigned int key_w_40 = sel_lists[entry_w_39];
                            unsigned int idx_w_41 = sel_lists[entry_w_39 + 1];
                            if (key_w_40 != 0) {
                                unsigned int bits_0_76 = key_w_40 ^ 4294967295u;
                                if (key_w_40 >= 2147483648u) {
                                    bits_0_76 = key_w_40 ^ 2147483648u;
                                }
                                float value_1_65 = __uint_as_float(bits_0_76);
                                float _fma_64 = __fmaf_rn(value_1_65, scale_s, bias_s);
                                int _max_76 = (((int)_fma_64) > (0) ? ((int)_fma_64) : (0));
                                int _min_76 = ((_max_76) < (65535) ? (_max_76) : (65535));
                                int t_73 = _min_76;
                                unsigned int q_71 = (unsigned int)t_73;
                                unsigned int q_w_14 = q_71;
                                if (q_w_14 >= bound_s) {
                                    surv_key[slot] = q_w_14;
                                    surv_idx[slot] = idx_w_41 & 2147483647;
                                    slot = slot + 1;
                                }
                            }
                            int entry_w_42 = ((lane_l + 96) * 4 + 3) * 2;
                            unsigned int key_w_43 = sel_lists[entry_w_42];
                            unsigned int idx_w_44 = sel_lists[entry_w_42 + 1];
                            if (key_w_43 != 0) {
                                unsigned int bits_0_77 = key_w_43 ^ 4294967295u;
                                if (key_w_43 >= 2147483648u) {
                                    bits_0_77 = key_w_43 ^ 2147483648u;
                                }
                                float value_1_66 = __uint_as_float(bits_0_77);
                                float _fma_65 = __fmaf_rn(value_1_66, scale_s, bias_s);
                                int _max_77 = (((int)_fma_65) > (0) ? ((int)_fma_65) : (0));
                                int _min_77 = ((_max_77) < (65535) ? (_max_77) : (65535));
                                int t_74 = _min_77;
                                unsigned int q_72 = (unsigned int)t_74;
                                unsigned int q_w_15 = q_72;
                                if (q_w_15 >= bound_s) {
                                    surv_key[slot] = q_w_15;
                                    surv_idx[slot] = idx_w_44 & 2147483647;
                                    slot = slot + 1;
                                }
                            }
                            int entry_w_45 = (lane_l + 128) * 4 * 2;
                            unsigned int key_w_46 = sel_lists[entry_w_45];
                            unsigned int idx_w_47 = sel_lists[entry_w_45 + 1];
                            if (key_w_46 != 0) {
                                unsigned int bits_0_78 = key_w_46 ^ 4294967295u;
                                if (key_w_46 >= 2147483648u) {
                                    bits_0_78 = key_w_46 ^ 2147483648u;
                                }
                                float value_1_67 = __uint_as_float(bits_0_78);
                                float _fma_66 = __fmaf_rn(value_1_67, scale_s, bias_s);
                                int _max_78 = (((int)_fma_66) > (0) ? ((int)_fma_66) : (0));
                                int _min_78 = ((_max_78) < (65535) ? (_max_78) : (65535));
                                int t_75 = _min_78;
                                unsigned int q_73 = (unsigned int)t_75;
                                unsigned int q_w_16 = q_73;
                                if (q_w_16 >= bound_s) {
                                    surv_key[slot] = q_w_16;
                                    surv_idx[slot] = idx_w_47 & 2147483647;
                                    slot = slot + 1;
                                }
                            }
                            int entry_w_48 = ((lane_l + 128) * 4 + 1) * 2;
                            unsigned int key_w_49 = sel_lists[entry_w_48];
                            unsigned int idx_w_50 = sel_lists[entry_w_48 + 1];
                            if (key_w_49 != 0) {
                                unsigned int bits_0_79 = key_w_49 ^ 4294967295u;
                                if (key_w_49 >= 2147483648u) {
                                    bits_0_79 = key_w_49 ^ 2147483648u;
                                }
                                float value_1_68 = __uint_as_float(bits_0_79);
                                float _fma_67 = __fmaf_rn(value_1_68, scale_s, bias_s);
                                int _max_79 = (((int)_fma_67) > (0) ? ((int)_fma_67) : (0));
                                int _min_79 = ((_max_79) < (65535) ? (_max_79) : (65535));
                                int t_76 = _min_79;
                                unsigned int q_74 = (unsigned int)t_76;
                                unsigned int q_w_17 = q_74;
                                if (q_w_17 >= bound_s) {
                                    surv_key[slot] = q_w_17;
                                    surv_idx[slot] = idx_w_50 & 2147483647;
                                    slot = slot + 1;
                                }
                            }
                            int entry_w_51 = ((lane_l + 128) * 4 + 2) * 2;
                            unsigned int key_w_52 = sel_lists[entry_w_51];
                            unsigned int idx_w_53 = sel_lists[entry_w_51 + 1];
                            if (key_w_52 != 0) {
                                unsigned int bits_0_80 = key_w_52 ^ 4294967295u;
                                if (key_w_52 >= 2147483648u) {
                                    bits_0_80 = key_w_52 ^ 2147483648u;
                                }
                                float value_1_69 = __uint_as_float(bits_0_80);
                                float _fma_68 = __fmaf_rn(value_1_69, scale_s, bias_s);
                                int _max_80 = (((int)_fma_68) > (0) ? ((int)_fma_68) : (0));
                                int _min_80 = ((_max_80) < (65535) ? (_max_80) : (65535));
                                int t_77 = _min_80;
                                unsigned int q_75 = (unsigned int)t_77;
                                unsigned int q_w_18 = q_75;
                                if (q_w_18 >= bound_s) {
                                    surv_key[slot] = q_w_18;
                                    surv_idx[slot] = idx_w_53 & 2147483647;
                                    slot = slot + 1;
                                }
                            }
                            int entry_w_54 = ((lane_l + 128) * 4 + 3) * 2;
                            unsigned int key_w_55 = sel_lists[entry_w_54];
                            unsigned int idx_w_56 = sel_lists[entry_w_54 + 1];
                            if (key_w_55 != 0) {
                                unsigned int bits_0_81 = key_w_55 ^ 4294967295u;
                                if (key_w_55 >= 2147483648u) {
                                    bits_0_81 = key_w_55 ^ 2147483648u;
                                }
                                float value_1_70 = __uint_as_float(bits_0_81);
                                float _fma_69 = __fmaf_rn(value_1_70, scale_s, bias_s);
                                int _max_81 = (((int)_fma_69) > (0) ? ((int)_fma_69) : (0));
                                int _min_81 = ((_max_81) < (65535) ? (_max_81) : (65535));
                                int t_78 = _min_81;
                                unsigned int q_76 = (unsigned int)t_78;
                                unsigned int q_w_19 = q_76;
                                if (q_w_19 >= bound_s) {
                                    surv_key[slot] = q_w_19;
                                    surv_idx[slot] = idx_w_56 & 2147483647;
                                    slot = slot + 1;
                                }
                            }
                            int entry_w_57 = (lane_l + 160) * 4 * 2;
                            unsigned int key_w_58 = sel_lists[entry_w_57];
                            unsigned int idx_w_59 = sel_lists[entry_w_57 + 1];
                            if (key_w_58 != 0) {
                                unsigned int bits_0_82 = key_w_58 ^ 4294967295u;
                                if (key_w_58 >= 2147483648u) {
                                    bits_0_82 = key_w_58 ^ 2147483648u;
                                }
                                float value_1_71 = __uint_as_float(bits_0_82);
                                float _fma_70 = __fmaf_rn(value_1_71, scale_s, bias_s);
                                int _max_82 = (((int)_fma_70) > (0) ? ((int)_fma_70) : (0));
                                int _min_82 = ((_max_82) < (65535) ? (_max_82) : (65535));
                                int t_79 = _min_82;
                                unsigned int q_77 = (unsigned int)t_79;
                                unsigned int q_w_20 = q_77;
                                if (q_w_20 >= bound_s) {
                                    surv_key[slot] = q_w_20;
                                    surv_idx[slot] = idx_w_59 & 2147483647;
                                    slot = slot + 1;
                                }
                            }
                            int entry_w_60 = ((lane_l + 160) * 4 + 1) * 2;
                            unsigned int key_w_61 = sel_lists[entry_w_60];
                            unsigned int idx_w_62 = sel_lists[entry_w_60 + 1];
                            if (key_w_61 != 0) {
                                unsigned int bits_0_83 = key_w_61 ^ 4294967295u;
                                if (key_w_61 >= 2147483648u) {
                                    bits_0_83 = key_w_61 ^ 2147483648u;
                                }
                                float value_1_72 = __uint_as_float(bits_0_83);
                                float _fma_71 = __fmaf_rn(value_1_72, scale_s, bias_s);
                                int _max_83 = (((int)_fma_71) > (0) ? ((int)_fma_71) : (0));
                                int _min_83 = ((_max_83) < (65535) ? (_max_83) : (65535));
                                int t_80 = _min_83;
                                unsigned int q_78 = (unsigned int)t_80;
                                unsigned int q_w_21 = q_78;
                                if (q_w_21 >= bound_s) {
                                    surv_key[slot] = q_w_21;
                                    surv_idx[slot] = idx_w_62 & 2147483647;
                                    slot = slot + 1;
                                }
                            }
                            int entry_w_63 = ((lane_l + 160) * 4 + 2) * 2;
                            unsigned int key_w_64 = sel_lists[entry_w_63];
                            unsigned int idx_w_65 = sel_lists[entry_w_63 + 1];
                            if (key_w_64 != 0) {
                                unsigned int bits_0_84 = key_w_64 ^ 4294967295u;
                                if (key_w_64 >= 2147483648u) {
                                    bits_0_84 = key_w_64 ^ 2147483648u;
                                }
                                float value_1_73 = __uint_as_float(bits_0_84);
                                float _fma_72 = __fmaf_rn(value_1_73, scale_s, bias_s);
                                int _max_84 = (((int)_fma_72) > (0) ? ((int)_fma_72) : (0));
                                int _min_84 = ((_max_84) < (65535) ? (_max_84) : (65535));
                                int t_81 = _min_84;
                                unsigned int q_79 = (unsigned int)t_81;
                                unsigned int q_w_22 = q_79;
                                if (q_w_22 >= bound_s) {
                                    surv_key[slot] = q_w_22;
                                    surv_idx[slot] = idx_w_65 & 2147483647;
                                    slot = slot + 1;
                                }
                            }
                            int entry_w_66 = ((lane_l + 160) * 4 + 3) * 2;
                            unsigned int key_w_67 = sel_lists[entry_w_66];
                            unsigned int idx_w_68 = sel_lists[entry_w_66 + 1];
                            if (key_w_67 != 0) {
                                unsigned int bits_0_85 = key_w_67 ^ 4294967295u;
                                if (key_w_67 >= 2147483648u) {
                                    bits_0_85 = key_w_67 ^ 2147483648u;
                                }
                                float value_1_74 = __uint_as_float(bits_0_85);
                                float _fma_73 = __fmaf_rn(value_1_74, scale_s, bias_s);
                                int _max_85 = (((int)_fma_73) > (0) ? ((int)_fma_73) : (0));
                                int _min_85 = ((_max_85) < (65535) ? (_max_85) : (65535));
                                int t_82 = _min_85;
                                unsigned int q_80 = (unsigned int)t_82;
                                unsigned int q_w_23 = q_80;
                                if (q_w_23 >= bound_s) {
                                    surv_key[slot] = q_w_23;
                                    surv_idx[slot] = idx_w_68 & 2147483647;
                                    slot = slot + 1;
                                }
                            }
                            int entry_w_69 = (lane_l + 192) * 4 * 2;
                            unsigned int key_w_70 = sel_lists[entry_w_69];
                            unsigned int idx_w_71 = sel_lists[entry_w_69 + 1];
                            if (key_w_70 != 0) {
                                unsigned int bits_0_86 = key_w_70 ^ 4294967295u;
                                if (key_w_70 >= 2147483648u) {
                                    bits_0_86 = key_w_70 ^ 2147483648u;
                                }
                                float value_1_75 = __uint_as_float(bits_0_86);
                                float _fma_74 = __fmaf_rn(value_1_75, scale_s, bias_s);
                                int _max_86 = (((int)_fma_74) > (0) ? ((int)_fma_74) : (0));
                                int _min_86 = ((_max_86) < (65535) ? (_max_86) : (65535));
                                int t_83 = _min_86;
                                unsigned int q_81 = (unsigned int)t_83;
                                unsigned int q_w_24 = q_81;
                                if (q_w_24 >= bound_s) {
                                    surv_key[slot] = q_w_24;
                                    surv_idx[slot] = idx_w_71 & 2147483647;
                                    slot = slot + 1;
                                }
                            }
                            int entry_w_72 = ((lane_l + 192) * 4 + 1) * 2;
                            unsigned int key_w_73 = sel_lists[entry_w_72];
                            unsigned int idx_w_74 = sel_lists[entry_w_72 + 1];
                            if (key_w_73 != 0) {
                                unsigned int bits_0_87 = key_w_73 ^ 4294967295u;
                                if (key_w_73 >= 2147483648u) {
                                    bits_0_87 = key_w_73 ^ 2147483648u;
                                }
                                float value_1_76 = __uint_as_float(bits_0_87);
                                float _fma_75 = __fmaf_rn(value_1_76, scale_s, bias_s);
                                int _max_87 = (((int)_fma_75) > (0) ? ((int)_fma_75) : (0));
                                int _min_87 = ((_max_87) < (65535) ? (_max_87) : (65535));
                                int t_84 = _min_87;
                                unsigned int q_82 = (unsigned int)t_84;
                                unsigned int q_w_25 = q_82;
                                if (q_w_25 >= bound_s) {
                                    surv_key[slot] = q_w_25;
                                    surv_idx[slot] = idx_w_74 & 2147483647;
                                    slot = slot + 1;
                                }
                            }
                            int entry_w_75 = ((lane_l + 192) * 4 + 2) * 2;
                            unsigned int key_w_76 = sel_lists[entry_w_75];
                            unsigned int idx_w_77 = sel_lists[entry_w_75 + 1];
                            if (key_w_76 != 0) {
                                unsigned int bits_0_88 = key_w_76 ^ 4294967295u;
                                if (key_w_76 >= 2147483648u) {
                                    bits_0_88 = key_w_76 ^ 2147483648u;
                                }
                                float value_1_77 = __uint_as_float(bits_0_88);
                                float _fma_76 = __fmaf_rn(value_1_77, scale_s, bias_s);
                                int _max_88 = (((int)_fma_76) > (0) ? ((int)_fma_76) : (0));
                                int _min_88 = ((_max_88) < (65535) ? (_max_88) : (65535));
                                int t_85 = _min_88;
                                unsigned int q_83 = (unsigned int)t_85;
                                unsigned int q_w_26 = q_83;
                                if (q_w_26 >= bound_s) {
                                    surv_key[slot] = q_w_26;
                                    surv_idx[slot] = idx_w_77 & 2147483647;
                                    slot = slot + 1;
                                }
                            }
                            int entry_w_78 = ((lane_l + 192) * 4 + 3) * 2;
                            unsigned int key_w_79 = sel_lists[entry_w_78];
                            unsigned int idx_w_80 = sel_lists[entry_w_78 + 1];
                            if (key_w_79 != 0) {
                                unsigned int bits_0_89 = key_w_79 ^ 4294967295u;
                                if (key_w_79 >= 2147483648u) {
                                    bits_0_89 = key_w_79 ^ 2147483648u;
                                }
                                float value_1_78 = __uint_as_float(bits_0_89);
                                float _fma_77 = __fmaf_rn(value_1_78, scale_s, bias_s);
                                int _max_89 = (((int)_fma_77) > (0) ? ((int)_fma_77) : (0));
                                int _min_89 = ((_max_89) < (65535) ? (_max_89) : (65535));
                                int t_86 = _min_89;
                                unsigned int q_84 = (unsigned int)t_86;
                                unsigned int q_w_27 = q_84;
                                if (q_w_27 >= bound_s) {
                                    surv_key[slot] = q_w_27;
                                    surv_idx[slot] = idx_w_80 & 2147483647;
                                    slot = slot + 1;
                                }
                            }
                            int entry_w_81 = (lane_l + 224) * 4 * 2;
                            unsigned int key_w_82 = sel_lists[entry_w_81];
                            unsigned int idx_w_83 = sel_lists[entry_w_81 + 1];
                            if (key_w_82 != 0) {
                                unsigned int bits_0_90 = key_w_82 ^ 4294967295u;
                                if (key_w_82 >= 2147483648u) {
                                    bits_0_90 = key_w_82 ^ 2147483648u;
                                }
                                float value_1_79 = __uint_as_float(bits_0_90);
                                float _fma_78 = __fmaf_rn(value_1_79, scale_s, bias_s);
                                int _max_90 = (((int)_fma_78) > (0) ? ((int)_fma_78) : (0));
                                int _min_90 = ((_max_90) < (65535) ? (_max_90) : (65535));
                                int t_87 = _min_90;
                                unsigned int q_85 = (unsigned int)t_87;
                                unsigned int q_w_28 = q_85;
                                if (q_w_28 >= bound_s) {
                                    surv_key[slot] = q_w_28;
                                    surv_idx[slot] = idx_w_83 & 2147483647;
                                    slot = slot + 1;
                                }
                            }
                            int entry_w_84 = ((lane_l + 224) * 4 + 1) * 2;
                            unsigned int key_w_85 = sel_lists[entry_w_84];
                            unsigned int idx_w_86 = sel_lists[entry_w_84 + 1];
                            if (key_w_85 != 0) {
                                unsigned int bits_0_91 = key_w_85 ^ 4294967295u;
                                if (key_w_85 >= 2147483648u) {
                                    bits_0_91 = key_w_85 ^ 2147483648u;
                                }
                                float value_1_80 = __uint_as_float(bits_0_91);
                                float _fma_79 = __fmaf_rn(value_1_80, scale_s, bias_s);
                                int _max_91 = (((int)_fma_79) > (0) ? ((int)_fma_79) : (0));
                                int _min_91 = ((_max_91) < (65535) ? (_max_91) : (65535));
                                int t_88 = _min_91;
                                unsigned int q_86 = (unsigned int)t_88;
                                unsigned int q_w_29 = q_86;
                                if (q_w_29 >= bound_s) {
                                    surv_key[slot] = q_w_29;
                                    surv_idx[slot] = idx_w_86 & 2147483647;
                                    slot = slot + 1;
                                }
                            }
                            int entry_w_87 = ((lane_l + 224) * 4 + 2) * 2;
                            unsigned int key_w_88 = sel_lists[entry_w_87];
                            unsigned int idx_w_89 = sel_lists[entry_w_87 + 1];
                            if (key_w_88 != 0) {
                                unsigned int bits_0_92 = key_w_88 ^ 4294967295u;
                                if (key_w_88 >= 2147483648u) {
                                    bits_0_92 = key_w_88 ^ 2147483648u;
                                }
                                float value_1_81 = __uint_as_float(bits_0_92);
                                float _fma_80 = __fmaf_rn(value_1_81, scale_s, bias_s);
                                int _max_92 = (((int)_fma_80) > (0) ? ((int)_fma_80) : (0));
                                int _min_92 = ((_max_92) < (65535) ? (_max_92) : (65535));
                                int t_89 = _min_92;
                                unsigned int q_87 = (unsigned int)t_89;
                                unsigned int q_w_30 = q_87;
                                if (q_w_30 >= bound_s) {
                                    surv_key[slot] = q_w_30;
                                    surv_idx[slot] = idx_w_89 & 2147483647;
                                    slot = slot + 1;
                                }
                            }
                            int entry_w_90 = ((lane_l + 224) * 4 + 3) * 2;
                            unsigned int key_w_91 = sel_lists[entry_w_90];
                            unsigned int idx_w_92 = sel_lists[entry_w_90 + 1];
                            if (key_w_91 != 0) {
                                unsigned int bits_0_93 = key_w_91 ^ 4294967295u;
                                if (key_w_91 >= 2147483648u) {
                                    bits_0_93 = key_w_91 ^ 2147483648u;
                                }
                                float value_1_82 = __uint_as_float(bits_0_93);
                                float _fma_81 = __fmaf_rn(value_1_82, scale_s, bias_s);
                                int _max_93 = (((int)_fma_81) > (0) ? ((int)_fma_81) : (0));
                                int _min_93 = ((_max_93) < (65535) ? (_max_93) : (65535));
                                int t_90 = _min_93;
                                unsigned int q_88 = (unsigned int)t_90;
                                unsigned int q_w_31 = q_88;
                                if (q_w_31 >= bound_s) {
                                    surv_key[slot] = q_w_31;
                                    surv_idx[slot] = idx_w_92 & 2147483647;
                                    slot = slot + 1;
                                }
                            }
                            int entry_w_93 = (lane_l + 256) * 4 * 2;
                            unsigned int key_w_94 = sel_lists[entry_w_93];
                            unsigned int idx_w_95 = sel_lists[entry_w_93 + 1];
                            if (key_w_94 != 0) {
                                unsigned int bits_0_94 = key_w_94 ^ 4294967295u;
                                if (key_w_94 >= 2147483648u) {
                                    bits_0_94 = key_w_94 ^ 2147483648u;
                                }
                                float value_1_83 = __uint_as_float(bits_0_94);
                                float _fma_82 = __fmaf_rn(value_1_83, scale_s, bias_s);
                                int _max_94 = (((int)_fma_82) > (0) ? ((int)_fma_82) : (0));
                                int _min_94 = ((_max_94) < (65535) ? (_max_94) : (65535));
                                int t_91 = _min_94;
                                unsigned int q_89 = (unsigned int)t_91;
                                unsigned int q_w_32 = q_89;
                                if (q_w_32 >= bound_s) {
                                    surv_key[slot] = q_w_32;
                                    surv_idx[slot] = idx_w_95 & 2147483647;
                                    slot = slot + 1;
                                }
                            }
                            int entry_w_96 = ((lane_l + 256) * 4 + 1) * 2;
                            unsigned int key_w_97 = sel_lists[entry_w_96];
                            unsigned int idx_w_98 = sel_lists[entry_w_96 + 1];
                            if (key_w_97 != 0) {
                                unsigned int bits_0_95 = key_w_97 ^ 4294967295u;
                                if (key_w_97 >= 2147483648u) {
                                    bits_0_95 = key_w_97 ^ 2147483648u;
                                }
                                float value_1_84 = __uint_as_float(bits_0_95);
                                float _fma_83 = __fmaf_rn(value_1_84, scale_s, bias_s);
                                int _max_95 = (((int)_fma_83) > (0) ? ((int)_fma_83) : (0));
                                int _min_95 = ((_max_95) < (65535) ? (_max_95) : (65535));
                                int t_92 = _min_95;
                                unsigned int q_90 = (unsigned int)t_92;
                                unsigned int q_w_33 = q_90;
                                if (q_w_33 >= bound_s) {
                                    surv_key[slot] = q_w_33;
                                    surv_idx[slot] = idx_w_98 & 2147483647;
                                    slot = slot + 1;
                                }
                            }
                            int entry_w_99 = ((lane_l + 256) * 4 + 2) * 2;
                            unsigned int key_w_100 = sel_lists[entry_w_99];
                            unsigned int idx_w_101 = sel_lists[entry_w_99 + 1];
                            if (key_w_100 != 0) {
                                unsigned int bits_0_96 = key_w_100 ^ 4294967295u;
                                if (key_w_100 >= 2147483648u) {
                                    bits_0_96 = key_w_100 ^ 2147483648u;
                                }
                                float value_1_85 = __uint_as_float(bits_0_96);
                                float _fma_84 = __fmaf_rn(value_1_85, scale_s, bias_s);
                                int _max_96 = (((int)_fma_84) > (0) ? ((int)_fma_84) : (0));
                                int _min_96 = ((_max_96) < (65535) ? (_max_96) : (65535));
                                int t_93 = _min_96;
                                unsigned int q_91 = (unsigned int)t_93;
                                unsigned int q_w_34 = q_91;
                                if (q_w_34 >= bound_s) {
                                    surv_key[slot] = q_w_34;
                                    surv_idx[slot] = idx_w_101 & 2147483647;
                                    slot = slot + 1;
                                }
                            }
                            int entry_w_102 = ((lane_l + 256) * 4 + 3) * 2;
                            unsigned int key_w_103 = sel_lists[entry_w_102];
                            unsigned int idx_w_104 = sel_lists[entry_w_102 + 1];
                            if (key_w_103 != 0) {
                                unsigned int bits_0_97 = key_w_103 ^ 4294967295u;
                                if (key_w_103 >= 2147483648u) {
                                    bits_0_97 = key_w_103 ^ 2147483648u;
                                }
                                float value_1_86 = __uint_as_float(bits_0_97);
                                float _fma_85 = __fmaf_rn(value_1_86, scale_s, bias_s);
                                int _max_97 = (((int)_fma_85) > (0) ? ((int)_fma_85) : (0));
                                int _min_97 = ((_max_97) < (65535) ? (_max_97) : (65535));
                                int t_94 = _min_97;
                                unsigned int q_92 = (unsigned int)t_94;
                                unsigned int q_w_35 = q_92;
                                if (q_w_35 >= bound_s) {
                                    surv_key[slot] = q_w_35;
                                    surv_idx[slot] = idx_w_104 & 2147483647;
                                    slot = slot + 1;
                                }
                            }
                            int entry_w_105 = (lane_l + 288) * 4 * 2;
                            unsigned int key_w_106 = sel_lists[entry_w_105];
                            unsigned int idx_w_107 = sel_lists[entry_w_105 + 1];
                            if (key_w_106 != 0) {
                                unsigned int bits_0_98 = key_w_106 ^ 4294967295u;
                                if (key_w_106 >= 2147483648u) {
                                    bits_0_98 = key_w_106 ^ 2147483648u;
                                }
                                float value_1_87 = __uint_as_float(bits_0_98);
                                float _fma_86 = __fmaf_rn(value_1_87, scale_s, bias_s);
                                int _max_98 = (((int)_fma_86) > (0) ? ((int)_fma_86) : (0));
                                int _min_98 = ((_max_98) < (65535) ? (_max_98) : (65535));
                                int t_95 = _min_98;
                                unsigned int q_93 = (unsigned int)t_95;
                                unsigned int q_w_36 = q_93;
                                if (q_w_36 >= bound_s) {
                                    surv_key[slot] = q_w_36;
                                    surv_idx[slot] = idx_w_107 & 2147483647;
                                    slot = slot + 1;
                                }
                            }
                            int entry_w_108 = ((lane_l + 288) * 4 + 1) * 2;
                            unsigned int key_w_109 = sel_lists[entry_w_108];
                            unsigned int idx_w_110 = sel_lists[entry_w_108 + 1];
                            if (key_w_109 != 0) {
                                unsigned int bits_0_99 = key_w_109 ^ 4294967295u;
                                if (key_w_109 >= 2147483648u) {
                                    bits_0_99 = key_w_109 ^ 2147483648u;
                                }
                                float value_1_88 = __uint_as_float(bits_0_99);
                                float _fma_87 = __fmaf_rn(value_1_88, scale_s, bias_s);
                                int _max_99 = (((int)_fma_87) > (0) ? ((int)_fma_87) : (0));
                                int _min_99 = ((_max_99) < (65535) ? (_max_99) : (65535));
                                int t_96 = _min_99;
                                unsigned int q_94 = (unsigned int)t_96;
                                unsigned int q_w_37 = q_94;
                                if (q_w_37 >= bound_s) {
                                    surv_key[slot] = q_w_37;
                                    surv_idx[slot] = idx_w_110 & 2147483647;
                                    slot = slot + 1;
                                }
                            }
                            int entry_w_111 = ((lane_l + 288) * 4 + 2) * 2;
                            unsigned int key_w_112 = sel_lists[entry_w_111];
                            unsigned int idx_w_113 = sel_lists[entry_w_111 + 1];
                            if (key_w_112 != 0) {
                                unsigned int bits_0_100 = key_w_112 ^ 4294967295u;
                                if (key_w_112 >= 2147483648u) {
                                    bits_0_100 = key_w_112 ^ 2147483648u;
                                }
                                float value_1_89 = __uint_as_float(bits_0_100);
                                float _fma_88 = __fmaf_rn(value_1_89, scale_s, bias_s);
                                int _max_100 = (((int)_fma_88) > (0) ? ((int)_fma_88) : (0));
                                int _min_100 = ((_max_100) < (65535) ? (_max_100) : (65535));
                                int t_97 = _min_100;
                                unsigned int q_95 = (unsigned int)t_97;
                                unsigned int q_w_38 = q_95;
                                if (q_w_38 >= bound_s) {
                                    surv_key[slot] = q_w_38;
                                    surv_idx[slot] = idx_w_113 & 2147483647;
                                    slot = slot + 1;
                                }
                            }
                            int entry_w_114 = ((lane_l + 288) * 4 + 3) * 2;
                            unsigned int key_w_115 = sel_lists[entry_w_114];
                            unsigned int idx_w_116 = sel_lists[entry_w_114 + 1];
                            if (key_w_115 != 0) {
                                unsigned int bits_0_101 = key_w_115 ^ 4294967295u;
                                if (key_w_115 >= 2147483648u) {
                                    bits_0_101 = key_w_115 ^ 2147483648u;
                                }
                                float value_1_90 = __uint_as_float(bits_0_101);
                                float _fma_89 = __fmaf_rn(value_1_90, scale_s, bias_s);
                                int _max_101 = (((int)_fma_89) > (0) ? ((int)_fma_89) : (0));
                                int _min_101 = ((_max_101) < (65535) ? (_max_101) : (65535));
                                int t_98 = _min_101;
                                unsigned int q_96 = (unsigned int)t_98;
                                unsigned int q_w_39 = q_96;
                                if (q_w_39 >= bound_s) {
                                    surv_key[slot] = q_w_39;
                                    surv_idx[slot] = idx_w_116 & 2147483647;
                                    slot = slot + 1;
                                }
                            }
                            int entry_w_117 = (lane_l + 320) * 4 * 2;
                            unsigned int key_w_118 = sel_lists[entry_w_117];
                            unsigned int idx_w_119 = sel_lists[entry_w_117 + 1];
                            if (key_w_118 != 0) {
                                unsigned int bits_0_102 = key_w_118 ^ 4294967295u;
                                if (key_w_118 >= 2147483648u) {
                                    bits_0_102 = key_w_118 ^ 2147483648u;
                                }
                                float value_1_91 = __uint_as_float(bits_0_102);
                                float _fma_90 = __fmaf_rn(value_1_91, scale_s, bias_s);
                                int _max_102 = (((int)_fma_90) > (0) ? ((int)_fma_90) : (0));
                                int _min_102 = ((_max_102) < (65535) ? (_max_102) : (65535));
                                int t_99 = _min_102;
                                unsigned int q_97 = (unsigned int)t_99;
                                unsigned int q_w_40 = q_97;
                                if (q_w_40 >= bound_s) {
                                    surv_key[slot] = q_w_40;
                                    surv_idx[slot] = idx_w_119 & 2147483647;
                                    slot = slot + 1;
                                }
                            }
                            int entry_w_120 = ((lane_l + 320) * 4 + 1) * 2;
                            unsigned int key_w_121 = sel_lists[entry_w_120];
                            unsigned int idx_w_122 = sel_lists[entry_w_120 + 1];
                            if (key_w_121 != 0) {
                                unsigned int bits_0_103 = key_w_121 ^ 4294967295u;
                                if (key_w_121 >= 2147483648u) {
                                    bits_0_103 = key_w_121 ^ 2147483648u;
                                }
                                float value_1_92 = __uint_as_float(bits_0_103);
                                float _fma_91 = __fmaf_rn(value_1_92, scale_s, bias_s);
                                int _max_103 = (((int)_fma_91) > (0) ? ((int)_fma_91) : (0));
                                int _min_103 = ((_max_103) < (65535) ? (_max_103) : (65535));
                                int t_100 = _min_103;
                                unsigned int q_98 = (unsigned int)t_100;
                                unsigned int q_w_41 = q_98;
                                if (q_w_41 >= bound_s) {
                                    surv_key[slot] = q_w_41;
                                    surv_idx[slot] = idx_w_122 & 2147483647;
                                    slot = slot + 1;
                                }
                            }
                            int entry_w_123 = ((lane_l + 320) * 4 + 2) * 2;
                            unsigned int key_w_124 = sel_lists[entry_w_123];
                            unsigned int idx_w_125 = sel_lists[entry_w_123 + 1];
                            if (key_w_124 != 0) {
                                unsigned int bits_0_104 = key_w_124 ^ 4294967295u;
                                if (key_w_124 >= 2147483648u) {
                                    bits_0_104 = key_w_124 ^ 2147483648u;
                                }
                                float value_1_93 = __uint_as_float(bits_0_104);
                                float _fma_92 = __fmaf_rn(value_1_93, scale_s, bias_s);
                                int _max_104 = (((int)_fma_92) > (0) ? ((int)_fma_92) : (0));
                                int _min_104 = ((_max_104) < (65535) ? (_max_104) : (65535));
                                int t_101 = _min_104;
                                unsigned int q_99 = (unsigned int)t_101;
                                unsigned int q_w_42 = q_99;
                                if (q_w_42 >= bound_s) {
                                    surv_key[slot] = q_w_42;
                                    surv_idx[slot] = idx_w_125 & 2147483647;
                                    slot = slot + 1;
                                }
                            }
                            int entry_w_126 = ((lane_l + 320) * 4 + 3) * 2;
                            unsigned int key_w_127 = sel_lists[entry_w_126];
                            unsigned int idx_w_128 = sel_lists[entry_w_126 + 1];
                            if (key_w_127 != 0) {
                                unsigned int bits_0_105 = key_w_127 ^ 4294967295u;
                                if (key_w_127 >= 2147483648u) {
                                    bits_0_105 = key_w_127 ^ 2147483648u;
                                }
                                float value_1_94 = __uint_as_float(bits_0_105);
                                float _fma_93 = __fmaf_rn(value_1_94, scale_s, bias_s);
                                int _max_105 = (((int)_fma_93) > (0) ? ((int)_fma_93) : (0));
                                int _min_105 = ((_max_105) < (65535) ? (_max_105) : (65535));
                                int t_102 = _min_105;
                                unsigned int q_100 = (unsigned int)t_102;
                                unsigned int q_w_43 = q_100;
                                if (q_w_43 >= bound_s) {
                                    surv_key[slot] = q_w_43;
                                    surv_idx[slot] = idx_w_128 & 2147483647;
                                    slot = slot + 1;
                                }
                            }
                            int entry_w_129 = (lane_l + 352) * 4 * 2;
                            unsigned int key_w_130 = sel_lists[entry_w_129];
                            unsigned int idx_w_131 = sel_lists[entry_w_129 + 1];
                            if (key_w_130 != 0) {
                                unsigned int bits_0_106 = key_w_130 ^ 4294967295u;
                                if (key_w_130 >= 2147483648u) {
                                    bits_0_106 = key_w_130 ^ 2147483648u;
                                }
                                float value_1_95 = __uint_as_float(bits_0_106);
                                float _fma_94 = __fmaf_rn(value_1_95, scale_s, bias_s);
                                int _max_106 = (((int)_fma_94) > (0) ? ((int)_fma_94) : (0));
                                int _min_106 = ((_max_106) < (65535) ? (_max_106) : (65535));
                                int t_103 = _min_106;
                                unsigned int q_101 = (unsigned int)t_103;
                                unsigned int q_w_44 = q_101;
                                if (q_w_44 >= bound_s) {
                                    surv_key[slot] = q_w_44;
                                    surv_idx[slot] = idx_w_131 & 2147483647;
                                    slot = slot + 1;
                                }
                            }
                            int entry_w_132 = ((lane_l + 352) * 4 + 1) * 2;
                            unsigned int key_w_133 = sel_lists[entry_w_132];
                            unsigned int idx_w_134 = sel_lists[entry_w_132 + 1];
                            if (key_w_133 != 0) {
                                unsigned int bits_0_107 = key_w_133 ^ 4294967295u;
                                if (key_w_133 >= 2147483648u) {
                                    bits_0_107 = key_w_133 ^ 2147483648u;
                                }
                                float value_1_96 = __uint_as_float(bits_0_107);
                                float _fma_95 = __fmaf_rn(value_1_96, scale_s, bias_s);
                                int _max_107 = (((int)_fma_95) > (0) ? ((int)_fma_95) : (0));
                                int _min_107 = ((_max_107) < (65535) ? (_max_107) : (65535));
                                int t_104 = _min_107;
                                unsigned int q_102 = (unsigned int)t_104;
                                unsigned int q_w_45 = q_102;
                                if (q_w_45 >= bound_s) {
                                    surv_key[slot] = q_w_45;
                                    surv_idx[slot] = idx_w_134 & 2147483647;
                                    slot = slot + 1;
                                }
                            }
                            int entry_w_135 = ((lane_l + 352) * 4 + 2) * 2;
                            unsigned int key_w_136 = sel_lists[entry_w_135];
                            unsigned int idx_w_137 = sel_lists[entry_w_135 + 1];
                            if (key_w_136 != 0) {
                                unsigned int bits_0_108 = key_w_136 ^ 4294967295u;
                                if (key_w_136 >= 2147483648u) {
                                    bits_0_108 = key_w_136 ^ 2147483648u;
                                }
                                float value_1_97 = __uint_as_float(bits_0_108);
                                float _fma_96 = __fmaf_rn(value_1_97, scale_s, bias_s);
                                int _max_108 = (((int)_fma_96) > (0) ? ((int)_fma_96) : (0));
                                int _min_108 = ((_max_108) < (65535) ? (_max_108) : (65535));
                                int t_105 = _min_108;
                                unsigned int q_103 = (unsigned int)t_105;
                                unsigned int q_w_46 = q_103;
                                if (q_w_46 >= bound_s) {
                                    surv_key[slot] = q_w_46;
                                    surv_idx[slot] = idx_w_137 & 2147483647;
                                    slot = slot + 1;
                                }
                            }
                            int entry_w_138 = ((lane_l + 352) * 4 + 3) * 2;
                            unsigned int key_w_139 = sel_lists[entry_w_138];
                            unsigned int idx_w_140 = sel_lists[entry_w_138 + 1];
                            if (key_w_139 != 0) {
                                unsigned int bits_0_109 = key_w_139 ^ 4294967295u;
                                if (key_w_139 >= 2147483648u) {
                                    bits_0_109 = key_w_139 ^ 2147483648u;
                                }
                                float value_1_98 = __uint_as_float(bits_0_109);
                                float _fma_97 = __fmaf_rn(value_1_98, scale_s, bias_s);
                                int _max_109 = (((int)_fma_97) > (0) ? ((int)_fma_97) : (0));
                                int _min_109 = ((_max_109) < (65535) ? (_max_109) : (65535));
                                int t_106 = _min_109;
                                unsigned int q_104 = (unsigned int)t_106;
                                unsigned int q_w_47 = q_104;
                                if (q_w_47 >= bound_s) {
                                    surv_key[slot] = q_w_47;
                                    surv_idx[slot] = idx_w_140 & 2147483647;
                                    slot = slot + 1;
                                }
                            }
                        } else {
                            int _vec_load_10[1];
                            {
                                uint32_t _scalar_bits_10;
                                asm volatile("ld.global.cg.b32 %0, [%1];"
                                    : "=r"(_scalar_bits_10) : "l"((const void*)(Epoch + (0))) : "memory");
                                _vec_load_10[0] = (int32_t)_scalar_bits_10;
                            }
                            int epoch_i = _vec_load_10[0];
                            int ordinal_i = ordinal;
                            unsigned int epoch_t = (unsigned int)epoch_i & 67108863;
                            unsigned int tag_t = epoch_t << 6 | (unsigned int)ordinal_i;
                            int stride_t = (pages + 3) / 4 * 4;
                            unsigned long long base_t = sp4_bases[1];
                            int shards_t = 0;
                            if (count_l > 0) {
                                shards_t = (count_l + 4 - 1) / 4;
                            }
                            #pragma unroll 1
                            for (int r_2 = 0; r_2 < (shards_t + 512 - 1) / 512; r_2++) {
                                unsigned int pending_t = 0;
                                if (shards_t > r_2 * 16 * 32 + lane_l) {
                                    pending_t = pending_t | 1;
                                }
                                if (shards_t > (r_2 * 16 + 1) * 32 + lane_l) {
                                    pending_t = pending_t | 2;
                                }
                                if (shards_t > (r_2 * 16 + 2) * 32 + lane_l) {
                                    pending_t = pending_t | 4;
                                }
                                if (shards_t > (r_2 * 16 + 3) * 32 + lane_l) {
                                    pending_t = pending_t | 8;
                                }
                                if (shards_t > (r_2 * 16 + 4) * 32 + lane_l) {
                                    pending_t = pending_t | 16;
                                }
                                if (shards_t > (r_2 * 16 + 5) * 32 + lane_l) {
                                    pending_t = pending_t | 32;
                                }
                                if (shards_t > (r_2 * 16 + 6) * 32 + lane_l) {
                                    pending_t = pending_t | 64;
                                }
                                if (shards_t > (r_2 * 16 + 7) * 32 + lane_l) {
                                    pending_t = pending_t | 128;
                                }
                                if (shards_t > (r_2 * 16 + 8) * 32 + lane_l) {
                                    pending_t = pending_t | 256;
                                }
                                if (shards_t > (r_2 * 16 + 9) * 32 + lane_l) {
                                    pending_t = pending_t | 512;
                                }
                                if (shards_t > (r_2 * 16 + 10) * 32 + lane_l) {
                                    pending_t = pending_t | 1024;
                                }
                                if (shards_t > (r_2 * 16 + 11) * 32 + lane_l) {
                                    pending_t = pending_t | 2048;
                                }
                                if (shards_t > (r_2 * 16 + 12) * 32 + lane_l) {
                                    pending_t = pending_t | 4096;
                                }
                                if (shards_t > (r_2 * 16 + 13) * 32 + lane_l) {
                                    pending_t = pending_t | 8192;
                                }
                                if (shards_t > (r_2 * 16 + 14) * 32 + lane_l) {
                                    pending_t = pending_t | 16384;
                                }
                                if (shards_t > (r_2 * 16 + 15) * 32 + lane_l) {
                                    pending_t = pending_t | 32768;
                                }
                                unsigned long long words_t[16];
                                for (int _poll_2 = 0; _poll_2 < 1; _poll_2 += 0) {
                                    if ((pending_t & 1) != 0) {
                                        int at_t = row_l * stride_t + r_2 * 16 * 32 + lane_l;
                                        words_t[0] = reinterpret_cast<volatile unsigned long long*>(base_t + (unsigned long long)at_t * 8)[0];
                                    }
                                    if ((pending_t & 2) != 0) {
                                        int at_t_1 = row_l * stride_t + (r_2 * 16 + 1) * 32 + lane_l;
                                        words_t[1] = reinterpret_cast<volatile unsigned long long*>(base_t + (unsigned long long)at_t_1 * 8)[0];
                                    }
                                    if ((pending_t & 4) != 0) {
                                        int at_t_2 = row_l * stride_t + (r_2 * 16 + 2) * 32 + lane_l;
                                        words_t[2] = reinterpret_cast<volatile unsigned long long*>(base_t + (unsigned long long)at_t_2 * 8)[0];
                                    }
                                    if ((pending_t & 8) != 0) {
                                        int at_t_3 = row_l * stride_t + (r_2 * 16 + 3) * 32 + lane_l;
                                        words_t[3] = reinterpret_cast<volatile unsigned long long*>(base_t + (unsigned long long)at_t_3 * 8)[0];
                                    }
                                    if ((pending_t & 16) != 0) {
                                        int at_t_4 = row_l * stride_t + (r_2 * 16 + 4) * 32 + lane_l;
                                        words_t[4] = reinterpret_cast<volatile unsigned long long*>(base_t + (unsigned long long)at_t_4 * 8)[0];
                                    }
                                    if ((pending_t & 32) != 0) {
                                        int at_t_5 = row_l * stride_t + (r_2 * 16 + 5) * 32 + lane_l;
                                        words_t[5] = reinterpret_cast<volatile unsigned long long*>(base_t + (unsigned long long)at_t_5 * 8)[0];
                                    }
                                    if ((pending_t & 64) != 0) {
                                        int at_t_6 = row_l * stride_t + (r_2 * 16 + 6) * 32 + lane_l;
                                        words_t[6] = reinterpret_cast<volatile unsigned long long*>(base_t + (unsigned long long)at_t_6 * 8)[0];
                                    }
                                    if ((pending_t & 128) != 0) {
                                        int at_t_7 = row_l * stride_t + (r_2 * 16 + 7) * 32 + lane_l;
                                        words_t[7] = reinterpret_cast<volatile unsigned long long*>(base_t + (unsigned long long)at_t_7 * 8)[0];
                                    }
                                    if ((pending_t & 256) != 0) {
                                        int at_t_8 = row_l * stride_t + (r_2 * 16 + 8) * 32 + lane_l;
                                        words_t[8] = reinterpret_cast<volatile unsigned long long*>(base_t + (unsigned long long)at_t_8 * 8)[0];
                                    }
                                    if ((pending_t & 512) != 0) {
                                        int at_t_9 = row_l * stride_t + (r_2 * 16 + 9) * 32 + lane_l;
                                        words_t[9] = reinterpret_cast<volatile unsigned long long*>(base_t + (unsigned long long)at_t_9 * 8)[0];
                                    }
                                    if ((pending_t & 1024) != 0) {
                                        int at_t_10 = row_l * stride_t + (r_2 * 16 + 10) * 32 + lane_l;
                                        words_t[10] = reinterpret_cast<volatile unsigned long long*>(base_t + (unsigned long long)at_t_10 * 8)[0];
                                    }
                                    if ((pending_t & 2048) != 0) {
                                        int at_t_11 = row_l * stride_t + (r_2 * 16 + 11) * 32 + lane_l;
                                        words_t[11] = reinterpret_cast<volatile unsigned long long*>(base_t + (unsigned long long)at_t_11 * 8)[0];
                                    }
                                    if ((pending_t & 4096) != 0) {
                                        int at_t_12 = row_l * stride_t + (r_2 * 16 + 12) * 32 + lane_l;
                                        words_t[12] = reinterpret_cast<volatile unsigned long long*>(base_t + (unsigned long long)at_t_12 * 8)[0];
                                    }
                                    if ((pending_t & 8192) != 0) {
                                        int at_t_13 = row_l * stride_t + (r_2 * 16 + 13) * 32 + lane_l;
                                        words_t[13] = reinterpret_cast<volatile unsigned long long*>(base_t + (unsigned long long)at_t_13 * 8)[0];
                                    }
                                    if ((pending_t & 16384) != 0) {
                                        int at_t_14 = row_l * stride_t + (r_2 * 16 + 14) * 32 + lane_l;
                                        words_t[14] = reinterpret_cast<volatile unsigned long long*>(base_t + (unsigned long long)at_t_14 * 8)[0];
                                    }
                                    if ((pending_t & 32768) != 0) {
                                        int at_t_15 = row_l * stride_t + (r_2 * 16 + 15) * 32 + lane_l;
                                        words_t[15] = reinterpret_cast<volatile unsigned long long*>(base_t + (unsigned long long)at_t_15 * 8)[0];
                                    }
                                    if ((pending_t & 1) != 0) {
                                        if ((unsigned int)(words_t[0] >> 32) == tag_t) {
                                            int shard_t = r_2 * 16 * 32 + lane_l;
                                            sel_scores[shard_t] = __uint_as_float((unsigned int)words_t[0]);
                                            pending_t = pending_t ^ 1;
                                        }
                                    }
                                    if ((pending_t & 2) != 0) {
                                        if ((unsigned int)(words_t[1] >> 32) == tag_t) {
                                            int shard_t_1 = (r_2 * 16 + 1) * 32 + lane_l;
                                            sel_scores[shard_t_1] = __uint_as_float((unsigned int)words_t[1]);
                                            pending_t = pending_t ^ 2;
                                        }
                                    }
                                    if ((pending_t & 4) != 0) {
                                        if ((unsigned int)(words_t[2] >> 32) == tag_t) {
                                            int shard_t_2 = (r_2 * 16 + 2) * 32 + lane_l;
                                            sel_scores[shard_t_2] = __uint_as_float((unsigned int)words_t[2]);
                                            pending_t = pending_t ^ 4;
                                        }
                                    }
                                    if ((pending_t & 8) != 0) {
                                        if ((unsigned int)(words_t[3] >> 32) == tag_t) {
                                            int shard_t_3 = (r_2 * 16 + 3) * 32 + lane_l;
                                            sel_scores[shard_t_3] = __uint_as_float((unsigned int)words_t[3]);
                                            pending_t = pending_t ^ 8;
                                        }
                                    }
                                    if ((pending_t & 16) != 0) {
                                        if ((unsigned int)(words_t[4] >> 32) == tag_t) {
                                            int shard_t_4 = (r_2 * 16 + 4) * 32 + lane_l;
                                            sel_scores[shard_t_4] = __uint_as_float((unsigned int)words_t[4]);
                                            pending_t = pending_t ^ 16;
                                        }
                                    }
                                    if ((pending_t & 32) != 0) {
                                        if ((unsigned int)(words_t[5] >> 32) == tag_t) {
                                            int shard_t_5 = (r_2 * 16 + 5) * 32 + lane_l;
                                            sel_scores[shard_t_5] = __uint_as_float((unsigned int)words_t[5]);
                                            pending_t = pending_t ^ 32;
                                        }
                                    }
                                    if ((pending_t & 64) != 0) {
                                        if ((unsigned int)(words_t[6] >> 32) == tag_t) {
                                            int shard_t_6 = (r_2 * 16 + 6) * 32 + lane_l;
                                            sel_scores[shard_t_6] = __uint_as_float((unsigned int)words_t[6]);
                                            pending_t = pending_t ^ 64;
                                        }
                                    }
                                    if ((pending_t & 128) != 0) {
                                        if ((unsigned int)(words_t[7] >> 32) == tag_t) {
                                            int shard_t_7 = (r_2 * 16 + 7) * 32 + lane_l;
                                            sel_scores[shard_t_7] = __uint_as_float((unsigned int)words_t[7]);
                                            pending_t = pending_t ^ 128;
                                        }
                                    }
                                    if ((pending_t & 256) != 0) {
                                        if ((unsigned int)(words_t[8] >> 32) == tag_t) {
                                            int shard_t_8 = (r_2 * 16 + 8) * 32 + lane_l;
                                            sel_scores[shard_t_8] = __uint_as_float((unsigned int)words_t[8]);
                                            pending_t = pending_t ^ 256;
                                        }
                                    }
                                    if ((pending_t & 512) != 0) {
                                        if ((unsigned int)(words_t[9] >> 32) == tag_t) {
                                            int shard_t_9 = (r_2 * 16 + 9) * 32 + lane_l;
                                            sel_scores[shard_t_9] = __uint_as_float((unsigned int)words_t[9]);
                                            pending_t = pending_t ^ 512;
                                        }
                                    }
                                    if ((pending_t & 1024) != 0) {
                                        if ((unsigned int)(words_t[10] >> 32) == tag_t) {
                                            int shard_t_10 = (r_2 * 16 + 10) * 32 + lane_l;
                                            sel_scores[shard_t_10] = __uint_as_float((unsigned int)words_t[10]);
                                            pending_t = pending_t ^ 1024;
                                        }
                                    }
                                    if ((pending_t & 2048) != 0) {
                                        if ((unsigned int)(words_t[11] >> 32) == tag_t) {
                                            int shard_t_11 = (r_2 * 16 + 11) * 32 + lane_l;
                                            sel_scores[shard_t_11] = __uint_as_float((unsigned int)words_t[11]);
                                            pending_t = pending_t ^ 2048;
                                        }
                                    }
                                    if ((pending_t & 4096) != 0) {
                                        if ((unsigned int)(words_t[12] >> 32) == tag_t) {
                                            int shard_t_12 = (r_2 * 16 + 12) * 32 + lane_l;
                                            sel_scores[shard_t_12] = __uint_as_float((unsigned int)words_t[12]);
                                            pending_t = pending_t ^ 4096;
                                        }
                                    }
                                    if ((pending_t & 8192) != 0) {
                                        if ((unsigned int)(words_t[13] >> 32) == tag_t) {
                                            int shard_t_13 = (r_2 * 16 + 13) * 32 + lane_l;
                                            sel_scores[shard_t_13] = __uint_as_float((unsigned int)words_t[13]);
                                            pending_t = pending_t ^ 8192;
                                        }
                                    }
                                    if ((pending_t & 16384) != 0) {
                                        if ((unsigned int)(words_t[14] >> 32) == tag_t) {
                                            int shard_t_14 = (r_2 * 16 + 14) * 32 + lane_l;
                                            sel_scores[shard_t_14] = __uint_as_float((unsigned int)words_t[14]);
                                            pending_t = pending_t ^ 16384;
                                        }
                                    }
                                    if ((pending_t & 32768) != 0) {
                                        if ((unsigned int)(words_t[15] >> 32) == tag_t) {
                                            int shard_t_15 = (r_2 * 16 + 15) * 32 + lane_l;
                                            sel_scores[shard_t_15] = __uint_as_float((unsigned int)words_t[15]);
                                            pending_t = pending_t ^ 32768;
                                        }
                                    }
                                    int _vote_1 = __any_sync(0xFFFFFFFF, pending_t != 0);
                                    if (_vote_1 == 0) {
                                        break;
                                    }
                                }
                            }
                            unsigned long long base_t_0 = sp4_bases[2];
                            int shards_t_1 = 0;
                            if (count_l > 1) {
                                shards_t_1 = (count_l - 1 + 4 - 1) / 4;
                            }
                            #pragma unroll 1
                            for (int r_3 = 0; r_3 < (shards_t_1 + 512 - 1) / 512; r_3++) {
                                unsigned int pending_t_1 = 0;
                                if (shards_t_1 > r_3 * 16 * 32 + lane_l) {
                                    pending_t_1 = pending_t_1 | 1;
                                }
                                if (shards_t_1 > (r_3 * 16 + 1) * 32 + lane_l) {
                                    pending_t_1 = pending_t_1 | 2;
                                }
                                if (shards_t_1 > (r_3 * 16 + 2) * 32 + lane_l) {
                                    pending_t_1 = pending_t_1 | 4;
                                }
                                if (shards_t_1 > (r_3 * 16 + 3) * 32 + lane_l) {
                                    pending_t_1 = pending_t_1 | 8;
                                }
                                if (shards_t_1 > (r_3 * 16 + 4) * 32 + lane_l) {
                                    pending_t_1 = pending_t_1 | 16;
                                }
                                if (shards_t_1 > (r_3 * 16 + 5) * 32 + lane_l) {
                                    pending_t_1 = pending_t_1 | 32;
                                }
                                if (shards_t_1 > (r_3 * 16 + 6) * 32 + lane_l) {
                                    pending_t_1 = pending_t_1 | 64;
                                }
                                if (shards_t_1 > (r_3 * 16 + 7) * 32 + lane_l) {
                                    pending_t_1 = pending_t_1 | 128;
                                }
                                if (shards_t_1 > (r_3 * 16 + 8) * 32 + lane_l) {
                                    pending_t_1 = pending_t_1 | 256;
                                }
                                if (shards_t_1 > (r_3 * 16 + 9) * 32 + lane_l) {
                                    pending_t_1 = pending_t_1 | 512;
                                }
                                if (shards_t_1 > (r_3 * 16 + 10) * 32 + lane_l) {
                                    pending_t_1 = pending_t_1 | 1024;
                                }
                                if (shards_t_1 > (r_3 * 16 + 11) * 32 + lane_l) {
                                    pending_t_1 = pending_t_1 | 2048;
                                }
                                if (shards_t_1 > (r_3 * 16 + 12) * 32 + lane_l) {
                                    pending_t_1 = pending_t_1 | 4096;
                                }
                                if (shards_t_1 > (r_3 * 16 + 13) * 32 + lane_l) {
                                    pending_t_1 = pending_t_1 | 8192;
                                }
                                if (shards_t_1 > (r_3 * 16 + 14) * 32 + lane_l) {
                                    pending_t_1 = pending_t_1 | 16384;
                                }
                                if (shards_t_1 > (r_3 * 16 + 15) * 32 + lane_l) {
                                    pending_t_1 = pending_t_1 | 32768;
                                }
                                unsigned long long words_t_1[16];
                                for (int _poll_3 = 0; _poll_3 < 1; _poll_3 += 0) {
                                    if ((pending_t_1 & 1) != 0) {
                                        int at_t_16 = row_l * stride_t + r_3 * 16 * 32 + lane_l;
                                        words_t_1[0] = reinterpret_cast<volatile unsigned long long*>(base_t_0 + (unsigned long long)at_t_16 * 8)[0];
                                    }
                                    if ((pending_t_1 & 2) != 0) {
                                        int at_t_17 = row_l * stride_t + (r_3 * 16 + 1) * 32 + lane_l;
                                        words_t_1[1] = reinterpret_cast<volatile unsigned long long*>(base_t_0 + (unsigned long long)at_t_17 * 8)[0];
                                    }
                                    if ((pending_t_1 & 4) != 0) {
                                        int at_t_18 = row_l * stride_t + (r_3 * 16 + 2) * 32 + lane_l;
                                        words_t_1[2] = reinterpret_cast<volatile unsigned long long*>(base_t_0 + (unsigned long long)at_t_18 * 8)[0];
                                    }
                                    if ((pending_t_1 & 8) != 0) {
                                        int at_t_19 = row_l * stride_t + (r_3 * 16 + 3) * 32 + lane_l;
                                        words_t_1[3] = reinterpret_cast<volatile unsigned long long*>(base_t_0 + (unsigned long long)at_t_19 * 8)[0];
                                    }
                                    if ((pending_t_1 & 16) != 0) {
                                        int at_t_20 = row_l * stride_t + (r_3 * 16 + 4) * 32 + lane_l;
                                        words_t_1[4] = reinterpret_cast<volatile unsigned long long*>(base_t_0 + (unsigned long long)at_t_20 * 8)[0];
                                    }
                                    if ((pending_t_1 & 32) != 0) {
                                        int at_t_21 = row_l * stride_t + (r_3 * 16 + 5) * 32 + lane_l;
                                        words_t_1[5] = reinterpret_cast<volatile unsigned long long*>(base_t_0 + (unsigned long long)at_t_21 * 8)[0];
                                    }
                                    if ((pending_t_1 & 64) != 0) {
                                        int at_t_22 = row_l * stride_t + (r_3 * 16 + 6) * 32 + lane_l;
                                        words_t_1[6] = reinterpret_cast<volatile unsigned long long*>(base_t_0 + (unsigned long long)at_t_22 * 8)[0];
                                    }
                                    if ((pending_t_1 & 128) != 0) {
                                        int at_t_23 = row_l * stride_t + (r_3 * 16 + 7) * 32 + lane_l;
                                        words_t_1[7] = reinterpret_cast<volatile unsigned long long*>(base_t_0 + (unsigned long long)at_t_23 * 8)[0];
                                    }
                                    if ((pending_t_1 & 256) != 0) {
                                        int at_t_24 = row_l * stride_t + (r_3 * 16 + 8) * 32 + lane_l;
                                        words_t_1[8] = reinterpret_cast<volatile unsigned long long*>(base_t_0 + (unsigned long long)at_t_24 * 8)[0];
                                    }
                                    if ((pending_t_1 & 512) != 0) {
                                        int at_t_25 = row_l * stride_t + (r_3 * 16 + 9) * 32 + lane_l;
                                        words_t_1[9] = reinterpret_cast<volatile unsigned long long*>(base_t_0 + (unsigned long long)at_t_25 * 8)[0];
                                    }
                                    if ((pending_t_1 & 1024) != 0) {
                                        int at_t_26 = row_l * stride_t + (r_3 * 16 + 10) * 32 + lane_l;
                                        words_t_1[10] = reinterpret_cast<volatile unsigned long long*>(base_t_0 + (unsigned long long)at_t_26 * 8)[0];
                                    }
                                    if ((pending_t_1 & 2048) != 0) {
                                        int at_t_27 = row_l * stride_t + (r_3 * 16 + 11) * 32 + lane_l;
                                        words_t_1[11] = reinterpret_cast<volatile unsigned long long*>(base_t_0 + (unsigned long long)at_t_27 * 8)[0];
                                    }
                                    if ((pending_t_1 & 4096) != 0) {
                                        int at_t_28 = row_l * stride_t + (r_3 * 16 + 12) * 32 + lane_l;
                                        words_t_1[12] = reinterpret_cast<volatile unsigned long long*>(base_t_0 + (unsigned long long)at_t_28 * 8)[0];
                                    }
                                    if ((pending_t_1 & 8192) != 0) {
                                        int at_t_29 = row_l * stride_t + (r_3 * 16 + 13) * 32 + lane_l;
                                        words_t_1[13] = reinterpret_cast<volatile unsigned long long*>(base_t_0 + (unsigned long long)at_t_29 * 8)[0];
                                    }
                                    if ((pending_t_1 & 16384) != 0) {
                                        int at_t_30 = row_l * stride_t + (r_3 * 16 + 14) * 32 + lane_l;
                                        words_t_1[14] = reinterpret_cast<volatile unsigned long long*>(base_t_0 + (unsigned long long)at_t_30 * 8)[0];
                                    }
                                    if ((pending_t_1 & 32768) != 0) {
                                        int at_t_31 = row_l * stride_t + (r_3 * 16 + 15) * 32 + lane_l;
                                        words_t_1[15] = reinterpret_cast<volatile unsigned long long*>(base_t_0 + (unsigned long long)at_t_31 * 8)[0];
                                    }
                                    if ((pending_t_1 & 1) != 0) {
                                        if ((unsigned int)(words_t_1[0] >> 32) == tag_t) {
                                            int shard_t_16 = r_3 * 16 * 32 + lane_l;
                                            sel_scores[quarter_s + shard_t_16] = __uint_as_float((unsigned int)words_t_1[0]);
                                            pending_t_1 = pending_t_1 ^ 1;
                                        }
                                    }
                                    if ((pending_t_1 & 2) != 0) {
                                        if ((unsigned int)(words_t_1[1] >> 32) == tag_t) {
                                            int shard_t_17 = (r_3 * 16 + 1) * 32 + lane_l;
                                            sel_scores[quarter_s + shard_t_17] = __uint_as_float((unsigned int)words_t_1[1]);
                                            pending_t_1 = pending_t_1 ^ 2;
                                        }
                                    }
                                    if ((pending_t_1 & 4) != 0) {
                                        if ((unsigned int)(words_t_1[2] >> 32) == tag_t) {
                                            int shard_t_18 = (r_3 * 16 + 2) * 32 + lane_l;
                                            sel_scores[quarter_s + shard_t_18] = __uint_as_float((unsigned int)words_t_1[2]);
                                            pending_t_1 = pending_t_1 ^ 4;
                                        }
                                    }
                                    if ((pending_t_1 & 8) != 0) {
                                        if ((unsigned int)(words_t_1[3] >> 32) == tag_t) {
                                            int shard_t_19 = (r_3 * 16 + 3) * 32 + lane_l;
                                            sel_scores[quarter_s + shard_t_19] = __uint_as_float((unsigned int)words_t_1[3]);
                                            pending_t_1 = pending_t_1 ^ 8;
                                        }
                                    }
                                    if ((pending_t_1 & 16) != 0) {
                                        if ((unsigned int)(words_t_1[4] >> 32) == tag_t) {
                                            int shard_t_20 = (r_3 * 16 + 4) * 32 + lane_l;
                                            sel_scores[quarter_s + shard_t_20] = __uint_as_float((unsigned int)words_t_1[4]);
                                            pending_t_1 = pending_t_1 ^ 16;
                                        }
                                    }
                                    if ((pending_t_1 & 32) != 0) {
                                        if ((unsigned int)(words_t_1[5] >> 32) == tag_t) {
                                            int shard_t_21 = (r_3 * 16 + 5) * 32 + lane_l;
                                            sel_scores[quarter_s + shard_t_21] = __uint_as_float((unsigned int)words_t_1[5]);
                                            pending_t_1 = pending_t_1 ^ 32;
                                        }
                                    }
                                    if ((pending_t_1 & 64) != 0) {
                                        if ((unsigned int)(words_t_1[6] >> 32) == tag_t) {
                                            int shard_t_22 = (r_3 * 16 + 6) * 32 + lane_l;
                                            sel_scores[quarter_s + shard_t_22] = __uint_as_float((unsigned int)words_t_1[6]);
                                            pending_t_1 = pending_t_1 ^ 64;
                                        }
                                    }
                                    if ((pending_t_1 & 128) != 0) {
                                        if ((unsigned int)(words_t_1[7] >> 32) == tag_t) {
                                            int shard_t_23 = (r_3 * 16 + 7) * 32 + lane_l;
                                            sel_scores[quarter_s + shard_t_23] = __uint_as_float((unsigned int)words_t_1[7]);
                                            pending_t_1 = pending_t_1 ^ 128;
                                        }
                                    }
                                    if ((pending_t_1 & 256) != 0) {
                                        if ((unsigned int)(words_t_1[8] >> 32) == tag_t) {
                                            int shard_t_24 = (r_3 * 16 + 8) * 32 + lane_l;
                                            sel_scores[quarter_s + shard_t_24] = __uint_as_float((unsigned int)words_t_1[8]);
                                            pending_t_1 = pending_t_1 ^ 256;
                                        }
                                    }
                                    if ((pending_t_1 & 512) != 0) {
                                        if ((unsigned int)(words_t_1[9] >> 32) == tag_t) {
                                            int shard_t_25 = (r_3 * 16 + 9) * 32 + lane_l;
                                            sel_scores[quarter_s + shard_t_25] = __uint_as_float((unsigned int)words_t_1[9]);
                                            pending_t_1 = pending_t_1 ^ 512;
                                        }
                                    }
                                    if ((pending_t_1 & 1024) != 0) {
                                        if ((unsigned int)(words_t_1[10] >> 32) == tag_t) {
                                            int shard_t_26 = (r_3 * 16 + 10) * 32 + lane_l;
                                            sel_scores[quarter_s + shard_t_26] = __uint_as_float((unsigned int)words_t_1[10]);
                                            pending_t_1 = pending_t_1 ^ 1024;
                                        }
                                    }
                                    if ((pending_t_1 & 2048) != 0) {
                                        if ((unsigned int)(words_t_1[11] >> 32) == tag_t) {
                                            int shard_t_27 = (r_3 * 16 + 11) * 32 + lane_l;
                                            sel_scores[quarter_s + shard_t_27] = __uint_as_float((unsigned int)words_t_1[11]);
                                            pending_t_1 = pending_t_1 ^ 2048;
                                        }
                                    }
                                    if ((pending_t_1 & 4096) != 0) {
                                        if ((unsigned int)(words_t_1[12] >> 32) == tag_t) {
                                            int shard_t_28 = (r_3 * 16 + 12) * 32 + lane_l;
                                            sel_scores[quarter_s + shard_t_28] = __uint_as_float((unsigned int)words_t_1[12]);
                                            pending_t_1 = pending_t_1 ^ 4096;
                                        }
                                    }
                                    if ((pending_t_1 & 8192) != 0) {
                                        if ((unsigned int)(words_t_1[13] >> 32) == tag_t) {
                                            int shard_t_29 = (r_3 * 16 + 13) * 32 + lane_l;
                                            sel_scores[quarter_s + shard_t_29] = __uint_as_float((unsigned int)words_t_1[13]);
                                            pending_t_1 = pending_t_1 ^ 8192;
                                        }
                                    }
                                    if ((pending_t_1 & 16384) != 0) {
                                        if ((unsigned int)(words_t_1[14] >> 32) == tag_t) {
                                            int shard_t_30 = (r_3 * 16 + 14) * 32 + lane_l;
                                            sel_scores[quarter_s + shard_t_30] = __uint_as_float((unsigned int)words_t_1[14]);
                                            pending_t_1 = pending_t_1 ^ 16384;
                                        }
                                    }
                                    if ((pending_t_1 & 32768) != 0) {
                                        if ((unsigned int)(words_t_1[15] >> 32) == tag_t) {
                                            int shard_t_31 = (r_3 * 16 + 15) * 32 + lane_l;
                                            sel_scores[quarter_s + shard_t_31] = __uint_as_float((unsigned int)words_t_1[15]);
                                            pending_t_1 = pending_t_1 ^ 32768;
                                        }
                                    }
                                    int _vote_2 = __any_sync(0xFFFFFFFF, pending_t_1 != 0);
                                    if (_vote_2 == 0) {
                                        break;
                                    }
                                }
                            }
                            unsigned long long base_t_2 = sp4_bases[3];
                            int shards_t_3 = 0;
                            if (count_l > 2) {
                                shards_t_3 = (count_l - 2 + 4 - 1) / 4;
                            }
                            #pragma unroll 1
                            for (int r_4 = 0; r_4 < (shards_t_3 + 512 - 1) / 512; r_4++) {
                                unsigned int pending_t_2 = 0;
                                if (shards_t_3 > r_4 * 16 * 32 + lane_l) {
                                    pending_t_2 = pending_t_2 | 1;
                                }
                                if (shards_t_3 > (r_4 * 16 + 1) * 32 + lane_l) {
                                    pending_t_2 = pending_t_2 | 2;
                                }
                                if (shards_t_3 > (r_4 * 16 + 2) * 32 + lane_l) {
                                    pending_t_2 = pending_t_2 | 4;
                                }
                                if (shards_t_3 > (r_4 * 16 + 3) * 32 + lane_l) {
                                    pending_t_2 = pending_t_2 | 8;
                                }
                                if (shards_t_3 > (r_4 * 16 + 4) * 32 + lane_l) {
                                    pending_t_2 = pending_t_2 | 16;
                                }
                                if (shards_t_3 > (r_4 * 16 + 5) * 32 + lane_l) {
                                    pending_t_2 = pending_t_2 | 32;
                                }
                                if (shards_t_3 > (r_4 * 16 + 6) * 32 + lane_l) {
                                    pending_t_2 = pending_t_2 | 64;
                                }
                                if (shards_t_3 > (r_4 * 16 + 7) * 32 + lane_l) {
                                    pending_t_2 = pending_t_2 | 128;
                                }
                                if (shards_t_3 > (r_4 * 16 + 8) * 32 + lane_l) {
                                    pending_t_2 = pending_t_2 | 256;
                                }
                                if (shards_t_3 > (r_4 * 16 + 9) * 32 + lane_l) {
                                    pending_t_2 = pending_t_2 | 512;
                                }
                                if (shards_t_3 > (r_4 * 16 + 10) * 32 + lane_l) {
                                    pending_t_2 = pending_t_2 | 1024;
                                }
                                if (shards_t_3 > (r_4 * 16 + 11) * 32 + lane_l) {
                                    pending_t_2 = pending_t_2 | 2048;
                                }
                                if (shards_t_3 > (r_4 * 16 + 12) * 32 + lane_l) {
                                    pending_t_2 = pending_t_2 | 4096;
                                }
                                if (shards_t_3 > (r_4 * 16 + 13) * 32 + lane_l) {
                                    pending_t_2 = pending_t_2 | 8192;
                                }
                                if (shards_t_3 > (r_4 * 16 + 14) * 32 + lane_l) {
                                    pending_t_2 = pending_t_2 | 16384;
                                }
                                if (shards_t_3 > (r_4 * 16 + 15) * 32 + lane_l) {
                                    pending_t_2 = pending_t_2 | 32768;
                                }
                                unsigned long long words_t_2[16];
                                for (int _poll_4 = 0; _poll_4 < 1; _poll_4 += 0) {
                                    if ((pending_t_2 & 1) != 0) {
                                        int at_t_32 = row_l * stride_t + r_4 * 16 * 32 + lane_l;
                                        words_t_2[0] = reinterpret_cast<volatile unsigned long long*>(base_t_2 + (unsigned long long)at_t_32 * 8)[0];
                                    }
                                    if ((pending_t_2 & 2) != 0) {
                                        int at_t_33 = row_l * stride_t + (r_4 * 16 + 1) * 32 + lane_l;
                                        words_t_2[1] = reinterpret_cast<volatile unsigned long long*>(base_t_2 + (unsigned long long)at_t_33 * 8)[0];
                                    }
                                    if ((pending_t_2 & 4) != 0) {
                                        int at_t_34 = row_l * stride_t + (r_4 * 16 + 2) * 32 + lane_l;
                                        words_t_2[2] = reinterpret_cast<volatile unsigned long long*>(base_t_2 + (unsigned long long)at_t_34 * 8)[0];
                                    }
                                    if ((pending_t_2 & 8) != 0) {
                                        int at_t_35 = row_l * stride_t + (r_4 * 16 + 3) * 32 + lane_l;
                                        words_t_2[3] = reinterpret_cast<volatile unsigned long long*>(base_t_2 + (unsigned long long)at_t_35 * 8)[0];
                                    }
                                    if ((pending_t_2 & 16) != 0) {
                                        int at_t_36 = row_l * stride_t + (r_4 * 16 + 4) * 32 + lane_l;
                                        words_t_2[4] = reinterpret_cast<volatile unsigned long long*>(base_t_2 + (unsigned long long)at_t_36 * 8)[0];
                                    }
                                    if ((pending_t_2 & 32) != 0) {
                                        int at_t_37 = row_l * stride_t + (r_4 * 16 + 5) * 32 + lane_l;
                                        words_t_2[5] = reinterpret_cast<volatile unsigned long long*>(base_t_2 + (unsigned long long)at_t_37 * 8)[0];
                                    }
                                    if ((pending_t_2 & 64) != 0) {
                                        int at_t_38 = row_l * stride_t + (r_4 * 16 + 6) * 32 + lane_l;
                                        words_t_2[6] = reinterpret_cast<volatile unsigned long long*>(base_t_2 + (unsigned long long)at_t_38 * 8)[0];
                                    }
                                    if ((pending_t_2 & 128) != 0) {
                                        int at_t_39 = row_l * stride_t + (r_4 * 16 + 7) * 32 + lane_l;
                                        words_t_2[7] = reinterpret_cast<volatile unsigned long long*>(base_t_2 + (unsigned long long)at_t_39 * 8)[0];
                                    }
                                    if ((pending_t_2 & 256) != 0) {
                                        int at_t_40 = row_l * stride_t + (r_4 * 16 + 8) * 32 + lane_l;
                                        words_t_2[8] = reinterpret_cast<volatile unsigned long long*>(base_t_2 + (unsigned long long)at_t_40 * 8)[0];
                                    }
                                    if ((pending_t_2 & 512) != 0) {
                                        int at_t_41 = row_l * stride_t + (r_4 * 16 + 9) * 32 + lane_l;
                                        words_t_2[9] = reinterpret_cast<volatile unsigned long long*>(base_t_2 + (unsigned long long)at_t_41 * 8)[0];
                                    }
                                    if ((pending_t_2 & 1024) != 0) {
                                        int at_t_42 = row_l * stride_t + (r_4 * 16 + 10) * 32 + lane_l;
                                        words_t_2[10] = reinterpret_cast<volatile unsigned long long*>(base_t_2 + (unsigned long long)at_t_42 * 8)[0];
                                    }
                                    if ((pending_t_2 & 2048) != 0) {
                                        int at_t_43 = row_l * stride_t + (r_4 * 16 + 11) * 32 + lane_l;
                                        words_t_2[11] = reinterpret_cast<volatile unsigned long long*>(base_t_2 + (unsigned long long)at_t_43 * 8)[0];
                                    }
                                    if ((pending_t_2 & 4096) != 0) {
                                        int at_t_44 = row_l * stride_t + (r_4 * 16 + 12) * 32 + lane_l;
                                        words_t_2[12] = reinterpret_cast<volatile unsigned long long*>(base_t_2 + (unsigned long long)at_t_44 * 8)[0];
                                    }
                                    if ((pending_t_2 & 8192) != 0) {
                                        int at_t_45 = row_l * stride_t + (r_4 * 16 + 13) * 32 + lane_l;
                                        words_t_2[13] = reinterpret_cast<volatile unsigned long long*>(base_t_2 + (unsigned long long)at_t_45 * 8)[0];
                                    }
                                    if ((pending_t_2 & 16384) != 0) {
                                        int at_t_46 = row_l * stride_t + (r_4 * 16 + 14) * 32 + lane_l;
                                        words_t_2[14] = reinterpret_cast<volatile unsigned long long*>(base_t_2 + (unsigned long long)at_t_46 * 8)[0];
                                    }
                                    if ((pending_t_2 & 32768) != 0) {
                                        int at_t_47 = row_l * stride_t + (r_4 * 16 + 15) * 32 + lane_l;
                                        words_t_2[15] = reinterpret_cast<volatile unsigned long long*>(base_t_2 + (unsigned long long)at_t_47 * 8)[0];
                                    }
                                    if ((pending_t_2 & 1) != 0) {
                                        if ((unsigned int)(words_t_2[0] >> 32) == tag_t) {
                                            int shard_t_32 = r_4 * 16 * 32 + lane_l;
                                            sel_scores[2 * quarter_s + shard_t_32] = __uint_as_float((unsigned int)words_t_2[0]);
                                            pending_t_2 = pending_t_2 ^ 1;
                                        }
                                    }
                                    if ((pending_t_2 & 2) != 0) {
                                        if ((unsigned int)(words_t_2[1] >> 32) == tag_t) {
                                            int shard_t_33 = (r_4 * 16 + 1) * 32 + lane_l;
                                            sel_scores[2 * quarter_s + shard_t_33] = __uint_as_float((unsigned int)words_t_2[1]);
                                            pending_t_2 = pending_t_2 ^ 2;
                                        }
                                    }
                                    if ((pending_t_2 & 4) != 0) {
                                        if ((unsigned int)(words_t_2[2] >> 32) == tag_t) {
                                            int shard_t_34 = (r_4 * 16 + 2) * 32 + lane_l;
                                            sel_scores[2 * quarter_s + shard_t_34] = __uint_as_float((unsigned int)words_t_2[2]);
                                            pending_t_2 = pending_t_2 ^ 4;
                                        }
                                    }
                                    if ((pending_t_2 & 8) != 0) {
                                        if ((unsigned int)(words_t_2[3] >> 32) == tag_t) {
                                            int shard_t_35 = (r_4 * 16 + 3) * 32 + lane_l;
                                            sel_scores[2 * quarter_s + shard_t_35] = __uint_as_float((unsigned int)words_t_2[3]);
                                            pending_t_2 = pending_t_2 ^ 8;
                                        }
                                    }
                                    if ((pending_t_2 & 16) != 0) {
                                        if ((unsigned int)(words_t_2[4] >> 32) == tag_t) {
                                            int shard_t_36 = (r_4 * 16 + 4) * 32 + lane_l;
                                            sel_scores[2 * quarter_s + shard_t_36] = __uint_as_float((unsigned int)words_t_2[4]);
                                            pending_t_2 = pending_t_2 ^ 16;
                                        }
                                    }
                                    if ((pending_t_2 & 32) != 0) {
                                        if ((unsigned int)(words_t_2[5] >> 32) == tag_t) {
                                            int shard_t_37 = (r_4 * 16 + 5) * 32 + lane_l;
                                            sel_scores[2 * quarter_s + shard_t_37] = __uint_as_float((unsigned int)words_t_2[5]);
                                            pending_t_2 = pending_t_2 ^ 32;
                                        }
                                    }
                                    if ((pending_t_2 & 64) != 0) {
                                        if ((unsigned int)(words_t_2[6] >> 32) == tag_t) {
                                            int shard_t_38 = (r_4 * 16 + 6) * 32 + lane_l;
                                            sel_scores[2 * quarter_s + shard_t_38] = __uint_as_float((unsigned int)words_t_2[6]);
                                            pending_t_2 = pending_t_2 ^ 64;
                                        }
                                    }
                                    if ((pending_t_2 & 128) != 0) {
                                        if ((unsigned int)(words_t_2[7] >> 32) == tag_t) {
                                            int shard_t_39 = (r_4 * 16 + 7) * 32 + lane_l;
                                            sel_scores[2 * quarter_s + shard_t_39] = __uint_as_float((unsigned int)words_t_2[7]);
                                            pending_t_2 = pending_t_2 ^ 128;
                                        }
                                    }
                                    if ((pending_t_2 & 256) != 0) {
                                        if ((unsigned int)(words_t_2[8] >> 32) == tag_t) {
                                            int shard_t_40 = (r_4 * 16 + 8) * 32 + lane_l;
                                            sel_scores[2 * quarter_s + shard_t_40] = __uint_as_float((unsigned int)words_t_2[8]);
                                            pending_t_2 = pending_t_2 ^ 256;
                                        }
                                    }
                                    if ((pending_t_2 & 512) != 0) {
                                        if ((unsigned int)(words_t_2[9] >> 32) == tag_t) {
                                            int shard_t_41 = (r_4 * 16 + 9) * 32 + lane_l;
                                            sel_scores[2 * quarter_s + shard_t_41] = __uint_as_float((unsigned int)words_t_2[9]);
                                            pending_t_2 = pending_t_2 ^ 512;
                                        }
                                    }
                                    if ((pending_t_2 & 1024) != 0) {
                                        if ((unsigned int)(words_t_2[10] >> 32) == tag_t) {
                                            int shard_t_42 = (r_4 * 16 + 10) * 32 + lane_l;
                                            sel_scores[2 * quarter_s + shard_t_42] = __uint_as_float((unsigned int)words_t_2[10]);
                                            pending_t_2 = pending_t_2 ^ 1024;
                                        }
                                    }
                                    if ((pending_t_2 & 2048) != 0) {
                                        if ((unsigned int)(words_t_2[11] >> 32) == tag_t) {
                                            int shard_t_43 = (r_4 * 16 + 11) * 32 + lane_l;
                                            sel_scores[2 * quarter_s + shard_t_43] = __uint_as_float((unsigned int)words_t_2[11]);
                                            pending_t_2 = pending_t_2 ^ 2048;
                                        }
                                    }
                                    if ((pending_t_2 & 4096) != 0) {
                                        if ((unsigned int)(words_t_2[12] >> 32) == tag_t) {
                                            int shard_t_44 = (r_4 * 16 + 12) * 32 + lane_l;
                                            sel_scores[2 * quarter_s + shard_t_44] = __uint_as_float((unsigned int)words_t_2[12]);
                                            pending_t_2 = pending_t_2 ^ 4096;
                                        }
                                    }
                                    if ((pending_t_2 & 8192) != 0) {
                                        if ((unsigned int)(words_t_2[13] >> 32) == tag_t) {
                                            int shard_t_45 = (r_4 * 16 + 13) * 32 + lane_l;
                                            sel_scores[2 * quarter_s + shard_t_45] = __uint_as_float((unsigned int)words_t_2[13]);
                                            pending_t_2 = pending_t_2 ^ 8192;
                                        }
                                    }
                                    if ((pending_t_2 & 16384) != 0) {
                                        if ((unsigned int)(words_t_2[14] >> 32) == tag_t) {
                                            int shard_t_46 = (r_4 * 16 + 14) * 32 + lane_l;
                                            sel_scores[2 * quarter_s + shard_t_46] = __uint_as_float((unsigned int)words_t_2[14]);
                                            pending_t_2 = pending_t_2 ^ 16384;
                                        }
                                    }
                                    if ((pending_t_2 & 32768) != 0) {
                                        if ((unsigned int)(words_t_2[15] >> 32) == tag_t) {
                                            int shard_t_47 = (r_4 * 16 + 15) * 32 + lane_l;
                                            sel_scores[2 * quarter_s + shard_t_47] = __uint_as_float((unsigned int)words_t_2[15]);
                                            pending_t_2 = pending_t_2 ^ 32768;
                                        }
                                    }
                                    int _vote_3 = __any_sync(0xFFFFFFFF, pending_t_2 != 0);
                                    if (_vote_3 == 0) {
                                        break;
                                    }
                                }
                            }
                            unsigned long long base_t_4 = sp4_bases[4];
                            int shards_t_5 = 0;
                            if (count_l > 3) {
                                shards_t_5 = (count_l - 3 + 4 - 1) / 4;
                            }
                            #pragma unroll 1
                            for (int r_5 = 0; r_5 < (shards_t_5 + 512 - 1) / 512; r_5++) {
                                unsigned int pending_t_3 = 0;
                                if (shards_t_5 > r_5 * 16 * 32 + lane_l) {
                                    pending_t_3 = pending_t_3 | 1;
                                }
                                if (shards_t_5 > (r_5 * 16 + 1) * 32 + lane_l) {
                                    pending_t_3 = pending_t_3 | 2;
                                }
                                if (shards_t_5 > (r_5 * 16 + 2) * 32 + lane_l) {
                                    pending_t_3 = pending_t_3 | 4;
                                }
                                if (shards_t_5 > (r_5 * 16 + 3) * 32 + lane_l) {
                                    pending_t_3 = pending_t_3 | 8;
                                }
                                if (shards_t_5 > (r_5 * 16 + 4) * 32 + lane_l) {
                                    pending_t_3 = pending_t_3 | 16;
                                }
                                if (shards_t_5 > (r_5 * 16 + 5) * 32 + lane_l) {
                                    pending_t_3 = pending_t_3 | 32;
                                }
                                if (shards_t_5 > (r_5 * 16 + 6) * 32 + lane_l) {
                                    pending_t_3 = pending_t_3 | 64;
                                }
                                if (shards_t_5 > (r_5 * 16 + 7) * 32 + lane_l) {
                                    pending_t_3 = pending_t_3 | 128;
                                }
                                if (shards_t_5 > (r_5 * 16 + 8) * 32 + lane_l) {
                                    pending_t_3 = pending_t_3 | 256;
                                }
                                if (shards_t_5 > (r_5 * 16 + 9) * 32 + lane_l) {
                                    pending_t_3 = pending_t_3 | 512;
                                }
                                if (shards_t_5 > (r_5 * 16 + 10) * 32 + lane_l) {
                                    pending_t_3 = pending_t_3 | 1024;
                                }
                                if (shards_t_5 > (r_5 * 16 + 11) * 32 + lane_l) {
                                    pending_t_3 = pending_t_3 | 2048;
                                }
                                if (shards_t_5 > (r_5 * 16 + 12) * 32 + lane_l) {
                                    pending_t_3 = pending_t_3 | 4096;
                                }
                                if (shards_t_5 > (r_5 * 16 + 13) * 32 + lane_l) {
                                    pending_t_3 = pending_t_3 | 8192;
                                }
                                if (shards_t_5 > (r_5 * 16 + 14) * 32 + lane_l) {
                                    pending_t_3 = pending_t_3 | 16384;
                                }
                                if (shards_t_5 > (r_5 * 16 + 15) * 32 + lane_l) {
                                    pending_t_3 = pending_t_3 | 32768;
                                }
                                unsigned long long words_t_3[16];
                                for (int _poll_5 = 0; _poll_5 < 1; _poll_5 += 0) {
                                    if ((pending_t_3 & 1) != 0) {
                                        int at_t_48 = row_l * stride_t + r_5 * 16 * 32 + lane_l;
                                        words_t_3[0] = reinterpret_cast<volatile unsigned long long*>(base_t_4 + (unsigned long long)at_t_48 * 8)[0];
                                    }
                                    if ((pending_t_3 & 2) != 0) {
                                        int at_t_49 = row_l * stride_t + (r_5 * 16 + 1) * 32 + lane_l;
                                        words_t_3[1] = reinterpret_cast<volatile unsigned long long*>(base_t_4 + (unsigned long long)at_t_49 * 8)[0];
                                    }
                                    if ((pending_t_3 & 4) != 0) {
                                        int at_t_50 = row_l * stride_t + (r_5 * 16 + 2) * 32 + lane_l;
                                        words_t_3[2] = reinterpret_cast<volatile unsigned long long*>(base_t_4 + (unsigned long long)at_t_50 * 8)[0];
                                    }
                                    if ((pending_t_3 & 8) != 0) {
                                        int at_t_51 = row_l * stride_t + (r_5 * 16 + 3) * 32 + lane_l;
                                        words_t_3[3] = reinterpret_cast<volatile unsigned long long*>(base_t_4 + (unsigned long long)at_t_51 * 8)[0];
                                    }
                                    if ((pending_t_3 & 16) != 0) {
                                        int at_t_52 = row_l * stride_t + (r_5 * 16 + 4) * 32 + lane_l;
                                        words_t_3[4] = reinterpret_cast<volatile unsigned long long*>(base_t_4 + (unsigned long long)at_t_52 * 8)[0];
                                    }
                                    if ((pending_t_3 & 32) != 0) {
                                        int at_t_53 = row_l * stride_t + (r_5 * 16 + 5) * 32 + lane_l;
                                        words_t_3[5] = reinterpret_cast<volatile unsigned long long*>(base_t_4 + (unsigned long long)at_t_53 * 8)[0];
                                    }
                                    if ((pending_t_3 & 64) != 0) {
                                        int at_t_54 = row_l * stride_t + (r_5 * 16 + 6) * 32 + lane_l;
                                        words_t_3[6] = reinterpret_cast<volatile unsigned long long*>(base_t_4 + (unsigned long long)at_t_54 * 8)[0];
                                    }
                                    if ((pending_t_3 & 128) != 0) {
                                        int at_t_55 = row_l * stride_t + (r_5 * 16 + 7) * 32 + lane_l;
                                        words_t_3[7] = reinterpret_cast<volatile unsigned long long*>(base_t_4 + (unsigned long long)at_t_55 * 8)[0];
                                    }
                                    if ((pending_t_3 & 256) != 0) {
                                        int at_t_56 = row_l * stride_t + (r_5 * 16 + 8) * 32 + lane_l;
                                        words_t_3[8] = reinterpret_cast<volatile unsigned long long*>(base_t_4 + (unsigned long long)at_t_56 * 8)[0];
                                    }
                                    if ((pending_t_3 & 512) != 0) {
                                        int at_t_57 = row_l * stride_t + (r_5 * 16 + 9) * 32 + lane_l;
                                        words_t_3[9] = reinterpret_cast<volatile unsigned long long*>(base_t_4 + (unsigned long long)at_t_57 * 8)[0];
                                    }
                                    if ((pending_t_3 & 1024) != 0) {
                                        int at_t_58 = row_l * stride_t + (r_5 * 16 + 10) * 32 + lane_l;
                                        words_t_3[10] = reinterpret_cast<volatile unsigned long long*>(base_t_4 + (unsigned long long)at_t_58 * 8)[0];
                                    }
                                    if ((pending_t_3 & 2048) != 0) {
                                        int at_t_59 = row_l * stride_t + (r_5 * 16 + 11) * 32 + lane_l;
                                        words_t_3[11] = reinterpret_cast<volatile unsigned long long*>(base_t_4 + (unsigned long long)at_t_59 * 8)[0];
                                    }
                                    if ((pending_t_3 & 4096) != 0) {
                                        int at_t_60 = row_l * stride_t + (r_5 * 16 + 12) * 32 + lane_l;
                                        words_t_3[12] = reinterpret_cast<volatile unsigned long long*>(base_t_4 + (unsigned long long)at_t_60 * 8)[0];
                                    }
                                    if ((pending_t_3 & 8192) != 0) {
                                        int at_t_61 = row_l * stride_t + (r_5 * 16 + 13) * 32 + lane_l;
                                        words_t_3[13] = reinterpret_cast<volatile unsigned long long*>(base_t_4 + (unsigned long long)at_t_61 * 8)[0];
                                    }
                                    if ((pending_t_3 & 16384) != 0) {
                                        int at_t_62 = row_l * stride_t + (r_5 * 16 + 14) * 32 + lane_l;
                                        words_t_3[14] = reinterpret_cast<volatile unsigned long long*>(base_t_4 + (unsigned long long)at_t_62 * 8)[0];
                                    }
                                    if ((pending_t_3 & 32768) != 0) {
                                        int at_t_63 = row_l * stride_t + (r_5 * 16 + 15) * 32 + lane_l;
                                        words_t_3[15] = reinterpret_cast<volatile unsigned long long*>(base_t_4 + (unsigned long long)at_t_63 * 8)[0];
                                    }
                                    if ((pending_t_3 & 1) != 0) {
                                        if ((unsigned int)(words_t_3[0] >> 32) == tag_t) {
                                            int shard_t_48 = r_5 * 16 * 32 + lane_l;
                                            sel_scores[3 * quarter_s + shard_t_48] = __uint_as_float((unsigned int)words_t_3[0]);
                                            pending_t_3 = pending_t_3 ^ 1;
                                        }
                                    }
                                    if ((pending_t_3 & 2) != 0) {
                                        if ((unsigned int)(words_t_3[1] >> 32) == tag_t) {
                                            int shard_t_49 = (r_5 * 16 + 1) * 32 + lane_l;
                                            sel_scores[3 * quarter_s + shard_t_49] = __uint_as_float((unsigned int)words_t_3[1]);
                                            pending_t_3 = pending_t_3 ^ 2;
                                        }
                                    }
                                    if ((pending_t_3 & 4) != 0) {
                                        if ((unsigned int)(words_t_3[2] >> 32) == tag_t) {
                                            int shard_t_50 = (r_5 * 16 + 2) * 32 + lane_l;
                                            sel_scores[3 * quarter_s + shard_t_50] = __uint_as_float((unsigned int)words_t_3[2]);
                                            pending_t_3 = pending_t_3 ^ 4;
                                        }
                                    }
                                    if ((pending_t_3 & 8) != 0) {
                                        if ((unsigned int)(words_t_3[3] >> 32) == tag_t) {
                                            int shard_t_51 = (r_5 * 16 + 3) * 32 + lane_l;
                                            sel_scores[3 * quarter_s + shard_t_51] = __uint_as_float((unsigned int)words_t_3[3]);
                                            pending_t_3 = pending_t_3 ^ 8;
                                        }
                                    }
                                    if ((pending_t_3 & 16) != 0) {
                                        if ((unsigned int)(words_t_3[4] >> 32) == tag_t) {
                                            int shard_t_52 = (r_5 * 16 + 4) * 32 + lane_l;
                                            sel_scores[3 * quarter_s + shard_t_52] = __uint_as_float((unsigned int)words_t_3[4]);
                                            pending_t_3 = pending_t_3 ^ 16;
                                        }
                                    }
                                    if ((pending_t_3 & 32) != 0) {
                                        if ((unsigned int)(words_t_3[5] >> 32) == tag_t) {
                                            int shard_t_53 = (r_5 * 16 + 5) * 32 + lane_l;
                                            sel_scores[3 * quarter_s + shard_t_53] = __uint_as_float((unsigned int)words_t_3[5]);
                                            pending_t_3 = pending_t_3 ^ 32;
                                        }
                                    }
                                    if ((pending_t_3 & 64) != 0) {
                                        if ((unsigned int)(words_t_3[6] >> 32) == tag_t) {
                                            int shard_t_54 = (r_5 * 16 + 6) * 32 + lane_l;
                                            sel_scores[3 * quarter_s + shard_t_54] = __uint_as_float((unsigned int)words_t_3[6]);
                                            pending_t_3 = pending_t_3 ^ 64;
                                        }
                                    }
                                    if ((pending_t_3 & 128) != 0) {
                                        if ((unsigned int)(words_t_3[7] >> 32) == tag_t) {
                                            int shard_t_55 = (r_5 * 16 + 7) * 32 + lane_l;
                                            sel_scores[3 * quarter_s + shard_t_55] = __uint_as_float((unsigned int)words_t_3[7]);
                                            pending_t_3 = pending_t_3 ^ 128;
                                        }
                                    }
                                    if ((pending_t_3 & 256) != 0) {
                                        if ((unsigned int)(words_t_3[8] >> 32) == tag_t) {
                                            int shard_t_56 = (r_5 * 16 + 8) * 32 + lane_l;
                                            sel_scores[3 * quarter_s + shard_t_56] = __uint_as_float((unsigned int)words_t_3[8]);
                                            pending_t_3 = pending_t_3 ^ 256;
                                        }
                                    }
                                    if ((pending_t_3 & 512) != 0) {
                                        if ((unsigned int)(words_t_3[9] >> 32) == tag_t) {
                                            int shard_t_57 = (r_5 * 16 + 9) * 32 + lane_l;
                                            sel_scores[3 * quarter_s + shard_t_57] = __uint_as_float((unsigned int)words_t_3[9]);
                                            pending_t_3 = pending_t_3 ^ 512;
                                        }
                                    }
                                    if ((pending_t_3 & 1024) != 0) {
                                        if ((unsigned int)(words_t_3[10] >> 32) == tag_t) {
                                            int shard_t_58 = (r_5 * 16 + 10) * 32 + lane_l;
                                            sel_scores[3 * quarter_s + shard_t_58] = __uint_as_float((unsigned int)words_t_3[10]);
                                            pending_t_3 = pending_t_3 ^ 1024;
                                        }
                                    }
                                    if ((pending_t_3 & 2048) != 0) {
                                        if ((unsigned int)(words_t_3[11] >> 32) == tag_t) {
                                            int shard_t_59 = (r_5 * 16 + 11) * 32 + lane_l;
                                            sel_scores[3 * quarter_s + shard_t_59] = __uint_as_float((unsigned int)words_t_3[11]);
                                            pending_t_3 = pending_t_3 ^ 2048;
                                        }
                                    }
                                    if ((pending_t_3 & 4096) != 0) {
                                        if ((unsigned int)(words_t_3[12] >> 32) == tag_t) {
                                            int shard_t_60 = (r_5 * 16 + 12) * 32 + lane_l;
                                            sel_scores[3 * quarter_s + shard_t_60] = __uint_as_float((unsigned int)words_t_3[12]);
                                            pending_t_3 = pending_t_3 ^ 4096;
                                        }
                                    }
                                    if ((pending_t_3 & 8192) != 0) {
                                        if ((unsigned int)(words_t_3[13] >> 32) == tag_t) {
                                            int shard_t_61 = (r_5 * 16 + 13) * 32 + lane_l;
                                            sel_scores[3 * quarter_s + shard_t_61] = __uint_as_float((unsigned int)words_t_3[13]);
                                            pending_t_3 = pending_t_3 ^ 8192;
                                        }
                                    }
                                    if ((pending_t_3 & 16384) != 0) {
                                        if ((unsigned int)(words_t_3[14] >> 32) == tag_t) {
                                            int shard_t_62 = (r_5 * 16 + 14) * 32 + lane_l;
                                            sel_scores[3 * quarter_s + shard_t_62] = __uint_as_float((unsigned int)words_t_3[14]);
                                            pending_t_3 = pending_t_3 ^ 16384;
                                        }
                                    }
                                    if ((pending_t_3 & 32768) != 0) {
                                        if ((unsigned int)(words_t_3[15] >> 32) == tag_t) {
                                            int shard_t_63 = (r_5 * 16 + 15) * 32 + lane_l;
                                            sel_scores[3 * quarter_s + shard_t_63] = __uint_as_float((unsigned int)words_t_3[15]);
                                            pending_t_3 = pending_t_3 ^ 32768;
                                        }
                                    }
                                    int _vote_4 = __any_sync(0xFFFFFFFF, pending_t_3 != 0);
                                    if (_vote_4 == 0) {
                                        break;
                                    }
                                }
                            }
                            __syncwarp();
                            int words_2 = (count_l + 1023) / 1024;
                            unsigned int mine2 = 0;
                            #pragma unroll 1
                            for (int w_2 = 0; w_2 < words_2; w_2++) {
                                float vals[32];
                                vals[0] = 0.0f;
                                int index_b = w_2 * 32 * 32 + lane_l;
                                if (index_b < count_l) {
                                    float value_t = sel_scores[index_b % 4 * quarter_s + index_b / 4];
                                    vals[0] = value_t;
                                }
                                vals[1] = 0.0f;
                                int index_b_0 = (w_2 * 32 + 1) * 32 + lane_l;
                                if (index_b_0 < count_l) {
                                    float value_t_1 = sel_scores[index_b_0 % 4 * quarter_s + index_b_0 / 4];
                                    vals[1] = value_t_1;
                                }
                                vals[2] = 0.0f;
                                int index_b_1 = (w_2 * 32 + 2) * 32 + lane_l;
                                if (index_b_1 < count_l) {
                                    float value_t_2 = sel_scores[index_b_1 % 4 * quarter_s + index_b_1 / 4];
                                    vals[2] = value_t_2;
                                }
                                vals[3] = 0.0f;
                                int index_b_2 = (w_2 * 32 + 3) * 32 + lane_l;
                                if (index_b_2 < count_l) {
                                    float value_t_3 = sel_scores[index_b_2 % 4 * quarter_s + index_b_2 / 4];
                                    vals[3] = value_t_3;
                                }
                                vals[4] = 0.0f;
                                int index_b_3 = (w_2 * 32 + 4) * 32 + lane_l;
                                if (index_b_3 < count_l) {
                                    float value_t_4 = sel_scores[index_b_3 % 4 * quarter_s + index_b_3 / 4];
                                    vals[4] = value_t_4;
                                }
                                vals[5] = 0.0f;
                                int index_b_4 = (w_2 * 32 + 5) * 32 + lane_l;
                                if (index_b_4 < count_l) {
                                    float value_t_5 = sel_scores[index_b_4 % 4 * quarter_s + index_b_4 / 4];
                                    vals[5] = value_t_5;
                                }
                                vals[6] = 0.0f;
                                int index_b_5 = (w_2 * 32 + 6) * 32 + lane_l;
                                if (index_b_5 < count_l) {
                                    float value_t_6 = sel_scores[index_b_5 % 4 * quarter_s + index_b_5 / 4];
                                    vals[6] = value_t_6;
                                }
                                vals[7] = 0.0f;
                                int index_b_6 = (w_2 * 32 + 7) * 32 + lane_l;
                                if (index_b_6 < count_l) {
                                    float value_t_7 = sel_scores[index_b_6 % 4 * quarter_s + index_b_6 / 4];
                                    vals[7] = value_t_7;
                                }
                                vals[8] = 0.0f;
                                int index_b_7 = (w_2 * 32 + 8) * 32 + lane_l;
                                if (index_b_7 < count_l) {
                                    float value_t_8 = sel_scores[index_b_7 % 4 * quarter_s + index_b_7 / 4];
                                    vals[8] = value_t_8;
                                }
                                vals[9] = 0.0f;
                                int index_b_8 = (w_2 * 32 + 9) * 32 + lane_l;
                                if (index_b_8 < count_l) {
                                    float value_t_9 = sel_scores[index_b_8 % 4 * quarter_s + index_b_8 / 4];
                                    vals[9] = value_t_9;
                                }
                                vals[10] = 0.0f;
                                int index_b_9 = (w_2 * 32 + 10) * 32 + lane_l;
                                if (index_b_9 < count_l) {
                                    float value_t_10 = sel_scores[index_b_9 % 4 * quarter_s + index_b_9 / 4];
                                    vals[10] = value_t_10;
                                }
                                vals[11] = 0.0f;
                                int index_b_10 = (w_2 * 32 + 11) * 32 + lane_l;
                                if (index_b_10 < count_l) {
                                    float value_t_11 = sel_scores[index_b_10 % 4 * quarter_s + index_b_10 / 4];
                                    vals[11] = value_t_11;
                                }
                                vals[12] = 0.0f;
                                int index_b_11 = (w_2 * 32 + 12) * 32 + lane_l;
                                if (index_b_11 < count_l) {
                                    float value_t_12 = sel_scores[index_b_11 % 4 * quarter_s + index_b_11 / 4];
                                    vals[12] = value_t_12;
                                }
                                vals[13] = 0.0f;
                                int index_b_12 = (w_2 * 32 + 13) * 32 + lane_l;
                                if (index_b_12 < count_l) {
                                    float value_t_13 = sel_scores[index_b_12 % 4 * quarter_s + index_b_12 / 4];
                                    vals[13] = value_t_13;
                                }
                                vals[14] = 0.0f;
                                int index_b_13 = (w_2 * 32 + 14) * 32 + lane_l;
                                if (index_b_13 < count_l) {
                                    float value_t_14 = sel_scores[index_b_13 % 4 * quarter_s + index_b_13 / 4];
                                    vals[14] = value_t_14;
                                }
                                vals[15] = 0.0f;
                                int index_b_14 = (w_2 * 32 + 15) * 32 + lane_l;
                                if (index_b_14 < count_l) {
                                    float value_t_15 = sel_scores[index_b_14 % 4 * quarter_s + index_b_14 / 4];
                                    vals[15] = value_t_15;
                                }
                                vals[16] = 0.0f;
                                int index_b_15 = (w_2 * 32 + 16) * 32 + lane_l;
                                if (index_b_15 < count_l) {
                                    float value_t_16 = sel_scores[index_b_15 % 4 * quarter_s + index_b_15 / 4];
                                    vals[16] = value_t_16;
                                }
                                vals[17] = 0.0f;
                                int index_b_16 = (w_2 * 32 + 17) * 32 + lane_l;
                                if (index_b_16 < count_l) {
                                    float value_t_17 = sel_scores[index_b_16 % 4 * quarter_s + index_b_16 / 4];
                                    vals[17] = value_t_17;
                                }
                                vals[18] = 0.0f;
                                int index_b_17 = (w_2 * 32 + 18) * 32 + lane_l;
                                if (index_b_17 < count_l) {
                                    float value_t_18 = sel_scores[index_b_17 % 4 * quarter_s + index_b_17 / 4];
                                    vals[18] = value_t_18;
                                }
                                vals[19] = 0.0f;
                                int index_b_18 = (w_2 * 32 + 19) * 32 + lane_l;
                                if (index_b_18 < count_l) {
                                    float value_t_19 = sel_scores[index_b_18 % 4 * quarter_s + index_b_18 / 4];
                                    vals[19] = value_t_19;
                                }
                                vals[20] = 0.0f;
                                int index_b_19 = (w_2 * 32 + 20) * 32 + lane_l;
                                if (index_b_19 < count_l) {
                                    float value_t_20 = sel_scores[index_b_19 % 4 * quarter_s + index_b_19 / 4];
                                    vals[20] = value_t_20;
                                }
                                vals[21] = 0.0f;
                                int index_b_20 = (w_2 * 32 + 21) * 32 + lane_l;
                                if (index_b_20 < count_l) {
                                    float value_t_21 = sel_scores[index_b_20 % 4 * quarter_s + index_b_20 / 4];
                                    vals[21] = value_t_21;
                                }
                                vals[22] = 0.0f;
                                int index_b_21 = (w_2 * 32 + 22) * 32 + lane_l;
                                if (index_b_21 < count_l) {
                                    float value_t_22 = sel_scores[index_b_21 % 4 * quarter_s + index_b_21 / 4];
                                    vals[22] = value_t_22;
                                }
                                vals[23] = 0.0f;
                                int index_b_22 = (w_2 * 32 + 23) * 32 + lane_l;
                                if (index_b_22 < count_l) {
                                    float value_t_23 = sel_scores[index_b_22 % 4 * quarter_s + index_b_22 / 4];
                                    vals[23] = value_t_23;
                                }
                                vals[24] = 0.0f;
                                int index_b_23 = (w_2 * 32 + 24) * 32 + lane_l;
                                if (index_b_23 < count_l) {
                                    float value_t_24 = sel_scores[index_b_23 % 4 * quarter_s + index_b_23 / 4];
                                    vals[24] = value_t_24;
                                }
                                vals[25] = 0.0f;
                                int index_b_24 = (w_2 * 32 + 25) * 32 + lane_l;
                                if (index_b_24 < count_l) {
                                    float value_t_25 = sel_scores[index_b_24 % 4 * quarter_s + index_b_24 / 4];
                                    vals[25] = value_t_25;
                                }
                                vals[26] = 0.0f;
                                int index_b_25 = (w_2 * 32 + 26) * 32 + lane_l;
                                if (index_b_25 < count_l) {
                                    float value_t_26 = sel_scores[index_b_25 % 4 * quarter_s + index_b_25 / 4];
                                    vals[26] = value_t_26;
                                }
                                vals[27] = 0.0f;
                                int index_b_26 = (w_2 * 32 + 27) * 32 + lane_l;
                                if (index_b_26 < count_l) {
                                    float value_t_27 = sel_scores[index_b_26 % 4 * quarter_s + index_b_26 / 4];
                                    vals[27] = value_t_27;
                                }
                                vals[28] = 0.0f;
                                int index_b_27 = (w_2 * 32 + 28) * 32 + lane_l;
                                if (index_b_27 < count_l) {
                                    float value_t_28 = sel_scores[index_b_27 % 4 * quarter_s + index_b_27 / 4];
                                    vals[28] = value_t_28;
                                }
                                vals[29] = 0.0f;
                                int index_b_28 = (w_2 * 32 + 29) * 32 + lane_l;
                                if (index_b_28 < count_l) {
                                    float value_t_29 = sel_scores[index_b_28 % 4 * quarter_s + index_b_28 / 4];
                                    vals[29] = value_t_29;
                                }
                                vals[30] = 0.0f;
                                int index_b_29 = (w_2 * 32 + 30) * 32 + lane_l;
                                if (index_b_29 < count_l) {
                                    float value_t_30 = sel_scores[index_b_29 % 4 * quarter_s + index_b_29 / 4];
                                    vals[30] = value_t_30;
                                }
                                vals[31] = 0.0f;
                                int index_b_30 = (w_2 * 32 + 31) * 32 + lane_l;
                                if (index_b_30 < count_l) {
                                    float value_t_31 = sel_scores[index_b_30 % 4 * quarter_s + index_b_30 / 4];
                                    vals[31] = value_t_31;
                                }
                                unsigned int bits_w = 0;
                                float _fma_98 = __fmaf_rn(vals[0], scale_s, bias_s);
                                int _max_110 = (((int)_fma_98) > (0) ? ((int)_fma_98) : (0));
                                int _min_110 = ((_max_110) < (65535) ? (_max_110) : (65535));
                                int t_107 = _min_110;
                                unsigned int q_105 = (unsigned int)t_107;
                                unsigned int q_b = q_105;
                                if (count_l > w_2 * 32 * 32 + lane_l && q_b >= bound_s) {
                                    bits_w = bits_w | 1;
                                }
                                float _fma_99 = __fmaf_rn(vals[1], scale_s, bias_s);
                                int _max_111 = (((int)_fma_99) > (0) ? ((int)_fma_99) : (0));
                                int _min_111 = ((_max_111) < (65535) ? (_max_111) : (65535));
                                int t_31_1 = _min_111;
                                unsigned int q_32_1 = (unsigned int)t_31_1;
                                unsigned int q_b_33 = q_32_1;
                                if (count_l > (w_2 * 32 + 1) * 32 + lane_l && q_b_33 >= bound_s) {
                                    bits_w = bits_w | 2;
                                }
                                float _fma_100 = __fmaf_rn(vals[2], scale_s, bias_s);
                                int _max_112 = (((int)_fma_100) > (0) ? ((int)_fma_100) : (0));
                                int _min_112 = ((_max_112) < (65535) ? (_max_112) : (65535));
                                int t_34_1 = _min_112;
                                unsigned int q_35_1 = (unsigned int)t_34_1;
                                unsigned int q_b_36 = q_35_1;
                                if (count_l > (w_2 * 32 + 2) * 32 + lane_l && q_b_36 >= bound_s) {
                                    bits_w = bits_w | 4;
                                }
                                float _fma_101 = __fmaf_rn(vals[3], scale_s, bias_s);
                                int _max_113 = (((int)_fma_101) > (0) ? ((int)_fma_101) : (0));
                                int _min_113 = ((_max_113) < (65535) ? (_max_113) : (65535));
                                int t_37_1 = _min_113;
                                unsigned int q_38_1 = (unsigned int)t_37_1;
                                unsigned int q_b_39 = q_38_1;
                                if (count_l > (w_2 * 32 + 3) * 32 + lane_l && q_b_39 >= bound_s) {
                                    bits_w = bits_w | 8;
                                }
                                float _fma_102 = __fmaf_rn(vals[4], scale_s, bias_s);
                                int _max_114 = (((int)_fma_102) > (0) ? ((int)_fma_102) : (0));
                                int _min_114 = ((_max_114) < (65535) ? (_max_114) : (65535));
                                int t_40_1 = _min_114;
                                unsigned int q_41_1 = (unsigned int)t_40_1;
                                unsigned int q_b_42 = q_41_1;
                                if (count_l > (w_2 * 32 + 4) * 32 + lane_l && q_b_42 >= bound_s) {
                                    bits_w = bits_w | 16;
                                }
                                float _fma_103 = __fmaf_rn(vals[5], scale_s, bias_s);
                                int _max_115 = (((int)_fma_103) > (0) ? ((int)_fma_103) : (0));
                                int _min_115 = ((_max_115) < (65535) ? (_max_115) : (65535));
                                int t_43_1 = _min_115;
                                unsigned int q_44_1 = (unsigned int)t_43_1;
                                unsigned int q_b_45 = q_44_1;
                                if (count_l > (w_2 * 32 + 5) * 32 + lane_l && q_b_45 >= bound_s) {
                                    bits_w = bits_w | 32;
                                }
                                float _fma_104 = __fmaf_rn(vals[6], scale_s, bias_s);
                                int _max_116 = (((int)_fma_104) > (0) ? ((int)_fma_104) : (0));
                                int _min_116 = ((_max_116) < (65535) ? (_max_116) : (65535));
                                int t_46_1 = _min_116;
                                unsigned int q_47_1 = (unsigned int)t_46_1;
                                unsigned int q_b_48 = q_47_1;
                                if (count_l > (w_2 * 32 + 6) * 32 + lane_l && q_b_48 >= bound_s) {
                                    bits_w = bits_w | 64;
                                }
                                float _fma_105 = __fmaf_rn(vals[7], scale_s, bias_s);
                                int _max_117 = (((int)_fma_105) > (0) ? ((int)_fma_105) : (0));
                                int _min_117 = ((_max_117) < (65535) ? (_max_117) : (65535));
                                int t_49_1 = _min_117;
                                unsigned int q_50_1 = (unsigned int)t_49_1;
                                unsigned int q_b_51 = q_50_1;
                                if (count_l > (w_2 * 32 + 7) * 32 + lane_l && q_b_51 >= bound_s) {
                                    bits_w = bits_w | 128;
                                }
                                float _fma_106 = __fmaf_rn(vals[8], scale_s, bias_s);
                                int _max_118 = (((int)_fma_106) > (0) ? ((int)_fma_106) : (0));
                                int _min_118 = ((_max_118) < (65535) ? (_max_118) : (65535));
                                int t_52_1 = _min_118;
                                unsigned int q_53_1 = (unsigned int)t_52_1;
                                unsigned int q_b_54 = q_53_1;
                                if (count_l > (w_2 * 32 + 8) * 32 + lane_l && q_b_54 >= bound_s) {
                                    bits_w = bits_w | 256;
                                }
                                float _fma_107 = __fmaf_rn(vals[9], scale_s, bias_s);
                                int _max_119 = (((int)_fma_107) > (0) ? ((int)_fma_107) : (0));
                                int _min_119 = ((_max_119) < (65535) ? (_max_119) : (65535));
                                int t_55_1 = _min_119;
                                unsigned int q_56_1 = (unsigned int)t_55_1;
                                unsigned int q_b_57 = q_56_1;
                                if (count_l > (w_2 * 32 + 9) * 32 + lane_l && q_b_57 >= bound_s) {
                                    bits_w = bits_w | 512;
                                }
                                float _fma_108 = __fmaf_rn(vals[10], scale_s, bias_s);
                                int _max_120 = (((int)_fma_108) > (0) ? ((int)_fma_108) : (0));
                                int _min_120 = ((_max_120) < (65535) ? (_max_120) : (65535));
                                int t_58_1 = _min_120;
                                unsigned int q_59_1 = (unsigned int)t_58_1;
                                unsigned int q_b_60 = q_59_1;
                                if (count_l > (w_2 * 32 + 10) * 32 + lane_l && q_b_60 >= bound_s) {
                                    bits_w = bits_w | 1024;
                                }
                                float _fma_109 = __fmaf_rn(vals[11], scale_s, bias_s);
                                int _max_121 = (((int)_fma_109) > (0) ? ((int)_fma_109) : (0));
                                int _min_121 = ((_max_121) < (65535) ? (_max_121) : (65535));
                                int t_61_1 = _min_121;
                                unsigned int q_62_1 = (unsigned int)t_61_1;
                                unsigned int q_b_63 = q_62_1;
                                if (count_l > (w_2 * 32 + 11) * 32 + lane_l && q_b_63 >= bound_s) {
                                    bits_w = bits_w | 2048;
                                }
                                float _fma_110 = __fmaf_rn(vals[12], scale_s, bias_s);
                                int _max_122 = (((int)_fma_110) > (0) ? ((int)_fma_110) : (0));
                                int _min_122 = ((_max_122) < (65535) ? (_max_122) : (65535));
                                int t_64_1 = _min_122;
                                unsigned int q_65_1 = (unsigned int)t_64_1;
                                unsigned int q_b_66 = q_65_1;
                                if (count_l > (w_2 * 32 + 12) * 32 + lane_l && q_b_66 >= bound_s) {
                                    bits_w = bits_w | 4096;
                                }
                                float _fma_111 = __fmaf_rn(vals[13], scale_s, bias_s);
                                int _max_123 = (((int)_fma_111) > (0) ? ((int)_fma_111) : (0));
                                int _min_123 = ((_max_123) < (65535) ? (_max_123) : (65535));
                                int t_67_1 = _min_123;
                                unsigned int q_68_1 = (unsigned int)t_67_1;
                                unsigned int q_b_69 = q_68_1;
                                if (count_l > (w_2 * 32 + 13) * 32 + lane_l && q_b_69 >= bound_s) {
                                    bits_w = bits_w | 8192;
                                }
                                float _fma_112 = __fmaf_rn(vals[14], scale_s, bias_s);
                                int _max_124 = (((int)_fma_112) > (0) ? ((int)_fma_112) : (0));
                                int _min_124 = ((_max_124) < (65535) ? (_max_124) : (65535));
                                int t_70_1 = _min_124;
                                unsigned int q_71_1 = (unsigned int)t_70_1;
                                unsigned int q_b_72 = q_71_1;
                                if (count_l > (w_2 * 32 + 14) * 32 + lane_l && q_b_72 >= bound_s) {
                                    bits_w = bits_w | 16384;
                                }
                                float _fma_113 = __fmaf_rn(vals[15], scale_s, bias_s);
                                int _max_125 = (((int)_fma_113) > (0) ? ((int)_fma_113) : (0));
                                int _min_125 = ((_max_125) < (65535) ? (_max_125) : (65535));
                                int t_73_1 = _min_125;
                                unsigned int q_74_1 = (unsigned int)t_73_1;
                                unsigned int q_b_75 = q_74_1;
                                if (count_l > (w_2 * 32 + 15) * 32 + lane_l && q_b_75 >= bound_s) {
                                    bits_w = bits_w | 32768;
                                }
                                float _fma_114 = __fmaf_rn(vals[16], scale_s, bias_s);
                                int _max_126 = (((int)_fma_114) > (0) ? ((int)_fma_114) : (0));
                                int _min_126 = ((_max_126) < (65535) ? (_max_126) : (65535));
                                int t_76_1 = _min_126;
                                unsigned int q_77_1 = (unsigned int)t_76_1;
                                unsigned int q_b_78 = q_77_1;
                                if (count_l > (w_2 * 32 + 16) * 32 + lane_l && q_b_78 >= bound_s) {
                                    bits_w = bits_w | 65536;
                                }
                                float _fma_115 = __fmaf_rn(vals[17], scale_s, bias_s);
                                int _max_127 = (((int)_fma_115) > (0) ? ((int)_fma_115) : (0));
                                int _min_127 = ((_max_127) < (65535) ? (_max_127) : (65535));
                                int t_79_1 = _min_127;
                                unsigned int q_80_1 = (unsigned int)t_79_1;
                                unsigned int q_b_81 = q_80_1;
                                if (count_l > (w_2 * 32 + 17) * 32 + lane_l && q_b_81 >= bound_s) {
                                    bits_w = bits_w | 131072;
                                }
                                float _fma_116 = __fmaf_rn(vals[18], scale_s, bias_s);
                                int _max_128 = (((int)_fma_116) > (0) ? ((int)_fma_116) : (0));
                                int _min_128 = ((_max_128) < (65535) ? (_max_128) : (65535));
                                int t_82_1 = _min_128;
                                unsigned int q_83_1 = (unsigned int)t_82_1;
                                unsigned int q_b_84 = q_83_1;
                                if (count_l > (w_2 * 32 + 18) * 32 + lane_l && q_b_84 >= bound_s) {
                                    bits_w = bits_w | 262144;
                                }
                                float _fma_117 = __fmaf_rn(vals[19], scale_s, bias_s);
                                int _max_129 = (((int)_fma_117) > (0) ? ((int)_fma_117) : (0));
                                int _min_129 = ((_max_129) < (65535) ? (_max_129) : (65535));
                                int t_85_1 = _min_129;
                                unsigned int q_86_1 = (unsigned int)t_85_1;
                                unsigned int q_b_87 = q_86_1;
                                if (count_l > (w_2 * 32 + 19) * 32 + lane_l && q_b_87 >= bound_s) {
                                    bits_w = bits_w | 524288;
                                }
                                float _fma_118 = __fmaf_rn(vals[20], scale_s, bias_s);
                                int _max_130 = (((int)_fma_118) > (0) ? ((int)_fma_118) : (0));
                                int _min_130 = ((_max_130) < (65535) ? (_max_130) : (65535));
                                int t_88_1 = _min_130;
                                unsigned int q_89_1 = (unsigned int)t_88_1;
                                unsigned int q_b_90 = q_89_1;
                                if (count_l > (w_2 * 32 + 20) * 32 + lane_l && q_b_90 >= bound_s) {
                                    bits_w = bits_w | 1048576;
                                }
                                float _fma_119 = __fmaf_rn(vals[21], scale_s, bias_s);
                                int _max_131 = (((int)_fma_119) > (0) ? ((int)_fma_119) : (0));
                                int _min_131 = ((_max_131) < (65535) ? (_max_131) : (65535));
                                int t_91_1 = _min_131;
                                unsigned int q_92_1 = (unsigned int)t_91_1;
                                unsigned int q_b_93 = q_92_1;
                                if (count_l > (w_2 * 32 + 21) * 32 + lane_l && q_b_93 >= bound_s) {
                                    bits_w = bits_w | 2097152;
                                }
                                float _fma_120 = __fmaf_rn(vals[22], scale_s, bias_s);
                                int _max_132 = (((int)_fma_120) > (0) ? ((int)_fma_120) : (0));
                                int _min_132 = ((_max_132) < (65535) ? (_max_132) : (65535));
                                int t_94_1 = _min_132;
                                unsigned int q_95_1 = (unsigned int)t_94_1;
                                unsigned int q_b_96 = q_95_1;
                                if (count_l > (w_2 * 32 + 22) * 32 + lane_l && q_b_96 >= bound_s) {
                                    bits_w = bits_w | 4194304;
                                }
                                float _fma_121 = __fmaf_rn(vals[23], scale_s, bias_s);
                                int _max_133 = (((int)_fma_121) > (0) ? ((int)_fma_121) : (0));
                                int _min_133 = ((_max_133) < (65535) ? (_max_133) : (65535));
                                int t_97_1 = _min_133;
                                unsigned int q_98_1 = (unsigned int)t_97_1;
                                unsigned int q_b_99 = q_98_1;
                                if (count_l > (w_2 * 32 + 23) * 32 + lane_l && q_b_99 >= bound_s) {
                                    bits_w = bits_w | 8388608;
                                }
                                float _fma_122 = __fmaf_rn(vals[24], scale_s, bias_s);
                                int _max_134 = (((int)_fma_122) > (0) ? ((int)_fma_122) : (0));
                                int _min_134 = ((_max_134) < (65535) ? (_max_134) : (65535));
                                int t_100_1 = _min_134;
                                unsigned int q_101_1 = (unsigned int)t_100_1;
                                unsigned int q_b_102 = q_101_1;
                                if (count_l > (w_2 * 32 + 24) * 32 + lane_l && q_b_102 >= bound_s) {
                                    bits_w = bits_w | 16777216;
                                }
                                float _fma_123 = __fmaf_rn(vals[25], scale_s, bias_s);
                                int _max_135 = (((int)_fma_123) > (0) ? ((int)_fma_123) : (0));
                                int _min_135 = ((_max_135) < (65535) ? (_max_135) : (65535));
                                int t_103_1 = _min_135;
                                unsigned int q_104_1 = (unsigned int)t_103_1;
                                unsigned int q_b_105 = q_104_1;
                                if (count_l > (w_2 * 32 + 25) * 32 + lane_l && q_b_105 >= bound_s) {
                                    bits_w = bits_w | 33554432;
                                }
                                float _fma_124 = __fmaf_rn(vals[26], scale_s, bias_s);
                                int _max_136 = (((int)_fma_124) > (0) ? ((int)_fma_124) : (0));
                                int _min_136 = ((_max_136) < (65535) ? (_max_136) : (65535));
                                int t_106_1 = _min_136;
                                unsigned int q_107 = (unsigned int)t_106_1;
                                unsigned int q_b_108 = q_107;
                                if (count_l > (w_2 * 32 + 26) * 32 + lane_l && q_b_108 >= bound_s) {
                                    bits_w = bits_w | 67108864;
                                }
                                float _fma_125 = __fmaf_rn(vals[27], scale_s, bias_s);
                                int _max_137 = (((int)_fma_125) > (0) ? ((int)_fma_125) : (0));
                                int _min_137 = ((_max_137) < (65535) ? (_max_137) : (65535));
                                int t_109 = _min_137;
                                unsigned int q_110 = (unsigned int)t_109;
                                unsigned int q_b_111 = q_110;
                                if (count_l > (w_2 * 32 + 27) * 32 + lane_l && q_b_111 >= bound_s) {
                                    bits_w = bits_w | 134217728;
                                }
                                float _fma_126 = __fmaf_rn(vals[28], scale_s, bias_s);
                                int _max_138 = (((int)_fma_126) > (0) ? ((int)_fma_126) : (0));
                                int _min_138 = ((_max_138) < (65535) ? (_max_138) : (65535));
                                int t_112 = _min_138;
                                unsigned int q_113 = (unsigned int)t_112;
                                unsigned int q_b_114 = q_113;
                                if (count_l > (w_2 * 32 + 28) * 32 + lane_l && q_b_114 >= bound_s) {
                                    bits_w = bits_w | 268435456;
                                }
                                float _fma_127 = __fmaf_rn(vals[29], scale_s, bias_s);
                                int _max_139 = (((int)_fma_127) > (0) ? ((int)_fma_127) : (0));
                                int _min_139 = ((_max_139) < (65535) ? (_max_139) : (65535));
                                int t_115 = _min_139;
                                unsigned int q_116 = (unsigned int)t_115;
                                unsigned int q_b_117 = q_116;
                                if (count_l > (w_2 * 32 + 29) * 32 + lane_l && q_b_117 >= bound_s) {
                                    bits_w = bits_w | 536870912;
                                }
                                float _fma_128 = __fmaf_rn(vals[30], scale_s, bias_s);
                                int _max_140 = (((int)_fma_128) > (0) ? ((int)_fma_128) : (0));
                                int _min_140 = ((_max_140) < (65535) ? (_max_140) : (65535));
                                int t_118 = _min_140;
                                unsigned int q_119 = (unsigned int)t_118;
                                unsigned int q_b_120 = q_119;
                                if (count_l > (w_2 * 32 + 30) * 32 + lane_l && q_b_120 >= bound_s) {
                                    bits_w = bits_w | 1073741824;
                                }
                                float _fma_129 = __fmaf_rn(vals[31], scale_s, bias_s);
                                int _max_141 = (((int)_fma_129) > (0) ? ((int)_fma_129) : (0));
                                int _min_141 = ((_max_141) < (65535) ? (_max_141) : (65535));
                                int t_121 = _min_141;
                                unsigned int q_122 = (unsigned int)t_121;
                                unsigned int q_b_123 = q_122;
                                if (count_l > (w_2 * 32 + 31) * 32 + lane_l && q_b_123 >= bound_s) {
                                    bits_w = bits_w | 2147483648u;
                                }
                                bits[lane_l + w_2 * 32] = bits_w;
                                int _popc_0 = __popc(bits_w);
                                mine2 = mine2 + (unsigned int)_popc_0;
                            }
                            uint32_t _warp_scan_sum_u32_1 = mine2;
                            asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_1) : "r"(1));
                            asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_1) : "r"(2));
                            asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_1) : "r"(4));
                            asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_1) : "r"(8));
                            asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_1) : "r"(16));
                            unsigned int inclusive2 = _warp_scan_sum_u32_1;
                            unsigned int _shfl_34 = __shfl_sync(0xFFFFFFFF, inclusive2, 31);
                            found = _shfl_34;
                            unsigned int slot2 = inclusive2 - mine2;
                            #pragma unroll 1
                            for (int w2 = 0; w2 < words_2; w2++) {
                                unsigned int left = bits[lane_l + w2 * 32];
                                int _popc_1 = __popc(left);
                                #pragma unroll 1
                                for (int t_108 = 0; t_108 < _popc_1; t_108++) {
                                    int _ffs_1 = __ffs(left);
                                    int b3 = _ffs_1 - 1;
                                    left = left & left - 1;
                                    int index_t = (w2 * 32 + b3) * 32 + lane_l;
                                    if (slot2 < 256) {
                                        float value_t_32 = sel_scores[index_t % 4 * quarter_s + index_t / 4];
                                        float _fma_130 = __fmaf_rn(value_t_32, scale_s, bias_s);
                                        int _max_142 = (((int)_fma_130) > (0) ? ((int)_fma_130) : (0));
                                        int _min_142 = ((_max_142) < (65535) ? (_max_142) : (65535));
                                        int t_0 = _min_142;
                                        unsigned int q_106 = (unsigned int)t_0;
                                        surv_key[slot2] = q_106;
                                        surv_idx[slot2] = (unsigned int)index_t;
                                    }
                                    slot2 = slot2 + 1;
                                }
                            }
                        }
                        __syncwarp();
                        if (found <= 32) {
                            unsigned int key_r = 0;
                            unsigned int idx_r = 0;
                            if (found > (unsigned int)lane_l) {
                                key_r = surv_key[lane_l];
                                idx_r = surv_idx[lane_l];
                            }
                            int rank_r = 0;
                            unsigned int _shfl_35 = __shfl_sync(0xFFFFFFFF, key_r, 0);
                            unsigned int key_o = _shfl_35;
                            unsigned int _shfl_36 = __shfl_sync(0xFFFFFFFF, idx_r, 0);
                            unsigned int idx_o = _shfl_36;
                            if (found > 0 && (key_o > key_r || key_o == key_r && idx_o < idx_r)) {
                                rank_r = rank_r + 1;
                            }
                            unsigned int _shfl_37 = __shfl_sync(0xFFFFFFFF, key_r, 1);
                            unsigned int key_o_0 = _shfl_37;
                            unsigned int _shfl_38 = __shfl_sync(0xFFFFFFFF, idx_r, 1);
                            unsigned int idx_o_1 = _shfl_38;
                            if (found > 1 && (key_o_0 > key_r || key_o_0 == key_r && idx_o_1 < idx_r)) {
                                rank_r = rank_r + 1;
                            }
                            unsigned int _shfl_39 = __shfl_sync(0xFFFFFFFF, key_r, 2);
                            unsigned int key_o_2 = _shfl_39;
                            unsigned int _shfl_40 = __shfl_sync(0xFFFFFFFF, idx_r, 2);
                            unsigned int idx_o_3 = _shfl_40;
                            if (found > 2 && (key_o_2 > key_r || key_o_2 == key_r && idx_o_3 < idx_r)) {
                                rank_r = rank_r + 1;
                            }
                            unsigned int _shfl_41 = __shfl_sync(0xFFFFFFFF, key_r, 3);
                            unsigned int key_o_4 = _shfl_41;
                            unsigned int _shfl_42 = __shfl_sync(0xFFFFFFFF, idx_r, 3);
                            unsigned int idx_o_5 = _shfl_42;
                            if (found > 3 && (key_o_4 > key_r || key_o_4 == key_r && idx_o_5 < idx_r)) {
                                rank_r = rank_r + 1;
                            }
                            unsigned int _shfl_43 = __shfl_sync(0xFFFFFFFF, key_r, 4);
                            unsigned int key_o_6 = _shfl_43;
                            unsigned int _shfl_44 = __shfl_sync(0xFFFFFFFF, idx_r, 4);
                            unsigned int idx_o_7 = _shfl_44;
                            if (found > 4 && (key_o_6 > key_r || key_o_6 == key_r && idx_o_7 < idx_r)) {
                                rank_r = rank_r + 1;
                            }
                            unsigned int _shfl_45 = __shfl_sync(0xFFFFFFFF, key_r, 5);
                            unsigned int key_o_8 = _shfl_45;
                            unsigned int _shfl_46 = __shfl_sync(0xFFFFFFFF, idx_r, 5);
                            unsigned int idx_o_9 = _shfl_46;
                            if (found > 5 && (key_o_8 > key_r || key_o_8 == key_r && idx_o_9 < idx_r)) {
                                rank_r = rank_r + 1;
                            }
                            unsigned int _shfl_47 = __shfl_sync(0xFFFFFFFF, key_r, 6);
                            unsigned int key_o_10 = _shfl_47;
                            unsigned int _shfl_48 = __shfl_sync(0xFFFFFFFF, idx_r, 6);
                            unsigned int idx_o_11 = _shfl_48;
                            if (found > 6 && (key_o_10 > key_r || key_o_10 == key_r && idx_o_11 < idx_r)) {
                                rank_r = rank_r + 1;
                            }
                            unsigned int _shfl_49 = __shfl_sync(0xFFFFFFFF, key_r, 7);
                            unsigned int key_o_12 = _shfl_49;
                            unsigned int _shfl_50 = __shfl_sync(0xFFFFFFFF, idx_r, 7);
                            unsigned int idx_o_13 = _shfl_50;
                            if (found > 7 && (key_o_12 > key_r || key_o_12 == key_r && idx_o_13 < idx_r)) {
                                rank_r = rank_r + 1;
                            }
                            unsigned int _shfl_51 = __shfl_sync(0xFFFFFFFF, key_r, 8);
                            unsigned int key_o_14 = _shfl_51;
                            unsigned int _shfl_52 = __shfl_sync(0xFFFFFFFF, idx_r, 8);
                            unsigned int idx_o_15 = _shfl_52;
                            if (found > 8 && (key_o_14 > key_r || key_o_14 == key_r && idx_o_15 < idx_r)) {
                                rank_r = rank_r + 1;
                            }
                            unsigned int _shfl_53 = __shfl_sync(0xFFFFFFFF, key_r, 9);
                            unsigned int key_o_16 = _shfl_53;
                            unsigned int _shfl_54 = __shfl_sync(0xFFFFFFFF, idx_r, 9);
                            unsigned int idx_o_17 = _shfl_54;
                            if (found > 9 && (key_o_16 > key_r || key_o_16 == key_r && idx_o_17 < idx_r)) {
                                rank_r = rank_r + 1;
                            }
                            unsigned int _shfl_55 = __shfl_sync(0xFFFFFFFF, key_r, 10);
                            unsigned int key_o_18 = _shfl_55;
                            unsigned int _shfl_56 = __shfl_sync(0xFFFFFFFF, idx_r, 10);
                            unsigned int idx_o_19 = _shfl_56;
                            if (found > 10 && (key_o_18 > key_r || key_o_18 == key_r && idx_o_19 < idx_r)) {
                                rank_r = rank_r + 1;
                            }
                            unsigned int _shfl_57 = __shfl_sync(0xFFFFFFFF, key_r, 11);
                            unsigned int key_o_20 = _shfl_57;
                            unsigned int _shfl_58 = __shfl_sync(0xFFFFFFFF, idx_r, 11);
                            unsigned int idx_o_21 = _shfl_58;
                            if (found > 11 && (key_o_20 > key_r || key_o_20 == key_r && idx_o_21 < idx_r)) {
                                rank_r = rank_r + 1;
                            }
                            unsigned int _shfl_59 = __shfl_sync(0xFFFFFFFF, key_r, 12);
                            unsigned int key_o_22 = _shfl_59;
                            unsigned int _shfl_60 = __shfl_sync(0xFFFFFFFF, idx_r, 12);
                            unsigned int idx_o_23 = _shfl_60;
                            if (found > 12 && (key_o_22 > key_r || key_o_22 == key_r && idx_o_23 < idx_r)) {
                                rank_r = rank_r + 1;
                            }
                            unsigned int _shfl_61 = __shfl_sync(0xFFFFFFFF, key_r, 13);
                            unsigned int key_o_24 = _shfl_61;
                            unsigned int _shfl_62 = __shfl_sync(0xFFFFFFFF, idx_r, 13);
                            unsigned int idx_o_25 = _shfl_62;
                            if (found > 13 && (key_o_24 > key_r || key_o_24 == key_r && idx_o_25 < idx_r)) {
                                rank_r = rank_r + 1;
                            }
                            unsigned int _shfl_63 = __shfl_sync(0xFFFFFFFF, key_r, 14);
                            unsigned int key_o_26 = _shfl_63;
                            unsigned int _shfl_64 = __shfl_sync(0xFFFFFFFF, idx_r, 14);
                            unsigned int idx_o_27 = _shfl_64;
                            if (found > 14 && (key_o_26 > key_r || key_o_26 == key_r && idx_o_27 < idx_r)) {
                                rank_r = rank_r + 1;
                            }
                            unsigned int _shfl_65 = __shfl_sync(0xFFFFFFFF, key_r, 15);
                            unsigned int key_o_28 = _shfl_65;
                            unsigned int _shfl_66 = __shfl_sync(0xFFFFFFFF, idx_r, 15);
                            unsigned int idx_o_29 = _shfl_66;
                            if (found > 15 && (key_o_28 > key_r || key_o_28 == key_r && idx_o_29 < idx_r)) {
                                rank_r = rank_r + 1;
                            }
                            unsigned int _shfl_67 = __shfl_sync(0xFFFFFFFF, key_r, 16);
                            unsigned int key_o_30 = _shfl_67;
                            unsigned int _shfl_68 = __shfl_sync(0xFFFFFFFF, idx_r, 16);
                            unsigned int idx_o_31 = _shfl_68;
                            if (found > 16 && (key_o_30 > key_r || key_o_30 == key_r && idx_o_31 < idx_r)) {
                                rank_r = rank_r + 1;
                            }
                            unsigned int _shfl_69 = __shfl_sync(0xFFFFFFFF, key_r, 17);
                            unsigned int key_o_32 = _shfl_69;
                            unsigned int _shfl_70 = __shfl_sync(0xFFFFFFFF, idx_r, 17);
                            unsigned int idx_o_33 = _shfl_70;
                            if (found > 17 && (key_o_32 > key_r || key_o_32 == key_r && idx_o_33 < idx_r)) {
                                rank_r = rank_r + 1;
                            }
                            unsigned int _shfl_71 = __shfl_sync(0xFFFFFFFF, key_r, 18);
                            unsigned int key_o_34 = _shfl_71;
                            unsigned int _shfl_72 = __shfl_sync(0xFFFFFFFF, idx_r, 18);
                            unsigned int idx_o_35 = _shfl_72;
                            if (found > 18 && (key_o_34 > key_r || key_o_34 == key_r && idx_o_35 < idx_r)) {
                                rank_r = rank_r + 1;
                            }
                            unsigned int _shfl_73 = __shfl_sync(0xFFFFFFFF, key_r, 19);
                            unsigned int key_o_36 = _shfl_73;
                            unsigned int _shfl_74 = __shfl_sync(0xFFFFFFFF, idx_r, 19);
                            unsigned int idx_o_37 = _shfl_74;
                            if (found > 19 && (key_o_36 > key_r || key_o_36 == key_r && idx_o_37 < idx_r)) {
                                rank_r = rank_r + 1;
                            }
                            unsigned int _shfl_75 = __shfl_sync(0xFFFFFFFF, key_r, 20);
                            unsigned int key_o_38 = _shfl_75;
                            unsigned int _shfl_76 = __shfl_sync(0xFFFFFFFF, idx_r, 20);
                            unsigned int idx_o_39 = _shfl_76;
                            if (found > 20 && (key_o_38 > key_r || key_o_38 == key_r && idx_o_39 < idx_r)) {
                                rank_r = rank_r + 1;
                            }
                            unsigned int _shfl_77 = __shfl_sync(0xFFFFFFFF, key_r, 21);
                            unsigned int key_o_40 = _shfl_77;
                            unsigned int _shfl_78 = __shfl_sync(0xFFFFFFFF, idx_r, 21);
                            unsigned int idx_o_41 = _shfl_78;
                            if (found > 21 && (key_o_40 > key_r || key_o_40 == key_r && idx_o_41 < idx_r)) {
                                rank_r = rank_r + 1;
                            }
                            unsigned int _shfl_79 = __shfl_sync(0xFFFFFFFF, key_r, 22);
                            unsigned int key_o_42 = _shfl_79;
                            unsigned int _shfl_80 = __shfl_sync(0xFFFFFFFF, idx_r, 22);
                            unsigned int idx_o_43 = _shfl_80;
                            if (found > 22 && (key_o_42 > key_r || key_o_42 == key_r && idx_o_43 < idx_r)) {
                                rank_r = rank_r + 1;
                            }
                            unsigned int _shfl_81 = __shfl_sync(0xFFFFFFFF, key_r, 23);
                            unsigned int key_o_44 = _shfl_81;
                            unsigned int _shfl_82 = __shfl_sync(0xFFFFFFFF, idx_r, 23);
                            unsigned int idx_o_45 = _shfl_82;
                            if (found > 23 && (key_o_44 > key_r || key_o_44 == key_r && idx_o_45 < idx_r)) {
                                rank_r = rank_r + 1;
                            }
                            unsigned int _shfl_83 = __shfl_sync(0xFFFFFFFF, key_r, 24);
                            unsigned int key_o_46 = _shfl_83;
                            unsigned int _shfl_84 = __shfl_sync(0xFFFFFFFF, idx_r, 24);
                            unsigned int idx_o_47 = _shfl_84;
                            if (found > 24 && (key_o_46 > key_r || key_o_46 == key_r && idx_o_47 < idx_r)) {
                                rank_r = rank_r + 1;
                            }
                            unsigned int _shfl_85 = __shfl_sync(0xFFFFFFFF, key_r, 25);
                            unsigned int key_o_48 = _shfl_85;
                            unsigned int _shfl_86 = __shfl_sync(0xFFFFFFFF, idx_r, 25);
                            unsigned int idx_o_49 = _shfl_86;
                            if (found > 25 && (key_o_48 > key_r || key_o_48 == key_r && idx_o_49 < idx_r)) {
                                rank_r = rank_r + 1;
                            }
                            unsigned int _shfl_87 = __shfl_sync(0xFFFFFFFF, key_r, 26);
                            unsigned int key_o_50 = _shfl_87;
                            unsigned int _shfl_88 = __shfl_sync(0xFFFFFFFF, idx_r, 26);
                            unsigned int idx_o_51 = _shfl_88;
                            if (found > 26 && (key_o_50 > key_r || key_o_50 == key_r && idx_o_51 < idx_r)) {
                                rank_r = rank_r + 1;
                            }
                            unsigned int _shfl_89 = __shfl_sync(0xFFFFFFFF, key_r, 27);
                            unsigned int key_o_52 = _shfl_89;
                            unsigned int _shfl_90 = __shfl_sync(0xFFFFFFFF, idx_r, 27);
                            unsigned int idx_o_53 = _shfl_90;
                            if (found > 27 && (key_o_52 > key_r || key_o_52 == key_r && idx_o_53 < idx_r)) {
                                rank_r = rank_r + 1;
                            }
                            unsigned int _shfl_91 = __shfl_sync(0xFFFFFFFF, key_r, 28);
                            unsigned int key_o_54 = _shfl_91;
                            unsigned int _shfl_92 = __shfl_sync(0xFFFFFFFF, idx_r, 28);
                            unsigned int idx_o_55 = _shfl_92;
                            if (found > 28 && (key_o_54 > key_r || key_o_54 == key_r && idx_o_55 < idx_r)) {
                                rank_r = rank_r + 1;
                            }
                            unsigned int _shfl_93 = __shfl_sync(0xFFFFFFFF, key_r, 29);
                            unsigned int key_o_56 = _shfl_93;
                            unsigned int _shfl_94 = __shfl_sync(0xFFFFFFFF, idx_r, 29);
                            unsigned int idx_o_57 = _shfl_94;
                            if (found > 29 && (key_o_56 > key_r || key_o_56 == key_r && idx_o_57 < idx_r)) {
                                rank_r = rank_r + 1;
                            }
                            unsigned int _shfl_95 = __shfl_sync(0xFFFFFFFF, key_r, 30);
                            unsigned int key_o_58 = _shfl_95;
                            unsigned int _shfl_96 = __shfl_sync(0xFFFFFFFF, idx_r, 30);
                            unsigned int idx_o_59 = _shfl_96;
                            if (found > 30 && (key_o_58 > key_r || key_o_58 == key_r && idx_o_59 < idx_r)) {
                                rank_r = rank_r + 1;
                            }
                            unsigned int _shfl_97 = __shfl_sync(0xFFFFFFFF, key_r, 31);
                            unsigned int key_o_60 = _shfl_97;
                            unsigned int _shfl_98 = __shfl_sync(0xFFFFFFFF, idx_r, 31);
                            unsigned int idx_o_61 = _shfl_98;
                            if (found > 31 && (key_o_60 > key_r || key_o_60 == key_r && idx_o_61 < idx_r)) {
                                rank_r = rank_r + 1;
                            }
                            if (found > (unsigned int)lane_l && rank_r < 15) {
                                ids[rank_r] = (int)idx_r;
                            }
                        } else if (found <= 256) {
                            int survivors = (int)found;
                            #pragma unroll 1
                            for (int s = lane_l; s < survivors; s += 32) {
                                unsigned int key_q = surv_key[s];
                                unsigned int idx_q = surv_idx[s];
                                int rank_q_1 = 0;
                                #pragma unroll 4
                                for (int t2 = 0; t2 < survivors; t2++) {
                                    unsigned int key_t = surv_key[t2];
                                    unsigned int idx_t = surv_idx[t2];
                                    if (key_t > key_q || key_t == key_q && idx_t < idx_q) {
                                        rank_q_1 = rank_q_1 + 1;
                                    }
                                }
                                if (rank_q_1 < 15) {
                                    ids[rank_q_1] = (int)idx_q;
                                }
                            }
                        } else {
                            unsigned int bound_key = 4294967295u;
                            int bound_idx = -1;
                            #pragma unroll 1
                            for (int rnd = 0; rnd < 15; rnd++) {
                                unsigned int best_key = 0;
                                int best_idx = 2147483647;
                                #pragma unroll 4
                                for (int j = lane_l; j < count_l; j += 32) {
                                    float value_t_33 = sel_scores[j % 4 * quarter_s + j / 4];
                                    float _fma_131 = __fmaf_rn(value_t_33, scale_s, bias_s);
                                    int _max_143 = (((int)_fma_131) > (0) ? ((int)_fma_131) : (0));
                                    int _min_143 = ((_max_143) < (65535) ? (_max_143) : (65535));
                                    int t_110 = _min_143;
                                    unsigned int q_108 = (unsigned int)t_110;
                                    unsigned int key_j_1 = q_108;
                                    if ((key_j_1 < bound_key || key_j_1 == bound_key && bound_idx < j) && (key_j_1 > best_key || key_j_1 == best_key && best_idx > j)) {
                                        best_key = key_j_1;
                                        best_idx = j;
                                    }
                                }
                                unsigned int _shfl_xor_0 = __shfl_xor_sync(0xFFFFFFFF, best_key, 16);
                                unsigned int other_key = _shfl_xor_0;
                                int _shfl_xor_1 = __shfl_xor_sync(0xFFFFFFFF, best_idx, 16);
                                int other_idx = _shfl_xor_1;
                                if (other_key > best_key || other_key == best_key && other_idx < best_idx) {
                                    best_key = other_key;
                                    best_idx = other_idx;
                                }
                                unsigned int _shfl_xor_2 = __shfl_xor_sync(0xFFFFFFFF, best_key, 8);
                                unsigned int other_key_0 = _shfl_xor_2;
                                int _shfl_xor_3 = __shfl_xor_sync(0xFFFFFFFF, best_idx, 8);
                                int other_idx_1 = _shfl_xor_3;
                                if (other_key_0 > best_key || other_key_0 == best_key && other_idx_1 < best_idx) {
                                    best_key = other_key_0;
                                    best_idx = other_idx_1;
                                }
                                unsigned int _shfl_xor_4 = __shfl_xor_sync(0xFFFFFFFF, best_key, 4);
                                unsigned int other_key_2 = _shfl_xor_4;
                                int _shfl_xor_5 = __shfl_xor_sync(0xFFFFFFFF, best_idx, 4);
                                int other_idx_3 = _shfl_xor_5;
                                if (other_key_2 > best_key || other_key_2 == best_key && other_idx_3 < best_idx) {
                                    best_key = other_key_2;
                                    best_idx = other_idx_3;
                                }
                                unsigned int _shfl_xor_6 = __shfl_xor_sync(0xFFFFFFFF, best_key, 2);
                                unsigned int other_key_4 = _shfl_xor_6;
                                int _shfl_xor_7 = __shfl_xor_sync(0xFFFFFFFF, best_idx, 2);
                                int other_idx_5 = _shfl_xor_7;
                                if (other_key_4 > best_key || other_key_4 == best_key && other_idx_5 < best_idx) {
                                    best_key = other_key_4;
                                    best_idx = other_idx_5;
                                }
                                unsigned int _shfl_xor_8 = __shfl_xor_sync(0xFFFFFFFF, best_key, 1);
                                unsigned int other_key_6 = _shfl_xor_8;
                                int _shfl_xor_9 = __shfl_xor_sync(0xFFFFFFFF, best_idx, 1);
                                int other_idx_7 = _shfl_xor_9;
                                if (other_key_6 > best_key || other_key_6 == best_key && other_idx_7 < best_idx) {
                                    best_key = other_key_6;
                                    best_idx = other_idx_7;
                                }
                                if (lane_l == 0) {
                                    ids[rnd] = best_idx;
                                }
                                bound_key = best_key;
                                bound_idx = best_idx;
                            }
                        }
                        if (lane_l == 15) {
                            int last_s = -1;
                            if (local_l < pages) {
                                last_s = local_l;
                            }
                            ids[lane_l] = last_s;
                        }
                    }
                }
                __syncwarp();
                int page_l = ids[rank_l];
                int mine_l = (int)(page_l >= 0 && page_l < pages && page_l <= local_l);
                if (mine_l != 0) {
                    int _vec_load_11[1];
                    {
                        uint32_t _scalar_bits_11;
                        asm volatile("ld.global.cg.b32 %0, [%1];"
                            : "=r"(_scalar_bits_11) : "l"((const void*)(KvTable + (page_l))) : "memory");
                        _vec_load_11[0] = (int32_t)_scalar_bits_11;
                    }
                    if (elect_sync()) {
                        mbarrier_arrive_expect_tx(full_addr, 18432);
                        unsigned long long policy_l = 1364590687093260288;
                        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                            "[%0], [%1], %2, [%3], %4;"
                            :: "r"(kv_tiles_addr), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(KV) + ((unsigned long long)((unsigned long long)_vec_load_11[0] * 18432) * (unsigned long long)1))), "r"((uint32_t)(18432)),
                               "r"(full_addr), "l"(policy_l) : "memory");
                    }
                }
                if (rank_l == 0 && lane_l < 16) {
                    Sel[row_l * 16 + lane_l] = ids[lane_l];
                }
                if (lane_l < 16) {
                    int pv = ids[lane_l];
                    meta[16 + lane_l] = pv;
                    meta[lane_l] = -1;
                    if (pv >= 0 && pv < pages && pv <= local_l) {
                        meta[lane_l] = lane_l;
                    }
                }
                __syncwarp();
                if (elect_sync()) {
                    mbarrier_arrive(meta_full_addr);
                }
                if (lane_l == 0) {
                    int _atomic_old_0 = atomicAdd(Arrivals + 0, 1);
                }
                if (mine_l != 0) {
                    mbarrier_wait(full_addr, 0);
                }
                if (elect_sync()) {
                    mbarrier_arrive_expect_tx(weights_full_addr, 33792);
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                        " [%0], [%1, {%2, %3}], [%4], %5;"
                        :: "r"(w_tiles_addr), "l"((&W)), "r"(0), "r"(blockIdx.x * 64),
                           "r"(weights_full_addr), "l"(0x12F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                        " [%0], [%1, {%2, %3}], [%4], %5;"
                        :: "r"(w_tiles_addr + 8192), "l"((&W)), "r"(128), "r"(blockIdx.x * 64),
                           "r"(weights_full_addr), "l"(0x12F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                        " [%0], [%1, {%2, %3}], [%4], %5;"
                        :: "r"(w_tiles_addr + 16384), "l"((&W)), "r"(256), "r"(blockIdx.x * 64),
                           "r"(weights_full_addr), "l"(0x12F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                        " [%0], [%1, {%2, %3}], [%4], %5;"
                        :: "r"(w_tiles_addr + 24576), "l"((&W)), "r"(384), "r"(blockIdx.x * 64),
                           "r"(weights_full_addr), "l"(0x12F0000000000000ULL) : "memory");
                    cp_async_bulk_gmem2smem(w_scales_addr, reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(S) + ((unsigned long long)(blockIdx.x * 1024) * (unsigned long long)1)), 1024, weights_full_addr);
                }
                if (lane_l == 0) {
                    unsigned int _atomic_old_1;
                    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
                        : "=r"(_atomic_old_1) : "l"(&Arrivals[2]), "r"(static_cast<uint32_t>(1)) : "memory");
                    unsigned int readers = _atomic_old_1;
                    if (readers == 95) {
                        Arrivals[0] = 0;
                        Arrivals[2] = 0;
                    }
                }
            } else {
                if (lane_l == 0) {
                    #pragma unroll 1
                    for (int _poll_6 = 0; _poll_6 < 1; _poll_6 += 0) {
                        unsigned int _load_acquire_0;
                        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(_load_acquire_0) : "l"((reinterpret_cast<unsigned int*>(Arrivals) + (0))) : "memory");
                        unsigned int seen = _load_acquire_0;
                        if (seen >= 64) {
                            break;
                        }
                    }
                }
                __syncwarp();
                if (elect_sync()) {
                    mbarrier_arrive_expect_tx(weights_full_addr, 33792);
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                        " [%0], [%1, {%2, %3}], [%4], %5;"
                        :: "r"(w_tiles_addr), "l"((&W)), "r"(0), "r"(blockIdx.x * 64),
                           "r"(weights_full_addr), "l"(0x12F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                        " [%0], [%1, {%2, %3}], [%4], %5;"
                        :: "r"(w_tiles_addr + 8192), "l"((&W)), "r"(128), "r"(blockIdx.x * 64),
                           "r"(weights_full_addr), "l"(0x12F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                        " [%0], [%1, {%2, %3}], [%4], %5;"
                        :: "r"(w_tiles_addr + 16384), "l"((&W)), "r"(256), "r"(blockIdx.x * 64),
                           "r"(weights_full_addr), "l"(0x12F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                        " [%0], [%1, {%2, %3}], [%4], %5;"
                        :: "r"(w_tiles_addr + 24576), "l"((&W)), "r"(384), "r"(blockIdx.x * 64),
                           "r"(weights_full_addr), "l"(0x12F0000000000000ULL) : "memory");
                    cp_async_bulk_gmem2smem(w_scales_addr, reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(S) + ((unsigned long long)(blockIdx.x * 1024) * (unsigned long long)1)), 1024, weights_full_addr);
                }
                if (lane_l == 0) {
                    unsigned int _atomic_old_2;
                    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
                        : "=r"(_atomic_old_2) : "l"(&Arrivals[2]), "r"(static_cast<uint32_t>(1)) : "memory");
                    unsigned int readers_1 = _atomic_old_2;
                    if (readers_1 == 95) {
                        Arrivals[0] = 0;
                        Arrivals[2] = 0;
                    }
                }
            }
        }
    }

    // Cleanup
}

} // extern "C"

