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
template <int N>
struct __align__(128) LoomTensorMapPack { LoomTensorMap maps[N]; };

#if defined(__CUDACC_RTC__)
typedef struct __align__(128) { uint64_t opaque[16]; } CUtensorMap;
#else
#include <cuda.h>
#endif

static_assert(sizeof(CUtensorMap) == 128, "CUtensorMap CUDA ABI must be 128 bytes");
static_assert(alignof(LoomTensorMap) >= alignof(CUtensorMap), "LoomTensorMap alignment must cover the CUtensorMap CUDA ABI");
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#define LOOM_INF CUDART_INF_F
#define TMEM_NCOLS 432
#define TMEM_UP_ACC_OFFSET 0
#define TMEM_UP_W_SF_OFFSET 16
#define TMEM_UP_X_SF_OFFSET 144
#define TMEM_DN_SFB_OFFSET 272
#define TMEM_DN_SFA_OFFSET 288
#define TMEM_DN_ACC_OFFSET 384
#define NUM_MAIN_STAGES 1
#define SMEM_RING_OFF 1024
#define SMEM_RING_STAGE_BYTES 184320
#define SMEM_RING_STRIDE 184320
#define SMEM_RING_WORDS_OFF 1024
#define SMEM_RING_WORDS_STAGE_BYTES 184320
#define SMEM_RING_WORDS_STRIDE 184320
#define SMEM_SMEM_W_OFF 1024
#define SMEM_SMEM_W_STAGE_BYTES 16384
#define SMEM_SMEM_W_STRIDE 18432
#define SMEM_SMEM_X_OFF 185344
#define SMEM_SMEM_X_STAGE_BYTES 1024
#define SMEM_SMEM_X_STRIDE 1024
#define SMEM_X_WORDS_OFF 185344
#define SMEM_X_WORDS_STAGE_BYTES 8192
#define SMEM_X_WORDS_STRIDE 8192
#define SMEM_SMEM_ATOM_OFF 201728
#define SMEM_SMEM_ATOM_STAGE_BYTES 1024
#define SMEM_SMEM_ATOM_STRIDE 1024
#define SMEM_ATOM_WORDS_OFF 201728
#define SMEM_ATOM_WORDS_STAGE_BYTES 1024
#define SMEM_ATOM_WORDS_STRIDE 1024
#define SMEM_X_SCALES_OFF 203776
#define SMEM_X_SCALES_STAGE_BYTES 512
#define SMEM_X_SCALES_STRIDE 512
#define SMEM_X_SCALE_WORDS_OFF 203776
#define SMEM_X_SCALE_WORDS_STAGE_BYTES 512
#define SMEM_X_SCALE_WORDS_STRIDE 512
#define SMEM_PARTIALS_OFF 204288
#define SMEM_PARTIALS_STAGE_BYTES 4096
#define SMEM_PARTIALS_STRIDE 4096
#define SMEM_TSCALE_WORDS_OFF 208384
#define SMEM_TSCALE_WORDS_STAGE_BYTES 48
#define SMEM_TSCALE_WORDS_STRIDE 48
#define SMEM_XCHG_OFF 208432
#define SMEM_XCHG_STAGE_BYTES 1024
#define SMEM_XCHG_STRIDE 1024
#define SMEM_HSTAGE_OFF 209456
#define SMEM_HSTAGE_STAGE_BYTES 144
#define SMEM_HSTAGE_STRIDE 144
#define SMEM_HSTAGE_WORDS_OFF 209456
#define SMEM_HSTAGE_WORDS_STAGE_BYTES 144
#define SMEM_HSTAGE_WORDS_STRIDE 144
#define SMEM_SMEM_W8_OFF 1024
#define SMEM_SMEM_W8_STAGE_BYTES 16384
#define SMEM_SMEM_W8_STRIDE 18432
#define SMEM_SMEM_X8_OFF 185344
#define SMEM_SMEM_X8_STAGE_BYTES 1024
#define SMEM_SMEM_X8_STRIDE 1024
#define SMEM_X8_WORDS_OFF 185344
#define SMEM_X8_WORDS_STAGE_BYTES 16384
#define SMEM_X8_WORDS_STRIDE 16384
#define SMEM_SMEM_ATOM8_OFF 201728
#define SMEM_SMEM_ATOM8_STAGE_BYTES 1024
#define SMEM_SMEM_ATOM8_STRIDE 1024
#define SMEM_ATOM8_WORDS_OFF 201728
#define SMEM_ATOM8_WORDS_STAGE_BYTES 2048
#define SMEM_ATOM8_WORDS_STRIDE 2048
#define SMEM_X8_SCALES_OFF 203776
#define SMEM_X8_SCALES_STAGE_BYTES 256
#define SMEM_X8_SCALES_STRIDE 256
#define SMEM_X8_SCALE_WORDS_OFF 203776
#define SMEM_X8_SCALE_WORDS_STAGE_BYTES 256
#define SMEM_X8_SCALE_WORDS_STRIDE 256
#define SMEM_HSTAGE8_OFF 209456
#define SMEM_HSTAGE8_STAGE_BYTES 272
#define SMEM_HSTAGE8_STRIDE 272
#define SMEM_HSTAGE8_WORDS_OFF 209456
#define SMEM_HSTAGE8_WORDS_STAGE_BYTES 272
#define SMEM_HSTAGE8_WORDS_STRIDE 272
#define SMEM_PEAKS_OFF 209728
#define SMEM_PEAKS_STAGE_BYTES 96
#define SMEM_PEAKS_STRIDE 96
#define SMEM_TOTAL 209920
#define THREADS 192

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


__device__ __forceinline__ void tcgen05_mma_mxf4nvf4_bs(
    int taddr, uint64_t a_desc, uint64_t b_desc, uint32_t i_desc,
    int sfa_taddr, int sfb_taddr, int enable_input_d) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %6, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::4X"
        " [%0], %1, %2, %3, [%4], [%5], p;\n\t"
        "}\n"
        :: "r"(taddr), "l"(a_desc), "l"(b_desc),
           "r"(i_desc), "r"(sfa_taddr), "r"(sfb_taddr),
           "r"(enable_input_d));
}


__device__ __forceinline__ void tcgen05_mma_mxf8_bs(
    int taddr, uint64_t a_desc, uint64_t b_desc, uint32_t i_desc,
    int sfa_taddr, int sfb_taddr, int enable_input_d) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %6, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale"
        " [%0], %1, %2, %3, [%4], [%5], p;\n\t"
        "}\n"
        :: "r"(taddr), "l"(a_desc), "l"(b_desc),
           "r"(i_desc), "r"(sfa_taddr), "r"(sfb_taddr),
           "r"(enable_input_d));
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


__device__ __forceinline__ float approx_rcp(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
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


__device__ __forceinline__ void tmem_ld_x8(float* dst, int tmem_addr) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x8.b32"
        " {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=f"(dst[0]), "=f"(dst[1]), "=f"(dst[2]), "=f"(dst[3]),
          "=f"(dst[4]), "=f"(dst[5]), "=f"(dst[6]), "=f"(dst[7])
        : "r"(tmem_addr));
}


__device__ __forceinline__ void tmem_ld_x8_wait(float* dst, int addr) {
    tmem_ld_x8(dst, addr);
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

__global__ __launch_bounds__(192, 1) __cluster_dims__(9,1,1) void
kernel_mm3_moe_ffn_q_row(__nv_bfloat16* __restrict__ Xn, int* __restrict__ Ids, uint8_t* __restrict__ UpPages, uint8_t* __restrict__ DownPages, float* __restrict__ Gs13, float* __restrict__ Gs2, __nv_bfloat16* __restrict__ Y, unsigned long long* __restrict__ Trace, uint8_t* __restrict__ SharedUp, uint8_t* __restrict__ SharedDown, __nv_bfloat16* __restrict__ Shared, float* __restrict__ XqScale, float a13, float a2, float g13, float g2)
{
    const int tid = threadIdx.x;
    const int warp = make_warp_uniform(tid / 32);
    const int lane = tid % 32;

    extern __shared__ __align__(1024) char smem_raw[];
    int smem;
    smem = (int)(unsigned long long)__cvta_generic_to_shared(smem_raw);

    const int mbar_base = smem;
    #define full_addr (mbar_base + 0)
    #define free_addr (mbar_base + 80)
    #define up_sf_addr (mbar_base + 160)
    #define x_ready_addr (mbar_base + 288)
    #define acc_ready_addr (mbar_base + 296)
    #define part_full_addr (mbar_base + 304)
    #define h_full_addr (mbar_base + 312)
    #define d_sf_addr (mbar_base + 320)
    #define d_acc_addr (mbar_base + 368)
    #define peak_full_addr (mbar_base + 416)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;
    const unsigned int clusters_x = gridDim.x / 9;
    const unsigned int cluster_id = ((blockIdx.z * gridDim.y + blockIdx.y) * clusters_x) + blockIdx.x / 9;
    const unsigned int num_clusters = clusters_x * gridDim.y * gridDim.z;

    int cta_rank;
    asm volatile("mov.b32 %0, %%cluster_ctarank;" : "=r"(cta_rank));

    // Kernel setup ops
    uint8_t* ring = reinterpret_cast<uint8_t*>(smem_raw + 1024);
    const int ring_addr = smem + 1024;
    unsigned int* ring_words = reinterpret_cast<unsigned int*>(smem_raw + 1024);
    const int ring_words_addr = smem + 1024;
    uint8_t* smem_w = reinterpret_cast<uint8_t*>(smem_raw + 1024);
    const int smem_w_addr = smem + 1024;
    uint8_t* smem_x = reinterpret_cast<uint8_t*>(smem_raw + 185344);
    const int smem_x_addr = smem + 185344;
    unsigned int* x_words = reinterpret_cast<unsigned int*>(smem_raw + 185344);
    const int x_words_addr = smem + 185344;
    uint8_t* smem_atom = reinterpret_cast<uint8_t*>(smem_raw + 201728);
    const int smem_atom_addr = smem + 201728;
    unsigned int* atom_words = reinterpret_cast<unsigned int*>(smem_raw + 201728);
    const int atom_words_addr = smem + 201728;
    uint8_t* x_scales = reinterpret_cast<uint8_t*>(smem_raw + 203776);
    const int x_scales_addr = smem + 203776;
    unsigned int* x_scale_words = reinterpret_cast<unsigned int*>(smem_raw + 203776);
    const int x_scale_words_addr = smem + 203776;
    float* partials = reinterpret_cast<float*>(smem_raw + 204288);
    const int partials_addr = smem + 204288;
    unsigned int* tscale_words = reinterpret_cast<unsigned int*>(smem_raw + 208384);
    const int tscale_words_addr = smem + 208384;
    float* xchg = reinterpret_cast<float*>(smem_raw + 208432);
    const int xchg_addr = smem + 208432;
    uint8_t* hstage = reinterpret_cast<uint8_t*>(smem_raw + 209456);
    const int hstage_addr = smem + 209456;
    unsigned int* hstage_words = reinterpret_cast<unsigned int*>(smem_raw + 209456);
    const int hstage_words_addr = smem + 209456;
    uint8_t* smem_w8 = reinterpret_cast<uint8_t*>(smem_raw + 1024);
    const int smem_w8_addr = smem + 1024;
    uint8_t* smem_x8 = reinterpret_cast<uint8_t*>(smem_raw + 185344);
    const int smem_x8_addr = smem + 185344;
    unsigned int* x8_words = reinterpret_cast<unsigned int*>(smem_raw + 185344);
    const int x8_words_addr = smem + 185344;
    uint8_t* smem_atom8 = reinterpret_cast<uint8_t*>(smem_raw + 201728);
    const int smem_atom8_addr = smem + 201728;
    unsigned int* atom8_words = reinterpret_cast<unsigned int*>(smem_raw + 201728);
    const int atom8_words_addr = smem + 201728;
    uint8_t* x8_scales = reinterpret_cast<uint8_t*>(smem_raw + 203776);
    const int x8_scales_addr = smem + 203776;
    unsigned int* x8_scale_words = reinterpret_cast<unsigned int*>(smem_raw + 203776);
    const int x8_scale_words_addr = smem + 203776;
    uint8_t* hstage8 = reinterpret_cast<uint8_t*>(smem_raw + 209456);
    const int hstage8_addr = smem + 209456;
    unsigned int* hstage8_words = reinterpret_cast<unsigned int*>(smem_raw + 209456);
    const int hstage8_words_addr = smem + 209456;
    float* peaks = reinterpret_cast<float*>(smem_raw + 209728);
    const int peaks_addr = smem + 209728;

    // Mbarrier init (10 pipeline groups, 0 ordered-sequence groups, 53 barriers)
    // Mbarriers at smem_raw[0..424)

    if (warp == 0) {
        uint32_t leader = elect_sync();
        if (leader) {
            // full: 10 barriers, init_count=1
            mbarrier_init(smem + 0, 1);
            mbarrier_init(smem + 8, 1);
            mbarrier_init(smem + 16, 1);
            mbarrier_init(smem + 24, 1);
            mbarrier_init(smem + 32, 1);
            mbarrier_init(smem + 40, 1);
            mbarrier_init(smem + 48, 1);
            mbarrier_init(smem + 56, 1);
            mbarrier_init(smem + 64, 1);
            mbarrier_init(smem + 72, 1);
            // free: 10 barriers, init_count=1
            mbarrier_init(smem + 80, 1);
            mbarrier_init(smem + 88, 1);
            mbarrier_init(smem + 96, 1);
            mbarrier_init(smem + 104, 1);
            mbarrier_init(smem + 112, 1);
            mbarrier_init(smem + 120, 1);
            mbarrier_init(smem + 128, 1);
            mbarrier_init(smem + 136, 1);
            mbarrier_init(smem + 144, 1);
            mbarrier_init(smem + 152, 1);
            // up_sf: 16 barriers, init_count=4
            mbarrier_init(smem + 160, 4);
            mbarrier_init(smem + 168, 4);
            mbarrier_init(smem + 176, 4);
            mbarrier_init(smem + 184, 4);
            mbarrier_init(smem + 192, 4);
            mbarrier_init(smem + 200, 4);
            mbarrier_init(smem + 208, 4);
            mbarrier_init(smem + 216, 4);
            mbarrier_init(smem + 224, 4);
            mbarrier_init(smem + 232, 4);
            mbarrier_init(smem + 240, 4);
            mbarrier_init(smem + 248, 4);
            mbarrier_init(smem + 256, 4);
            mbarrier_init(smem + 264, 4);
            mbarrier_init(smem + 272, 4);
            mbarrier_init(smem + 280, 4);
            // x_ready: 1 barriers, init_count=1
            mbarrier_init(smem + 288, 1);
            // acc_ready: 1 barriers, init_count=1
            mbarrier_init(smem + 296, 1);
            // part_full: 1 barriers, init_count=1
            mbarrier_init(smem + 304, 1);
            // h_full: 1 barriers, init_count=1
            mbarrier_init(smem + 312, 1);
            // d_sf: 6 barriers, init_count=4
            mbarrier_init(smem + 320, 4);
            mbarrier_init(smem + 328, 4);
            mbarrier_init(smem + 336, 4);
            mbarrier_init(smem + 344, 4);
            mbarrier_init(smem + 352, 4);
            mbarrier_init(smem + 360, 4);
            // d_acc: 6 barriers, init_count=1
            mbarrier_init(smem + 368, 1);
            mbarrier_init(smem + 376, 1);
            mbarrier_init(smem + 384, 1);
            mbarrier_init(smem + 392, 1);
            mbarrier_init(smem + 400, 1);
            mbarrier_init(smem + 408, 1);
            // peak_full: 1 barriers, init_count=1
            mbarrier_init(smem + 416, 1);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncwarp();

    // TMEM alloc (512 columns, 432 used)
    volatile int* tmem_addr_storage = (volatile int*)(smem_raw + 424);
    if (warp == 0) {
        int _tmem_hold = smem + 424;
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(_tmem_hold), "r"(512) : "memory");
        __syncwarp();
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }

    __syncthreads();
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

    const int taddr = tmem_addr_storage[0];

    // Kernel post-init ops
    const int tmem_up_acc = taddr;
    const int tmem_up_w_sf = taddr + 16;
    const int tmem_up_x_sf = taddr + 144;
    const int tmem_dn_sfb = taddr + 272;
    const int tmem_dn_sfa = taddr + 288;
    const int tmem_dn_acc = taddr + 384;

    // ---- Role: load ----
    if (warp == 0) {
        { // load_main
            if (blockIdx.x < 9) {
                int rank_l = blockIdx.x % 9;
                unsigned long long sh_up = (unsigned long long)(rank_l % 3 * 48 + rank_l / 3 * 16) * 16896;
                int pages_l = 16 + 2 * ((47 - rank_l) / 9 + 1);
                unsigned long long policy = 1364590687093260288;
                #pragma unroll 1
                for (int i_l = 0; i_l < pages_l; i_l++) {
                    if (i_l == 4) {
                        if (elect_sync()) {
                            { uint64_t prefetch_policy; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(prefetch_policy)); asm volatile("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0], %1, %2;" :: "l"((uint64_t)(SharedUp + (sh_up + 67584))), "r"((uint32_t)(67584)), "l"(prefetch_policy) : "memory"); }
                            { uint64_t prefetch_policy; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(prefetch_policy)); asm volatile("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0], %1, %2;" :: "l"((uint64_t)(SharedUp + (sh_up + 135168))), "r"((uint32_t)(67584)), "l"(prefetch_policy) : "memory"); }
                            { uint64_t prefetch_policy; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(prefetch_policy)); asm volatile("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0], %1, %2;" :: "l"((uint64_t)(SharedUp + (sh_up + 202752))), "r"((uint32_t)(67584)), "l"(prefetch_policy) : "memory"); }
                            #pragma unroll 1
                            for (int k_p = 0; k_p < (47 - rank_l) / 9 + 1; k_p++) {
                                { uint64_t prefetch_policy; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(prefetch_policy)); asm volatile("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0], %1, %2;" :: "l"((uint64_t)(SharedDown + ((unsigned long long)((rank_l + k_p * 9) * 2) * 16896))), "r"((uint32_t)(33792)), "l"(prefetch_policy) : "memory"); }
                            }
                        }
                        mbarrier_wait(x_ready_addr, 0);
                    }
                    int slot_r = i_l % 10;
                    mbarrier_wait(free_addr + (slot_r) * 8, i_l / 10 % 2 ^ 1);
                    int j_l = i_l - 16;
                    if (elect_sync()) {
                        mbarrier_arrive_expect_tx(full_addr + (slot_r) * 8, 16896);
                        if (i_l < 16) {
                            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                                "[%0], [%1], %2, [%3], %4;"
                                :: "r"(ring_addr + (unsigned int)(slot_r * 18432)), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(SharedUp) + ((unsigned long long)(sh_up + (unsigned long long)i_l * 16896) * (unsigned long long)1))), "r"((uint32_t)(16896)),
                                   "r"(full_addr + (slot_r) * 8), "l"(policy) : "memory");
                        } else {
                            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                                "[%0], [%1], %2, [%3], %4;"
                                :: "r"(ring_addr + (unsigned int)(slot_r * 18432)), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(SharedDown) + ((unsigned long long)((unsigned long long)((rank_l + j_l / 2 * 9) * 2 + j_l % 2) * 16896) * (unsigned long long)1))), "r"((uint32_t)(16896)),
                                   "r"(full_addr + (slot_r) * 8), "l"(policy) : "memory");
                        }
                    }
                }
            } else {
                asm volatile("griddepcontrol.wait;" ::: "memory");
                int lane_u = lane;
                int expert_u = -1;
                if (lane_u < 16) {
                    int _vec_load_0[1];
                    {
                        uint32_t _scalar_bits_0;
                        asm volatile("ld.global.cg.b32 %0, [%1];"
                            : "=r"(_scalar_bits_0) : "l"((const void*)(Ids + (lane_u))) : "memory");
                        _vec_load_0[0] = (int32_t)_scalar_bits_0;
                    }
                    int id_value = _vec_load_0[0];
                    expert_u = id_value;
                }
                unsigned int bit = 0;
                if (expert_u >= 0 && expert_u < 32) {
                    bit = (unsigned int)(1 << expert_u);
                }
                unsigned int _shfl_xor_0 = __shfl_xor_sync(0xFFFFFFFF, bit, 16);
                bit = bit | _shfl_xor_0;
                unsigned int _shfl_xor_1 = __shfl_xor_sync(0xFFFFFFFF, bit, 8);
                bit = bit | _shfl_xor_1;
                unsigned int _shfl_xor_2 = __shfl_xor_sync(0xFFFFFFFF, bit, 4);
                bit = bit | _shfl_xor_2;
                unsigned int _shfl_xor_3 = __shfl_xor_sync(0xFFFFFFFF, bit, 2);
                bit = bit | _shfl_xor_3;
                unsigned int _shfl_xor_4 = __shfl_xor_sync(0xFFFFFFFF, bit, 1);
                bit = bit | _shfl_xor_4;
                unsigned int bit_0 = 0;
                if (expert_u >= 32 && expert_u < 64) {
                    bit_0 = (unsigned int)(1 << expert_u - 32);
                }
                unsigned int _shfl_xor_5 = __shfl_xor_sync(0xFFFFFFFF, bit_0, 16);
                bit_0 = bit_0 | _shfl_xor_5;
                unsigned int _shfl_xor_6 = __shfl_xor_sync(0xFFFFFFFF, bit_0, 8);
                bit_0 = bit_0 | _shfl_xor_6;
                unsigned int _shfl_xor_7 = __shfl_xor_sync(0xFFFFFFFF, bit_0, 4);
                bit_0 = bit_0 | _shfl_xor_7;
                unsigned int _shfl_xor_8 = __shfl_xor_sync(0xFFFFFFFF, bit_0, 2);
                bit_0 = bit_0 | _shfl_xor_8;
                unsigned int _shfl_xor_9 = __shfl_xor_sync(0xFFFFFFFF, bit_0, 1);
                bit_0 = bit_0 | _shfl_xor_9;
                unsigned int bit_1 = 0;
                if (expert_u >= 64 && expert_u < 96) {
                    bit_1 = (unsigned int)(1 << expert_u - 64);
                }
                unsigned int _shfl_xor_10 = __shfl_xor_sync(0xFFFFFFFF, bit_1, 16);
                bit_1 = bit_1 | _shfl_xor_10;
                unsigned int _shfl_xor_11 = __shfl_xor_sync(0xFFFFFFFF, bit_1, 8);
                bit_1 = bit_1 | _shfl_xor_11;
                unsigned int _shfl_xor_12 = __shfl_xor_sync(0xFFFFFFFF, bit_1, 4);
                bit_1 = bit_1 | _shfl_xor_12;
                unsigned int _shfl_xor_13 = __shfl_xor_sync(0xFFFFFFFF, bit_1, 2);
                bit_1 = bit_1 | _shfl_xor_13;
                unsigned int _shfl_xor_14 = __shfl_xor_sync(0xFFFFFFFF, bit_1, 1);
                bit_1 = bit_1 | _shfl_xor_14;
                unsigned int bit_2 = 0;
                if (expert_u >= 96 && expert_u < 128) {
                    bit_2 = (unsigned int)(1 << expert_u - 96);
                }
                unsigned int _shfl_xor_15 = __shfl_xor_sync(0xFFFFFFFF, bit_2, 16);
                bit_2 = bit_2 | _shfl_xor_15;
                unsigned int _shfl_xor_16 = __shfl_xor_sync(0xFFFFFFFF, bit_2, 8);
                bit_2 = bit_2 | _shfl_xor_16;
                unsigned int _shfl_xor_17 = __shfl_xor_sync(0xFFFFFFFF, bit_2, 4);
                bit_2 = bit_2 | _shfl_xor_17;
                unsigned int _shfl_xor_18 = __shfl_xor_sync(0xFFFFFFFF, bit_2, 2);
                bit_2 = bit_2 | _shfl_xor_18;
                unsigned int _shfl_xor_19 = __shfl_xor_sync(0xFFFFFFFF, bit_2, 1);
                bit_2 = bit_2 | _shfl_xor_19;
                int slot_l = (blockIdx.x - 9) / 9;
                int _popc_0 = __popc(bit);
                int _popc_1 = __popc(bit_0);
                int _popc_2 = __popc(bit_1);
                int _popc_3 = __popc(bit_2);
                if (slot_l < _popc_0 + _popc_1 + _popc_2 + _popc_3) {
                    int rank_l_1 = blockIdx.x % 9;
                    int found = 0;
                    int remaining = slot_l;
                    int _popc_4 = __popc(bit);
                    int count_w = _popc_4;
                    if (remaining >= 0 && remaining < count_w) {
                        unsigned int bits = bit;
                        #pragma unroll 1
                        for (int _clear = 0; _clear < remaining; _clear++) {
                            bits = bits & bits - 1;
                        }
                        int _ffs_0 = __ffs(bits);
                        found = _ffs_0 - 1;
                    }
                    remaining = remaining - count_w;
                    int _popc_5 = __popc(bit_0);
                    int count_w_0 = _popc_5;
                    if (remaining >= 0 && remaining < count_w_0) {
                        unsigned int bits_1 = bit_0;
                        #pragma unroll 1
                        for (int _clear_1 = 0; _clear_1 < remaining; _clear_1++) {
                            bits_1 = bits_1 & bits_1 - 1;
                        }
                        int _ffs_1 = __ffs(bits_1);
                        found = 32 + _ffs_1 - 1;
                    }
                    remaining = remaining - count_w_0;
                    int _popc_6 = __popc(bit_1);
                    int count_w_1 = _popc_6;
                    if (remaining >= 0 && remaining < count_w_1) {
                        unsigned int bits_2 = bit_1;
                        #pragma unroll 1
                        for (int _clear_2 = 0; _clear_2 < remaining; _clear_2++) {
                            bits_2 = bits_2 & bits_2 - 1;
                        }
                        int _ffs_2 = __ffs(bits_2);
                        found = 64 + _ffs_2 - 1;
                    }
                    remaining = remaining - count_w_1;
                    int _popc_7 = __popc(bit_2);
                    int count_w_2 = _popc_7;
                    if (remaining >= 0 && remaining < count_w_2) {
                        unsigned int bits_3 = bit_2;
                        #pragma unroll 1
                        for (int _clear_3 = 0; _clear_3 < remaining; _clear_3++) {
                            bits_3 = bits_3 & bits_3 - 1;
                        }
                        int _ffs_3 = __ffs(bits_3);
                        found = 96 + _ffs_3 - 1;
                    }
                    remaining = remaining - count_w_2;
                    int expert_l = found;
                    unsigned long long up_base = (unsigned long long)((expert_l * 3 + rank_l_1 % 3) * 24 + rank_l_1 / 3 * 8) * 18432;
                    unsigned long long down_base = (unsigned long long)(expert_l * 48 + rank_l_1) * 18432;
                    int pages_l_1 = 8 + ((47 - rank_l_1) / 9 + 1);
                    unsigned long long policy_1 = 1364590687093260288;
                    #pragma unroll 1
                    for (int i_l_1 = 0; i_l_1 < pages_l_1; i_l_1++) {
                        if (i_l_1 == 4) {
                            mbarrier_wait(x_ready_addr, 0);
                        }
                        int slot_r_1 = i_l_1 % 10;
                        mbarrier_wait(free_addr + (slot_r_1) * 8, i_l_1 / 10 % 2 ^ 1);
                        if (elect_sync()) {
                            mbarrier_arrive_expect_tx(full_addr + (slot_r_1) * 8, 18432);
                            if (i_l_1 < 8) {
                                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                                    "[%0], [%1], %2, [%3], %4;"
                                    :: "r"(ring_addr + (unsigned int)(slot_r_1 * 18432)), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(UpPages) + ((unsigned long long)(up_base + (unsigned long long)i_l_1 * 18432) * (unsigned long long)1))), "r"((uint32_t)(18432)),
                                       "r"(full_addr + (slot_r_1) * 8), "l"(policy_1) : "memory");
                            } else {
                                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                                    "[%0], [%1], %2, [%3], %4;"
                                    :: "r"(ring_addr + (unsigned int)(slot_r_1 * 18432)), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(DownPages) + ((unsigned long long)(down_base + (unsigned long long)((i_l_1 - 8) * 9) * 18432) * (unsigned long long)1))), "r"((uint32_t)(18432)),
                                       "r"(full_addr + (slot_r_1) * 8), "l"(policy_1) : "memory");
                            }
                        }
                    }
                }
            }
        }
    }
    // ---- Role: mma ----
    if (warp == 1) {
        { // mma_main
            if (blockIdx.x < 9) {
                int rank_m = blockIdx.x % 9;
                mbarrier_wait(x_ready_addr, 0);
                #pragma unroll 1
                for (int ks_m = 0; ks_m < 16; ks_m++) {
                    mbarrier_wait(full_addr + (ks_m % 10) * 8, ks_m / 10 % 2);
                    mbarrier_wait(up_sf_addr + (ks_m) * 8, 0);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    int init_m = ((ks_m == 0) ? 1 : 0);
                    int _mma_a_lo_0 = make_warp_uniform((((smem_w8_addr) >> 4) & 0x3FFF) + (ks_m % 10) * 1152);
                    int _mma_b_lo_0 = make_warp_uniform((((smem_x8_addr) >> 4) & 0x3FFF) + (ks_m) * 64);
                    if (elect_sync()) {
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_mma_a_lo_0) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_mma_b_lo_0) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf8_bs(tmem_up_acc, a_desc + 0, b_desc + 0,
                                0x8820000U, tmem_up_w_sf + ks_m * 4, tmem_up_x_sf + ks_m * 2, ((init_m) ? 0 : 1));
                            tcgen05_mma_mxf8_bs(tmem_up_acc, a_desc + 2, b_desc + 2,
                                0x28820010U, tmem_up_w_sf + ks_m * 4, tmem_up_x_sf + ks_m * 2, 1);
                            tcgen05_mma_mxf8_bs(tmem_up_acc, a_desc + 4, b_desc + 4,
                                0x48820020U, tmem_up_w_sf + ks_m * 4, tmem_up_x_sf + ks_m * 2, 1);
                            tcgen05_mma_mxf8_bs(tmem_up_acc, a_desc + 6, b_desc + 6,
                                0x68820030U, tmem_up_w_sf + ks_m * 4, tmem_up_x_sf + ks_m * 2, 1);
                        }
                    }
                    elect_commit(free_addr + (ks_m % 10) * 8);
                    if (ks_m == 0) {
                    }
                }
                elect_commit(acc_ready_addr);
                #pragma unroll 1
                for (int k_m = 0; k_m < (47 - rank_m) / 9 + 1; k_m++) {
                    mbarrier_wait(d_sf_addr + (k_m) * 8, 0);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    int page_m = 16 + 2 * k_m;
                    int _mma_a_lo_1 = make_warp_uniform((((smem_w8_addr) >> 4) & 0x3FFF) + (page_m % 10) * 1152);
                    int _mma_b_lo_1 = make_warp_uniform((((smem_atom8_addr) >> 4) & 0x3FFF) + (0) * 64);
                    if (elect_sync()) {
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_mma_a_lo_1) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_mma_b_lo_1) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf8_bs((tmem_dn_acc + (k_m * 8)), a_desc + 0, b_desc + 0,
                                0x8820000U, tmem_dn_sfa + k_m * 16, tmem_dn_sfb, 0);
                            tcgen05_mma_mxf8_bs((tmem_dn_acc + (k_m * 8)), a_desc + 2, b_desc + 2,
                                0x28820010U, tmem_dn_sfa + k_m * 16, tmem_dn_sfb, 1);
                            tcgen05_mma_mxf8_bs((tmem_dn_acc + (k_m * 8)), a_desc + 4, b_desc + 4,
                                0x48820020U, tmem_dn_sfa + k_m * 16, tmem_dn_sfb, 1);
                            tcgen05_mma_mxf8_bs((tmem_dn_acc + (k_m * 8)), a_desc + 6, b_desc + 6,
                                0x68820030U, tmem_dn_sfa + k_m * 16, tmem_dn_sfb, 1);
                        }
                    }
                    int _mma_a_lo_2 = make_warp_uniform((((smem_w8_addr) >> 4) & 0x3FFF) + ((page_m + 1) % 10) * 1152);
                    int _mma_b_lo_2 = make_warp_uniform((((smem_atom8_addr) >> 4) & 0x3FFF) + (1) * 64);
                    if (elect_sync()) {
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_mma_a_lo_2) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_mma_b_lo_2) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf8_bs((tmem_dn_acc + (k_m * 8)), a_desc + 0, b_desc + 0,
                                0x8820000U, tmem_dn_sfa + (k_m * 16 + 4), tmem_dn_sfb + 2, 1);
                            tcgen05_mma_mxf8_bs((tmem_dn_acc + (k_m * 8)), a_desc + 2, b_desc + 2,
                                0x28820010U, tmem_dn_sfa + (k_m * 16 + 4), tmem_dn_sfb + 2, 1);
                            tcgen05_mma_mxf8_bs((tmem_dn_acc + (k_m * 8)), a_desc + 4, b_desc + 4,
                                0x48820020U, tmem_dn_sfa + (k_m * 16 + 4), tmem_dn_sfb + 2, 1);
                            tcgen05_mma_mxf8_bs((tmem_dn_acc + (k_m * 8)), a_desc + 6, b_desc + 6,
                                0x68820030U, tmem_dn_sfa + (k_m * 16 + 4), tmem_dn_sfb + 2, 1);
                        }
                    }
                    elect_commit(free_addr + (page_m % 10) * 8);
                    elect_commit(free_addr + ((page_m + 1) % 10) * 8);
                    elect_commit(d_acc_addr + (k_m) * 8);
                }
            } else {
                asm volatile("griddepcontrol.wait;" ::: "memory");
                int lane_u_1 = lane;
                int expert_u_1 = -1;
                if (lane_u_1 < 16) {
                    int _vec_load_1[1];
                    {
                        uint32_t _scalar_bits_0;
                        asm volatile("ld.global.cg.b32 %0, [%1];"
                            : "=r"(_scalar_bits_0) : "l"((const void*)(Ids + (lane_u_1))) : "memory");
                        _vec_load_1[0] = (int32_t)_scalar_bits_0;
                    }
                    int id_value_1 = _vec_load_1[0];
                    expert_u_1 = id_value_1;
                }
                unsigned int bit_3 = 0;
                if (expert_u_1 >= 0 && expert_u_1 < 32) {
                    bit_3 = (unsigned int)(1 << expert_u_1);
                }
                unsigned int _shfl_xor_20 = __shfl_xor_sync(0xFFFFFFFF, bit_3, 16);
                bit_3 = bit_3 | _shfl_xor_20;
                unsigned int _shfl_xor_21 = __shfl_xor_sync(0xFFFFFFFF, bit_3, 8);
                bit_3 = bit_3 | _shfl_xor_21;
                unsigned int _shfl_xor_22 = __shfl_xor_sync(0xFFFFFFFF, bit_3, 4);
                bit_3 = bit_3 | _shfl_xor_22;
                unsigned int _shfl_xor_23 = __shfl_xor_sync(0xFFFFFFFF, bit_3, 2);
                bit_3 = bit_3 | _shfl_xor_23;
                unsigned int _shfl_xor_24 = __shfl_xor_sync(0xFFFFFFFF, bit_3, 1);
                bit_3 = bit_3 | _shfl_xor_24;
                unsigned int bit_0_1 = 0;
                if (expert_u_1 >= 32 && expert_u_1 < 64) {
                    bit_0_1 = (unsigned int)(1 << expert_u_1 - 32);
                }
                unsigned int _shfl_xor_25 = __shfl_xor_sync(0xFFFFFFFF, bit_0_1, 16);
                bit_0_1 = bit_0_1 | _shfl_xor_25;
                unsigned int _shfl_xor_26 = __shfl_xor_sync(0xFFFFFFFF, bit_0_1, 8);
                bit_0_1 = bit_0_1 | _shfl_xor_26;
                unsigned int _shfl_xor_27 = __shfl_xor_sync(0xFFFFFFFF, bit_0_1, 4);
                bit_0_1 = bit_0_1 | _shfl_xor_27;
                unsigned int _shfl_xor_28 = __shfl_xor_sync(0xFFFFFFFF, bit_0_1, 2);
                bit_0_1 = bit_0_1 | _shfl_xor_28;
                unsigned int _shfl_xor_29 = __shfl_xor_sync(0xFFFFFFFF, bit_0_1, 1);
                bit_0_1 = bit_0_1 | _shfl_xor_29;
                unsigned int bit_1_1 = 0;
                if (expert_u_1 >= 64 && expert_u_1 < 96) {
                    bit_1_1 = (unsigned int)(1 << expert_u_1 - 64);
                }
                unsigned int _shfl_xor_30 = __shfl_xor_sync(0xFFFFFFFF, bit_1_1, 16);
                bit_1_1 = bit_1_1 | _shfl_xor_30;
                unsigned int _shfl_xor_31 = __shfl_xor_sync(0xFFFFFFFF, bit_1_1, 8);
                bit_1_1 = bit_1_1 | _shfl_xor_31;
                unsigned int _shfl_xor_32 = __shfl_xor_sync(0xFFFFFFFF, bit_1_1, 4);
                bit_1_1 = bit_1_1 | _shfl_xor_32;
                unsigned int _shfl_xor_33 = __shfl_xor_sync(0xFFFFFFFF, bit_1_1, 2);
                bit_1_1 = bit_1_1 | _shfl_xor_33;
                unsigned int _shfl_xor_34 = __shfl_xor_sync(0xFFFFFFFF, bit_1_1, 1);
                bit_1_1 = bit_1_1 | _shfl_xor_34;
                unsigned int bit_2_1 = 0;
                if (expert_u_1 >= 96 && expert_u_1 < 128) {
                    bit_2_1 = (unsigned int)(1 << expert_u_1 - 96);
                }
                unsigned int _shfl_xor_35 = __shfl_xor_sync(0xFFFFFFFF, bit_2_1, 16);
                bit_2_1 = bit_2_1 | _shfl_xor_35;
                unsigned int _shfl_xor_36 = __shfl_xor_sync(0xFFFFFFFF, bit_2_1, 8);
                bit_2_1 = bit_2_1 | _shfl_xor_36;
                unsigned int _shfl_xor_37 = __shfl_xor_sync(0xFFFFFFFF, bit_2_1, 4);
                bit_2_1 = bit_2_1 | _shfl_xor_37;
                unsigned int _shfl_xor_38 = __shfl_xor_sync(0xFFFFFFFF, bit_2_1, 2);
                bit_2_1 = bit_2_1 | _shfl_xor_38;
                unsigned int _shfl_xor_39 = __shfl_xor_sync(0xFFFFFFFF, bit_2_1, 1);
                bit_2_1 = bit_2_1 | _shfl_xor_39;
                int slot_m = (blockIdx.x - 9) / 9;
                int _popc_8 = __popc(bit_3);
                int _popc_9 = __popc(bit_0_1);
                int _popc_10 = __popc(bit_1_1);
                int _popc_11 = __popc(bit_2_1);
                if (slot_m < _popc_8 + _popc_9 + _popc_10 + _popc_11) {
                    int rank_m_1 = blockIdx.x % 9;
                    mbarrier_wait(x_ready_addr, 0);
                    #pragma unroll 1
                    for (int ks_m_1 = 0; ks_m_1 < 8; ks_m_1++) {
                        mbarrier_wait(full_addr + (ks_m_1) * 8, 0);
                        mbarrier_wait(up_sf_addr + (ks_m_1) * 8, 0);
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        int init_m_1 = ((ks_m_1 == 0) ? 1 : 0);
                        int _mma_a_lo_3 = make_warp_uniform((((smem_w_addr) >> 4) & 0x3FFF) + (ks_m_1) * 1152);
                        int _mma_b_lo_3 = make_warp_uniform((((smem_x_addr) >> 4) & 0x3FFF) + (ks_m_1) * 64);
                        if (elect_sync()) {
                            {
                                uint64_t a_desc = ((uint64_t)(uint32_t)_mma_a_lo_3) | ((uint64_t)0x40004040 << 32);
                                uint64_t b_desc = ((uint64_t)(uint32_t)_mma_b_lo_3) | ((uint64_t)0x40004040 << 32);

                                tcgen05_mma_mxf4nvf4_bs(tmem_up_acc, a_desc + 0, b_desc + 0,
                                    0x8020480U, tmem_up_w_sf + ks_m_1 * 16 + 0, tmem_up_x_sf + ks_m_1 * 16 + 0, ((init_m_1) ? 0 : 1));
                                tcgen05_mma_mxf4nvf4_bs(tmem_up_acc, a_desc + 2, b_desc + 2,
                                    0x8020480U, tmem_up_w_sf + ks_m_1 * 16 + 4, tmem_up_x_sf + ks_m_1 * 16 + 4, 1);
                                tcgen05_mma_mxf4nvf4_bs(tmem_up_acc, a_desc + 4, b_desc + 4,
                                    0x8020480U, tmem_up_w_sf + ks_m_1 * 16 + 8, tmem_up_x_sf + ks_m_1 * 16 + 8, 1);
                                tcgen05_mma_mxf4nvf4_bs(tmem_up_acc, a_desc + 6, b_desc + 6,
                                    0x8020480U, tmem_up_w_sf + ks_m_1 * 16 + 12, tmem_up_x_sf + ks_m_1 * 16 + 12, 1);
                            }
                        }
                        elect_commit(free_addr + (ks_m_1) * 8);
                        if (ks_m_1 == 0) {
                        }
                    }
                    elect_commit(acc_ready_addr);
                    #pragma unroll 1
                    for (int k_m_1 = 0; k_m_1 < (47 - rank_m_1) / 9 + 1; k_m_1++) {
                        mbarrier_wait(d_sf_addr + (k_m_1) * 8, 0);
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        int _mma_a_lo_4 = make_warp_uniform((((smem_w_addr) >> 4) & 0x3FFF) + ((8 + k_m_1) % 10) * 1152);
                        int _mma_b_lo_4 = make_warp_uniform((((smem_atom_addr) >> 4) & 0x3FFF) + (0) * 64);
                        if (elect_sync()) {
                            {
                                uint64_t a_desc = ((uint64_t)(uint32_t)_mma_a_lo_4) | ((uint64_t)0x40004040 << 32);
                                uint64_t b_desc = ((uint64_t)(uint32_t)_mma_b_lo_4) | ((uint64_t)0x40004040 << 32);

                                tcgen05_mma_mxf4nvf4_bs((tmem_dn_acc + (k_m_1 * 8)), a_desc + 0, b_desc + 0,
                                    0x8020480U, tmem_dn_sfa + k_m_1 * 16 + 0, tmem_dn_sfb + 0, 0);
                                tcgen05_mma_mxf4nvf4_bs((tmem_dn_acc + (k_m_1 * 8)), a_desc + 2, b_desc + 2,
                                    0x8020480U, tmem_dn_sfa + k_m_1 * 16 + 4, tmem_dn_sfb + 4, 1);
                                tcgen05_mma_mxf4nvf4_bs((tmem_dn_acc + (k_m_1 * 8)), a_desc + 4, b_desc + 4,
                                    0x8020480U, tmem_dn_sfa + k_m_1 * 16 + 8, tmem_dn_sfb + 8, 1);
                                tcgen05_mma_mxf4nvf4_bs((tmem_dn_acc + (k_m_1 * 8)), a_desc + 6, b_desc + 6,
                                    0x8020480U, tmem_dn_sfa + k_m_1 * 16 + 12, tmem_dn_sfb + 12, 1);
                            }
                        }
                        elect_commit(d_acc_addr + (k_m_1) * 8);
                    }
                }
            }
        }
    }
    // ---- Role: aux ----
    if (warp >= 2 && warp <= 5) {
        { // aux_main
            if (blockIdx.x < 9) {
                if (warp == 2) {
                }
                int rank_a = blockIdx.x % 9;
                int tile_a = rank_a % 3;
                int split_a = rank_a / 3;
                int downs_a = (47 - rank_a) / 9 + 1;
                int tid_0 = tid - 64;
                unsigned int raw8[32];
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                int lane_1 = lane;
                int quarter = warp % 4;
                int row_t = quarter * 32 + lane_1;
                int column = taddr + (unsigned int)(quarter * 32 << 16);
                if (warp == 2) {
                }
                #pragma unroll
                for (int zi = 0; zi < 2; zi++) {
                    int z_idx = zi * 128 + tid_0;
                    if (z_idx < 256) {
                        atom8_words[z_idx / 128 * 256 + 128 + z_idx % 128] = 0;
                    }
                }
                if (tid_0 < 64) {
                    int z_row = tid_0 / 16;
                    int z_unit = 4 + tid_0 / 4 % 4;
                    atom8_words[256 + z_row * 32 + (z_unit ^ z_row) * 4 + tid_0 % 4] = 0;
                }
                if (tid_0 < 4) {
                    hstage8_words[64 + tid_0] = 0;
                }
                #pragma unroll
                for (int word = 0; word < 32; word++) {
                    x8_words[word * 128 + tid_0] = 0;
                }
                asm volatile("barrier.sync 14, 128;" ::: "memory");
                asm volatile("griddepcontrol.wait;" ::: "memory");
                #pragma unroll
                for (int item_q8 = 0; item_q8 < 2; item_q8++) {
                    int block_q8 = item_q8 * 128 + tid_0;
                    if (block_q8 < 256) {
                        int token_q8 = block_q8 / 64;
                        int kb_q8 = block_q8 % 64;
                        unsigned int packed_q8[8];
                        int src_q8 = (token_q8 * 9792 + 3456 + split_a * 2048 + kb_q8 * 32) / 2;
                        {
                            const uint4* _vptr_0 = reinterpret_cast<const uint4*>(Xn + src_q8);
                            uint4* _vdst_0 = reinterpret_cast<uint4*>(&packed_q8[0]);
                            #pragma unroll
                            for (int _blk = 0; _blk < 1; _blk++) {
                                asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                                    : "=r"(_vdst_0[_blk].x), "=r"(_vdst_0[_blk].y), "=r"(_vdst_0[_blk].z), "=r"(_vdst_0[_blk].w) : "l"((const void*)(_vptr_0 + _blk)) : "memory");
                            }
                        }
                        {
                            const uint4* _vptr_1 = reinterpret_cast<const uint4*>(Xn + src_q8 + 8);
                            uint4* _vdst_1 = reinterpret_cast<uint4*>(&packed_q8[4]);
                            #pragma unroll
                            for (int _blk = 0; _blk < 1; _blk++) {
                                asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                                    : "=r"(_vdst_1[_blk].x), "=r"(_vdst_1[_blk].y), "=r"(_vdst_1[_blk].z), "=r"(_vdst_1[_blk].w) : "l"((const void*)(_vptr_1 + _blk)) : "memory");
                            }
                        }
                        #pragma unroll
                        for (int half_q = 0; half_q < 2; half_q++) {
                            int unit_q8 = 2 * (kb_q8 % 4) + half_q ^ token_q8;
                            int base_q8 = (kb_q8 / 4 * 1024 + token_q8 * 128 + unit_q8 * 16) / 4;
                            #pragma unroll
                            for (int w_q8 = 0; w_q8 < 4; w_q8++) {
                                x8_words[base_q8 + w_q8] = packed_q8[4 * half_q + w_q8];
                            }
                        }
                    }
                }
                if (tid_0 < 16) {
                    int row_s8 = tid_0 / 4;
                    int chunk_s8 = tid_0 % 4;
                    unsigned int scale_q8[4];
                    {
                        const uint4* _vptr_2 = reinterpret_cast<const uint4*>(Xn + (row_s8 * 9792 + 9600 + split_a * 64 + chunk_s8 * 16) / 2);
                        uint4* _vdst_2 = reinterpret_cast<uint4*>(&scale_q8[0]);
                        #pragma unroll
                        for (int _blk = 0; _blk < 1; _blk++) {
                            asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                                : "=r"(_vdst_2[_blk].x), "=r"(_vdst_2[_blk].y), "=r"(_vdst_2[_blk].z), "=r"(_vdst_2[_blk].w) : "l"((const void*)(_vptr_2 + _blk)) : "memory");
                        }
                    }
                    #pragma unroll
                    for (int w_s8 = 0; w_s8 < 4; w_s8++) {
                        x8_scale_words[row_s8 * 16 + chunk_s8 * 4 + w_s8] = scale_q8[w_s8];
                    }
                }
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                asm volatile("barrier.sync 14, 128;" ::: "memory");
                if (warp == 2) {
                    if (elect_sync()) {
                        mbarrier_arrive(x_ready_addr);
                    }
                }
                if (warp == 2) {
                }
                if (warp == 2) {
                    if (elect_sync()) {
                        mbarrier_arrive_expect_tx(h_full_addr, 816);
                        if (split_a == 0) {
                            mbarrier_arrive_expect_tx(part_full_addr, 4096);
                        }
                    }
                }
                #pragma unroll 1
                for (int ks_a = 0; ks_a < 16; ks_a++) {
                    mbarrier_wait(full_addr + (ks_a % 10) * 8, ks_a / 10 % 2);
                    if (ks_a == 0) {
                        if (warp == 2) {
                        }
                    }
                    unsigned int w8_sf[4];
                    unsigned int x8_sf[1];
                    int sbase8 = (ks_a % 10 * 18432 + 16384) / 4;
                    #pragma unroll
                    for (int c = 0; c < 4; c++) {
                        w8_sf[c] = ring_words[sbase8 + 32 * c + lane_1];
                    }
                    x8_sf[0] = 0;
                    if (lane_1 < 4) {
                        x8_sf[0] = x8_scale_words[lane_1 * 16 + ks_a];
                    }
                    asm volatile(
                        "tcgen05.st.sync.aligned.32x32b.x4.b32"
                        " [%0], {%1, %2, %3, %4};"
                        :: "r"(column + 16 + ks_a * 4), "r"(w8_sf[0]), "r"(w8_sf[1]), "r"(w8_sf[2]), "r"(w8_sf[3]));
                    asm volatile(
                        "tcgen05.st.sync.aligned.32x32b.x1.b32"
                        " [%0], {%1};"
                        :: "r"(column + 144 + ks_a * 2), "r"(x8_sf[0]));
                    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    if (elect_sync()) {
                        mbarrier_arrive(up_sf_addr + (ks_a) * 8);
                    }
                }
                mbarrier_wait(acc_ready_addr, 0);
                asm volatile("tcgen05.fence::after_thread_sync;");
                if (warp == 2) {
                }
                float _tmem_load_0[8];
                tmem_ld_x8(&_tmem_load_0[0], taddr + (unsigned int)(row_t << 16));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                if (split_a != 0) {
                    uint32_t _mapa_0;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mapa_0) : "r"(partials_addr + (unsigned int)(((split_a - 1) * 128 + row_t) * 16)), "r"(tile_a));
                    uint32_t _mapa_1;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mapa_1) : "r"(part_full_addr), "r"(tile_a));
                    asm volatile(
                        "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                        :: "r"(_mapa_0), "r"(__float_as_uint(_tmem_load_0[0])), "r"(__float_as_uint(_tmem_load_0[1])), "r"(__float_as_uint(_tmem_load_0[2])), "r"(__float_as_uint(_tmem_load_0[3])), "r"(_mapa_1) : "memory");
                    if (warp == 2) {
                    }
                } else {
                    mbarrier_wait_cluster_hint(part_full_addr, 0, 10000000);
                    if (warp == 2) {
                    }
                    float gu[4];
                    #pragma unroll
                    for (int n = 0; n < 4; n++) {
                        __nv_bfloat16 _cvt_bf16_0 = __float2bfloat16(_tmem_load_0[n] + partials[row_t * 4 + n] + partials[(128 + row_t) * 4 + n]);
                        float _cvt_f32_0 = __bfloat162float(_cvt_bf16_0);
                        gu[n] = _cvt_f32_0;
                    }
                    if (quarter >= 2) {
                        #pragma unroll
                        for (int n_1 = 0; n_1 < 4; n_1++) {
                            xchg[(row_t - 64) * 4 + n_1] = gu[n_1];
                        }
                    }
                    asm volatile("barrier.sync 14, 128;" ::: "memory");
                    if (quarter < 2) {
                        #pragma unroll
                        for (int n_2 = 0; n_2 < 4; n_2++) {
                            float _min_0 = fminf(gu[n_2], 7.0f);
                            float gate_v = _min_0;
                            float _max_0 = max_noftz(xchg[row_t * 4 + n_2], -7.0f);
                            float _min_1 = fminf(_max_0, 7.0f);
                            float up_v = _min_1;
                            float _exp_0 = expf(-(1.702f * gate_v));
                            float _fdiv_rn_0 = __fdiv_rn(1.0f, 1.0f + _exp_0);
                            float sig = _fdiv_rn_0;
                            __nv_bfloat16 _cvt_bf16_1 = __float2bfloat16(gate_v * sig * (up_v + 1.0f));
                            float _cvt_f32_1 = __bfloat162float(_cvt_bf16_1);
                            float h = _cvt_f32_1;
                            float _fabs_0 = fabsf(h);
                            float amax_h = _fabs_0;
                            float _shfl_xor_40 = __shfl_xor_sync(0xFFFFFFFF, amax_h, 16);
                            float _max_1 = max_noftz(amax_h, _shfl_xor_40);
                            amax_h = _max_1;
                            float _shfl_xor_41 = __shfl_xor_sync(0xFFFFFFFF, amax_h, 8);
                            float _max_2 = max_noftz(amax_h, _shfl_xor_41);
                            amax_h = _max_2;
                            float _shfl_xor_42 = __shfl_xor_sync(0xFFFFFFFF, amax_h, 4);
                            float _max_3 = max_noftz(amax_h, _shfl_xor_42);
                            amax_h = _max_3;
                            float _shfl_xor_43 = __shfl_xor_sync(0xFFFFFFFF, amax_h, 2);
                            float _max_4 = max_noftz(amax_h, _shfl_xor_43);
                            amax_h = _max_4;
                            float _shfl_xor_44 = __shfl_xor_sync(0xFFFFFFFF, amax_h, 1);
                            float _max_5 = max_noftz(amax_h, _shfl_xor_44);
                            amax_h = _max_5;
                            unsigned int bits_q = __as_u32(amax_h * 0.002232142857142857f);
                            unsigned int exp_q = bits_q >> 23 & 255;
                            unsigned int man_q = bits_q & 8388607;
                            unsigned int code_q = exp_q;
                            if (man_q != 0) {
                                code_q = exp_q + 1;
                                if (exp_q == 0) {
                                    if (man_q <= 4194304) {
                                        code_q = exp_q;
                                    }
                                }
                            }
                            if (code_q > 254) {
                                code_q = 254;
                            }
                            unsigned int inv_bits = 254 - code_q << 23;
                            if (code_q == 0) {
                                inv_bits = 0;
                            }
                            float _min_2 = fminf(h * __uint_as_float(inv_bits), 448.0f);
                            float _max_6 = max_noftz(_min_2, -448.0f);
                            uint8_t _fp8_encode_raw_0;
                            float _fp8_encode_decoded_0;
                            uint16_t _e4m3x2_encode_3;
                            uint32_t _f16x2_encode_3;
                            asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_encode_3) : "f"(0.0f), "f"(_max_6));
                            _fp8_encode_raw_0 = (uint8_t)(_e4m3x2_encode_3 & 0x00ffu);
                            asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_encode_3) : "h"(_e4m3x2_encode_3));
                            uint16_t _fp8_encode_h0_3 = (uint16_t)(_f16x2_encode_3 & 0xffffu);
                            asm volatile("cvt.f32.f16 %0, %1;" : "=f"(_fp8_encode_decoded_0) : "h"(_fp8_encode_h0_3));
                            hstage8[n_2 * 64 + row_t] = _fp8_encode_raw_0;
                            if (lane_1 == 0) {
                                hstage8[256 + n_2 * 2 + quarter] = (uint8_t)code_q;
                            }
                        }
                    }
                    asm volatile("barrier.sync 14, 128;" ::: "memory");
                    #pragma unroll
                    for (int it = 0; it < 2; it++) {
                        int p_idx = it * 128 + tid_0;
                        if (p_idx < 153) {
                            int dest = p_idx / 17;
                            int piece = p_idx % 17;
                            uint32_t _mapa_2;
                            asm volatile(
                                "mapa.shared::cluster.u32 %0, %1, %2;"
                                : "=r"(_mapa_2) : "r"(h_full_addr), "r"(dest));
                            if (piece < 16) {
                                int p_row = piece / 4;
                                int p_unit = tile_a % 2 * 4 + piece % 4;
                                uint32_t _mapa_3;
                                asm volatile(
                                    "mapa.shared::cluster.u32 %0, %1, %2;"
                                    : "=r"(_mapa_3) : "r"(atom8_words_addr + (unsigned int)(tile_a / 2 * 1024) + (unsigned int)(p_row * 128) + (unsigned int)((p_unit ^ p_row) * 16)), "r"(dest));
                                asm volatile(
                                    "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                                    :: "r"(_mapa_3), "r"(hstage8_words[piece * 4]), "r"(hstage8_words[piece * 4 + 1]), "r"(hstage8_words[piece * 4 + 2]), "r"(hstage8_words[piece * 4 + 3]), "r"(_mapa_2) : "memory");
                            } else {
                                uint32_t _mapa_4;
                                asm volatile(
                                    "mapa.shared::cluster.u32 %0, %1, %2;"
                                    : "=r"(_mapa_4) : "r"(tscale_words_addr + (unsigned int)(tile_a * 16)), "r"(dest));
                                asm volatile(
                                    "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                                    :: "r"(_mapa_4), "r"(hstage8_words[64]), "r"(hstage8_words[65]), "r"(hstage8_words[66]), "r"(hstage8_words[67]), "r"(_mapa_2) : "memory");
                            }
                        }
                    }
                    if (warp == 2) {
                    }
                }
                mbarrier_wait_cluster_hint(h_full_addr, 0, 10000000);
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                if (warp == 2) {
                }
                unsigned int sfb_lo[1];
                unsigned int sfb_hi[1];
                sfb_lo[0] = 0;
                sfb_hi[0] = 0;
                if (lane_1 < 4) {
                    unsigned int shift = lane_1 % 2 * 16;
                    sfb_lo[0] = tscale_words[lane_1 / 2] >> shift & 65535 | (tscale_words[4 + lane_1 / 2] >> shift & 65535) << 16;
                    sfb_hi[0] = tscale_words[8 + lane_1 / 2] >> shift & 65535;
                }
                asm volatile(
                    "tcgen05.st.sync.aligned.32x32b.x1.b32"
                    " [%0], {%1};"
                    :: "r"(column + 272), "r"(sfb_lo[0]));
                asm volatile(
                    "tcgen05.st.sync.aligned.32x32b.x1.b32"
                    " [%0], {%1};"
                    :: "r"(column + 272 + 2), "r"(sfb_hi[0]));
                #pragma unroll 1
                for (int k_s = 0; k_s < downs_a; k_s++) {
                    #pragma unroll
                    for (int half = 0; half < 2; half++) {
                        int page_s = 16 + 2 * k_s + half;
                        mbarrier_wait(full_addr + (page_s % 10) * 8, page_s / 10 % 2);
                        unsigned int sfa8[4];
                        int pbase8 = (page_s % 10 * 18432 + 16384) / 4;
                        #pragma unroll
                        for (int c_1 = 0; c_1 < 4; c_1++) {
                            sfa8[c_1] = ring_words[pbase8 + 32 * c_1 + lane_1];
                        }
                        asm volatile(
                            "tcgen05.st.sync.aligned.32x32b.x4.b32"
                            " [%0], {%1, %2, %3, %4};"
                            :: "r"(column + 288 + k_s * 16 + half * 4), "r"(sfa8[0]), "r"(sfa8[1]), "r"(sfa8[2]), "r"(sfa8[3]));
                    }
                    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    if (elect_sync()) {
                        mbarrier_arrive(d_sf_addr + (k_s) * 8);
                    }
                }
                if (warp == 2) {
                }
                #pragma unroll 1
                for (int k_o = 0; k_o < downs_a; k_o++) {
                    mbarrier_wait(d_acc_addr + (k_o) * 8, 0);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    if (k_o == 0) {
                        if (warp == 2) {
                        }
                    }
                    float _tmem_load_1[8];
                    tmem_ld_x8(&_tmem_load_1[0], taddr + (unsigned int)(row_t << 16) + 384 + (unsigned int)(k_o * 8));
                    asm volatile("tcgen05.wait::ld.sync.aligned;");
                    int out_row = (rank_a + k_o * 9) * 128 + row_t;
                    #pragma unroll
                    for (int n_3 = 0; n_3 < 4; n_3++) {
                        __nv_bfloat16 _cvt_bf16_2 = __float2bfloat16(_tmem_load_1[n_3]);
                        Shared[n_3 * 6144 + out_row] = _cvt_bf16_2;
                    }
                }
                if (warp == 2) {
                }
            } else {
                if (warp == 2) {
                }
                int rank_a_1 = blockIdx.x % 9;
                int tile_a_1 = rank_a_1 % 3;
                int split_a_1 = rank_a_1 / 3;
                int downs_a_1 = (47 - rank_a_1) / 9 + 1;
                int tid_0_1 = tid - 64;
                int lane_1_1 = lane;
                int quarter_1 = warp % 4;
                int row_t_1 = quarter_1 * 32 + lane_1_1;
                int column_1 = taddr + (unsigned int)(quarter_1 * 32 << 16);
                if (warp == 2) {
                }
                atom_words[128 + tid_0_1] = 0;
                if (tid_0_1 < 32) {
                    int pad_row = tid_0_1 / 8;
                    int pad_unit = 6 + tid_0_1 / 4 % 2;
                    atom_words[(pad_row * 128 + (pad_unit ^ pad_row) * 16) / 4 + tid_0_1 % 4] = 0;
                }
                #pragma unroll
                for (int word_1 = 0; word_1 < 16; word_1++) {
                    x_words[word_1 * 128 + tid_0_1] = 0;
                }
                asm volatile("barrier.sync 14, 128;" ::: "memory");
                float _rcp_0 = approx_rcp(g13);
                float rcp_g = _rcp_0;
                float _rcp_1 = approx_rcp(6.0f);
                float sixth = _rcp_1;
                unsigned int raw[32];
                asm volatile("griddepcontrol.wait;" ::: "memory");
                #pragma unroll
                for (int item_q = 0; item_q < 4; item_q++) {
                    int block_q = item_q * 128 + tid_0_1;
                    int token_q = block_q / 128;
                    int kb_q = block_q % 128;
                    unsigned int code_q_1[2];
                    {
                        uint2 _vld_4;
                        asm volatile("ld.global.cg.v2.b32 {%0, %1}, [%2];"
                            : "=r"(_vld_4.x), "=r"(_vld_4.y) : "l"((const void*)(Xn + (token_q * 9792 + (split_a_1 * 128 + kb_q) * 8) / 2)) : "memory");
                        uint2* _vdst_4 = reinterpret_cast<uint2*>(&code_q_1[0]);
                        *_vdst_4 = _vld_4;
                    }
                    int unit_q = kb_q % 16 / 2 ^ token_q;
                    int byte_q = kb_q / 16 * 1024 + token_q * 128 + unit_q * 16 + kb_q % 2 * 8;
                    x_words[byte_q / 4] = code_q_1[0];
                    x_words[byte_q / 4 + 1] = code_q_1[1];
                }
                if (tid_0_1 < 32) {
                    int row_s = tid_0_1 / 8;
                    int chunk_s = tid_0_1 % 8;
                    unsigned int scale_q[4];
                    {
                        const uint4* _vptr_5 = reinterpret_cast<const uint4*>(Xn + (row_s * 9792 + 3072 + split_a_1 * 128 + chunk_s * 16) / 2);
                        uint4* _vdst_5 = reinterpret_cast<uint4*>(&scale_q[0]);
                        #pragma unroll
                        for (int _blk = 0; _blk < 1; _blk++) {
                            asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                                : "=r"(_vdst_5[_blk].x), "=r"(_vdst_5[_blk].y), "=r"(_vdst_5[_blk].z), "=r"(_vdst_5[_blk].w) : "l"((const void*)(_vptr_5 + _blk)) : "memory");
                        }
                    }
                    #pragma unroll
                    for (int w_s = 0; w_s < 4; w_s++) {
                        x_scale_words[row_s * 32 + chunk_s * 4 + w_s] = scale_q[w_s];
                    }
                }
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                asm volatile("barrier.sync 14, 128;" ::: "memory");
                if (warp == 2) {
                    if (elect_sync()) {
                        mbarrier_arrive(x_ready_addr);
                    }
                }
                if (warp == 2) {
                }
                asm volatile("griddepcontrol.wait;" ::: "memory");
                asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
                int lane_u_2 = lane;
                int expert_u_2 = -1;
                if (lane_u_2 < 16) {
                    int _vec_load_2[1];
                    {
                        uint32_t _scalar_bits_6;
                        asm volatile("ld.global.cg.b32 %0, [%1];"
                            : "=r"(_scalar_bits_6) : "l"((const void*)(Ids + (lane_u_2))) : "memory");
                        _vec_load_2[0] = (int32_t)_scalar_bits_6;
                    }
                    int id_value_2 = _vec_load_2[0];
                    expert_u_2 = id_value_2;
                }
                unsigned int bit_4 = 0;
                if (expert_u_2 >= 0 && expert_u_2 < 32) {
                    bit_4 = (unsigned int)(1 << expert_u_2);
                }
                unsigned int _shfl_xor_45 = __shfl_xor_sync(0xFFFFFFFF, bit_4, 16);
                bit_4 = bit_4 | _shfl_xor_45;
                unsigned int _shfl_xor_46 = __shfl_xor_sync(0xFFFFFFFF, bit_4, 8);
                bit_4 = bit_4 | _shfl_xor_46;
                unsigned int _shfl_xor_47 = __shfl_xor_sync(0xFFFFFFFF, bit_4, 4);
                bit_4 = bit_4 | _shfl_xor_47;
                unsigned int _shfl_xor_48 = __shfl_xor_sync(0xFFFFFFFF, bit_4, 2);
                bit_4 = bit_4 | _shfl_xor_48;
                unsigned int _shfl_xor_49 = __shfl_xor_sync(0xFFFFFFFF, bit_4, 1);
                bit_4 = bit_4 | _shfl_xor_49;
                unsigned int bit_2_2 = 0;
                if (expert_u_2 >= 32 && expert_u_2 < 64) {
                    bit_2_2 = (unsigned int)(1 << expert_u_2 - 32);
                }
                unsigned int _shfl_xor_50 = __shfl_xor_sync(0xFFFFFFFF, bit_2_2, 16);
                bit_2_2 = bit_2_2 | _shfl_xor_50;
                unsigned int _shfl_xor_51 = __shfl_xor_sync(0xFFFFFFFF, bit_2_2, 8);
                bit_2_2 = bit_2_2 | _shfl_xor_51;
                unsigned int _shfl_xor_52 = __shfl_xor_sync(0xFFFFFFFF, bit_2_2, 4);
                bit_2_2 = bit_2_2 | _shfl_xor_52;
                unsigned int _shfl_xor_53 = __shfl_xor_sync(0xFFFFFFFF, bit_2_2, 2);
                bit_2_2 = bit_2_2 | _shfl_xor_53;
                unsigned int _shfl_xor_54 = __shfl_xor_sync(0xFFFFFFFF, bit_2_2, 1);
                bit_2_2 = bit_2_2 | _shfl_xor_54;
                unsigned int bit_3_1 = 0;
                if (expert_u_2 >= 64 && expert_u_2 < 96) {
                    bit_3_1 = (unsigned int)(1 << expert_u_2 - 64);
                }
                unsigned int _shfl_xor_55 = __shfl_xor_sync(0xFFFFFFFF, bit_3_1, 16);
                bit_3_1 = bit_3_1 | _shfl_xor_55;
                unsigned int _shfl_xor_56 = __shfl_xor_sync(0xFFFFFFFF, bit_3_1, 8);
                bit_3_1 = bit_3_1 | _shfl_xor_56;
                unsigned int _shfl_xor_57 = __shfl_xor_sync(0xFFFFFFFF, bit_3_1, 4);
                bit_3_1 = bit_3_1 | _shfl_xor_57;
                unsigned int _shfl_xor_58 = __shfl_xor_sync(0xFFFFFFFF, bit_3_1, 2);
                bit_3_1 = bit_3_1 | _shfl_xor_58;
                unsigned int _shfl_xor_59 = __shfl_xor_sync(0xFFFFFFFF, bit_3_1, 1);
                bit_3_1 = bit_3_1 | _shfl_xor_59;
                unsigned int bit_4_1 = 0;
                if (expert_u_2 >= 96 && expert_u_2 < 128) {
                    bit_4_1 = (unsigned int)(1 << expert_u_2 - 96);
                }
                unsigned int _shfl_xor_60 = __shfl_xor_sync(0xFFFFFFFF, bit_4_1, 16);
                bit_4_1 = bit_4_1 | _shfl_xor_60;
                unsigned int _shfl_xor_61 = __shfl_xor_sync(0xFFFFFFFF, bit_4_1, 8);
                bit_4_1 = bit_4_1 | _shfl_xor_61;
                unsigned int _shfl_xor_62 = __shfl_xor_sync(0xFFFFFFFF, bit_4_1, 4);
                bit_4_1 = bit_4_1 | _shfl_xor_62;
                unsigned int _shfl_xor_63 = __shfl_xor_sync(0xFFFFFFFF, bit_4_1, 2);
                bit_4_1 = bit_4_1 | _shfl_xor_63;
                unsigned int _shfl_xor_64 = __shfl_xor_sync(0xFFFFFFFF, bit_4_1, 1);
                bit_4_1 = bit_4_1 | _shfl_xor_64;
                int slot_a = (blockIdx.x - 9) / 9;
                int _popc_12 = __popc(bit_4);
                int _popc_13 = __popc(bit_2_2);
                int _popc_14 = __popc(bit_3_1);
                int _popc_15 = __popc(bit_4_1);
                if (slot_a < _popc_12 + _popc_13 + _popc_14 + _popc_15) {
                    int found_1 = 0;
                    int remaining_1 = slot_a;
                    int _popc_16 = __popc(bit_4);
                    int count_w_3 = _popc_16;
                    if (remaining_1 >= 0 && remaining_1 < count_w_3) {
                        unsigned int bits_4 = bit_4;
                        #pragma unroll 1
                        for (int _clear_4 = 0; _clear_4 < remaining_1; _clear_4++) {
                            bits_4 = bits_4 & bits_4 - 1;
                        }
                        int _ffs_4 = __ffs(bits_4);
                        found_1 = _ffs_4 - 1;
                    }
                    remaining_1 = remaining_1 - count_w_3;
                    int _popc_17 = __popc(bit_2_2);
                    int count_w_0_1 = _popc_17;
                    if (remaining_1 >= 0 && remaining_1 < count_w_0_1) {
                        unsigned int bits_5 = bit_2_2;
                        #pragma unroll 1
                        for (int _clear_5 = 0; _clear_5 < remaining_1; _clear_5++) {
                            bits_5 = bits_5 & bits_5 - 1;
                        }
                        int _ffs_5 = __ffs(bits_5);
                        found_1 = 32 + _ffs_5 - 1;
                    }
                    remaining_1 = remaining_1 - count_w_0_1;
                    int _popc_18 = __popc(bit_3_1);
                    int count_w_1_1 = _popc_18;
                    if (remaining_1 >= 0 && remaining_1 < count_w_1_1) {
                        unsigned int bits_6 = bit_3_1;
                        #pragma unroll 1
                        for (int _clear_6 = 0; _clear_6 < remaining_1; _clear_6++) {
                            bits_6 = bits_6 & bits_6 - 1;
                        }
                        int _ffs_6 = __ffs(bits_6);
                        found_1 = 64 + _ffs_6 - 1;
                    }
                    remaining_1 = remaining_1 - count_w_1_1;
                    int _popc_19 = __popc(bit_4_1);
                    int count_w_2_1 = _popc_19;
                    if (remaining_1 >= 0 && remaining_1 < count_w_2_1) {
                        unsigned int bits_7 = bit_4_1;
                        #pragma unroll 1
                        for (int _clear_7 = 0; _clear_7 < remaining_1; _clear_7++) {
                            bits_7 = bits_7 & bits_7 - 1;
                        }
                        int _ffs_7 = __ffs(bits_7);
                        found_1 = 96 + _ffs_7 - 1;
                    }
                    remaining_1 = remaining_1 - count_w_2_1;
                    int expert_a = found_1;
                    int _vec_load_3[4];
                    {
                        const int4* _ivptr_7 = reinterpret_cast<const int4*>(Ids + 0);
                        int4 _ivld_7;
                        asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                            : "=r"(_ivld_7.x), "=r"(_ivld_7.y), "=r"(_ivld_7.z), "=r"(_ivld_7.w) : "l"((const void*)(_ivptr_7)) : "memory");
                        _vec_load_3[0 + 0] = _ivld_7.x;
                        _vec_load_3[0 + 1] = _ivld_7.y;
                        _vec_load_3[0 + 2] = _ivld_7.z;
                        _vec_load_3[0 + 3] = _ivld_7.w;
                    }
                    int _vec_load_4[4];
                    {
                        const int4* _ivptr_8 = reinterpret_cast<const int4*>(Ids + 4);
                        int4 _ivld_8;
                        asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                            : "=r"(_ivld_8.x), "=r"(_ivld_8.y), "=r"(_ivld_8.z), "=r"(_ivld_8.w) : "l"((const void*)(_ivptr_8)) : "memory");
                        _vec_load_4[0 + 0] = _ivld_8.x;
                        _vec_load_4[0 + 1] = _ivld_8.y;
                        _vec_load_4[0 + 2] = _ivld_8.z;
                        _vec_load_4[0 + 3] = _ivld_8.w;
                    }
                    int _vec_load_5[4];
                    {
                        const int4* _ivptr_9 = reinterpret_cast<const int4*>(Ids + 8);
                        int4 _ivld_9;
                        asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                            : "=r"(_ivld_9.x), "=r"(_ivld_9.y), "=r"(_ivld_9.z), "=r"(_ivld_9.w) : "l"((const void*)(_ivptr_9)) : "memory");
                        _vec_load_5[0 + 0] = _ivld_9.x;
                        _vec_load_5[0 + 1] = _ivld_9.y;
                        _vec_load_5[0 + 2] = _ivld_9.z;
                        _vec_load_5[0 + 3] = _ivld_9.w;
                    }
                    int _vec_load_6[4];
                    {
                        const int4* _ivptr_10 = reinterpret_cast<const int4*>(Ids + 12);
                        int4 _ivld_10;
                        asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                            : "=r"(_ivld_10.x), "=r"(_ivld_10.y), "=r"(_ivld_10.z), "=r"(_ivld_10.w) : "l"((const void*)(_ivptr_10)) : "memory");
                        _vec_load_6[0 + 0] = _ivld_10.x;
                        _vec_load_6[0 + 1] = _ivld_10.y;
                        _vec_load_6[0 + 2] = _ivld_10.z;
                        _vec_load_6[0 + 3] = _ivld_10.w;
                    }
                    float _vec_load_7[4];
                    {
                        unsigned _v4_11_0;
                        unsigned _v4_11_1;
                        unsigned _v4_11_2;
                        unsigned _v4_11_3;
                        asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                            : "=r"(_v4_11_0), "=r"(_v4_11_1), "=r"(_v4_11_2), "=r"(_v4_11_3) : "l"((const void*)(XqScale + (0))) : "memory");
                        _vec_load_7[0 + 0] = __uint_as_float(_v4_11_0);
                        _vec_load_7[0 + 1] = __uint_as_float(_v4_11_1);
                        _vec_load_7[0 + 2] = __uint_as_float(_v4_11_2);
                        _vec_load_7[0 + 3] = __uint_as_float(_v4_11_3);
                    }
                    float gs13_a = Gs13[expert_a];
                    float gs2_a = Gs2[expert_a];
                    float _fdiv_rn_1 = __fdiv_rn(1.0f, 2688.0f);
                    float inverse = _fdiv_rn_1;
                    float inv_2688 = inverse;
                    float _rcp_2 = approx_rcp(6.0f);
                    float value = _rcp_2;
                    float six_inv = value;
                    float s2_r[4];
                    if (warp == 2) {
                        if (elect_sync()) {
                            mbarrier_arrive_expect_tx(h_full_addr, 432);
                            if (split_a_1 == 0) {
                                mbarrier_arrive_expect_tx(part_full_addr, 4096);
                            }
                            mbarrier_arrive_expect_tx(peak_full_addr, 96);
                        }
                    }
                    #pragma unroll 1
                    for (int ks_a_1 = 0; ks_a_1 < 8; ks_a_1++) {
                        mbarrier_wait(full_addr + (ks_a_1) * 8, 0);
                        if (ks_a_1 == 0) {
                            if (warp == 2) {
                            }
                        }
                        unsigned int w_sf_words[16];
                        unsigned int x_sf_cols[16];
                        int sbase = (ks_a_1 * 18432 + 16384) / 4;
                        #pragma unroll
                        for (int c_2 = 0; c_2 < 4; c_2++) {
                            #pragma unroll
                            for (int j = 0; j < 4; j++) {
                                w_sf_words[4 * j + c_2] = ring_words[sbase + (32 * c_2 + lane_1_1) * 4 + j];
                                x_sf_cols[4 * j + c_2] = 0;
                            }
                        }
                        if (lane_1_1 < 4) {
                            #pragma unroll
                            for (int j_1 = 0; j_1 < 4; j_1++) {
                                x_sf_cols[4 * j_1] = x_scale_words[(lane_1_1 * 128 + ks_a_1 * 16) / 4 + j_1];
                            }
                        }
                        asm volatile(
                            "tcgen05.st.sync.aligned.32x32b.x16.b32"
                            " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};"
                            :: "r"(column_1 + 16 + ks_a_1 * 16), "r"(w_sf_words[0]), "r"(w_sf_words[1]), "r"(w_sf_words[2]), "r"(w_sf_words[3]), "r"(w_sf_words[4]), "r"(w_sf_words[5]), "r"(w_sf_words[6]), "r"(w_sf_words[7]), "r"(w_sf_words[8]), "r"(w_sf_words[9]), "r"(w_sf_words[10]), "r"(w_sf_words[11]), "r"(w_sf_words[12]), "r"(w_sf_words[13]), "r"(w_sf_words[14]), "r"(w_sf_words[15]));
                        asm volatile(
                            "tcgen05.st.sync.aligned.32x32b.x16.b32"
                            " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};"
                            :: "r"(column_1 + 144 + ks_a_1 * 16), "r"(x_sf_cols[0]), "r"(x_sf_cols[1]), "r"(x_sf_cols[2]), "r"(x_sf_cols[3]), "r"(x_sf_cols[4]), "r"(x_sf_cols[5]), "r"(x_sf_cols[6]), "r"(x_sf_cols[7]), "r"(x_sf_cols[8]), "r"(x_sf_cols[9]), "r"(x_sf_cols[10]), "r"(x_sf_cols[11]), "r"(x_sf_cols[12]), "r"(x_sf_cols[13]), "r"(x_sf_cols[14]), "r"(x_sf_cols[15]));
                        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        if (elect_sync()) {
                            mbarrier_arrive(up_sf_addr + (ks_a_1) * 8);
                        }
                    }
                    mbarrier_wait(acc_ready_addr, 0);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    if (warp == 2) {
                    }
                    float _tmem_load_2[8];
                    tmem_ld_x8(&_tmem_load_2[0], taddr + (unsigned int)(row_t_1 << 16));
                    asm volatile("tcgen05.wait::ld.sync.aligned;");
                    if (split_a_1 != 0) {
                        uint32_t _mapa_5;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_5) : "r"(partials_addr + (unsigned int)(((split_a_1 - 1) * 128 + row_t_1) * 16)), "r"(tile_a_1));
                        uint32_t _mapa_6;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mapa_6) : "r"(part_full_addr), "r"(tile_a_1));
                        asm volatile(
                            "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                            :: "r"(_mapa_5), "r"(__float_as_uint(_tmem_load_2[0])), "r"(__float_as_uint(_tmem_load_2[1])), "r"(__float_as_uint(_tmem_load_2[2])), "r"(__float_as_uint(_tmem_load_2[3])), "r"(_mapa_6) : "memory");
                        if (warp == 2) {
                        }
                    } else {
                        mbarrier_wait_cluster_hint(part_full_addr, 0, 10000000);
                        if (warp == 2) {
                        }
                        float total[4];
                        #pragma unroll
                        for (int n_4 = 0; n_4 < 4; n_4++) {
                            total[n_4] = _tmem_load_2[n_4] + partials[row_t_1 * 4 + n_4] + partials[(128 + row_t_1) * 4 + n_4];
                        }
                        float alpha13_r[4];
                        #pragma unroll
                        for (int n_5 = 0; n_5 < 4; n_5++) {
                            alpha13_r[n_5] = _vec_load_7[n_5] * gs13_a;
                        }
                        if (quarter_1 >= 2) {
                            #pragma unroll
                            for (int n_6 = 0; n_6 < 4; n_6++) {
                                xchg[(row_t_1 - 64) * 4 + n_6] = total[n_6] * alpha13_r[n_6];
                            }
                        }
                        asm volatile("barrier.sync 14, 128;" ::: "memory");
                        if (warp == 2) {
                        }
                        float h_r[4];
                        float block_r[4];
                        if (quarter_1 < 2) {
                            float peak_r[4];
                            #pragma unroll
                            for (int n_7 = 0; n_7 < 4; n_7++) {
                                float _min_3 = fminf(total[n_7] * alpha13_r[n_7], 7.0f);
                                float gate_r = _min_3;
                                float _max_7 = max_noftz(xchg[row_t_1 * 4 + n_7], -7.0f);
                                float _min_4 = fminf(_max_7, 7.0f);
                                float up_r = _min_4;
                                float _exp_1 = expf(-(1.702f * gate_r));
                                float _fdiv_rn_2 = __fdiv_rn(1.0f, 1.0f + _exp_1);
                                float sig_r = _fdiv_rn_2;
                                __nv_bfloat16 _cvt_bf16_3 = __float2bfloat16(gate_r * sig_r * (up_r + 1.0f));
                                float _cvt_f32_2 = __bfloat162float(_cvt_bf16_3);
                                h_r[n_7] = _cvt_f32_2;
                                float _fabs_1 = fabsf(h_r[n_7]);
                                float block_m = _fabs_1;
                                float _shfl_xor_65 = __shfl_xor_sync(0xFFFFFFFF, block_m, 1);
                                float _max_8 = max_noftz(block_m, _shfl_xor_65);
                                block_m = _max_8;
                                float _shfl_xor_66 = __shfl_xor_sync(0xFFFFFFFF, block_m, 2);
                                float _max_9 = max_noftz(block_m, _shfl_xor_66);
                                block_m = _max_9;
                                float _shfl_xor_67 = __shfl_xor_sync(0xFFFFFFFF, block_m, 4);
                                float _max_10 = max_noftz(block_m, _shfl_xor_67);
                                block_m = _max_10;
                                float _shfl_xor_68 = __shfl_xor_sync(0xFFFFFFFF, block_m, 8);
                                float _max_11 = max_noftz(block_m, _shfl_xor_68);
                                block_m = _max_11;
                                block_r[n_7] = block_m;
                                float _shfl_xor_69 = __shfl_xor_sync(0xFFFFFFFF, block_m, 16);
                                float _max_12 = max_noftz(block_m, _shfl_xor_69);
                                peak_r[n_7] = _max_12;
                            }
                            if (lane_1_1 < 9) {
                                int peak_slot = tile_a_1 * 2 + quarter_1;
                                uint32_t _mapa_7;
                                asm volatile(
                                    "mapa.shared::cluster.u32 %0, %1, %2;"
                                    : "=r"(_mapa_7) : "r"(peaks_addr + (unsigned int)(peak_slot * 16)), "r"(lane_1_1));
                                uint32_t _mapa_8;
                                asm volatile(
                                    "mapa.shared::cluster.u32 %0, %1, %2;"
                                    : "=r"(_mapa_8) : "r"(peak_full_addr), "r"(lane_1_1));
                                asm volatile(
                                    "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                                    :: "r"(_mapa_7), "r"(__float_as_uint(peak_r[0])), "r"(__float_as_uint(peak_r[1])), "r"(__float_as_uint(peak_r[2])), "r"(__float_as_uint(peak_r[3])), "r"(_mapa_8) : "memory");
                            }
                        }
                        mbarrier_wait_cluster_hint(peak_full_addr, 0, 10000000);
                        if (warp == 2) {
                        }
                        #pragma unroll
                        for (int n_8 = 0; n_8 < 4; n_8++) {
                            float peak_n = 0.0f;
                            #pragma unroll
                            for (int p = 0; p < 6; p++) {
                                float _max_13 = max_noftz(peak_n, peaks[p * 4 + n_8]);
                                peak_n = _max_13;
                            }
                            float scale = peak_n * inv_2688;
                            unsigned int scale_bits = __as_u32(scale);
                            if (scale_bits < 8388608) {
                                scale = 0.0f;
                            }
                            s2_r[n_8] = scale;
                        }
                        if (quarter_1 < 2) {
                            #pragma unroll
                            for (int n_9 = 0; n_9 < 4; n_9++) {
                                float encode = 0.0f;
                                if (s2_r[n_9] != 0.0f) {
                                    float _rcp_3 = approx_rcp(s2_r[n_9]);
                                    encode = _rcp_3;
                                }
                                float _rcp_4 = approx_rcp(encode);
                                float rcp_g_0 = _rcp_4;
                                float kept_max = block_r[n_9];
                                unsigned int max_bits = __as_u32(block_r[n_9]);
                                if (max_bits < 8388608) {
                                    kept_max = 0.0f;
                                }
                                float scaled_max = kept_max * six_inv;
                                unsigned int scaled_bits = __as_u32(scaled_max);
                                if (scaled_bits < 8388608) {
                                    scaled_max = 0.0f;
                                }
                                uint8_t _fp8_encode_raw_1;
                                float _fp8_encode_decoded_1;
                                uint16_t _e4m3x2_encode_12;
                                uint32_t _f16x2_encode_12;
                                asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_encode_12) : "f"(0.0f), "f"(encode * scaled_max));
                                _fp8_encode_raw_1 = (uint8_t)(_e4m3x2_encode_12 & 0x00ffu);
                                asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_encode_12) : "h"(_e4m3x2_encode_12));
                                uint16_t _fp8_encode_h0_12 = (uint16_t)(_f16x2_encode_12 & 0xffffu);
                                asm volatile("cvt.f32.f16 %0, %1;" : "=f"(_fp8_encode_decoded_1) : "h"(_fp8_encode_h0_12));
                                float out = 0.0f;
                                if (kept_max != 0.0f) {
                                    float _rcp_5 = approx_rcp(_fp8_encode_decoded_1 * rcp_g_0);
                                    out = _rcp_5;
                                }
                                float kept = h_r[n_9];
                                unsigned int value_bits = __as_u32(h_r[n_9]);
                                unsigned int magnitude = value_bits & 2147483647;
                                if (magnitude < 8388608) {
                                    kept = __uint_as_float(value_bits & 2147483648u);
                                }
                                float scaled = kept * out;
                                float _shfl_down_0 = __shfl_down_sync(0xFFFFFFFF, scaled, 1, 32);
                                float neighbour_r = _shfl_down_0;
                                uint32_t _fp4_pair_0;
                                asm volatile("{\n"             ".reg .b8 byte0;\n"             "cvt.rn.satfinite.e2m1x2.f32 byte0, %2, %1;\n"             "mov.b32 %0, {byte0, 0, 0, 0};\n"             "}\n"             : "=r"(_fp4_pair_0) : "f"(scaled), "f"(neighbour_r));
                                unsigned int pair_r = _fp4_pair_0;
                                if (lane_1_1 % 2 == 0) {
                                    hstage[n_9 * 32 + row_t_1 / 2] = pair_r & 255;
                                }
                                if (lane_1_1 % 16 == 0) {
                                    hstage[128 + n_9 * 4 + row_t_1 / 16] = _fp8_encode_raw_1;
                                }
                            }
                        }
                        asm volatile("barrier.sync 14, 128;" ::: "memory");
                        if (warp == 2) {
                        }
                        if (tid_0_1 < 81) {
                            int dest_1 = tid_0_1 / 9;
                            int piece_1 = tid_0_1 % 9;
                            uint32_t _mapa_9;
                            asm volatile(
                                "mapa.shared::cluster.u32 %0, %1, %2;"
                                : "=r"(_mapa_9) : "r"(h_full_addr), "r"(dest_1));
                            if (piece_1 < 8) {
                                int p_row_1 = piece_1 / 2;
                                int p_unit_1 = 2 * tile_a_1 + piece_1 % 2;
                                uint32_t _mapa_10;
                                asm volatile(
                                    "mapa.shared::cluster.u32 %0, %1, %2;"
                                    : "=r"(_mapa_10) : "r"(atom_words_addr + (unsigned int)(p_row_1 * 128) + (unsigned int)((p_unit_1 ^ p_row_1) * 16)), "r"(dest_1));
                                asm volatile(
                                    "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                                    :: "r"(_mapa_10), "r"(hstage_words[piece_1 * 4]), "r"(hstage_words[piece_1 * 4 + 1]), "r"(hstage_words[piece_1 * 4 + 2]), "r"(hstage_words[piece_1 * 4 + 3]), "r"(_mapa_9) : "memory");
                            } else {
                                uint32_t _mapa_11;
                                asm volatile(
                                    "mapa.shared::cluster.u32 %0, %1, %2;"
                                    : "=r"(_mapa_11) : "r"(tscale_words_addr + (unsigned int)(tile_a_1 * 16)), "r"(dest_1));
                                asm volatile(
                                    "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                                    :: "r"(_mapa_11), "r"(hstage_words[32]), "r"(hstage_words[33]), "r"(hstage_words[34]), "r"(hstage_words[35]), "r"(_mapa_9) : "memory");
                            }
                        }
                        if (warp == 2) {
                        }
                    }
                    #pragma unroll 1
                    for (int k_s_1 = 0; k_s_1 < downs_a_1; k_s_1++) {
                        int page_s_1 = 8 + k_s_1;
                        mbarrier_wait(full_addr + (page_s_1 % 10) * 8, page_s_1 / 10 % 2);
                        unsigned int sfa_words[16];
                        int pbase = (page_s_1 % 10 * 18432 + 16384) / 4;
                        #pragma unroll
                        for (int c_3 = 0; c_3 < 4; c_3++) {
                            #pragma unroll
                            for (int j_2 = 0; j_2 < 4; j_2++) {
                                sfa_words[4 * j_2 + c_3] = ring_words[pbase + (32 * c_3 + lane_1_1) * 4 + j_2];
                            }
                        }
                        asm volatile(
                            "tcgen05.st.sync.aligned.32x32b.x16.b32"
                            " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};"
                            :: "r"(column_1 + 288 + k_s_1 * 16), "r"(sfa_words[0]), "r"(sfa_words[1]), "r"(sfa_words[2]), "r"(sfa_words[3]), "r"(sfa_words[4]), "r"(sfa_words[5]), "r"(sfa_words[6]), "r"(sfa_words[7]), "r"(sfa_words[8]), "r"(sfa_words[9]), "r"(sfa_words[10]), "r"(sfa_words[11]), "r"(sfa_words[12]), "r"(sfa_words[13]), "r"(sfa_words[14]), "r"(sfa_words[15]));
                    }
                    if (warp == 2) {
                    }
                    mbarrier_wait_cluster_hint(h_full_addr, 0, 10000000);
                    if (warp == 2) {
                    }
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    if (warp == 2) {
                    }
                    unsigned int sfb_cols[16];
                    #pragma unroll
                    for (int c_4 = 0; c_4 < 16; c_4++) {
                        sfb_cols[c_4] = 0;
                    }
                    if (lane_1_1 < 4) {
                        #pragma unroll
                        for (int j_3 = 0; j_3 < 3; j_3++) {
                            sfb_cols[4 * j_3] = tscale_words[j_3 * 4 + lane_1_1];
                        }
                    }
                    asm volatile(
                        "tcgen05.st.sync.aligned.32x32b.x16.b32"
                        " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};"
                        :: "r"(column_1 + 272), "r"(sfb_cols[0]), "r"(sfb_cols[1]), "r"(sfb_cols[2]), "r"(sfb_cols[3]), "r"(sfb_cols[4]), "r"(sfb_cols[5]), "r"(sfb_cols[6]), "r"(sfb_cols[7]), "r"(sfb_cols[8]), "r"(sfb_cols[9]), "r"(sfb_cols[10]), "r"(sfb_cols[11]), "r"(sfb_cols[12]), "r"(sfb_cols[13]), "r"(sfb_cols[14]), "r"(sfb_cols[15]));
                    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    if (elect_sync()) {
                        #pragma unroll 1
                        for (int k_r = 0; k_r < downs_a_1; k_r++) {
                            mbarrier_arrive(d_sf_addr + (k_r) * 8);
                        }
                    }
                    if (warp == 2) {
                    }
                    int pairs[4];
                    pairs[0] = -1;
                    if (_vec_load_3[0] == expert_a) {
                        pairs[0] = 0;
                    }
                    if (_vec_load_3[1] == expert_a) {
                        pairs[0] = 1;
                    }
                    if (_vec_load_3[2] == expert_a) {
                        pairs[0] = 2;
                    }
                    if (_vec_load_3[3] == expert_a) {
                        pairs[0] = 3;
                    }
                    pairs[1] = -1;
                    if (_vec_load_4[0] == expert_a) {
                        pairs[1] = 4;
                    }
                    if (_vec_load_4[1] == expert_a) {
                        pairs[1] = 5;
                    }
                    if (_vec_load_4[2] == expert_a) {
                        pairs[1] = 6;
                    }
                    if (_vec_load_4[3] == expert_a) {
                        pairs[1] = 7;
                    }
                    pairs[2] = -1;
                    if (_vec_load_5[0] == expert_a) {
                        pairs[2] = 8;
                    }
                    if (_vec_load_5[1] == expert_a) {
                        pairs[2] = 9;
                    }
                    if (_vec_load_5[2] == expert_a) {
                        pairs[2] = 10;
                    }
                    if (_vec_load_5[3] == expert_a) {
                        pairs[2] = 11;
                    }
                    pairs[3] = -1;
                    if (_vec_load_6[0] == expert_a) {
                        pairs[3] = 12;
                    }
                    if (_vec_load_6[1] == expert_a) {
                        pairs[3] = 13;
                    }
                    if (_vec_load_6[2] == expert_a) {
                        pairs[3] = 14;
                    }
                    if (_vec_load_6[3] == expert_a) {
                        pairs[3] = 15;
                    }
                    if (split_a_1 != 0) {
                        mbarrier_wait_cluster_hint(peak_full_addr, 0, 10000000);
                        if (warp == 2) {
                        }
                        #pragma unroll
                        for (int n_10 = 0; n_10 < 4; n_10++) {
                            float peak_e = 0.0f;
                            #pragma unroll
                            for (int p_1 = 0; p_1 < 6; p_1++) {
                                float _max_14 = max_noftz(peak_e, peaks[p_1 * 4 + n_10]);
                                peak_e = _max_14;
                            }
                            float scale_1 = peak_e * inv_2688;
                            unsigned int scale_bits_1 = __as_u32(scale_1);
                            if (scale_bits_1 < 8388608) {
                                scale_1 = 0.0f;
                            }
                            s2_r[n_10] = scale_1;
                        }
                    }
                    float alpha2_r[4];
                    #pragma unroll
                    for (int n_11 = 0; n_11 < 4; n_11++) {
                        alpha2_r[n_11] = s2_r[n_11] * gs2_a;
                    }
                    #pragma unroll 1
                    for (int k_o_1 = 0; k_o_1 < downs_a_1; k_o_1++) {
                        mbarrier_wait(d_acc_addr + (k_o_1) * 8, 0);
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        if (k_o_1 == 0) {
                            if (warp == 2) {
                            }
                        }
                        float _tmem_load_3[8];
                        tmem_ld_x8(&_tmem_load_3[0], taddr + (unsigned int)(row_t_1 << 16) + 384 + (unsigned int)(k_o_1 * 8));
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        int out_row_1 = (rank_a_1 + k_o_1 * 9) * 128 + row_t_1;
                        #pragma unroll
                        for (int n_12 = 0; n_12 < 4; n_12++) {
                            if (pairs[n_12] >= 0) {
                                __nv_bfloat16 _cvt_bf16_4 = __float2bfloat16(_tmem_load_3[n_12] * alpha2_r[n_12]);
                                Y[pairs[n_12] * 6144 + out_row_1] = _cvt_bf16_4;
                            }
                        }
                    }
                    if (warp == 2) {
                    }
                }
            }
        }
    }

    // Cleanup
    __syncthreads(); // barrier before TMEM dealloc

    if (warp == 0) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(tmem_addr_storage[0]), "r"(512));
    }
}

} // extern "C"

