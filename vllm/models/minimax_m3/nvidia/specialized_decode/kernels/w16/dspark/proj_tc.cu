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

#define LOOM_INF CUDART_INF_F
#define TMEM_NCOLS 56
#define TMEM_ACC_OFFSET 0
#define TMEM_W_SF_OFFSET 32
#define TMEM_X_SF_OFFSET 48
#define NUM_MAIN_STAGES 1
#define SMEM_SMEM_W_OFF 1024
#define SMEM_SMEM_W_STAGE_BYTES 16384
#define SMEM_SMEM_W_STRIDE 16384
#define SMEM_SMEM_X_OFF 66560
#define SMEM_SMEM_X_STAGE_BYTES 1024
#define SMEM_SMEM_X_STRIDE 1024
#define SMEM_WSC_OFF 70656
#define SMEM_WSC_STAGE_BYTES 2048
#define SMEM_WSC_STRIDE 2048
#define SMEM_XSC_OFF 72704
#define SMEM_XSC_STAGE_BYTES 128
#define SMEM_XSC_STRIDE 128
#define SMEM_TOTAL 72832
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


__device__ __forceinline__ void tma_2d_gmem2smem(
    int dst, const void *tmap_ptr, int x, int y, int mbar_addr) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global"
        ".mbarrier::complete_tx::bytes"
        " [%0], [%1, {%2, %3}], [%4];"
        :: "r"(dst), "l"(tmap_ptr), "r"(x), "r"(y),
           "r"(mbar_addr) : "memory");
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


__device__ __forceinline__ void tmem_st_x8_u32(int addr, const uint32_t* src) {
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x8.b32"
        " [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
        :: "r"(addr),
           "r"(src[0]), "r"(src[1]), "r"(src[2]), "r"(src[3]),
           "r"(src[4]), "r"(src[5]), "r"(src[6]), "r"(src[7]));
}


__device__ __forceinline__ uint32_t make_warp_uniform(uint32_t val) {
    uint32_t result;
    asm volatile("shfl.sync.idx.b32 %0, %1, 0, 0x1f, 0xffffffff;"
        : "=r"(result) : "r"(val));
    return result;
}

extern "C" {

__global__ __launch_bounds__(192, 1) void
kernel_mm3b_proj_tc(const __grid_constant__ CUtensorMap W, const __grid_constant__ CUtensorMap X, unsigned int* __restrict__ Ws, unsigned int* __restrict__ Xq, __nv_bfloat16* __restrict__ Y, unsigned long long* __restrict__ Trace)
{
    const int tid = threadIdx.x;
    const int warp = make_warp_uniform(tid / 32);
    const int lane = tid % 32;

    extern __shared__ __align__(1024) char smem_raw[];
    int smem;
    smem = (int)(unsigned long long)__cvta_generic_to_shared(smem_raw);

    const int mbar_base = smem;
    #define full_addr (mbar_base + 0)
    #define free_addr (mbar_base + 32)
    #define sf_ready_addr (mbar_base + 64)
    #define acc_ready_addr (mbar_base + 72)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    const int cta_rank = 0;

    // Kernel setup ops
    uint8_t* smem_w = reinterpret_cast<uint8_t*>(smem_raw + 1024);
    const int smem_w_addr = smem + 1024;
    uint8_t* smem_x = reinterpret_cast<uint8_t*>(smem_raw + 66560);
    const int smem_x_addr = smem + 66560;
    unsigned int* wsc = reinterpret_cast<unsigned int*>(smem_raw + 70656);
    const int wsc_addr = smem + 70656;
    unsigned int* xsc = reinterpret_cast<unsigned int*>(smem_raw + 72704);
    const int xsc_addr = smem + 72704;

    // Mbarrier init (4 pipeline groups, 0 ordered-sequence groups, 10 barriers)
    // Mbarriers at smem_raw[0..80)

    if (warp == 0) {
        uint32_t leader = elect_sync();
        if (leader) {
            // full: 4 barriers, init_count=1
            mbarrier_init(smem + 0, 1);
            mbarrier_init(smem + 8, 1);
            mbarrier_init(smem + 16, 1);
            mbarrier_init(smem + 24, 1);
            // free: 4 barriers, init_count=1
            mbarrier_init(smem + 32, 1);
            mbarrier_init(smem + 40, 1);
            mbarrier_init(smem + 48, 1);
            mbarrier_init(smem + 56, 1);
            // sf_ready: 1 barriers, init_count=4
            mbarrier_init(smem + 64, 4);
            // acc_ready: 1 barriers, init_count=1
            mbarrier_init(smem + 72, 1);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncwarp();

    // TMEM alloc (64 columns, 56 used)
    volatile int* tmem_addr_storage = (volatile int*)(smem_raw + 80);
    if (warp == 0) {
        int _tmem_hold = smem + 80;
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(_tmem_hold), "r"(64) : "memory");
        __syncwarp();
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }

    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

    const int taddr = tmem_addr_storage[0];

    // Kernel post-init ops
    const int tmem_acc = taddr;
    const int tmem_w_sf = taddr + 32;
    const int tmem_x_sf = taddr + 48;

    // ---- Role: load ----
    if (warp == 0) {
        { // load_main
            int wrow_l = blockIdx.x * 128;
            int xrow_l = 0;
            if (elect_sync()) {
                mbarrier_arrive_expect_tx(full_addr, 17408);
                asm volatile(
                    "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                    " [%0], [%1, {%2, %3}], [%4], %5;"
                    :: "r"(smem_w_addr), "l"((&W)), "r"(0), "r"(wrow_l),
                       "r"(full_addr), "l"(0x12F0000000000000ULL) : "memory");
            }
            if (elect_sync()) {
                mbarrier_arrive_expect_tx(full_addr + 8, 17408);
                asm volatile(
                    "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                    " [%0], [%1, {%2, %3}], [%4], %5;"
                    :: "r"(smem_w_addr + 16384), "l"((&W)), "r"(128), "r"(wrow_l),
                       "r"(full_addr + 8), "l"(0x12F0000000000000ULL) : "memory");
            }
            if (elect_sync()) {
                mbarrier_arrive_expect_tx(full_addr + 16, 17408);
                asm volatile(
                    "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                    " [%0], [%1, {%2, %3}], [%4], %5;"
                    :: "r"(smem_w_addr + 32768), "l"((&W)), "r"(256), "r"(wrow_l),
                       "r"(full_addr + 16), "l"(0x12F0000000000000ULL) : "memory");
            }
            if (elect_sync()) {
                mbarrier_arrive_expect_tx(full_addr + 24, 17408);
                asm volatile(
                    "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                    " [%0], [%1, {%2, %3}], [%4], %5;"
                    :: "r"(smem_w_addr + 49152), "l"((&W)), "r"(384), "r"(wrow_l),
                       "r"(full_addr + 24), "l"(0x12F0000000000000ULL) : "memory");
            }
            asm volatile("griddepcontrol.wait;" ::: "memory");
            if (elect_sync()) {
                tma_2d_gmem2smem(smem_x_addr, (&X), 0, xrow_l, full_addr);
            }
            if (elect_sync()) {
                tma_2d_gmem2smem(smem_x_addr + 1024, (&X), 128, xrow_l, full_addr + 8);
            }
            if (elect_sync()) {
                tma_2d_gmem2smem(smem_x_addr + 2048, (&X), 256, xrow_l, full_addr + 16);
            }
            if (elect_sync()) {
                tma_2d_gmem2smem(smem_x_addr + 3072, (&X), 384, xrow_l, full_addr + 24);
            }
        }
    }
    // ---- Role: mma ----
    if (warp == 1) {
        { // mma_main
            {
                mbarrier_wait(sf_ready_addr, 0);
                {
                }
            }
            mbarrier_wait(full_addr, 0);
            asm volatile("tcgen05.fence::after_thread_sync;");
            int _mma_a_lo_0 = make_warp_uniform((((smem_w_addr) >> 4) & 0x3FFF) + (0) * 1024);
            int _mma_b_lo_0 = make_warp_uniform((((smem_x_addr) >> 4) & 0x3FFF) + (0) * 64);
            if (elect_sync()) {
                {
                    uint64_t a_desc = ((uint64_t)(uint32_t)_mma_a_lo_0) | ((uint64_t)0x40004040 << 32);
                    uint64_t b_desc = ((uint64_t)(uint32_t)_mma_b_lo_0) | ((uint64_t)0x40004040 << 32);

                    tcgen05_mma_mxf8_bs(tmem_acc, a_desc + 0, b_desc + 0,
                        0x8820000U, tmem_w_sf, tmem_x_sf, ((((1) ? 1 : 0)) ? 0 : 1));
                    tcgen05_mma_mxf8_bs(tmem_acc, a_desc + 2, b_desc + 2,
                        0x28820010U, tmem_w_sf, tmem_x_sf, 1);
                    tcgen05_mma_mxf8_bs(tmem_acc, a_desc + 4, b_desc + 4,
                        0x48820020U, tmem_w_sf, tmem_x_sf, 1);
                    tcgen05_mma_mxf8_bs(tmem_acc, a_desc + 6, b_desc + 6,
                        0x68820030U, tmem_w_sf, tmem_x_sf, 1);
                }
            }
            mbarrier_wait(full_addr + 8, 0);
            asm volatile("tcgen05.fence::after_thread_sync;");
            int _mma_a_lo_1 = make_warp_uniform((((smem_w_addr) >> 4) & 0x3FFF) + (1) * 1024);
            int _mma_b_lo_1 = make_warp_uniform((((smem_x_addr) >> 4) & 0x3FFF) + (1) * 64);
            if (elect_sync()) {
                {
                    uint64_t a_desc = ((uint64_t)(uint32_t)_mma_a_lo_1) | ((uint64_t)0x40004040 << 32);
                    uint64_t b_desc = ((uint64_t)(uint32_t)_mma_b_lo_1) | ((uint64_t)0x40004040 << 32);

                    tcgen05_mma_mxf8_bs(tmem_acc, a_desc + 0, b_desc + 0,
                        0x8820000U, tmem_w_sf + 4, tmem_x_sf + 2, ((((0) ? 1 : 0)) ? 0 : 1));
                    tcgen05_mma_mxf8_bs(tmem_acc, a_desc + 2, b_desc + 2,
                        0x28820010U, tmem_w_sf + 4, tmem_x_sf + 2, 1);
                    tcgen05_mma_mxf8_bs(tmem_acc, a_desc + 4, b_desc + 4,
                        0x48820020U, tmem_w_sf + 4, tmem_x_sf + 2, 1);
                    tcgen05_mma_mxf8_bs(tmem_acc, a_desc + 6, b_desc + 6,
                        0x68820030U, tmem_w_sf + 4, tmem_x_sf + 2, 1);
                }
            }
            mbarrier_wait(full_addr + 16, 0);
            asm volatile("tcgen05.fence::after_thread_sync;");
            int _mma_a_lo_2 = make_warp_uniform((((smem_w_addr) >> 4) & 0x3FFF) + (2) * 1024);
            int _mma_b_lo_2 = make_warp_uniform((((smem_x_addr) >> 4) & 0x3FFF) + (2) * 64);
            if (elect_sync()) {
                {
                    uint64_t a_desc = ((uint64_t)(uint32_t)_mma_a_lo_2) | ((uint64_t)0x40004040 << 32);
                    uint64_t b_desc = ((uint64_t)(uint32_t)_mma_b_lo_2) | ((uint64_t)0x40004040 << 32);

                    tcgen05_mma_mxf8_bs(tmem_acc, a_desc + 0, b_desc + 0,
                        0x8820000U, tmem_w_sf + 8, tmem_x_sf + 4, ((((0) ? 1 : 0)) ? 0 : 1));
                    tcgen05_mma_mxf8_bs(tmem_acc, a_desc + 2, b_desc + 2,
                        0x28820010U, tmem_w_sf + 8, tmem_x_sf + 4, 1);
                    tcgen05_mma_mxf8_bs(tmem_acc, a_desc + 4, b_desc + 4,
                        0x48820020U, tmem_w_sf + 8, tmem_x_sf + 4, 1);
                    tcgen05_mma_mxf8_bs(tmem_acc, a_desc + 6, b_desc + 6,
                        0x68820030U, tmem_w_sf + 8, tmem_x_sf + 4, 1);
                }
            }
            mbarrier_wait(full_addr + 24, 0);
            asm volatile("tcgen05.fence::after_thread_sync;");
            int _mma_a_lo_3 = make_warp_uniform((((smem_w_addr) >> 4) & 0x3FFF) + (3) * 1024);
            int _mma_b_lo_3 = make_warp_uniform((((smem_x_addr) >> 4) & 0x3FFF) + (3) * 64);
            if (elect_sync()) {
                {
                    uint64_t a_desc = ((uint64_t)(uint32_t)_mma_a_lo_3) | ((uint64_t)0x40004040 << 32);
                    uint64_t b_desc = ((uint64_t)(uint32_t)_mma_b_lo_3) | ((uint64_t)0x40004040 << 32);

                    tcgen05_mma_mxf8_bs(tmem_acc, a_desc + 0, b_desc + 0,
                        0x8820000U, tmem_w_sf + 12, tmem_x_sf + 6, ((((0) ? 1 : 0)) ? 0 : 1));
                    tcgen05_mma_mxf8_bs(tmem_acc, a_desc + 2, b_desc + 2,
                        0x28820010U, tmem_w_sf + 12, tmem_x_sf + 6, 1);
                    tcgen05_mma_mxf8_bs(tmem_acc, a_desc + 4, b_desc + 4,
                        0x48820020U, tmem_w_sf + 12, tmem_x_sf + 6, 1);
                    tcgen05_mma_mxf8_bs(tmem_acc, a_desc + 6, b_desc + 6,
                        0x68820030U, tmem_w_sf + 12, tmem_x_sf + 6, 1);
                }
            }
            elect_commit(acc_ready_addr);
        }
    }
    // ---- Role: epi ----
    if (warp >= 2 && warp <= 5) {
        { // epi_main
            int tile_e = blockIdx.x;
            int xrow_e = 0;
            int wrow_e = tile_e * 128;
            int lane_0 = lane;
            int quadrant = warp % 4;
            int row_m = quadrant * 32 + lane_0;
            int column = taddr + (unsigned int)(quadrant * 32 << 16);
            if (warp == 2) {
            }
            int tid_1 = tid - 64;
            #pragma unroll 4
            for (int c_w = tid_1; c_w < 128; c_w += 128) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(wsc_addr + (unsigned int)(c_w * 16)), "l"(Ws + ((wrow_e + c_w) * 4)));
            }
            asm volatile("cp.async.commit_group;");
            asm volatile("griddepcontrol.wait;" ::: "memory");
            if (warp == 2) {
            }
            asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
            int _min_0 = ((8) < (4 - xrow_e) ? (8) : (4 - xrow_e));
            int live = _min_0;
            #pragma unroll 4
            for (int c_s = tid_1; c_s < live; c_s += 128) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(xsc_addr + (unsigned int)(c_s * 16)), "l"(Xq + ((xrow_e + c_s) * 132 + 128)));
            }
            asm volatile("cp.async.commit_group;");
            asm volatile("cp.async.wait_group 0;");
            asm volatile("barrier.sync 13, 128;" ::: "memory");
            if (warp == 2) {
            }
            unsigned int w_words[16];
            unsigned int x_words[8];
            w_words[0] = wsc[lane_0 * 4];
            w_words[1] = wsc[(32 + lane_0) * 4];
            w_words[2] = wsc[(64 + lane_0) * 4];
            w_words[3] = wsc[(96 + lane_0) * 4];
            x_words[0] = 0;
            if (live > lane_0) {
                x_words[0] = xsc[lane_0 * 4];
            }
            x_words[1] = 0;
            if (live > 32 + lane_0) {
                x_words[1] = xsc[(32 + lane_0) * 4];
            }
            w_words[4] = wsc[lane_0 * 4 + 1];
            w_words[5] = wsc[(32 + lane_0) * 4 + 1];
            w_words[6] = wsc[(64 + lane_0) * 4 + 1];
            w_words[7] = wsc[(96 + lane_0) * 4 + 1];
            x_words[2] = 0;
            if (live > lane_0) {
                x_words[2] = xsc[lane_0 * 4 + 1];
            }
            x_words[3] = 0;
            if (live > 32 + lane_0) {
                x_words[3] = xsc[(32 + lane_0) * 4 + 1];
            }
            w_words[8] = wsc[lane_0 * 4 + 2];
            w_words[9] = wsc[(32 + lane_0) * 4 + 2];
            w_words[10] = wsc[(64 + lane_0) * 4 + 2];
            w_words[11] = wsc[(96 + lane_0) * 4 + 2];
            x_words[4] = 0;
            if (live > lane_0) {
                x_words[4] = xsc[lane_0 * 4 + 2];
            }
            x_words[5] = 0;
            if (live > 32 + lane_0) {
                x_words[5] = xsc[(32 + lane_0) * 4 + 2];
            }
            w_words[12] = wsc[lane_0 * 4 + 3];
            w_words[13] = wsc[(32 + lane_0) * 4 + 3];
            w_words[14] = wsc[(64 + lane_0) * 4 + 3];
            w_words[15] = wsc[(96 + lane_0) * 4 + 3];
            x_words[6] = 0;
            if (live > lane_0) {
                x_words[6] = xsc[lane_0 * 4 + 3];
            }
            x_words[7] = 0;
            if (live > 32 + lane_0) {
                x_words[7] = xsc[(32 + lane_0) * 4 + 3];
            }
            asm volatile(
                "tcgen05.st.sync.aligned.32x32b.x16.b32"
                " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};"
                :: "r"(column + 32), "r"(w_words[0]), "r"(w_words[1]), "r"(w_words[2]), "r"(w_words[3]), "r"(w_words[4]), "r"(w_words[5]), "r"(w_words[6]), "r"(w_words[7]), "r"(w_words[8]), "r"(w_words[9]), "r"(w_words[10]), "r"(w_words[11]), "r"(w_words[12]), "r"(w_words[13]), "r"(w_words[14]), "r"(w_words[15]));
            tmem_st_x8_u32(column + 48, (const uint32_t*)x_words);
            asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
            asm volatile("tcgen05.fence::before_thread_sync;");
            if (elect_sync()) {
                mbarrier_arrive(sf_ready_addr);
            }
            if (warp == 2) {
            }
            mbarrier_wait(acc_ready_addr, 0);
            asm volatile("tcgen05.fence::after_thread_sync;");
            if (warp == 2) {
            }
            float _tmem_load_0[8];
            tmem_ld_x8(&_tmem_load_0[0], column);
            asm volatile("tcgen05.wait::ld.sync.aligned;");
            int n_r = xrow_e;
            if (n_r < 4) {
                __nv_bfloat16 _cvt_bf16_0 = __float2bfloat16(_tmem_load_0[0]);
                Y[n_r * 6144 + wrow_e + row_m] = _cvt_bf16_0;
            }
            int n_r_2 = xrow_e + 1;
            if (n_r_2 < 4) {
                __nv_bfloat16 _cvt_bf16_1 = __float2bfloat16(_tmem_load_0[1]);
                Y[n_r_2 * 6144 + wrow_e + row_m] = _cvt_bf16_1;
            }
            int n_r_3 = xrow_e + 2;
            if (n_r_3 < 4) {
                __nv_bfloat16 _cvt_bf16_2 = __float2bfloat16(_tmem_load_0[2]);
                Y[n_r_3 * 6144 + wrow_e + row_m] = _cvt_bf16_2;
            }
            int n_r_4 = xrow_e + 3;
            if (n_r_4 < 4) {
                __nv_bfloat16 _cvt_bf16_3 = __float2bfloat16(_tmem_load_0[3]);
                Y[n_r_4 * 6144 + wrow_e + row_m] = _cvt_bf16_3;
            }
            int n_r_5 = xrow_e + 4;
            if (n_r_5 < 4) {
                __nv_bfloat16 _cvt_bf16_4 = __float2bfloat16(_tmem_load_0[4]);
                Y[n_r_5 * 6144 + wrow_e + row_m] = _cvt_bf16_4;
            }
            int n_r_6 = xrow_e + 5;
            if (n_r_6 < 4) {
                __nv_bfloat16 _cvt_bf16_5 = __float2bfloat16(_tmem_load_0[5]);
                Y[n_r_6 * 6144 + wrow_e + row_m] = _cvt_bf16_5;
            }
            int n_r_7 = xrow_e + 6;
            if (n_r_7 < 4) {
                __nv_bfloat16 _cvt_bf16_6 = __float2bfloat16(_tmem_load_0[6]);
                Y[n_r_7 * 6144 + wrow_e + row_m] = _cvt_bf16_6;
            }
            int n_r_8 = xrow_e + 7;
            if (n_r_8 < 4) {
                __nv_bfloat16 _cvt_bf16_7 = __float2bfloat16(_tmem_load_0[7]);
                Y[n_r_8 * 6144 + wrow_e + row_m] = _cvt_bf16_7;
            }
            if (warp == 2) {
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

