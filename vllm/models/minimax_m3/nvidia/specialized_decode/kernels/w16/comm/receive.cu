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

__device__ __forceinline__ int make_warp_uniform(int x) {
    int result;
    asm volatile("shfl.sync.idx.b32 %0, %1, 0, 0x1F, 0xFFFFFFFF;"
                 : "=r"(result) : "r"(x));
    return result;
}

#define LOOM_INF CUDART_INF_F
#define NUM_MAIN_STAGES 1
#define SMEM_SLOTS_OFF 1024
#define SMEM_SLOTS_STAGE_BYTES 96
#define SMEM_SLOTS_STRIDE 96
#define SMEM_TOTAL 1152
#define THREADS 96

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


__device__ __forceinline__ void fence_async_shared() {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

extern "C" {

__global__ __launch_bounds__(96, 1) __cluster_dims__(8,1,1) void
kernel_mm3c_kcomm_receive(unsigned int* Residual, float* Gamma, unsigned int* ResidualOut, unsigned int* Normed, float* Sum, unsigned long long local, int buffer, int tap)
{
    const int tid = threadIdx.x;
    const int warp = make_warp_uniform(tid / 32);
    const int lane = tid % 32;

    extern __shared__ __align__(1024) char smem_raw[];
    int smem;
    smem = (int)(unsigned long long)__cvta_generic_to_shared(smem_raw);

    const int mbar_base = smem;
    #define norm_full_addr (mbar_base + 0)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;
    const unsigned int clusters_x = gridDim.x / 8;
    const unsigned int cluster_id = ((blockIdx.z * gridDim.y + blockIdx.y) * clusters_x) + blockIdx.x / 8;
    const unsigned int num_clusters = clusters_x * gridDim.y * gridDim.z;

    int cta_rank;
    asm volatile("mov.b32 %0, %%cluster_ctarank;" : "=r"(cta_rank));

    // Kernel setup ops
    float* slots = reinterpret_cast<float*>(smem_raw + 1024);
    const int slots_addr = smem + 1024;

    // Mbarrier init (1 pipeline groups, 0 ordered-sequence groups, 1 barriers)
    // Mbarriers at smem_raw[0..8)

    if (warp == 0) {
        uint32_t leader = elect_sync();
        if (leader) {
            // norm_full: 1 barriers, init_count=1
            mbarrier_init(smem + 0, 1);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");

    // === Task calls (dependency order) ===
    int row = blockIdx.y;
    int record = cta_rank * 96 + tid;
    int element = row * 6144 + record * 8;
    float sums[8];
    float h[8];
    float g[8];
    unsigned int h_words[4];
    unsigned int normed_words[4];
    #pragma unroll
    for (int w = 0; w < 4; w++) {
        h_words[w] = 0;
        normed_words[w] = 0;
    }
    if (warp == 0) {
        if (elect_sync()) {
            mbarrier_arrive_expect_tx(norm_full_addr, 96);
        }
    }
    float _vec_load_0[4];
    {
        unsigned _v4_0_0;
        unsigned _v4_0_1;
        unsigned _v4_0_2;
        unsigned _v4_0_3;
        asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
            : "=r"(_v4_0_0), "=r"(_v4_0_1), "=r"(_v4_0_2), "=r"(_v4_0_3) : "l"((const void*)(Gamma + (record * 8))) : "memory");
        _vec_load_0[0 + 0] = __uint_as_float(_v4_0_0);
        _vec_load_0[0 + 1] = __uint_as_float(_v4_0_1);
        _vec_load_0[0 + 2] = __uint_as_float(_v4_0_2);
        _vec_load_0[0 + 3] = __uint_as_float(_v4_0_3);
    }
    float _vec_load_1[4];
    {
        unsigned _v4_1_0;
        unsigned _v4_1_1;
        unsigned _v4_1_2;
        unsigned _v4_1_3;
        asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
            : "=r"(_v4_1_0), "=r"(_v4_1_1), "=r"(_v4_1_2), "=r"(_v4_1_3) : "l"((const void*)(Gamma + (record * 8 + 4))) : "memory");
        _vec_load_1[0 + 0] = __uint_as_float(_v4_1_0);
        _vec_load_1[0 + 1] = __uint_as_float(_v4_1_1);
        _vec_load_1[0 + 2] = __uint_as_float(_v4_1_2);
        _vec_load_1[0 + 3] = __uint_as_float(_v4_1_3);
    }
    #pragma unroll
    for (int e = 0; e < 4; e++) {
        g[e] = _vec_load_0[e];
        g[4 + e] = _vec_load_1[e];
    }
    unsigned int _vec_load_2[4];
    {
        uint32_t _uv4_2_0;
        uint32_t _uv4_2_1;
        uint32_t _uv4_2_2;
        uint32_t _uv4_2_3;
        asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
            : "=r"(_uv4_2_0), "=r"(_uv4_2_1), "=r"(_uv4_2_2), "=r"(_uv4_2_3) : "l"((const void*)(Residual + (element / 2))) : "memory");
        _vec_load_2[0 + 0] = _uv4_2_0;
        _vec_load_2[0 + 1] = _uv4_2_1;
        _vec_load_2[0 + 2] = _uv4_2_2;
        _vec_load_2[0 + 3] = _uv4_2_3;
    }
    unsigned int polled[64];
    #pragma unroll
    for (int p = 0; p < 64; p++) {
        polled[p] = 0;
    }
    unsigned int zero[4];
    #pragma unroll
    for (int z = 0; z < 4; z++) {
        zero[z] = 0;
    }
    unsigned int pending = 65535;
    for (int _round = 0; _round < 1; _round += 0) {
        if ((pending & 1) != 0) {
            int index = (buffer * 16 * 4 + row) * 768 + record;
            unsigned long long offset = (unsigned long long)index * 16;
            unsigned long long address = local + offset;
            uint32_t _sysv_ld_0[4];
            asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_0[0]), "=r"(_sysv_ld_0[1]), "=r"(_sysv_ld_0[2]), "=r"(_sysv_ld_0[3]) : "l"(reinterpret_cast<unsigned int*>(address)) : "memory");
            #pragma unroll
            for (int w_1 = 0; w_1 < 4; w_1++) {
                polled[w_1] = _sysv_ld_0[w_1];
            }
        }
        if ((pending >> 1 & 1) != 0) {
            int index_1 = ((buffer * 16 + 1) * 4 + row) * 768 + record;
            unsigned long long offset_1 = (unsigned long long)index_1 * 16;
            unsigned long long address_1 = local + offset_1;
            uint32_t _sysv_ld_1[4];
            asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_1[0]), "=r"(_sysv_ld_1[1]), "=r"(_sysv_ld_1[2]), "=r"(_sysv_ld_1[3]) : "l"(reinterpret_cast<unsigned int*>(address_1)) : "memory");
            #pragma unroll
            for (int w_2 = 0; w_2 < 4; w_2++) {
                polled[4 + w_2] = _sysv_ld_1[w_2];
            }
        }
        if ((pending >> 2 & 1) != 0) {
            int index_2 = ((buffer * 16 + 2) * 4 + row) * 768 + record;
            unsigned long long offset_2 = (unsigned long long)index_2 * 16;
            unsigned long long address_2 = local + offset_2;
            uint32_t _sysv_ld_2[4];
            asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_2[0]), "=r"(_sysv_ld_2[1]), "=r"(_sysv_ld_2[2]), "=r"(_sysv_ld_2[3]) : "l"(reinterpret_cast<unsigned int*>(address_2)) : "memory");
            #pragma unroll
            for (int w_3 = 0; w_3 < 4; w_3++) {
                polled[8 + w_3] = _sysv_ld_2[w_3];
            }
        }
        if ((pending >> 3 & 1) != 0) {
            int index_3 = ((buffer * 16 + 3) * 4 + row) * 768 + record;
            unsigned long long offset_3 = (unsigned long long)index_3 * 16;
            unsigned long long address_3 = local + offset_3;
            uint32_t _sysv_ld_3[4];
            asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_3[0]), "=r"(_sysv_ld_3[1]), "=r"(_sysv_ld_3[2]), "=r"(_sysv_ld_3[3]) : "l"(reinterpret_cast<unsigned int*>(address_3)) : "memory");
            #pragma unroll
            for (int w_4 = 0; w_4 < 4; w_4++) {
                polled[12 + w_4] = _sysv_ld_3[w_4];
            }
        }
        if ((pending >> 4 & 1) != 0) {
            int index_4 = ((buffer * 16 + 4) * 4 + row) * 768 + record;
            unsigned long long offset_4 = (unsigned long long)index_4 * 16;
            unsigned long long address_4 = local + offset_4;
            uint32_t _sysv_ld_4[4];
            asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_4[0]), "=r"(_sysv_ld_4[1]), "=r"(_sysv_ld_4[2]), "=r"(_sysv_ld_4[3]) : "l"(reinterpret_cast<unsigned int*>(address_4)) : "memory");
            #pragma unroll
            for (int w_5 = 0; w_5 < 4; w_5++) {
                polled[16 + w_5] = _sysv_ld_4[w_5];
            }
        }
        if ((pending >> 5 & 1) != 0) {
            int index_5 = ((buffer * 16 + 5) * 4 + row) * 768 + record;
            unsigned long long offset_5 = (unsigned long long)index_5 * 16;
            unsigned long long address_5 = local + offset_5;
            uint32_t _sysv_ld_5[4];
            asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_5[0]), "=r"(_sysv_ld_5[1]), "=r"(_sysv_ld_5[2]), "=r"(_sysv_ld_5[3]) : "l"(reinterpret_cast<unsigned int*>(address_5)) : "memory");
            #pragma unroll
            for (int w_6 = 0; w_6 < 4; w_6++) {
                polled[20 + w_6] = _sysv_ld_5[w_6];
            }
        }
        if ((pending >> 6 & 1) != 0) {
            int index_6 = ((buffer * 16 + 6) * 4 + row) * 768 + record;
            unsigned long long offset_6 = (unsigned long long)index_6 * 16;
            unsigned long long address_6 = local + offset_6;
            uint32_t _sysv_ld_6[4];
            asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_6[0]), "=r"(_sysv_ld_6[1]), "=r"(_sysv_ld_6[2]), "=r"(_sysv_ld_6[3]) : "l"(reinterpret_cast<unsigned int*>(address_6)) : "memory");
            #pragma unroll
            for (int w_7 = 0; w_7 < 4; w_7++) {
                polled[24 + w_7] = _sysv_ld_6[w_7];
            }
        }
        if ((pending >> 7 & 1) != 0) {
            int index_7 = ((buffer * 16 + 7) * 4 + row) * 768 + record;
            unsigned long long offset_7 = (unsigned long long)index_7 * 16;
            unsigned long long address_7 = local + offset_7;
            uint32_t _sysv_ld_7[4];
            asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_7[0]), "=r"(_sysv_ld_7[1]), "=r"(_sysv_ld_7[2]), "=r"(_sysv_ld_7[3]) : "l"(reinterpret_cast<unsigned int*>(address_7)) : "memory");
            #pragma unroll
            for (int w_8 = 0; w_8 < 4; w_8++) {
                polled[28 + w_8] = _sysv_ld_7[w_8];
            }
        }
        if ((pending >> 8 & 1) != 0) {
            int index_8 = ((buffer * 16 + 8) * 4 + row) * 768 + record;
            unsigned long long offset_8 = (unsigned long long)index_8 * 16;
            unsigned long long address_8 = local + offset_8;
            uint32_t _sysv_ld_8[4];
            asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_8[0]), "=r"(_sysv_ld_8[1]), "=r"(_sysv_ld_8[2]), "=r"(_sysv_ld_8[3]) : "l"(reinterpret_cast<unsigned int*>(address_8)) : "memory");
            #pragma unroll
            for (int w_9 = 0; w_9 < 4; w_9++) {
                polled[32 + w_9] = _sysv_ld_8[w_9];
            }
        }
        if ((pending >> 9 & 1) != 0) {
            int index_9 = ((buffer * 16 + 9) * 4 + row) * 768 + record;
            unsigned long long offset_9 = (unsigned long long)index_9 * 16;
            unsigned long long address_9 = local + offset_9;
            uint32_t _sysv_ld_9[4];
            asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_9[0]), "=r"(_sysv_ld_9[1]), "=r"(_sysv_ld_9[2]), "=r"(_sysv_ld_9[3]) : "l"(reinterpret_cast<unsigned int*>(address_9)) : "memory");
            #pragma unroll
            for (int w_10 = 0; w_10 < 4; w_10++) {
                polled[36 + w_10] = _sysv_ld_9[w_10];
            }
        }
        if ((pending >> 10 & 1) != 0) {
            int index_10 = ((buffer * 16 + 10) * 4 + row) * 768 + record;
            unsigned long long offset_10 = (unsigned long long)index_10 * 16;
            unsigned long long address_10 = local + offset_10;
            uint32_t _sysv_ld_10[4];
            asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_10[0]), "=r"(_sysv_ld_10[1]), "=r"(_sysv_ld_10[2]), "=r"(_sysv_ld_10[3]) : "l"(reinterpret_cast<unsigned int*>(address_10)) : "memory");
            #pragma unroll
            for (int w_11 = 0; w_11 < 4; w_11++) {
                polled[40 + w_11] = _sysv_ld_10[w_11];
            }
        }
        if ((pending >> 11 & 1) != 0) {
            int index_11 = ((buffer * 16 + 11) * 4 + row) * 768 + record;
            unsigned long long offset_11 = (unsigned long long)index_11 * 16;
            unsigned long long address_11 = local + offset_11;
            uint32_t _sysv_ld_11[4];
            asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_11[0]), "=r"(_sysv_ld_11[1]), "=r"(_sysv_ld_11[2]), "=r"(_sysv_ld_11[3]) : "l"(reinterpret_cast<unsigned int*>(address_11)) : "memory");
            #pragma unroll
            for (int w_12 = 0; w_12 < 4; w_12++) {
                polled[44 + w_12] = _sysv_ld_11[w_12];
            }
        }
        if ((pending >> 12 & 1) != 0) {
            int index_12 = ((buffer * 16 + 12) * 4 + row) * 768 + record;
            unsigned long long offset_12 = (unsigned long long)index_12 * 16;
            unsigned long long address_12 = local + offset_12;
            uint32_t _sysv_ld_12[4];
            asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_12[0]), "=r"(_sysv_ld_12[1]), "=r"(_sysv_ld_12[2]), "=r"(_sysv_ld_12[3]) : "l"(reinterpret_cast<unsigned int*>(address_12)) : "memory");
            #pragma unroll
            for (int w_13 = 0; w_13 < 4; w_13++) {
                polled[48 + w_13] = _sysv_ld_12[w_13];
            }
        }
        if ((pending >> 13 & 1) != 0) {
            int index_13 = ((buffer * 16 + 13) * 4 + row) * 768 + record;
            unsigned long long offset_13 = (unsigned long long)index_13 * 16;
            unsigned long long address_13 = local + offset_13;
            uint32_t _sysv_ld_13[4];
            asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_13[0]), "=r"(_sysv_ld_13[1]), "=r"(_sysv_ld_13[2]), "=r"(_sysv_ld_13[3]) : "l"(reinterpret_cast<unsigned int*>(address_13)) : "memory");
            #pragma unroll
            for (int w_14 = 0; w_14 < 4; w_14++) {
                polled[52 + w_14] = _sysv_ld_13[w_14];
            }
        }
        if ((pending >> 14 & 1) != 0) {
            int index_14 = ((buffer * 16 + 14) * 4 + row) * 768 + record;
            unsigned long long offset_14 = (unsigned long long)index_14 * 16;
            unsigned long long address_14 = local + offset_14;
            uint32_t _sysv_ld_14[4];
            asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_14[0]), "=r"(_sysv_ld_14[1]), "=r"(_sysv_ld_14[2]), "=r"(_sysv_ld_14[3]) : "l"(reinterpret_cast<unsigned int*>(address_14)) : "memory");
            #pragma unroll
            for (int w_15 = 0; w_15 < 4; w_15++) {
                polled[56 + w_15] = _sysv_ld_14[w_15];
            }
        }
        if ((pending >> 15 & 1) != 0) {
            int index_15 = ((buffer * 16 + 15) * 4 + row) * 768 + record;
            unsigned long long offset_15 = (unsigned long long)index_15 * 16;
            unsigned long long address_15 = local + offset_15;
            uint32_t _sysv_ld_15[4];
            asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_15[0]), "=r"(_sysv_ld_15[1]), "=r"(_sysv_ld_15[2]), "=r"(_sysv_ld_15[3]) : "l"(reinterpret_cast<unsigned int*>(address_15)) : "memory");
            #pragma unroll
            for (int w_16 = 0; w_16 < 4; w_16++) {
                polled[60 + w_16] = _sysv_ld_15[w_16];
            }
        }
        if ((pending & 1) != 0) {
            unsigned int ready = 1;
            #pragma unroll
            for (int w2 = 0; w2 < 4; w2++) {
                unsigned int half_lo = polled[w2] & 65535;
                unsigned int half_hi = polled[w2] >> 16;
                if (half_lo == 0 || half_hi == 0) {
                    ready = 0;
                }
            }
            if (ready != 0) {
                pending = pending ^ 1;
                int index_16 = (buffer * 16 * 4 + row) * 768 + record;
                unsigned long long offset_16 = (unsigned long long)index_16 * 16;
                unsigned long long clear_at = local + offset_16;
                asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(clear_at)), "r"((zero)[0]), "r"((zero)[1]), "r"((zero)[2]), "r"((zero)[3]) : "memory");
            }
        }
        if ((pending >> 1 & 1) != 0) {
            unsigned int ready_1 = 1;
            #pragma unroll
            for (int w2_1 = 0; w2_1 < 4; w2_1++) {
                unsigned int half_lo_1 = polled[4 + w2_1] & 65535;
                unsigned int half_hi_1 = polled[4 + w2_1] >> 16;
                if (half_lo_1 == 0 || half_hi_1 == 0) {
                    ready_1 = 0;
                }
            }
            if (ready_1 != 0) {
                pending = pending ^ 2;
                int index_17 = ((buffer * 16 + 1) * 4 + row) * 768 + record;
                unsigned long long offset_17 = (unsigned long long)index_17 * 16;
                unsigned long long clear_at_1 = local + offset_17;
                asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(clear_at_1)), "r"((zero)[0]), "r"((zero)[1]), "r"((zero)[2]), "r"((zero)[3]) : "memory");
            }
        }
        if ((pending >> 2 & 1) != 0) {
            unsigned int ready_2 = 1;
            #pragma unroll
            for (int w2_2 = 0; w2_2 < 4; w2_2++) {
                unsigned int half_lo_2 = polled[8 + w2_2] & 65535;
                unsigned int half_hi_2 = polled[8 + w2_2] >> 16;
                if (half_lo_2 == 0 || half_hi_2 == 0) {
                    ready_2 = 0;
                }
            }
            if (ready_2 != 0) {
                pending = pending ^ 4;
                int index_18 = ((buffer * 16 + 2) * 4 + row) * 768 + record;
                unsigned long long offset_18 = (unsigned long long)index_18 * 16;
                unsigned long long clear_at_2 = local + offset_18;
                asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(clear_at_2)), "r"((zero)[0]), "r"((zero)[1]), "r"((zero)[2]), "r"((zero)[3]) : "memory");
            }
        }
        if ((pending >> 3 & 1) != 0) {
            unsigned int ready_3 = 1;
            #pragma unroll
            for (int w2_3 = 0; w2_3 < 4; w2_3++) {
                unsigned int half_lo_3 = polled[12 + w2_3] & 65535;
                unsigned int half_hi_3 = polled[12 + w2_3] >> 16;
                if (half_lo_3 == 0 || half_hi_3 == 0) {
                    ready_3 = 0;
                }
            }
            if (ready_3 != 0) {
                pending = pending ^ 8;
                int index_19 = ((buffer * 16 + 3) * 4 + row) * 768 + record;
                unsigned long long offset_19 = (unsigned long long)index_19 * 16;
                unsigned long long clear_at_3 = local + offset_19;
                asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(clear_at_3)), "r"((zero)[0]), "r"((zero)[1]), "r"((zero)[2]), "r"((zero)[3]) : "memory");
            }
        }
        if ((pending >> 4 & 1) != 0) {
            unsigned int ready_4 = 1;
            #pragma unroll
            for (int w2_4 = 0; w2_4 < 4; w2_4++) {
                unsigned int half_lo_4 = polled[16 + w2_4] & 65535;
                unsigned int half_hi_4 = polled[16 + w2_4] >> 16;
                if (half_lo_4 == 0 || half_hi_4 == 0) {
                    ready_4 = 0;
                }
            }
            if (ready_4 != 0) {
                pending = pending ^ 16;
                int index_20 = ((buffer * 16 + 4) * 4 + row) * 768 + record;
                unsigned long long offset_20 = (unsigned long long)index_20 * 16;
                unsigned long long clear_at_4 = local + offset_20;
                asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(clear_at_4)), "r"((zero)[0]), "r"((zero)[1]), "r"((zero)[2]), "r"((zero)[3]) : "memory");
            }
        }
        if ((pending >> 5 & 1) != 0) {
            unsigned int ready_5 = 1;
            #pragma unroll
            for (int w2_5 = 0; w2_5 < 4; w2_5++) {
                unsigned int half_lo_5 = polled[20 + w2_5] & 65535;
                unsigned int half_hi_5 = polled[20 + w2_5] >> 16;
                if (half_lo_5 == 0 || half_hi_5 == 0) {
                    ready_5 = 0;
                }
            }
            if (ready_5 != 0) {
                pending = pending ^ 32;
                int index_21 = ((buffer * 16 + 5) * 4 + row) * 768 + record;
                unsigned long long offset_21 = (unsigned long long)index_21 * 16;
                unsigned long long clear_at_5 = local + offset_21;
                asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(clear_at_5)), "r"((zero)[0]), "r"((zero)[1]), "r"((zero)[2]), "r"((zero)[3]) : "memory");
            }
        }
        if ((pending >> 6 & 1) != 0) {
            unsigned int ready_6 = 1;
            #pragma unroll
            for (int w2_6 = 0; w2_6 < 4; w2_6++) {
                unsigned int half_lo_6 = polled[24 + w2_6] & 65535;
                unsigned int half_hi_6 = polled[24 + w2_6] >> 16;
                if (half_lo_6 == 0 || half_hi_6 == 0) {
                    ready_6 = 0;
                }
            }
            if (ready_6 != 0) {
                pending = pending ^ 64;
                int index_22 = ((buffer * 16 + 6) * 4 + row) * 768 + record;
                unsigned long long offset_22 = (unsigned long long)index_22 * 16;
                unsigned long long clear_at_6 = local + offset_22;
                asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(clear_at_6)), "r"((zero)[0]), "r"((zero)[1]), "r"((zero)[2]), "r"((zero)[3]) : "memory");
            }
        }
        if ((pending >> 7 & 1) != 0) {
            unsigned int ready_7 = 1;
            #pragma unroll
            for (int w2_7 = 0; w2_7 < 4; w2_7++) {
                unsigned int half_lo_7 = polled[28 + w2_7] & 65535;
                unsigned int half_hi_7 = polled[28 + w2_7] >> 16;
                if (half_lo_7 == 0 || half_hi_7 == 0) {
                    ready_7 = 0;
                }
            }
            if (ready_7 != 0) {
                pending = pending ^ 128;
                int index_23 = ((buffer * 16 + 7) * 4 + row) * 768 + record;
                unsigned long long offset_23 = (unsigned long long)index_23 * 16;
                unsigned long long clear_at_7 = local + offset_23;
                asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(clear_at_7)), "r"((zero)[0]), "r"((zero)[1]), "r"((zero)[2]), "r"((zero)[3]) : "memory");
            }
        }
        if ((pending >> 8 & 1) != 0) {
            unsigned int ready_8 = 1;
            #pragma unroll
            for (int w2_8 = 0; w2_8 < 4; w2_8++) {
                unsigned int half_lo_8 = polled[32 + w2_8] & 65535;
                unsigned int half_hi_8 = polled[32 + w2_8] >> 16;
                if (half_lo_8 == 0 || half_hi_8 == 0) {
                    ready_8 = 0;
                }
            }
            if (ready_8 != 0) {
                pending = pending ^ 256;
                int index_24 = ((buffer * 16 + 8) * 4 + row) * 768 + record;
                unsigned long long offset_24 = (unsigned long long)index_24 * 16;
                unsigned long long clear_at_8 = local + offset_24;
                asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(clear_at_8)), "r"((zero)[0]), "r"((zero)[1]), "r"((zero)[2]), "r"((zero)[3]) : "memory");
            }
        }
        if ((pending >> 9 & 1) != 0) {
            unsigned int ready_9 = 1;
            #pragma unroll
            for (int w2_9 = 0; w2_9 < 4; w2_9++) {
                unsigned int half_lo_9 = polled[36 + w2_9] & 65535;
                unsigned int half_hi_9 = polled[36 + w2_9] >> 16;
                if (half_lo_9 == 0 || half_hi_9 == 0) {
                    ready_9 = 0;
                }
            }
            if (ready_9 != 0) {
                pending = pending ^ 512;
                int index_25 = ((buffer * 16 + 9) * 4 + row) * 768 + record;
                unsigned long long offset_25 = (unsigned long long)index_25 * 16;
                unsigned long long clear_at_9 = local + offset_25;
                asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(clear_at_9)), "r"((zero)[0]), "r"((zero)[1]), "r"((zero)[2]), "r"((zero)[3]) : "memory");
            }
        }
        if ((pending >> 10 & 1) != 0) {
            unsigned int ready_10 = 1;
            #pragma unroll
            for (int w2_10 = 0; w2_10 < 4; w2_10++) {
                unsigned int half_lo_10 = polled[40 + w2_10] & 65535;
                unsigned int half_hi_10 = polled[40 + w2_10] >> 16;
                if (half_lo_10 == 0 || half_hi_10 == 0) {
                    ready_10 = 0;
                }
            }
            if (ready_10 != 0) {
                pending = pending ^ 1024;
                int index_26 = ((buffer * 16 + 10) * 4 + row) * 768 + record;
                unsigned long long offset_26 = (unsigned long long)index_26 * 16;
                unsigned long long clear_at_10 = local + offset_26;
                asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(clear_at_10)), "r"((zero)[0]), "r"((zero)[1]), "r"((zero)[2]), "r"((zero)[3]) : "memory");
            }
        }
        if ((pending >> 11 & 1) != 0) {
            unsigned int ready_11 = 1;
            #pragma unroll
            for (int w2_11 = 0; w2_11 < 4; w2_11++) {
                unsigned int half_lo_11 = polled[44 + w2_11] & 65535;
                unsigned int half_hi_11 = polled[44 + w2_11] >> 16;
                if (half_lo_11 == 0 || half_hi_11 == 0) {
                    ready_11 = 0;
                }
            }
            if (ready_11 != 0) {
                pending = pending ^ 2048;
                int index_27 = ((buffer * 16 + 11) * 4 + row) * 768 + record;
                unsigned long long offset_27 = (unsigned long long)index_27 * 16;
                unsigned long long clear_at_11 = local + offset_27;
                asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(clear_at_11)), "r"((zero)[0]), "r"((zero)[1]), "r"((zero)[2]), "r"((zero)[3]) : "memory");
            }
        }
        if ((pending >> 12 & 1) != 0) {
            unsigned int ready_12 = 1;
            #pragma unroll
            for (int w2_12 = 0; w2_12 < 4; w2_12++) {
                unsigned int half_lo_12 = polled[48 + w2_12] & 65535;
                unsigned int half_hi_12 = polled[48 + w2_12] >> 16;
                if (half_lo_12 == 0 || half_hi_12 == 0) {
                    ready_12 = 0;
                }
            }
            if (ready_12 != 0) {
                pending = pending ^ 4096;
                int index_28 = ((buffer * 16 + 12) * 4 + row) * 768 + record;
                unsigned long long offset_28 = (unsigned long long)index_28 * 16;
                unsigned long long clear_at_12 = local + offset_28;
                asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(clear_at_12)), "r"((zero)[0]), "r"((zero)[1]), "r"((zero)[2]), "r"((zero)[3]) : "memory");
            }
        }
        if ((pending >> 13 & 1) != 0) {
            unsigned int ready_13 = 1;
            #pragma unroll
            for (int w2_13 = 0; w2_13 < 4; w2_13++) {
                unsigned int half_lo_13 = polled[52 + w2_13] & 65535;
                unsigned int half_hi_13 = polled[52 + w2_13] >> 16;
                if (half_lo_13 == 0 || half_hi_13 == 0) {
                    ready_13 = 0;
                }
            }
            if (ready_13 != 0) {
                pending = pending ^ 8192;
                int index_29 = ((buffer * 16 + 13) * 4 + row) * 768 + record;
                unsigned long long offset_29 = (unsigned long long)index_29 * 16;
                unsigned long long clear_at_13 = local + offset_29;
                asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(clear_at_13)), "r"((zero)[0]), "r"((zero)[1]), "r"((zero)[2]), "r"((zero)[3]) : "memory");
            }
        }
        if ((pending >> 14 & 1) != 0) {
            unsigned int ready_14 = 1;
            #pragma unroll
            for (int w2_14 = 0; w2_14 < 4; w2_14++) {
                unsigned int half_lo_14 = polled[56 + w2_14] & 65535;
                unsigned int half_hi_14 = polled[56 + w2_14] >> 16;
                if (half_lo_14 == 0 || half_hi_14 == 0) {
                    ready_14 = 0;
                }
            }
            if (ready_14 != 0) {
                pending = pending ^ 16384;
                int index_30 = ((buffer * 16 + 14) * 4 + row) * 768 + record;
                unsigned long long offset_30 = (unsigned long long)index_30 * 16;
                unsigned long long clear_at_14 = local + offset_30;
                asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(clear_at_14)), "r"((zero)[0]), "r"((zero)[1]), "r"((zero)[2]), "r"((zero)[3]) : "memory");
            }
        }
        if ((pending >> 15 & 1) != 0) {
            unsigned int ready_15 = 1;
            #pragma unroll
            for (int w2_15 = 0; w2_15 < 4; w2_15++) {
                unsigned int half_lo_15 = polled[60 + w2_15] & 65535;
                unsigned int half_hi_15 = polled[60 + w2_15] >> 16;
                if (half_lo_15 == 0 || half_hi_15 == 0) {
                    ready_15 = 0;
                }
            }
            if (ready_15 != 0) {
                pending = pending ^ 32768;
                int index_31 = ((buffer * 16 + 15) * 4 + row) * 768 + record;
                unsigned long long offset_31 = (unsigned long long)index_31 * 16;
                unsigned long long clear_at_15 = local + offset_31;
                asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(clear_at_15)), "r"((zero)[0]), "r"((zero)[1]), "r"((zero)[2]), "r"((zero)[3]) : "memory");
            }
        }
        if (pending == 0) {
            break;
        }
    }
    #pragma unroll
    for (int e_1 = 0; e_1 < 8; e_1++) {
        sums[e_1] = 0.0f;
    }
    unsigned int decoded[4];
    #pragma unroll
    for (int w3 = 0; w3 < 4; w3++) {
        decoded[w3] = polled[w3] ^ 2147516416u;
    }
    float decoded_f32[8];
    #pragma unroll
    for (int _pair = 0; _pair < 4; _pair++) {
        asm volatile(
            "{\n\t"
            "shl.b32 %0, %2, 16;\n\t"
            "and.b32 %1, %2, 0xffff0000;\n\t"
            "}\n"
            : "=f"((&decoded_f32[_pair * 2])[0]), "=f"((&decoded_f32[_pair * 2])[1])
            : "r"(decoded[_pair]));
    }
    #pragma unroll
    for (int e2 = 0; e2 < 8; e2++) {
        sums[e2] = sums[e2] + decoded_f32[e2];
    }
    unsigned int decoded_0[4];
    #pragma unroll
    for (int w3_1 = 0; w3_1 < 4; w3_1++) {
        decoded_0[w3_1] = polled[4 + w3_1] ^ 2147516416u;
    }
    float decoded_0_f32[8];
    #pragma unroll
    for (int _pair = 0; _pair < 4; _pair++) {
        asm volatile(
            "{\n\t"
            "shl.b32 %0, %2, 16;\n\t"
            "and.b32 %1, %2, 0xffff0000;\n\t"
            "}\n"
            : "=f"((&decoded_0_f32[_pair * 2])[0]), "=f"((&decoded_0_f32[_pair * 2])[1])
            : "r"(decoded_0[_pair]));
    }
    #pragma unroll
    for (int e2_1 = 0; e2_1 < 8; e2_1++) {
        sums[e2_1] = sums[e2_1] + decoded_0_f32[e2_1];
    }
    unsigned int decoded_1[4];
    #pragma unroll
    for (int w3_2 = 0; w3_2 < 4; w3_2++) {
        decoded_1[w3_2] = polled[8 + w3_2] ^ 2147516416u;
    }
    float decoded_1_f32[8];
    #pragma unroll
    for (int _pair = 0; _pair < 4; _pair++) {
        asm volatile(
            "{\n\t"
            "shl.b32 %0, %2, 16;\n\t"
            "and.b32 %1, %2, 0xffff0000;\n\t"
            "}\n"
            : "=f"((&decoded_1_f32[_pair * 2])[0]), "=f"((&decoded_1_f32[_pair * 2])[1])
            : "r"(decoded_1[_pair]));
    }
    #pragma unroll
    for (int e2_2 = 0; e2_2 < 8; e2_2++) {
        sums[e2_2] = sums[e2_2] + decoded_1_f32[e2_2];
    }
    unsigned int decoded_2[4];
    #pragma unroll
    for (int w3_3 = 0; w3_3 < 4; w3_3++) {
        decoded_2[w3_3] = polled[12 + w3_3] ^ 2147516416u;
    }
    float decoded_2_f32[8];
    #pragma unroll
    for (int _pair = 0; _pair < 4; _pair++) {
        asm volatile(
            "{\n\t"
            "shl.b32 %0, %2, 16;\n\t"
            "and.b32 %1, %2, 0xffff0000;\n\t"
            "}\n"
            : "=f"((&decoded_2_f32[_pair * 2])[0]), "=f"((&decoded_2_f32[_pair * 2])[1])
            : "r"(decoded_2[_pair]));
    }
    #pragma unroll
    for (int e2_3 = 0; e2_3 < 8; e2_3++) {
        sums[e2_3] = sums[e2_3] + decoded_2_f32[e2_3];
    }
    unsigned int decoded_3[4];
    #pragma unroll
    for (int w3_4 = 0; w3_4 < 4; w3_4++) {
        decoded_3[w3_4] = polled[16 + w3_4] ^ 2147516416u;
    }
    float decoded_3_f32[8];
    #pragma unroll
    for (int _pair = 0; _pair < 4; _pair++) {
        asm volatile(
            "{\n\t"
            "shl.b32 %0, %2, 16;\n\t"
            "and.b32 %1, %2, 0xffff0000;\n\t"
            "}\n"
            : "=f"((&decoded_3_f32[_pair * 2])[0]), "=f"((&decoded_3_f32[_pair * 2])[1])
            : "r"(decoded_3[_pair]));
    }
    #pragma unroll
    for (int e2_4 = 0; e2_4 < 8; e2_4++) {
        sums[e2_4] = sums[e2_4] + decoded_3_f32[e2_4];
    }
    unsigned int decoded_4[4];
    #pragma unroll
    for (int w3_5 = 0; w3_5 < 4; w3_5++) {
        decoded_4[w3_5] = polled[20 + w3_5] ^ 2147516416u;
    }
    float decoded_4_f32[8];
    #pragma unroll
    for (int _pair = 0; _pair < 4; _pair++) {
        asm volatile(
            "{\n\t"
            "shl.b32 %0, %2, 16;\n\t"
            "and.b32 %1, %2, 0xffff0000;\n\t"
            "}\n"
            : "=f"((&decoded_4_f32[_pair * 2])[0]), "=f"((&decoded_4_f32[_pair * 2])[1])
            : "r"(decoded_4[_pair]));
    }
    #pragma unroll
    for (int e2_5 = 0; e2_5 < 8; e2_5++) {
        sums[e2_5] = sums[e2_5] + decoded_4_f32[e2_5];
    }
    unsigned int decoded_5[4];
    #pragma unroll
    for (int w3_6 = 0; w3_6 < 4; w3_6++) {
        decoded_5[w3_6] = polled[24 + w3_6] ^ 2147516416u;
    }
    float decoded_5_f32[8];
    #pragma unroll
    for (int _pair = 0; _pair < 4; _pair++) {
        asm volatile(
            "{\n\t"
            "shl.b32 %0, %2, 16;\n\t"
            "and.b32 %1, %2, 0xffff0000;\n\t"
            "}\n"
            : "=f"((&decoded_5_f32[_pair * 2])[0]), "=f"((&decoded_5_f32[_pair * 2])[1])
            : "r"(decoded_5[_pair]));
    }
    #pragma unroll
    for (int e2_6 = 0; e2_6 < 8; e2_6++) {
        sums[e2_6] = sums[e2_6] + decoded_5_f32[e2_6];
    }
    unsigned int decoded_6[4];
    #pragma unroll
    for (int w3_7 = 0; w3_7 < 4; w3_7++) {
        decoded_6[w3_7] = polled[28 + w3_7] ^ 2147516416u;
    }
    float decoded_6_f32[8];
    #pragma unroll
    for (int _pair = 0; _pair < 4; _pair++) {
        asm volatile(
            "{\n\t"
            "shl.b32 %0, %2, 16;\n\t"
            "and.b32 %1, %2, 0xffff0000;\n\t"
            "}\n"
            : "=f"((&decoded_6_f32[_pair * 2])[0]), "=f"((&decoded_6_f32[_pair * 2])[1])
            : "r"(decoded_6[_pair]));
    }
    #pragma unroll
    for (int e2_7 = 0; e2_7 < 8; e2_7++) {
        sums[e2_7] = sums[e2_7] + decoded_6_f32[e2_7];
    }
    unsigned int decoded_7[4];
    #pragma unroll
    for (int w3_8 = 0; w3_8 < 4; w3_8++) {
        decoded_7[w3_8] = polled[32 + w3_8] ^ 2147516416u;
    }
    float decoded_7_f32[8];
    #pragma unroll
    for (int _pair = 0; _pair < 4; _pair++) {
        asm volatile(
            "{\n\t"
            "shl.b32 %0, %2, 16;\n\t"
            "and.b32 %1, %2, 0xffff0000;\n\t"
            "}\n"
            : "=f"((&decoded_7_f32[_pair * 2])[0]), "=f"((&decoded_7_f32[_pair * 2])[1])
            : "r"(decoded_7[_pair]));
    }
    #pragma unroll
    for (int e2_8 = 0; e2_8 < 8; e2_8++) {
        sums[e2_8] = sums[e2_8] + decoded_7_f32[e2_8];
    }
    unsigned int decoded_8[4];
    #pragma unroll
    for (int w3_9 = 0; w3_9 < 4; w3_9++) {
        decoded_8[w3_9] = polled[36 + w3_9] ^ 2147516416u;
    }
    float decoded_8_f32[8];
    #pragma unroll
    for (int _pair = 0; _pair < 4; _pair++) {
        asm volatile(
            "{\n\t"
            "shl.b32 %0, %2, 16;\n\t"
            "and.b32 %1, %2, 0xffff0000;\n\t"
            "}\n"
            : "=f"((&decoded_8_f32[_pair * 2])[0]), "=f"((&decoded_8_f32[_pair * 2])[1])
            : "r"(decoded_8[_pair]));
    }
    #pragma unroll
    for (int e2_9 = 0; e2_9 < 8; e2_9++) {
        sums[e2_9] = sums[e2_9] + decoded_8_f32[e2_9];
    }
    unsigned int decoded_9[4];
    #pragma unroll
    for (int w3_10 = 0; w3_10 < 4; w3_10++) {
        decoded_9[w3_10] = polled[40 + w3_10] ^ 2147516416u;
    }
    float decoded_9_f32[8];
    #pragma unroll
    for (int _pair = 0; _pair < 4; _pair++) {
        asm volatile(
            "{\n\t"
            "shl.b32 %0, %2, 16;\n\t"
            "and.b32 %1, %2, 0xffff0000;\n\t"
            "}\n"
            : "=f"((&decoded_9_f32[_pair * 2])[0]), "=f"((&decoded_9_f32[_pair * 2])[1])
            : "r"(decoded_9[_pair]));
    }
    #pragma unroll
    for (int e2_10 = 0; e2_10 < 8; e2_10++) {
        sums[e2_10] = sums[e2_10] + decoded_9_f32[e2_10];
    }
    unsigned int decoded_10[4];
    #pragma unroll
    for (int w3_11 = 0; w3_11 < 4; w3_11++) {
        decoded_10[w3_11] = polled[44 + w3_11] ^ 2147516416u;
    }
    float decoded_10_f32[8];
    #pragma unroll
    for (int _pair = 0; _pair < 4; _pair++) {
        asm volatile(
            "{\n\t"
            "shl.b32 %0, %2, 16;\n\t"
            "and.b32 %1, %2, 0xffff0000;\n\t"
            "}\n"
            : "=f"((&decoded_10_f32[_pair * 2])[0]), "=f"((&decoded_10_f32[_pair * 2])[1])
            : "r"(decoded_10[_pair]));
    }
    #pragma unroll
    for (int e2_11 = 0; e2_11 < 8; e2_11++) {
        sums[e2_11] = sums[e2_11] + decoded_10_f32[e2_11];
    }
    unsigned int decoded_11[4];
    #pragma unroll
    for (int w3_12 = 0; w3_12 < 4; w3_12++) {
        decoded_11[w3_12] = polled[48 + w3_12] ^ 2147516416u;
    }
    float decoded_11_f32[8];
    #pragma unroll
    for (int _pair = 0; _pair < 4; _pair++) {
        asm volatile(
            "{\n\t"
            "shl.b32 %0, %2, 16;\n\t"
            "and.b32 %1, %2, 0xffff0000;\n\t"
            "}\n"
            : "=f"((&decoded_11_f32[_pair * 2])[0]), "=f"((&decoded_11_f32[_pair * 2])[1])
            : "r"(decoded_11[_pair]));
    }
    #pragma unroll
    for (int e2_12 = 0; e2_12 < 8; e2_12++) {
        sums[e2_12] = sums[e2_12] + decoded_11_f32[e2_12];
    }
    unsigned int decoded_12[4];
    #pragma unroll
    for (int w3_13 = 0; w3_13 < 4; w3_13++) {
        decoded_12[w3_13] = polled[52 + w3_13] ^ 2147516416u;
    }
    float decoded_12_f32[8];
    #pragma unroll
    for (int _pair = 0; _pair < 4; _pair++) {
        asm volatile(
            "{\n\t"
            "shl.b32 %0, %2, 16;\n\t"
            "and.b32 %1, %2, 0xffff0000;\n\t"
            "}\n"
            : "=f"((&decoded_12_f32[_pair * 2])[0]), "=f"((&decoded_12_f32[_pair * 2])[1])
            : "r"(decoded_12[_pair]));
    }
    #pragma unroll
    for (int e2_13 = 0; e2_13 < 8; e2_13++) {
        sums[e2_13] = sums[e2_13] + decoded_12_f32[e2_13];
    }
    unsigned int decoded_13[4];
    #pragma unroll
    for (int w3_14 = 0; w3_14 < 4; w3_14++) {
        decoded_13[w3_14] = polled[56 + w3_14] ^ 2147516416u;
    }
    float decoded_13_f32[8];
    #pragma unroll
    for (int _pair = 0; _pair < 4; _pair++) {
        asm volatile(
            "{\n\t"
            "shl.b32 %0, %2, 16;\n\t"
            "and.b32 %1, %2, 0xffff0000;\n\t"
            "}\n"
            : "=f"((&decoded_13_f32[_pair * 2])[0]), "=f"((&decoded_13_f32[_pair * 2])[1])
            : "r"(decoded_13[_pair]));
    }
    #pragma unroll
    for (int e2_14 = 0; e2_14 < 8; e2_14++) {
        sums[e2_14] = sums[e2_14] + decoded_13_f32[e2_14];
    }
    unsigned int decoded_14[4];
    #pragma unroll
    for (int w3_15 = 0; w3_15 < 4; w3_15++) {
        decoded_14[w3_15] = polled[60 + w3_15] ^ 2147516416u;
    }
    float decoded_14_f32[8];
    #pragma unroll
    for (int _pair = 0; _pair < 4; _pair++) {
        asm volatile(
            "{\n\t"
            "shl.b32 %0, %2, 16;\n\t"
            "and.b32 %1, %2, 0xffff0000;\n\t"
            "}\n"
            : "=f"((&decoded_14_f32[_pair * 2])[0]), "=f"((&decoded_14_f32[_pair * 2])[1])
            : "r"(decoded_14[_pair]));
    }
    #pragma unroll
    for (int e2_15 = 0; e2_15 < 8; e2_15++) {
        sums[e2_15] = sums[e2_15] + decoded_14_f32[e2_15];
    }
    float _vec_load_2_f32[8];
    #pragma unroll
    for (int _pair = 0; _pair < 4; _pair++) {
        asm volatile(
            "{\n\t"
            "shl.b32 %0, %2, 16;\n\t"
            "and.b32 %1, %2, 0xffff0000;\n\t"
            "}\n"
            : "=f"((&_vec_load_2_f32[_pair * 2])[0]), "=f"((&_vec_load_2_f32[_pair * 2])[1])
            : "r"(_vec_load_2[_pair]));
    }
    #pragma unroll
    for (int e_2 = 0; e_2 < 8; e_2++) {
        h[e_2] = sums[e_2] + _vec_load_2_f32[e_2];
    }
    #pragma unroll
    for (int _lp = 0; _lp < 4; _lp++) {
        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(h[_lp*2 + 0], h[_lp*2+1 + 0]));
        h_words[_lp] = *(uint32_t*)&_bf2;
    }
    float partial = 0.0f;
    #pragma unroll
    for (int e_3 = 0; e_3 < 8; e_3++) {
        partial = partial + h[e_3] * h[e_3];
    }
    float _shfl_xor_0 = __shfl_xor_sync(0xFFFFFFFF, partial, 16);
    partial = partial + _shfl_xor_0;
    float _shfl_xor_1 = __shfl_xor_sync(0xFFFFFFFF, partial, 8);
    partial = partial + _shfl_xor_1;
    float _shfl_xor_2 = __shfl_xor_sync(0xFFFFFFFF, partial, 4);
    partial = partial + _shfl_xor_2;
    float _shfl_xor_3 = __shfl_xor_sync(0xFFFFFFFF, partial, 2);
    partial = partial + _shfl_xor_3;
    float _shfl_xor_4 = __shfl_xor_sync(0xFFFFFFFF, partial, 1);
    partial = partial + _shfl_xor_4;
    int lane_15 = lane;
    if (lane_15 < 8) {
        int slot = cta_rank * 3 + warp;
        uint32_t _mapa_0;
        asm volatile(
            "mapa.shared::cluster.u32 %0, %1, %2;"
            : "=r"(_mapa_0) : "r"(slots_addr + (unsigned int)(slot * 4)), "r"(lane_15));
        uint32_t _mapa_1;
        asm volatile(
            "mapa.shared::cluster.u32 %0, %1, %2;"
            : "=r"(_mapa_1) : "r"(norm_full_addr), "r"(lane_15));
        asm volatile(
            "st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];"
            :: "r"(_mapa_0), "f"(partial), "r"(_mapa_1) : "memory");
    }
    mbarrier_wait_cluster_hint(norm_full_addr, 0, 10000000);
    float total = 0.0f;
    #pragma unroll
    for (int c = 0; c < 24; c++) {
        total = total + slots[c];
    }
    float total_16 = total;
    float _fdiv_rn_0 = __fdiv_rn(total_16, 6144.0f);
    float mean = _fdiv_rn_0;
    float _rsqrt_0 = rsqrtf(mean + 1e-06f);
    float rstd = _rsqrt_0;
    float y[8];
    #pragma unroll
    for (int e_4 = 0; e_4 < 8; e_4++) {
        y[e_4] = h[e_4] * rstd * g[e_4];
    }
    #pragma unroll
    for (int _lp = 0; _lp < 4; _lp++) {
        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(y[_lp*2 + 0], y[_lp*2+1 + 0]));
        normed_words[_lp] = *(uint32_t*)&_bf2;
    }
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    reinterpret_cast<int4*>(ResidualOut + (unsigned long long)(element / 2))[0] = reinterpret_cast<int4*>(h_words)[0];
    reinterpret_cast<int4*>(Normed + (unsigned long long)(element / 2))[0] = reinterpret_cast<int4*>(normed_words)[0];
    if (tap != 0) {
        {
            float4 _v4 = make_float4(sums[0 + 0], sums[0 + 1], sums[0 + 2], sums[0 + 3]);
            *reinterpret_cast<float4*>(Sum + (unsigned long long)element + 0) = _v4;
        }
        {
            float4 _v4 = make_float4(sums[4 + 0], sums[4 + 1], sums[4 + 2], sums[4 + 3]);
            *reinterpret_cast<float4*>(Sum + (unsigned long long)(element + 4) + 0) = _v4;
        }
    }

    // Cleanup
    asm volatile("barrier.cluster.arrive.release.aligned;");
    asm volatile("barrier.cluster.wait.acquire.aligned;");
}

} // extern "C"

