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
#define SMEM_PEAKS_OFF 1152
#define SMEM_PEAKS_STAGE_BYTES 96
#define SMEM_PEAKS_STRIDE 96
#define SMEM_TOTAL 1280
#define THREADS 128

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

__global__ __launch_bounds__(128, 1) __cluster_dims__(8,1,1) void
kernel_mm3c_kcomm_receive_route_q_row(unsigned int* Residual, float* Gamma, float* Bias, unsigned int* ResidualOut, unsigned int* Normed, float* Sum, int* Ids, unsigned int* Weights, unsigned int* XqWords, uint8_t* XqBytes, float* XqScale, unsigned long long local, unsigned long long route_local, int buffer, int tap)
{
    const int tid = threadIdx.x;
    const int warp = make_warp_uniform(tid / 32);
    const int lane = tid % 32;

    extern __shared__ __align__(1024) char smem_raw[];
    int smem;
    smem = (int)(unsigned long long)__cvta_generic_to_shared(smem_raw);

    const int mbar_base = smem;
    #define norm_full_addr (mbar_base + 0)
    #define peak_full_addr (mbar_base + 8)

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
    float* peaks = reinterpret_cast<float*>(smem_raw + 1152);
    const int peaks_addr = smem + 1152;

    // Mbarrier init (2 pipeline groups, 0 ordered-sequence groups, 2 barriers)
    // Mbarriers at smem_raw[0..16)

    if (warp == 0) {
        uint32_t leader = elect_sync();
        if (leader) {
            // norm_full: 1 barriers, init_count=1
            mbarrier_init(smem + 0, 1);
            // peak_full: 1 barriers, init_count=1
            mbarrier_init(smem + 8, 1);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");

    // ---- Role: work ----
    if (warp <= 2) {
        { // work_main
            asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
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
                    mbarrier_arrive_expect_tx(peak_full_addr, 96);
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
            float normed_words_f32[8];
            #pragma unroll
            for (int _pair = 0; _pair < 4; _pair++) {
                asm volatile(
                    "{\n\t"
                    "shl.b32 %0, %2, 16;\n\t"
                    "and.b32 %1, %2, 0xffff0000;\n\t"
                    "}\n"
                    : "=f"((&normed_words_f32[_pair * 2])[0]), "=f"((&normed_words_f32[_pair * 2])[1])
                    : "r"(normed_words[_pair]));
            }
            float amax8 = 0.0f;
            #pragma unroll
            for (int v = 0; v < 8; v++) {
                float _fabs_0 = fabsf(normed_words_f32[v]);
                float _max_0 = max_noftz(amax8, _fabs_0);
                amax8 = _max_0;
            }
            float _shfl_xor_5 = __shfl_xor_sync(0xFFFFFFFF, amax8, 1);
            float _max_1 = max_noftz(amax8, _shfl_xor_5);
            float amax16 = _max_1;
            float _shfl_xor_6 = __shfl_xor_sync(0xFFFFFFFF, amax16, 2);
            float _max_2 = max_noftz(amax16, _shfl_xor_6);
            float amax32 = _max_2;
            float warp_peak = amax32;
            float _shfl_xor_7 = __shfl_xor_sync(0xFFFFFFFF, warp_peak, 4);
            float _max_3 = max_noftz(warp_peak, _shfl_xor_7);
            warp_peak = _max_3;
            float _shfl_xor_8 = __shfl_xor_sync(0xFFFFFFFF, warp_peak, 8);
            float _max_4 = max_noftz(warp_peak, _shfl_xor_8);
            warp_peak = _max_4;
            float _shfl_xor_9 = __shfl_xor_sync(0xFFFFFFFF, warp_peak, 16);
            float _max_5 = max_noftz(warp_peak, _shfl_xor_9);
            warp_peak = _max_5;
            int lane_17 = lane;
            if (lane_17 < 8) {
                int slot_1 = cta_rank * 3 + warp;
                uint32_t _mapa_2;
                asm volatile(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(_mapa_2) : "r"(peaks_addr + (unsigned int)(slot_1 * 4)), "r"(lane_17));
                uint32_t _mapa_3;
                asm volatile(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(_mapa_3) : "r"(peak_full_addr), "r"(lane_17));
                asm volatile(
                    "st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];"
                    :: "r"(_mapa_2), "f"(warp_peak), "r"(_mapa_3) : "memory");
            }
            unsigned int bits_q = __as_u32(amax32 * 0.002232142857142857f);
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
            unsigned int sq_words[2];
            #pragma unroll
            for (int w_17 = 0; w_17 < 2; w_17++) {
                float _min_0 = fminf(normed_words_f32[4 * w_17 + 1] * __uint_as_float(inv_bits), 448.0f);
                float _max_6 = max_noftz(_min_0, -448.0f);
                float _min_1 = fminf(normed_words_f32[4 * w_17] * __uint_as_float(inv_bits), 448.0f);
                float _max_7 = max_noftz(_min_1, -448.0f);
                uint16_t _e4m3x2_f32_0;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_0) : "f"(_max_6), "f"(_max_7));
                uint16_t pair_lo = _e4m3x2_f32_0;
                float _min_2 = fminf(normed_words_f32[4 * w_17 + 3] * __uint_as_float(inv_bits), 448.0f);
                float _max_8 = max_noftz(_min_2, -448.0f);
                float _min_3 = fminf(normed_words_f32[4 * w_17 + 2] * __uint_as_float(inv_bits), 448.0f);
                float _max_9 = max_noftz(_min_3, -448.0f);
                uint16_t _e4m3x2_f32_1;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_1) : "f"(_max_8), "f"(_max_9));
                uint16_t pair_hi = _e4m3x2_f32_1;
                sq_words[w_17] = (unsigned int)pair_lo | (unsigned int)pair_hi << 16;
            }
            mbarrier_wait_cluster_hint(peak_full_addr, 0, 10000000);
            float row_max = 0.0f;
            #pragma unroll
            for (int c_1 = 0; c_1 < 24; c_1++) {
                float _max_10 = max_noftz(row_max, peaks[c_1]);
                row_max = _max_10;
            }
            float _fdiv_rn_1 = __fdiv_rn(1.0f, 2688.0f);
            float scale = row_max * _fdiv_rn_1;
            unsigned int scale_bits = __as_u32(scale);
            if (scale_bits < 8388608) {
                scale = 0.0f;
            }
            float row_scale = scale;
            float encode = 0.0f;
            if (row_scale != 0.0f) {
                float _rcp_0 = approx_rcp(row_scale);
                encode = _rcp_0;
            }
            float _rcp_1 = approx_rcp(encode);
            float rcp_g = _rcp_1;
            float _rcp_2 = approx_rcp(6.0f);
            float sixth = _rcp_2;
            float block_max = amax16;
            unsigned int block_bits = __as_u32(block_max);
            if (block_bits < 8388608) {
                block_max = 0.0f;
            }
            float scaled_max = block_max * sixth;
            unsigned int scaled_bits = __as_u32(scaled_max);
            if (scaled_bits < 8388608) {
                scaled_max = 0.0f;
            }
            uint8_t _fp8_encode_raw_0;
            float _fp8_encode_decoded_0;
            uint16_t _e4m3x2_encode_3;
            uint32_t _f16x2_encode_3;
            asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_encode_3) : "f"(0.0f), "f"(encode * scaled_max));
            _fp8_encode_raw_0 = (uint8_t)(_e4m3x2_encode_3 & 0x00ffu);
            asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_encode_3) : "h"(_e4m3x2_encode_3));
            uint16_t _fp8_encode_h0_3 = (uint16_t)(_f16x2_encode_3 & 0xffffu);
            asm volatile("cvt.f32.f16 %0, %1;" : "=f"(_fp8_encode_decoded_0) : "h"(_fp8_encode_h0_3));
            float scale_18 = 0.0f;
            if (block_max != 0.0f) {
                float _rcp_3 = approx_rcp(_fp8_encode_decoded_0 * rcp_g);
                scale_18 = _rcp_3;
            }
            float kept[8];
            #pragma unroll
            for (int v_1 = 0; v_1 < 8; v_1++) {
                kept[v_1] = normed_words_f32[v_1];
                unsigned int value_bits = __as_u32(normed_words_f32[v_1]);
                unsigned int magnitude = value_bits & 2147483647;
                if (magnitude < 8388608) {
                    kept[v_1] = __uint_as_float(value_bits & 2147483648u);
                }
            }
            unsigned int word = 0;
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                uint32_t _fp4_pair_0;
                asm volatile("{\n"             ".reg .b8 byte0;\n"             "cvt.rn.satfinite.e2m1x2.f32 byte0, %2, %1;\n"             "mov.b32 %0, {byte0, 0, 0, 0};\n"             "}\n"             : "=r"(_fp4_pair_0) : "f"(kept[2 * i] * scale_18), "f"(kept[2 * i + 1] * scale_18));
                word = word | _fp4_pair_0 << (unsigned int)(8 * i);
            }
            asm volatile("griddepcontrol.wait;" ::: "memory");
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
            XqWords[row * 2448 + record] = word;
            if (record % 2 == 0) {
                XqBytes[row * 9792 + 3072 + record / 2] = (uint8_t)_fp8_encode_raw_0;
            }
            XqWords[row * 2448 + 864 + record * 2] = sq_words[0];
            XqWords[row * 2448 + 864 + record * 2 + 1] = sq_words[1];
            if (record % 4 == 0) {
                XqBytes[row * 9792 + 9600 + record / 4] = (uint8_t)code_q;
            }
            if (record == 0) {
                *(reinterpret_cast<float*>(XqScale + row) + (0)) = row_scale;
            }
        }
    }
    // ---- Role: route ----
    if (warp == 3) {
        { // route_main
            int route_row = blockIdx.y;
            int lane_0 = lane;
            float bias[4];
            float route_sums[4];
            float logits[4];
            unsigned int chosen[4];
            unsigned int weight_bits[4];
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                bias[j] = 0.0f;
                route_sums[j] = 0.0f;
                logits[j] = 0.0f;
            }
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                chosen[k] = 0;
                weight_bits[k] = 0;
            }
            if (cta_rank == 0) {
                float _vec_load_3[4];
                {
                    unsigned _v4_0_0;
                    unsigned _v4_0_1;
                    unsigned _v4_0_2;
                    unsigned _v4_0_3;
                    asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                        : "=r"(_v4_0_0), "=r"(_v4_0_1), "=r"(_v4_0_2), "=r"(_v4_0_3) : "l"((const void*)(Bias + (lane_0 * 4))) : "memory");
                    _vec_load_3[0 + 0] = __uint_as_float(_v4_0_0);
                    _vec_load_3[0 + 1] = __uint_as_float(_v4_0_1);
                    _vec_load_3[0 + 2] = __uint_as_float(_v4_0_2);
                    _vec_load_3[0 + 3] = __uint_as_float(_v4_0_3);
                }
                #pragma unroll
                for (int j1 = 0; j1 < 4; j1++) {
                    bias[j1] = _vec_load_3[j1];
                }
                unsigned int polled_1[64];
                #pragma unroll
                for (int p_1 = 0; p_1 < 64; p_1++) {
                    polled_1[p_1] = 0;
                }
                unsigned int zero_1[4];
                #pragma unroll
                for (int z_1 = 0; z_1 < 4; z_1++) {
                    zero_1[z_1] = 0;
                }
                unsigned int pending_1 = 65535;
                for (int _round_1 = 0; _round_1 < 1; _round_1 += 0) {
                    if ((pending_1 & 1) != 0) {
                        int index_32 = (buffer * 16 * 4 + route_row) * 32 + lane_0;
                        unsigned long long offset_32 = (unsigned long long)index_32 * 16;
                        unsigned long long address_16 = route_local + offset_32;
                        uint32_t _sysv_ld_16[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_16[0]), "=r"(_sysv_ld_16[1]), "=r"(_sysv_ld_16[2]), "=r"(_sysv_ld_16[3]) : "l"(reinterpret_cast<unsigned int*>(address_16)) : "memory");
                        #pragma unroll
                        for (int w_18 = 0; w_18 < 4; w_18++) {
                            polled_1[w_18] = _sysv_ld_16[w_18];
                        }
                    }
                    if ((pending_1 >> 1 & 1) != 0) {
                        int index_33 = ((buffer * 16 + 1) * 4 + route_row) * 32 + lane_0;
                        unsigned long long offset_33 = (unsigned long long)index_33 * 16;
                        unsigned long long address_17 = route_local + offset_33;
                        uint32_t _sysv_ld_17[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_17[0]), "=r"(_sysv_ld_17[1]), "=r"(_sysv_ld_17[2]), "=r"(_sysv_ld_17[3]) : "l"(reinterpret_cast<unsigned int*>(address_17)) : "memory");
                        #pragma unroll
                        for (int w_19 = 0; w_19 < 4; w_19++) {
                            polled_1[4 + w_19] = _sysv_ld_17[w_19];
                        }
                    }
                    if ((pending_1 >> 2 & 1) != 0) {
                        int index_34 = ((buffer * 16 + 2) * 4 + route_row) * 32 + lane_0;
                        unsigned long long offset_34 = (unsigned long long)index_34 * 16;
                        unsigned long long address_18 = route_local + offset_34;
                        uint32_t _sysv_ld_18[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_18[0]), "=r"(_sysv_ld_18[1]), "=r"(_sysv_ld_18[2]), "=r"(_sysv_ld_18[3]) : "l"(reinterpret_cast<unsigned int*>(address_18)) : "memory");
                        #pragma unroll
                        for (int w_20 = 0; w_20 < 4; w_20++) {
                            polled_1[8 + w_20] = _sysv_ld_18[w_20];
                        }
                    }
                    if ((pending_1 >> 3 & 1) != 0) {
                        int index_35 = ((buffer * 16 + 3) * 4 + route_row) * 32 + lane_0;
                        unsigned long long offset_35 = (unsigned long long)index_35 * 16;
                        unsigned long long address_19 = route_local + offset_35;
                        uint32_t _sysv_ld_19[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_19[0]), "=r"(_sysv_ld_19[1]), "=r"(_sysv_ld_19[2]), "=r"(_sysv_ld_19[3]) : "l"(reinterpret_cast<unsigned int*>(address_19)) : "memory");
                        #pragma unroll
                        for (int w_21 = 0; w_21 < 4; w_21++) {
                            polled_1[12 + w_21] = _sysv_ld_19[w_21];
                        }
                    }
                    if ((pending_1 >> 4 & 1) != 0) {
                        int index_36 = ((buffer * 16 + 4) * 4 + route_row) * 32 + lane_0;
                        unsigned long long offset_36 = (unsigned long long)index_36 * 16;
                        unsigned long long address_20 = route_local + offset_36;
                        uint32_t _sysv_ld_20[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_20[0]), "=r"(_sysv_ld_20[1]), "=r"(_sysv_ld_20[2]), "=r"(_sysv_ld_20[3]) : "l"(reinterpret_cast<unsigned int*>(address_20)) : "memory");
                        #pragma unroll
                        for (int w_22 = 0; w_22 < 4; w_22++) {
                            polled_1[16 + w_22] = _sysv_ld_20[w_22];
                        }
                    }
                    if ((pending_1 >> 5 & 1) != 0) {
                        int index_37 = ((buffer * 16 + 5) * 4 + route_row) * 32 + lane_0;
                        unsigned long long offset_37 = (unsigned long long)index_37 * 16;
                        unsigned long long address_21 = route_local + offset_37;
                        uint32_t _sysv_ld_21[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_21[0]), "=r"(_sysv_ld_21[1]), "=r"(_sysv_ld_21[2]), "=r"(_sysv_ld_21[3]) : "l"(reinterpret_cast<unsigned int*>(address_21)) : "memory");
                        #pragma unroll
                        for (int w_23 = 0; w_23 < 4; w_23++) {
                            polled_1[20 + w_23] = _sysv_ld_21[w_23];
                        }
                    }
                    if ((pending_1 >> 6 & 1) != 0) {
                        int index_38 = ((buffer * 16 + 6) * 4 + route_row) * 32 + lane_0;
                        unsigned long long offset_38 = (unsigned long long)index_38 * 16;
                        unsigned long long address_22 = route_local + offset_38;
                        uint32_t _sysv_ld_22[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_22[0]), "=r"(_sysv_ld_22[1]), "=r"(_sysv_ld_22[2]), "=r"(_sysv_ld_22[3]) : "l"(reinterpret_cast<unsigned int*>(address_22)) : "memory");
                        #pragma unroll
                        for (int w_24 = 0; w_24 < 4; w_24++) {
                            polled_1[24 + w_24] = _sysv_ld_22[w_24];
                        }
                    }
                    if ((pending_1 >> 7 & 1) != 0) {
                        int index_39 = ((buffer * 16 + 7) * 4 + route_row) * 32 + lane_0;
                        unsigned long long offset_39 = (unsigned long long)index_39 * 16;
                        unsigned long long address_23 = route_local + offset_39;
                        uint32_t _sysv_ld_23[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_23[0]), "=r"(_sysv_ld_23[1]), "=r"(_sysv_ld_23[2]), "=r"(_sysv_ld_23[3]) : "l"(reinterpret_cast<unsigned int*>(address_23)) : "memory");
                        #pragma unroll
                        for (int w_25 = 0; w_25 < 4; w_25++) {
                            polled_1[28 + w_25] = _sysv_ld_23[w_25];
                        }
                    }
                    if ((pending_1 >> 8 & 1) != 0) {
                        int index_40 = ((buffer * 16 + 8) * 4 + route_row) * 32 + lane_0;
                        unsigned long long offset_40 = (unsigned long long)index_40 * 16;
                        unsigned long long address_24 = route_local + offset_40;
                        uint32_t _sysv_ld_24[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_24[0]), "=r"(_sysv_ld_24[1]), "=r"(_sysv_ld_24[2]), "=r"(_sysv_ld_24[3]) : "l"(reinterpret_cast<unsigned int*>(address_24)) : "memory");
                        #pragma unroll
                        for (int w_26 = 0; w_26 < 4; w_26++) {
                            polled_1[32 + w_26] = _sysv_ld_24[w_26];
                        }
                    }
                    if ((pending_1 >> 9 & 1) != 0) {
                        int index_41 = ((buffer * 16 + 9) * 4 + route_row) * 32 + lane_0;
                        unsigned long long offset_41 = (unsigned long long)index_41 * 16;
                        unsigned long long address_25 = route_local + offset_41;
                        uint32_t _sysv_ld_25[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_25[0]), "=r"(_sysv_ld_25[1]), "=r"(_sysv_ld_25[2]), "=r"(_sysv_ld_25[3]) : "l"(reinterpret_cast<unsigned int*>(address_25)) : "memory");
                        #pragma unroll
                        for (int w_27 = 0; w_27 < 4; w_27++) {
                            polled_1[36 + w_27] = _sysv_ld_25[w_27];
                        }
                    }
                    if ((pending_1 >> 10 & 1) != 0) {
                        int index_42 = ((buffer * 16 + 10) * 4 + route_row) * 32 + lane_0;
                        unsigned long long offset_42 = (unsigned long long)index_42 * 16;
                        unsigned long long address_26 = route_local + offset_42;
                        uint32_t _sysv_ld_26[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_26[0]), "=r"(_sysv_ld_26[1]), "=r"(_sysv_ld_26[2]), "=r"(_sysv_ld_26[3]) : "l"(reinterpret_cast<unsigned int*>(address_26)) : "memory");
                        #pragma unroll
                        for (int w_28 = 0; w_28 < 4; w_28++) {
                            polled_1[40 + w_28] = _sysv_ld_26[w_28];
                        }
                    }
                    if ((pending_1 >> 11 & 1) != 0) {
                        int index_43 = ((buffer * 16 + 11) * 4 + route_row) * 32 + lane_0;
                        unsigned long long offset_43 = (unsigned long long)index_43 * 16;
                        unsigned long long address_27 = route_local + offset_43;
                        uint32_t _sysv_ld_27[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_27[0]), "=r"(_sysv_ld_27[1]), "=r"(_sysv_ld_27[2]), "=r"(_sysv_ld_27[3]) : "l"(reinterpret_cast<unsigned int*>(address_27)) : "memory");
                        #pragma unroll
                        for (int w_29 = 0; w_29 < 4; w_29++) {
                            polled_1[44 + w_29] = _sysv_ld_27[w_29];
                        }
                    }
                    if ((pending_1 >> 12 & 1) != 0) {
                        int index_44 = ((buffer * 16 + 12) * 4 + route_row) * 32 + lane_0;
                        unsigned long long offset_44 = (unsigned long long)index_44 * 16;
                        unsigned long long address_28 = route_local + offset_44;
                        uint32_t _sysv_ld_28[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_28[0]), "=r"(_sysv_ld_28[1]), "=r"(_sysv_ld_28[2]), "=r"(_sysv_ld_28[3]) : "l"(reinterpret_cast<unsigned int*>(address_28)) : "memory");
                        #pragma unroll
                        for (int w_30 = 0; w_30 < 4; w_30++) {
                            polled_1[48 + w_30] = _sysv_ld_28[w_30];
                        }
                    }
                    if ((pending_1 >> 13 & 1) != 0) {
                        int index_45 = ((buffer * 16 + 13) * 4 + route_row) * 32 + lane_0;
                        unsigned long long offset_45 = (unsigned long long)index_45 * 16;
                        unsigned long long address_29 = route_local + offset_45;
                        uint32_t _sysv_ld_29[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_29[0]), "=r"(_sysv_ld_29[1]), "=r"(_sysv_ld_29[2]), "=r"(_sysv_ld_29[3]) : "l"(reinterpret_cast<unsigned int*>(address_29)) : "memory");
                        #pragma unroll
                        for (int w_31 = 0; w_31 < 4; w_31++) {
                            polled_1[52 + w_31] = _sysv_ld_29[w_31];
                        }
                    }
                    if ((pending_1 >> 14 & 1) != 0) {
                        int index_46 = ((buffer * 16 + 14) * 4 + route_row) * 32 + lane_0;
                        unsigned long long offset_46 = (unsigned long long)index_46 * 16;
                        unsigned long long address_30 = route_local + offset_46;
                        uint32_t _sysv_ld_30[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_30[0]), "=r"(_sysv_ld_30[1]), "=r"(_sysv_ld_30[2]), "=r"(_sysv_ld_30[3]) : "l"(reinterpret_cast<unsigned int*>(address_30)) : "memory");
                        #pragma unroll
                        for (int w_32 = 0; w_32 < 4; w_32++) {
                            polled_1[56 + w_32] = _sysv_ld_30[w_32];
                        }
                    }
                    if ((pending_1 >> 15 & 1) != 0) {
                        int index_47 = ((buffer * 16 + 15) * 4 + route_row) * 32 + lane_0;
                        unsigned long long offset_47 = (unsigned long long)index_47 * 16;
                        unsigned long long address_31 = route_local + offset_47;
                        uint32_t _sysv_ld_31[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_31[0]), "=r"(_sysv_ld_31[1]), "=r"(_sysv_ld_31[2]), "=r"(_sysv_ld_31[3]) : "l"(reinterpret_cast<unsigned int*>(address_31)) : "memory");
                        #pragma unroll
                        for (int w_33 = 0; w_33 < 4; w_33++) {
                            polled_1[60 + w_33] = _sysv_ld_31[w_33];
                        }
                    }
                    if ((pending_1 & 1) != 0) {
                        unsigned int ready_16 = 1;
                        #pragma unroll
                        for (int w2_16 = 0; w2_16 < 4; w2_16++) {
                            if (polled_1[w2_16] == 0) {
                                ready_16 = 0;
                            }
                        }
                        if (ready_16 != 0) {
                            pending_1 = pending_1 ^ 1;
                            int index_48 = (buffer * 16 * 4 + route_row) * 32 + lane_0;
                            unsigned long long offset_48 = (unsigned long long)index_48 * 16;
                            unsigned long long clear_at_16 = route_local + offset_48;
                            asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(clear_at_16)), "r"((zero_1)[0]), "r"((zero_1)[1]), "r"((zero_1)[2]), "r"((zero_1)[3]) : "memory");
                        }
                    }
                    if ((pending_1 >> 1 & 1) != 0) {
                        unsigned int ready_17 = 1;
                        #pragma unroll
                        for (int w2_17 = 0; w2_17 < 4; w2_17++) {
                            if (polled_1[4 + w2_17] == 0) {
                                ready_17 = 0;
                            }
                        }
                        if (ready_17 != 0) {
                            pending_1 = pending_1 ^ 2;
                            int index_49 = ((buffer * 16 + 1) * 4 + route_row) * 32 + lane_0;
                            unsigned long long offset_49 = (unsigned long long)index_49 * 16;
                            unsigned long long clear_at_17 = route_local + offset_49;
                            asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(clear_at_17)), "r"((zero_1)[0]), "r"((zero_1)[1]), "r"((zero_1)[2]), "r"((zero_1)[3]) : "memory");
                        }
                    }
                    if ((pending_1 >> 2 & 1) != 0) {
                        unsigned int ready_18 = 1;
                        #pragma unroll
                        for (int w2_18 = 0; w2_18 < 4; w2_18++) {
                            if (polled_1[8 + w2_18] == 0) {
                                ready_18 = 0;
                            }
                        }
                        if (ready_18 != 0) {
                            pending_1 = pending_1 ^ 4;
                            int index_50 = ((buffer * 16 + 2) * 4 + route_row) * 32 + lane_0;
                            unsigned long long offset_50 = (unsigned long long)index_50 * 16;
                            unsigned long long clear_at_18 = route_local + offset_50;
                            asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(clear_at_18)), "r"((zero_1)[0]), "r"((zero_1)[1]), "r"((zero_1)[2]), "r"((zero_1)[3]) : "memory");
                        }
                    }
                    if ((pending_1 >> 3 & 1) != 0) {
                        unsigned int ready_19 = 1;
                        #pragma unroll
                        for (int w2_19 = 0; w2_19 < 4; w2_19++) {
                            if (polled_1[12 + w2_19] == 0) {
                                ready_19 = 0;
                            }
                        }
                        if (ready_19 != 0) {
                            pending_1 = pending_1 ^ 8;
                            int index_51 = ((buffer * 16 + 3) * 4 + route_row) * 32 + lane_0;
                            unsigned long long offset_51 = (unsigned long long)index_51 * 16;
                            unsigned long long clear_at_19 = route_local + offset_51;
                            asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(clear_at_19)), "r"((zero_1)[0]), "r"((zero_1)[1]), "r"((zero_1)[2]), "r"((zero_1)[3]) : "memory");
                        }
                    }
                    if ((pending_1 >> 4 & 1) != 0) {
                        unsigned int ready_20 = 1;
                        #pragma unroll
                        for (int w2_20 = 0; w2_20 < 4; w2_20++) {
                            if (polled_1[16 + w2_20] == 0) {
                                ready_20 = 0;
                            }
                        }
                        if (ready_20 != 0) {
                            pending_1 = pending_1 ^ 16;
                            int index_52 = ((buffer * 16 + 4) * 4 + route_row) * 32 + lane_0;
                            unsigned long long offset_52 = (unsigned long long)index_52 * 16;
                            unsigned long long clear_at_20 = route_local + offset_52;
                            asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(clear_at_20)), "r"((zero_1)[0]), "r"((zero_1)[1]), "r"((zero_1)[2]), "r"((zero_1)[3]) : "memory");
                        }
                    }
                    if ((pending_1 >> 5 & 1) != 0) {
                        unsigned int ready_21 = 1;
                        #pragma unroll
                        for (int w2_21 = 0; w2_21 < 4; w2_21++) {
                            if (polled_1[20 + w2_21] == 0) {
                                ready_21 = 0;
                            }
                        }
                        if (ready_21 != 0) {
                            pending_1 = pending_1 ^ 32;
                            int index_53 = ((buffer * 16 + 5) * 4 + route_row) * 32 + lane_0;
                            unsigned long long offset_53 = (unsigned long long)index_53 * 16;
                            unsigned long long clear_at_21 = route_local + offset_53;
                            asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(clear_at_21)), "r"((zero_1)[0]), "r"((zero_1)[1]), "r"((zero_1)[2]), "r"((zero_1)[3]) : "memory");
                        }
                    }
                    if ((pending_1 >> 6 & 1) != 0) {
                        unsigned int ready_22 = 1;
                        #pragma unroll
                        for (int w2_22 = 0; w2_22 < 4; w2_22++) {
                            if (polled_1[24 + w2_22] == 0) {
                                ready_22 = 0;
                            }
                        }
                        if (ready_22 != 0) {
                            pending_1 = pending_1 ^ 64;
                            int index_54 = ((buffer * 16 + 6) * 4 + route_row) * 32 + lane_0;
                            unsigned long long offset_54 = (unsigned long long)index_54 * 16;
                            unsigned long long clear_at_22 = route_local + offset_54;
                            asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(clear_at_22)), "r"((zero_1)[0]), "r"((zero_1)[1]), "r"((zero_1)[2]), "r"((zero_1)[3]) : "memory");
                        }
                    }
                    if ((pending_1 >> 7 & 1) != 0) {
                        unsigned int ready_23 = 1;
                        #pragma unroll
                        for (int w2_23 = 0; w2_23 < 4; w2_23++) {
                            if (polled_1[28 + w2_23] == 0) {
                                ready_23 = 0;
                            }
                        }
                        if (ready_23 != 0) {
                            pending_1 = pending_1 ^ 128;
                            int index_55 = ((buffer * 16 + 7) * 4 + route_row) * 32 + lane_0;
                            unsigned long long offset_55 = (unsigned long long)index_55 * 16;
                            unsigned long long clear_at_23 = route_local + offset_55;
                            asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(clear_at_23)), "r"((zero_1)[0]), "r"((zero_1)[1]), "r"((zero_1)[2]), "r"((zero_1)[3]) : "memory");
                        }
                    }
                    if ((pending_1 >> 8 & 1) != 0) {
                        unsigned int ready_24 = 1;
                        #pragma unroll
                        for (int w2_24 = 0; w2_24 < 4; w2_24++) {
                            if (polled_1[32 + w2_24] == 0) {
                                ready_24 = 0;
                            }
                        }
                        if (ready_24 != 0) {
                            pending_1 = pending_1 ^ 256;
                            int index_56 = ((buffer * 16 + 8) * 4 + route_row) * 32 + lane_0;
                            unsigned long long offset_56 = (unsigned long long)index_56 * 16;
                            unsigned long long clear_at_24 = route_local + offset_56;
                            asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(clear_at_24)), "r"((zero_1)[0]), "r"((zero_1)[1]), "r"((zero_1)[2]), "r"((zero_1)[3]) : "memory");
                        }
                    }
                    if ((pending_1 >> 9 & 1) != 0) {
                        unsigned int ready_25 = 1;
                        #pragma unroll
                        for (int w2_25 = 0; w2_25 < 4; w2_25++) {
                            if (polled_1[36 + w2_25] == 0) {
                                ready_25 = 0;
                            }
                        }
                        if (ready_25 != 0) {
                            pending_1 = pending_1 ^ 512;
                            int index_57 = ((buffer * 16 + 9) * 4 + route_row) * 32 + lane_0;
                            unsigned long long offset_57 = (unsigned long long)index_57 * 16;
                            unsigned long long clear_at_25 = route_local + offset_57;
                            asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(clear_at_25)), "r"((zero_1)[0]), "r"((zero_1)[1]), "r"((zero_1)[2]), "r"((zero_1)[3]) : "memory");
                        }
                    }
                    if ((pending_1 >> 10 & 1) != 0) {
                        unsigned int ready_26 = 1;
                        #pragma unroll
                        for (int w2_26 = 0; w2_26 < 4; w2_26++) {
                            if (polled_1[40 + w2_26] == 0) {
                                ready_26 = 0;
                            }
                        }
                        if (ready_26 != 0) {
                            pending_1 = pending_1 ^ 1024;
                            int index_58 = ((buffer * 16 + 10) * 4 + route_row) * 32 + lane_0;
                            unsigned long long offset_58 = (unsigned long long)index_58 * 16;
                            unsigned long long clear_at_26 = route_local + offset_58;
                            asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(clear_at_26)), "r"((zero_1)[0]), "r"((zero_1)[1]), "r"((zero_1)[2]), "r"((zero_1)[3]) : "memory");
                        }
                    }
                    if ((pending_1 >> 11 & 1) != 0) {
                        unsigned int ready_27 = 1;
                        #pragma unroll
                        for (int w2_27 = 0; w2_27 < 4; w2_27++) {
                            if (polled_1[44 + w2_27] == 0) {
                                ready_27 = 0;
                            }
                        }
                        if (ready_27 != 0) {
                            pending_1 = pending_1 ^ 2048;
                            int index_59 = ((buffer * 16 + 11) * 4 + route_row) * 32 + lane_0;
                            unsigned long long offset_59 = (unsigned long long)index_59 * 16;
                            unsigned long long clear_at_27 = route_local + offset_59;
                            asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(clear_at_27)), "r"((zero_1)[0]), "r"((zero_1)[1]), "r"((zero_1)[2]), "r"((zero_1)[3]) : "memory");
                        }
                    }
                    if ((pending_1 >> 12 & 1) != 0) {
                        unsigned int ready_28 = 1;
                        #pragma unroll
                        for (int w2_28 = 0; w2_28 < 4; w2_28++) {
                            if (polled_1[48 + w2_28] == 0) {
                                ready_28 = 0;
                            }
                        }
                        if (ready_28 != 0) {
                            pending_1 = pending_1 ^ 4096;
                            int index_60 = ((buffer * 16 + 12) * 4 + route_row) * 32 + lane_0;
                            unsigned long long offset_60 = (unsigned long long)index_60 * 16;
                            unsigned long long clear_at_28 = route_local + offset_60;
                            asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(clear_at_28)), "r"((zero_1)[0]), "r"((zero_1)[1]), "r"((zero_1)[2]), "r"((zero_1)[3]) : "memory");
                        }
                    }
                    if ((pending_1 >> 13 & 1) != 0) {
                        unsigned int ready_29 = 1;
                        #pragma unroll
                        for (int w2_29 = 0; w2_29 < 4; w2_29++) {
                            if (polled_1[52 + w2_29] == 0) {
                                ready_29 = 0;
                            }
                        }
                        if (ready_29 != 0) {
                            pending_1 = pending_1 ^ 8192;
                            int index_61 = ((buffer * 16 + 13) * 4 + route_row) * 32 + lane_0;
                            unsigned long long offset_61 = (unsigned long long)index_61 * 16;
                            unsigned long long clear_at_29 = route_local + offset_61;
                            asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(clear_at_29)), "r"((zero_1)[0]), "r"((zero_1)[1]), "r"((zero_1)[2]), "r"((zero_1)[3]) : "memory");
                        }
                    }
                    if ((pending_1 >> 14 & 1) != 0) {
                        unsigned int ready_30 = 1;
                        #pragma unroll
                        for (int w2_30 = 0; w2_30 < 4; w2_30++) {
                            if (polled_1[56 + w2_30] == 0) {
                                ready_30 = 0;
                            }
                        }
                        if (ready_30 != 0) {
                            pending_1 = pending_1 ^ 16384;
                            int index_62 = ((buffer * 16 + 14) * 4 + route_row) * 32 + lane_0;
                            unsigned long long offset_62 = (unsigned long long)index_62 * 16;
                            unsigned long long clear_at_30 = route_local + offset_62;
                            asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(clear_at_30)), "r"((zero_1)[0]), "r"((zero_1)[1]), "r"((zero_1)[2]), "r"((zero_1)[3]) : "memory");
                        }
                    }
                    if ((pending_1 >> 15 & 1) != 0) {
                        unsigned int ready_31 = 1;
                        #pragma unroll
                        for (int w2_31 = 0; w2_31 < 4; w2_31++) {
                            if (polled_1[60 + w2_31] == 0) {
                                ready_31 = 0;
                            }
                        }
                        if (ready_31 != 0) {
                            pending_1 = pending_1 ^ 32768;
                            int index_63 = ((buffer * 16 + 15) * 4 + route_row) * 32 + lane_0;
                            unsigned long long offset_63 = (unsigned long long)index_63 * 16;
                            unsigned long long clear_at_31 = route_local + offset_63;
                            asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(clear_at_31)), "r"((zero_1)[0]), "r"((zero_1)[1]), "r"((zero_1)[2]), "r"((zero_1)[3]) : "memory");
                        }
                    }
                    if (pending_1 == 0) {
                        break;
                    }
                }
                #pragma unroll
                for (int e_5 = 0; e_5 < 4; e_5++) {
                    route_sums[e_5] = 0.0f;
                }
                #pragma unroll
                for (int e2_16 = 0; e2_16 < 4; e2_16++) {
                    route_sums[e2_16] = route_sums[e2_16] + __uint_as_float(polled_1[e2_16] ^ 2147483648u);
                }
                #pragma unroll
                for (int e2_17 = 0; e2_17 < 4; e2_17++) {
                    route_sums[e2_17] = route_sums[e2_17] + __uint_as_float(polled_1[4 + e2_17] ^ 2147483648u);
                }
                #pragma unroll
                for (int e2_18 = 0; e2_18 < 4; e2_18++) {
                    route_sums[e2_18] = route_sums[e2_18] + __uint_as_float(polled_1[8 + e2_18] ^ 2147483648u);
                }
                #pragma unroll
                for (int e2_19 = 0; e2_19 < 4; e2_19++) {
                    route_sums[e2_19] = route_sums[e2_19] + __uint_as_float(polled_1[12 + e2_19] ^ 2147483648u);
                }
                #pragma unroll
                for (int e2_20 = 0; e2_20 < 4; e2_20++) {
                    route_sums[e2_20] = route_sums[e2_20] + __uint_as_float(polled_1[16 + e2_20] ^ 2147483648u);
                }
                #pragma unroll
                for (int e2_21 = 0; e2_21 < 4; e2_21++) {
                    route_sums[e2_21] = route_sums[e2_21] + __uint_as_float(polled_1[20 + e2_21] ^ 2147483648u);
                }
                #pragma unroll
                for (int e2_22 = 0; e2_22 < 4; e2_22++) {
                    route_sums[e2_22] = route_sums[e2_22] + __uint_as_float(polled_1[24 + e2_22] ^ 2147483648u);
                }
                #pragma unroll
                for (int e2_23 = 0; e2_23 < 4; e2_23++) {
                    route_sums[e2_23] = route_sums[e2_23] + __uint_as_float(polled_1[28 + e2_23] ^ 2147483648u);
                }
                #pragma unroll
                for (int e2_24 = 0; e2_24 < 4; e2_24++) {
                    route_sums[e2_24] = route_sums[e2_24] + __uint_as_float(polled_1[32 + e2_24] ^ 2147483648u);
                }
                #pragma unroll
                for (int e2_25 = 0; e2_25 < 4; e2_25++) {
                    route_sums[e2_25] = route_sums[e2_25] + __uint_as_float(polled_1[36 + e2_25] ^ 2147483648u);
                }
                #pragma unroll
                for (int e2_26 = 0; e2_26 < 4; e2_26++) {
                    route_sums[e2_26] = route_sums[e2_26] + __uint_as_float(polled_1[40 + e2_26] ^ 2147483648u);
                }
                #pragma unroll
                for (int e2_27 = 0; e2_27 < 4; e2_27++) {
                    route_sums[e2_27] = route_sums[e2_27] + __uint_as_float(polled_1[44 + e2_27] ^ 2147483648u);
                }
                #pragma unroll
                for (int e2_28 = 0; e2_28 < 4; e2_28++) {
                    route_sums[e2_28] = route_sums[e2_28] + __uint_as_float(polled_1[48 + e2_28] ^ 2147483648u);
                }
                #pragma unroll
                for (int e2_29 = 0; e2_29 < 4; e2_29++) {
                    route_sums[e2_29] = route_sums[e2_29] + __uint_as_float(polled_1[52 + e2_29] ^ 2147483648u);
                }
                #pragma unroll
                for (int e2_30 = 0; e2_30 < 4; e2_30++) {
                    route_sums[e2_30] = route_sums[e2_30] + __uint_as_float(polled_1[56 + e2_30] ^ 2147483648u);
                }
                #pragma unroll
                for (int e2_31 = 0; e2_31 < 4; e2_31++) {
                    route_sums[e2_31] = route_sums[e2_31] + __uint_as_float(polled_1[60 + e2_31] ^ 2147483648u);
                }
                mbarrier_wait_cluster_hint(norm_full_addr, 0, 10000000);
                float route_total = 0.0f;
                #pragma unroll
                for (int c_2 = 0; c_2 < 24; c_2++) {
                    route_total = route_total + slots[c_2];
                }
                float _fdiv_rn_2 = __fdiv_rn(route_total, 6144.0f);
                float mean_1 = _fdiv_rn_2;
                float _rsqrt_1 = rsqrtf(mean_1 + 1e-06f);
                float rstd_1 = _rsqrt_1;
                #pragma unroll
                for (int j2 = 0; j2 < 4; j2++) {
                    logits[j2] = route_sums[j2] * rstd_1;
                }
                int lane_1 = lane;
                float score[4];
                unsigned int keys[4];
                #pragma unroll
                for (int j_1 = 0; j_1 < 4; j_1++) {
                    float _exp_0 = expf(-logits[j_1]);
                    float _fdiv_rn_3 = __fdiv_rn(1.0f, _exp_0 + 1.0f);
                    float sigmoid = _fdiv_rn_3;
                    if ((__as_u32(sigmoid) & 2139095040) == 2139095040) {
                        sigmoid = 0.0f;
                    }
                    score[j_1] = sigmoid;
                    unsigned int bits = __as_u32(sigmoid + bias[j_1]);
                    unsigned int key = bits | 2147483648u;
                    if ((bits & 2147483648u) != 0) {
                        key = bits ^ 4294967295u;
                    }
                    keys[j_1] = key;
                }
                unsigned int best_key = keys[0];
                unsigned int best_j = 0;
                float best_score = score[0];
                if (keys[1] > best_key) {
                    best_key = keys[1];
                    best_j = 1;
                    best_score = score[1];
                }
                if (keys[2] > best_key) {
                    best_key = keys[2];
                    best_j = 2;
                    best_score = score[2];
                }
                if (keys[3] > best_key) {
                    best_key = keys[3];
                    best_j = 3;
                    best_score = score[3];
                }
                unsigned int _warp_redux_u32_0;
                asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_0) : "r"(best_key));
                unsigned int top = _warp_redux_u32_0;
                unsigned int _vote_0 = __ballot_sync(0xFFFFFFFF, best_key == top);
                unsigned int holders = (unsigned int)_vote_0;
                int _ffs_0 = __ffs(holders);
                int owner = _ffs_0 - 1;
                unsigned int mine = (unsigned int)(lane_1 == owner);
                unsigned int struck = mine & (unsigned int)(best_j == 0);
                keys[0] = keys[0] & struck - 1;
                unsigned int struck_2 = mine & (unsigned int)(best_j == 1);
                keys[1] = keys[1] & struck_2 - 1;
                unsigned int struck_3 = mine & (unsigned int)(best_j == 2);
                keys[2] = keys[2] & struck_3 - 1;
                unsigned int struck_4 = mine & (unsigned int)(best_j == 3);
                keys[3] = keys[3] & struck_4 - 1;
                unsigned int best_key_5 = keys[0];
                unsigned int best_j_6 = 0;
                float best_score_7 = score[0];
                if (keys[1] > best_key_5) {
                    best_key_5 = keys[1];
                    best_j_6 = 1;
                    best_score_7 = score[1];
                }
                if (keys[2] > best_key_5) {
                    best_key_5 = keys[2];
                    best_j_6 = 2;
                    best_score_7 = score[2];
                }
                if (keys[3] > best_key_5) {
                    best_key_5 = keys[3];
                    best_j_6 = 3;
                    best_score_7 = score[3];
                }
                unsigned int _warp_redux_u32_1;
                asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_1) : "r"(best_key_5));
                unsigned int top_8 = _warp_redux_u32_1;
                unsigned int _vote_1 = __ballot_sync(0xFFFFFFFF, best_key_5 == top_8);
                unsigned int holders_9 = (unsigned int)_vote_1;
                int _ffs_1 = __ffs(holders_9);
                int owner_10 = _ffs_1 - 1;
                unsigned int mine_11 = (unsigned int)(lane_1 == owner_10);
                unsigned int struck_12 = mine_11 & (unsigned int)(best_j_6 == 0);
                keys[0] = keys[0] & struck_12 - 1;
                unsigned int struck_13 = mine_11 & (unsigned int)(best_j_6 == 1);
                keys[1] = keys[1] & struck_13 - 1;
                unsigned int struck_14 = mine_11 & (unsigned int)(best_j_6 == 2);
                keys[2] = keys[2] & struck_14 - 1;
                unsigned int struck_15 = mine_11 & (unsigned int)(best_j_6 == 3);
                keys[3] = keys[3] & struck_15 - 1;
                unsigned int best_key_16 = keys[0];
                unsigned int best_j_17 = 0;
                float best_score_18 = score[0];
                if (keys[1] > best_key_16) {
                    best_key_16 = keys[1];
                    best_j_17 = 1;
                    best_score_18 = score[1];
                }
                if (keys[2] > best_key_16) {
                    best_key_16 = keys[2];
                    best_j_17 = 2;
                    best_score_18 = score[2];
                }
                if (keys[3] > best_key_16) {
                    best_key_16 = keys[3];
                    best_j_17 = 3;
                    best_score_18 = score[3];
                }
                unsigned int _warp_redux_u32_2;
                asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_2) : "r"(best_key_16));
                unsigned int top_19 = _warp_redux_u32_2;
                unsigned int _vote_2 = __ballot_sync(0xFFFFFFFF, best_key_16 == top_19);
                unsigned int holders_20 = (unsigned int)_vote_2;
                int _ffs_2 = __ffs(holders_20);
                int owner_21 = _ffs_2 - 1;
                unsigned int mine_22 = (unsigned int)(lane_1 == owner_21);
                unsigned int struck_23 = mine_22 & (unsigned int)(best_j_17 == 0);
                keys[0] = keys[0] & struck_23 - 1;
                unsigned int struck_24 = mine_22 & (unsigned int)(best_j_17 == 1);
                keys[1] = keys[1] & struck_24 - 1;
                unsigned int struck_25 = mine_22 & (unsigned int)(best_j_17 == 2);
                keys[2] = keys[2] & struck_25 - 1;
                unsigned int struck_26 = mine_22 & (unsigned int)(best_j_17 == 3);
                keys[3] = keys[3] & struck_26 - 1;
                unsigned int best_key_27 = keys[0];
                unsigned int best_j_28 = 0;
                float best_score_29 = score[0];
                if (keys[1] > best_key_27) {
                    best_key_27 = keys[1];
                    best_j_28 = 1;
                    best_score_29 = score[1];
                }
                if (keys[2] > best_key_27) {
                    best_key_27 = keys[2];
                    best_j_28 = 2;
                    best_score_29 = score[2];
                }
                if (keys[3] > best_key_27) {
                    best_key_27 = keys[3];
                    best_j_28 = 3;
                    best_score_29 = score[3];
                }
                unsigned int _warp_redux_u32_3;
                asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_3) : "r"(best_key_27));
                unsigned int top_30 = _warp_redux_u32_3;
                unsigned int _vote_3 = __ballot_sync(0xFFFFFFFF, best_key_27 == top_30);
                unsigned int holders_31 = (unsigned int)_vote_3;
                int _ffs_3 = __ffs(holders_31);
                int owner_32 = _ffs_3 - 1;
                unsigned int mine_33 = (unsigned int)(lane_1 == owner_32);
                unsigned int struck_34 = mine_33 & (unsigned int)(best_j_28 == 0);
                keys[0] = keys[0] & struck_34 - 1;
                unsigned int struck_35 = mine_33 & (unsigned int)(best_j_28 == 1);
                keys[1] = keys[1] & struck_35 - 1;
                unsigned int struck_36 = mine_33 & (unsigned int)(best_j_28 == 2);
                keys[2] = keys[2] & struck_36 - 1;
                unsigned int struck_37 = mine_33 & (unsigned int)(best_j_28 == 3);
                keys[3] = keys[3] & struck_37 - 1;
                float chosen_score[4];
                unsigned int _shfl_0 = __shfl_sync(0xFFFFFFFF, best_j, owner);
                chosen[0] = (unsigned int)(owner * 4) + _shfl_0;
                float _shfl_1;
                asm volatile("shfl.sync.idx.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=f"(_shfl_1) : "f"(best_score), "r"(owner));
                chosen_score[0] = _shfl_1;
                unsigned int _shfl_2 = __shfl_sync(0xFFFFFFFF, best_j_6, owner_10);
                chosen[1] = (unsigned int)(owner_10 * 4) + _shfl_2;
                float _shfl_3;
                asm volatile("shfl.sync.idx.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=f"(_shfl_3) : "f"(best_score_7), "r"(owner_10));
                chosen_score[1] = _shfl_3;
                unsigned int _shfl_4 = __shfl_sync(0xFFFFFFFF, best_j_17, owner_21);
                chosen[2] = (unsigned int)(owner_21 * 4) + _shfl_4;
                float _shfl_5;
                asm volatile("shfl.sync.idx.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=f"(_shfl_5) : "f"(best_score_18), "r"(owner_21));
                chosen_score[2] = _shfl_5;
                unsigned int _shfl_6 = __shfl_sync(0xFFFFFFFF, best_j_28, owner_32);
                chosen[3] = (unsigned int)(owner_32 * 4) + _shfl_6;
                float _shfl_7;
                asm volatile("shfl.sync.idx.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=f"(_shfl_7) : "f"(best_score_29), "r"(owner_32));
                chosen_score[3] = _shfl_7;
                float denominator = chosen_score[0];
                denominator = denominator + chosen_score[1];
                denominator = denominator + chosen_score[2];
                denominator = denominator + chosen_score[3];
                if (denominator <= 0.0f) {
                    denominator = 1.0f;
                }
                float own_score = chosen_score[0];
                if (lane_1 == 1) {
                    own_score = chosen_score[1];
                }
                if (lane_1 == 2) {
                    own_score = chosen_score[2];
                }
                if (lane_1 == 3) {
                    own_score = chosen_score[3];
                }
                float _fdiv_rn_4 = __fdiv_rn(own_score, denominator);
                unsigned int own_bits = __as_u32(_fdiv_rn_4 * 2.0f);
                weight_bits[0] = own_bits;
                weight_bits[1] = own_bits;
                weight_bits[2] = own_bits;
                weight_bits[3] = own_bits;
            }
            asm volatile("griddepcontrol.wait;" ::: "memory");
            if (cta_rank == 0) {
                if (lane_0 < 4) {
                    unsigned int own_id = chosen[0];
                    if (lane_0 == 1) {
                        own_id = chosen[1];
                    }
                    if (lane_0 == 2) {
                        own_id = chosen[2];
                    }
                    if (lane_0 == 3) {
                        own_id = chosen[3];
                    }
                    Ids[route_row * 4 + lane_0] = (int)own_id;
                    Weights[route_row * 4 + lane_0] = weight_bits[0];
                }
            }
        }
    }

    // Cleanup
}

} // extern "C"

