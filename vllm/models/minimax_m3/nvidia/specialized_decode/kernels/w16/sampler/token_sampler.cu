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

template <typename T, int N>
struct LoomParamArray {
    T v[N];
    __device__ __forceinline__ const T& operator[](int i) const { return v[i]; }
};

#define LOOM_INF CUDART_INF_F
#define NUM_MAIN_STAGES 1
#define SMEM_WARP64_OFF 0
#define SMEM_WARP64_STAGE_BYTES 256
#define SMEM_WARP64_STRIDE 256
#define SMEM_WARP32_OFF 256
#define SMEM_WARP32_STAGE_BYTES 128
#define SMEM_WARP32_STRIDE 128
#define SMEM_S64_OFF 384
#define SMEM_S64_STAGE_BYTES 128
#define SMEM_S64_STRIDE 128
#define SMEM_S32_OFF 512
#define SMEM_S32_STAGE_BYTES 128
#define SMEM_S32_STRIDE 128
#define SMEM_PEER_SMEM_OFF 640
#define SMEM_PEER_SMEM_STAGE_BYTES 128
#define SMEM_PEER_SMEM_STRIDE 128
#define SMEM_SMEM_V5_OFF 116992
#define SMEM_SMEM_V5_STAGE_BYTES 50048
#define SMEM_SMEM_V5_STRIDE 50048
#define SMEM_HDR_OFF 768
#define SMEM_HDR_STAGE_BYTES 512
#define SMEM_HDR_STRIDE 512
#define SMEM_HIST_COUNT_OFF 1280
#define SMEM_HIST_COUNT_STAGE_BYTES 1024
#define SMEM_HIST_COUNT_STRIDE 1024
#define SMEM_HIST_LOW_OFF 2304
#define SMEM_HIST_LOW_STAGE_BYTES 1024
#define SMEM_HIST_LOW_STRIDE 1024
#define SMEM_HIST_HIGH_OFF 3328
#define SMEM_HIST_HIGH_STAGE_BYTES 1024
#define SMEM_HIST_HIGH_STRIDE 1024
#define SMEM_CKEY_OFF 4352
#define SMEM_CKEY_STAGE_BYTES 1024
#define SMEM_CKEY_STRIDE 1024
#define SMEM_CID_OFF 5376
#define SMEM_CID_STAGE_BYTES 1024
#define SMEM_CID_STRIDE 1024
#define SMEM_MKEY_OFF 6400
#define SMEM_MKEY_STAGE_BYTES 16384
#define SMEM_MKEY_STRIDE 16384
#define SMEM_MID_OFF 22784
#define SMEM_MID_STAGE_BYTES 16384
#define SMEM_MID_STRIDE 16384
#define SMEM_MMASS_OFF 39168
#define SMEM_MMASS_STAGE_BYTES 32768
#define SMEM_MMASS_STRIDE 32768
#define SMEM_PCOUNT_OFF 71936
#define SMEM_PCOUNT_STAGE_BYTES 4096
#define SMEM_PCOUNT_STRIDE 4096
#define SMEM_PMASS_OFF 76032
#define SMEM_PMASS_STAGE_BYTES 8192
#define SMEM_PMASS_STRIDE 8192
#define SMEM_SCOUNT_OFF 84224
#define SMEM_SCOUNT_STAGE_BYTES 16384
#define SMEM_SCOUNT_STRIDE 16384
#define SMEM_TIES_OFF 100608
#define SMEM_TIES_STAGE_BYTES 16384
#define SMEM_TIES_STRIDE 16384
#define SMEM_TOTAL 167040
#define THREADS 1024
#define USE_PDL 1

#include <math_constants.h>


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

__global__ __launch_bounds__(1024, 1) void
kernel_mm3_token_sample(float* Logits, int* Control, int* TokenLog, int* Sampling, unsigned int* State, int* RowStats, int peer_rank, const LoomParamArray<unsigned long long, 16> peers)
{
    const int tid = threadIdx.x;
    const int warp = make_warp_uniform(tid / 32);
    const int lane = tid % 32;

    extern __shared__ __align__(1024) char smem_raw[];
    int smem;
    smem = (int)(unsigned long long)__cvta_generic_to_shared(smem_raw);

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    const int cta_rank = 0;

    // Kernel setup ops
    unsigned long long* warp64 = reinterpret_cast<unsigned long long*>(smem_raw + 0);
    const int warp64_addr = smem + 0;
    unsigned int* warp32 = reinterpret_cast<unsigned int*>(smem_raw + 256);
    const int warp32_addr = smem + 256;
    unsigned long long* s64 = reinterpret_cast<unsigned long long*>(smem_raw + 384);
    const int s64_addr = smem + 384;
    unsigned int* s32 = reinterpret_cast<unsigned int*>(smem_raw + 512);
    const int s32_addr = smem + 512;
    unsigned long long* peer_smem = reinterpret_cast<unsigned long long*>(smem_raw + 640);
    const int peer_smem_addr = smem + 640;
    float* smem_v5 = reinterpret_cast<float*>(smem_raw + 116992);
    const int smem_v5_addr = smem + 116992;
    unsigned int* hdr = reinterpret_cast<unsigned int*>(smem_raw + 768);
    const int hdr_addr = smem + 768;
    unsigned int* hist_count = reinterpret_cast<unsigned int*>(smem_raw + 1280);
    const int hist_count_addr = smem + 1280;
    unsigned int* hist_low = reinterpret_cast<unsigned int*>(smem_raw + 2304);
    const int hist_low_addr = smem + 2304;
    unsigned int* hist_high = reinterpret_cast<unsigned int*>(smem_raw + 3328);
    const int hist_high_addr = smem + 3328;
    unsigned int* ckey = reinterpret_cast<unsigned int*>(smem_raw + 4352);
    const int ckey_addr = smem + 4352;
    unsigned int* cid = reinterpret_cast<unsigned int*>(smem_raw + 5376);
    const int cid_addr = smem + 5376;
    unsigned int* mkey = reinterpret_cast<unsigned int*>(smem_raw + 6400);
    const int mkey_addr = smem + 6400;
    unsigned int* mid = reinterpret_cast<unsigned int*>(smem_raw + 22784);
    const int mid_addr = smem + 22784;
    unsigned long long* mmass = reinterpret_cast<unsigned long long*>(smem_raw + 39168);
    const int mmass_addr = smem + 39168;
    unsigned int* pcount = reinterpret_cast<unsigned int*>(smem_raw + 71936);
    const int pcount_addr = smem + 71936;
    unsigned long long* pmass = reinterpret_cast<unsigned long long*>(smem_raw + 76032);
    const int pmass_addr = smem + 76032;
    unsigned int* scount = reinterpret_cast<unsigned int*>(smem_raw + 84224);
    const int scount_addr = smem + 84224;
    unsigned int* ties = reinterpret_cast<unsigned int*>(smem_raw + 100608);
    const int ties_addr = smem + 100608;

    // === Task calls (dependency order) ===
    int row = bid;
    uint32_t _relaxed_ld_0;
    asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_relaxed_ld_0) : "l"(State + 0) : "memory");
    unsigned int launch = _relaxed_ld_0;
    unsigned int tag = launch + 1;
    int parity = (int)(launch & 1);
    int32_t _relaxed_ld_1;
    asm volatile("ld.relaxed.gpu.s32 %0, [%1];" : "=r"(_relaxed_ld_1) : "l"(Sampling + 0) : "memory");
    unsigned int temperature_bits = (unsigned int)_relaxed_ld_1;
    int32_t _relaxed_ld_2;
    asm volatile("ld.relaxed.gpu.s32 %0, [%1];" : "=r"(_relaxed_ld_2) : "l"(Sampling + 1) : "memory");
    unsigned int top_p_bits = (unsigned int)_relaxed_ld_2;
    int32_t _relaxed_ld_3;
    asm volatile("ld.relaxed.gpu.s32 %0, [%1];" : "=r"(_relaxed_ld_3) : "l"(Sampling + 5) : "memory");
    int top_k = _relaxed_ld_3;
    int32_t _relaxed_ld_4;
    asm volatile("ld.relaxed.gpu.s32 %0, [%1];" : "=r"(_relaxed_ld_4) : "l"(Control + 0) : "memory");
    int position = _relaxed_ld_4 + row;
    int draft = -1;
    if (row < 3) {
        int32_t _relaxed_ld_5;
        asm volatile("ld.relaxed.gpu.s32 %0, [%1];" : "=r"(_relaxed_ld_5) : "l"(TokenLog + (position + 1)) : "memory");
        draft = _relaxed_ld_5;
    }
    int has_draft = (int)(draft >= 0 && draft < 200064);
    float temperature = __uint_as_float(temperature_bits);
    float top_p = __uint_as_float(top_p_bits);
    unsigned int magnitude = temperature_bits & 2147483647;
    int greedy = (int)(magnitude == 0);
    int valid_t = (int)(temperature_bits >> 31 == 0 || greedy != 0) & (int)(magnitude < 2139095040);
    int supported = valid_t & (int)(top_k == 0);
    int sampled = 0;
    supported = supported & (int)(greedy != 0 || top_p > 0.0f && top_p <= 1.0f);
    sampled = supported & (int)(greedy == 0);
    {
        asm volatile("griddepcontrol.wait;" ::: "memory");
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
    int vocab_offset = peer_rank * 12504;
    unsigned long long best = 0;
    unsigned int z_top = 0;
    int first = tid * 4;
    if (first < 12504) {
        float _vec_load_0[4];
        {
            unsigned _v4_0_0;
            unsigned _v4_0_1;
            unsigned _v4_0_2;
            unsigned _v4_0_3;
            asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                : "=r"(_v4_0_0), "=r"(_v4_0_1), "=r"(_v4_0_2), "=r"(_v4_0_3) : "l"((const void*)(Logits + ((unsigned long long)(row * 12512 + first)))) : "memory");
            _vec_load_0[0 + 0] = __uint_as_float(_v4_0_0);
            _vec_load_0[0 + 1] = __uint_as_float(_v4_0_1);
            _vec_load_0[0 + 2] = __uint_as_float(_v4_0_2);
            _vec_load_0[0 + 3] = __uint_as_float(_v4_0_3);
        }
        if (first < 12504) {
            float value = _vec_load_0[0];
            __nv_bfloat16 _cvt_bf16_0 = __float2bfloat16(value);
            float _cvt_f32_0 = __bfloat162float(_cvt_bf16_0);
            value = _cvt_f32_0;
            unsigned int index = (unsigned int)(vocab_offset + first);
            unsigned int raw = __as_u32(value);
            unsigned int key = ((raw >> 31 != 0) ? ~raw : raw | 2147483648u);
            unsigned long long key_0 = (unsigned long long)key << 18 | (unsigned long long)(262143 - index);
            best = ((key_0 > best) ? key_0 : best);
            if (sampled != 0) {
                if (temperature_bits != 1065353216) {
                    float _fdiv_full_0;
                    asm volatile("div.full.f32 %0, %1, %2;" : "=f"(_fdiv_full_0) : "f"(value), "f"(temperature));
                    value = _fdiv_full_0;
                }
                smem_v5[first] = value;
                unsigned int raw_0 = __as_u32(value);
                unsigned int key_1 = ((raw_0 >> 31 != 0) ? ~raw_0 : raw_0 | 2147483648u);
                unsigned int z_key = key_1;
                z_top = ((z_key > z_top) ? z_key : z_top);
            }
        }
        if (first + 1 < 12504) {
            float value_1 = _vec_load_0[1];
            __nv_bfloat16 _cvt_bf16_1 = __float2bfloat16(value_1);
            float _cvt_f32_1 = __bfloat162float(_cvt_bf16_1);
            value_1 = _cvt_f32_1;
            unsigned int index_1 = (unsigned int)(vocab_offset + first + 1);
            unsigned int raw_1 = __as_u32(value_1);
            unsigned int key_2 = ((raw_1 >> 31 != 0) ? ~raw_1 : raw_1 | 2147483648u);
            unsigned long long key_0_1 = (unsigned long long)key_2 << 18 | (unsigned long long)(262143 - index_1);
            best = ((key_0_1 > best) ? key_0_1 : best);
            if (sampled != 0) {
                if (temperature_bits != 1065353216) {
                    float _fdiv_full_1;
                    asm volatile("div.full.f32 %0, %1, %2;" : "=f"(_fdiv_full_1) : "f"(value_1), "f"(temperature));
                    value_1 = _fdiv_full_1;
                }
                smem_v5[first + 1] = value_1;
                unsigned int raw_0_1 = __as_u32(value_1);
                unsigned int key_1_1 = ((raw_0_1 >> 31 != 0) ? ~raw_0_1 : raw_0_1 | 2147483648u);
                unsigned int z_key_1 = key_1_1;
                z_top = ((z_key_1 > z_top) ? z_key_1 : z_top);
            }
        }
        if (first + 2 < 12504) {
            float value_2 = _vec_load_0[2];
            __nv_bfloat16 _cvt_bf16_2 = __float2bfloat16(value_2);
            float _cvt_f32_2 = __bfloat162float(_cvt_bf16_2);
            value_2 = _cvt_f32_2;
            unsigned int index_2 = (unsigned int)(vocab_offset + first + 2);
            unsigned int raw_2 = __as_u32(value_2);
            unsigned int key_3 = ((raw_2 >> 31 != 0) ? ~raw_2 : raw_2 | 2147483648u);
            unsigned long long key_0_2 = (unsigned long long)key_3 << 18 | (unsigned long long)(262143 - index_2);
            best = ((key_0_2 > best) ? key_0_2 : best);
            if (sampled != 0) {
                if (temperature_bits != 1065353216) {
                    float _fdiv_full_2;
                    asm volatile("div.full.f32 %0, %1, %2;" : "=f"(_fdiv_full_2) : "f"(value_2), "f"(temperature));
                    value_2 = _fdiv_full_2;
                }
                smem_v5[first + 2] = value_2;
                unsigned int raw_0_2 = __as_u32(value_2);
                unsigned int key_1_2 = ((raw_0_2 >> 31 != 0) ? ~raw_0_2 : raw_0_2 | 2147483648u);
                unsigned int z_key_2 = key_1_2;
                z_top = ((z_key_2 > z_top) ? z_key_2 : z_top);
            }
        }
        if (first + 3 < 12504) {
            float value_3 = _vec_load_0[3];
            __nv_bfloat16 _cvt_bf16_3 = __float2bfloat16(value_3);
            float _cvt_f32_3 = __bfloat162float(_cvt_bf16_3);
            value_3 = _cvt_f32_3;
            unsigned int index_3 = (unsigned int)(vocab_offset + first + 3);
            unsigned int raw_3 = __as_u32(value_3);
            unsigned int key_4 = ((raw_3 >> 31 != 0) ? ~raw_3 : raw_3 | 2147483648u);
            unsigned long long key_0_3 = (unsigned long long)key_4 << 18 | (unsigned long long)(262143 - index_3);
            best = ((key_0_3 > best) ? key_0_3 : best);
            if (sampled != 0) {
                if (temperature_bits != 1065353216) {
                    float _fdiv_full_3;
                    asm volatile("div.full.f32 %0, %1, %2;" : "=f"(_fdiv_full_3) : "f"(value_3), "f"(temperature));
                    value_3 = _fdiv_full_3;
                }
                smem_v5[first + 3] = value_3;
                unsigned int raw_0_3 = __as_u32(value_3);
                unsigned int key_1_3 = ((raw_0_3 >> 31 != 0) ? ~raw_0_3 : raw_0_3 | 2147483648u);
                unsigned int z_key_3 = key_1_3;
                z_top = ((z_key_3 > z_top) ? z_key_3 : z_top);
            }
        }
    }
    int first_0 = (1024 + tid) * 4;
    if (first_0 < 12504) {
        float _vec_load_1[4];
        {
            unsigned _v4_1_0;
            unsigned _v4_1_1;
            unsigned _v4_1_2;
            unsigned _v4_1_3;
            asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                : "=r"(_v4_1_0), "=r"(_v4_1_1), "=r"(_v4_1_2), "=r"(_v4_1_3) : "l"((const void*)(Logits + ((unsigned long long)(row * 12512 + first_0)))) : "memory");
            _vec_load_1[0 + 0] = __uint_as_float(_v4_1_0);
            _vec_load_1[0 + 1] = __uint_as_float(_v4_1_1);
            _vec_load_1[0 + 2] = __uint_as_float(_v4_1_2);
            _vec_load_1[0 + 3] = __uint_as_float(_v4_1_3);
        }
        if (first_0 < 12504) {
            float value_4 = _vec_load_1[0];
            __nv_bfloat16 _cvt_bf16_4 = __float2bfloat16(value_4);
            float _cvt_f32_4 = __bfloat162float(_cvt_bf16_4);
            value_4 = _cvt_f32_4;
            unsigned int index_4 = (unsigned int)(vocab_offset + first_0);
            unsigned int raw_4 = __as_u32(value_4);
            unsigned int key_5 = ((raw_4 >> 31 != 0) ? ~raw_4 : raw_4 | 2147483648u);
            unsigned long long key_0_4 = (unsigned long long)key_5 << 18 | (unsigned long long)(262143 - index_4);
            best = ((key_0_4 > best) ? key_0_4 : best);
            if (sampled != 0) {
                if (temperature_bits != 1065353216) {
                    float _fdiv_full_4;
                    asm volatile("div.full.f32 %0, %1, %2;" : "=f"(_fdiv_full_4) : "f"(value_4), "f"(temperature));
                    value_4 = _fdiv_full_4;
                }
                smem_v5[first_0] = value_4;
                unsigned int raw_0_4 = __as_u32(value_4);
                unsigned int key_1_4 = ((raw_0_4 >> 31 != 0) ? ~raw_0_4 : raw_0_4 | 2147483648u);
                unsigned int z_key_4 = key_1_4;
                z_top = ((z_key_4 > z_top) ? z_key_4 : z_top);
            }
        }
        if (first_0 + 1 < 12504) {
            float value_5 = _vec_load_1[1];
            __nv_bfloat16 _cvt_bf16_5 = __float2bfloat16(value_5);
            float _cvt_f32_5 = __bfloat162float(_cvt_bf16_5);
            value_5 = _cvt_f32_5;
            unsigned int index_5 = (unsigned int)(vocab_offset + first_0 + 1);
            unsigned int raw_5 = __as_u32(value_5);
            unsigned int key_6 = ((raw_5 >> 31 != 0) ? ~raw_5 : raw_5 | 2147483648u);
            unsigned long long key_0_5 = (unsigned long long)key_6 << 18 | (unsigned long long)(262143 - index_5);
            best = ((key_0_5 > best) ? key_0_5 : best);
            if (sampled != 0) {
                if (temperature_bits != 1065353216) {
                    float _fdiv_full_5;
                    asm volatile("div.full.f32 %0, %1, %2;" : "=f"(_fdiv_full_5) : "f"(value_5), "f"(temperature));
                    value_5 = _fdiv_full_5;
                }
                smem_v5[first_0 + 1] = value_5;
                unsigned int raw_0_5 = __as_u32(value_5);
                unsigned int key_1_5 = ((raw_0_5 >> 31 != 0) ? ~raw_0_5 : raw_0_5 | 2147483648u);
                unsigned int z_key_5 = key_1_5;
                z_top = ((z_key_5 > z_top) ? z_key_5 : z_top);
            }
        }
        if (first_0 + 2 < 12504) {
            float value_6 = _vec_load_1[2];
            __nv_bfloat16 _cvt_bf16_6 = __float2bfloat16(value_6);
            float _cvt_f32_6 = __bfloat162float(_cvt_bf16_6);
            value_6 = _cvt_f32_6;
            unsigned int index_6 = (unsigned int)(vocab_offset + first_0 + 2);
            unsigned int raw_6 = __as_u32(value_6);
            unsigned int key_7 = ((raw_6 >> 31 != 0) ? ~raw_6 : raw_6 | 2147483648u);
            unsigned long long key_0_6 = (unsigned long long)key_7 << 18 | (unsigned long long)(262143 - index_6);
            best = ((key_0_6 > best) ? key_0_6 : best);
            if (sampled != 0) {
                if (temperature_bits != 1065353216) {
                    float _fdiv_full_6;
                    asm volatile("div.full.f32 %0, %1, %2;" : "=f"(_fdiv_full_6) : "f"(value_6), "f"(temperature));
                    value_6 = _fdiv_full_6;
                }
                smem_v5[first_0 + 2] = value_6;
                unsigned int raw_0_6 = __as_u32(value_6);
                unsigned int key_1_6 = ((raw_0_6 >> 31 != 0) ? ~raw_0_6 : raw_0_6 | 2147483648u);
                unsigned int z_key_6 = key_1_6;
                z_top = ((z_key_6 > z_top) ? z_key_6 : z_top);
            }
        }
        if (first_0 + 3 < 12504) {
            float value_7 = _vec_load_1[3];
            __nv_bfloat16 _cvt_bf16_7 = __float2bfloat16(value_7);
            float _cvt_f32_7 = __bfloat162float(_cvt_bf16_7);
            value_7 = _cvt_f32_7;
            unsigned int index_7 = (unsigned int)(vocab_offset + first_0 + 3);
            unsigned int raw_7 = __as_u32(value_7);
            unsigned int key_8 = ((raw_7 >> 31 != 0) ? ~raw_7 : raw_7 | 2147483648u);
            unsigned long long key_0_7 = (unsigned long long)key_8 << 18 | (unsigned long long)(262143 - index_7);
            best = ((key_0_7 > best) ? key_0_7 : best);
            if (sampled != 0) {
                if (temperature_bits != 1065353216) {
                    float _fdiv_full_7;
                    asm volatile("div.full.f32 %0, %1, %2;" : "=f"(_fdiv_full_7) : "f"(value_7), "f"(temperature));
                    value_7 = _fdiv_full_7;
                }
                smem_v5[first_0 + 3] = value_7;
                unsigned int raw_0_7 = __as_u32(value_7);
                unsigned int key_1_7 = ((raw_0_7 >> 31 != 0) ? ~raw_0_7 : raw_0_7 | 2147483648u);
                unsigned int z_key_7 = key_1_7;
                z_top = ((z_key_7 > z_top) ? z_key_7 : z_top);
            }
        }
    }
    int first_1 = (2048 + tid) * 4;
    if (first_1 < 12504) {
        float _vec_load_2[4];
        {
            unsigned _v4_2_0;
            unsigned _v4_2_1;
            unsigned _v4_2_2;
            unsigned _v4_2_3;
            asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                : "=r"(_v4_2_0), "=r"(_v4_2_1), "=r"(_v4_2_2), "=r"(_v4_2_3) : "l"((const void*)(Logits + ((unsigned long long)(row * 12512 + first_1)))) : "memory");
            _vec_load_2[0 + 0] = __uint_as_float(_v4_2_0);
            _vec_load_2[0 + 1] = __uint_as_float(_v4_2_1);
            _vec_load_2[0 + 2] = __uint_as_float(_v4_2_2);
            _vec_load_2[0 + 3] = __uint_as_float(_v4_2_3);
        }
        if (first_1 < 12504) {
            float value_8 = _vec_load_2[0];
            __nv_bfloat16 _cvt_bf16_8 = __float2bfloat16(value_8);
            float _cvt_f32_8 = __bfloat162float(_cvt_bf16_8);
            value_8 = _cvt_f32_8;
            unsigned int index_8 = (unsigned int)(vocab_offset + first_1);
            unsigned int raw_8 = __as_u32(value_8);
            unsigned int key_9 = ((raw_8 >> 31 != 0) ? ~raw_8 : raw_8 | 2147483648u);
            unsigned long long key_0_8 = (unsigned long long)key_9 << 18 | (unsigned long long)(262143 - index_8);
            best = ((key_0_8 > best) ? key_0_8 : best);
            if (sampled != 0) {
                if (temperature_bits != 1065353216) {
                    float _fdiv_full_8;
                    asm volatile("div.full.f32 %0, %1, %2;" : "=f"(_fdiv_full_8) : "f"(value_8), "f"(temperature));
                    value_8 = _fdiv_full_8;
                }
                smem_v5[first_1] = value_8;
                unsigned int raw_0_8 = __as_u32(value_8);
                unsigned int key_1_8 = ((raw_0_8 >> 31 != 0) ? ~raw_0_8 : raw_0_8 | 2147483648u);
                unsigned int z_key_8 = key_1_8;
                z_top = ((z_key_8 > z_top) ? z_key_8 : z_top);
            }
        }
        if (first_1 + 1 < 12504) {
            float value_9 = _vec_load_2[1];
            __nv_bfloat16 _cvt_bf16_9 = __float2bfloat16(value_9);
            float _cvt_f32_9 = __bfloat162float(_cvt_bf16_9);
            value_9 = _cvt_f32_9;
            unsigned int index_9 = (unsigned int)(vocab_offset + first_1 + 1);
            unsigned int raw_9 = __as_u32(value_9);
            unsigned int key_10 = ((raw_9 >> 31 != 0) ? ~raw_9 : raw_9 | 2147483648u);
            unsigned long long key_0_9 = (unsigned long long)key_10 << 18 | (unsigned long long)(262143 - index_9);
            best = ((key_0_9 > best) ? key_0_9 : best);
            if (sampled != 0) {
                if (temperature_bits != 1065353216) {
                    float _fdiv_full_9;
                    asm volatile("div.full.f32 %0, %1, %2;" : "=f"(_fdiv_full_9) : "f"(value_9), "f"(temperature));
                    value_9 = _fdiv_full_9;
                }
                smem_v5[first_1 + 1] = value_9;
                unsigned int raw_0_9 = __as_u32(value_9);
                unsigned int key_1_9 = ((raw_0_9 >> 31 != 0) ? ~raw_0_9 : raw_0_9 | 2147483648u);
                unsigned int z_key_9 = key_1_9;
                z_top = ((z_key_9 > z_top) ? z_key_9 : z_top);
            }
        }
        if (first_1 + 2 < 12504) {
            float value_10 = _vec_load_2[2];
            __nv_bfloat16 _cvt_bf16_10 = __float2bfloat16(value_10);
            float _cvt_f32_10 = __bfloat162float(_cvt_bf16_10);
            value_10 = _cvt_f32_10;
            unsigned int index_10 = (unsigned int)(vocab_offset + first_1 + 2);
            unsigned int raw_10 = __as_u32(value_10);
            unsigned int key_11 = ((raw_10 >> 31 != 0) ? ~raw_10 : raw_10 | 2147483648u);
            unsigned long long key_0_10 = (unsigned long long)key_11 << 18 | (unsigned long long)(262143 - index_10);
            best = ((key_0_10 > best) ? key_0_10 : best);
            if (sampled != 0) {
                if (temperature_bits != 1065353216) {
                    float _fdiv_full_10;
                    asm volatile("div.full.f32 %0, %1, %2;" : "=f"(_fdiv_full_10) : "f"(value_10), "f"(temperature));
                    value_10 = _fdiv_full_10;
                }
                smem_v5[first_1 + 2] = value_10;
                unsigned int raw_0_10 = __as_u32(value_10);
                unsigned int key_1_10 = ((raw_0_10 >> 31 != 0) ? ~raw_0_10 : raw_0_10 | 2147483648u);
                unsigned int z_key_10 = key_1_10;
                z_top = ((z_key_10 > z_top) ? z_key_10 : z_top);
            }
        }
        if (first_1 + 3 < 12504) {
            float value_11 = _vec_load_2[3];
            __nv_bfloat16 _cvt_bf16_11 = __float2bfloat16(value_11);
            float _cvt_f32_11 = __bfloat162float(_cvt_bf16_11);
            value_11 = _cvt_f32_11;
            unsigned int index_11 = (unsigned int)(vocab_offset + first_1 + 3);
            unsigned int raw_11 = __as_u32(value_11);
            unsigned int key_12 = ((raw_11 >> 31 != 0) ? ~raw_11 : raw_11 | 2147483648u);
            unsigned long long key_0_11 = (unsigned long long)key_12 << 18 | (unsigned long long)(262143 - index_11);
            best = ((key_0_11 > best) ? key_0_11 : best);
            if (sampled != 0) {
                if (temperature_bits != 1065353216) {
                    float _fdiv_full_11;
                    asm volatile("div.full.f32 %0, %1, %2;" : "=f"(_fdiv_full_11) : "f"(value_11), "f"(temperature));
                    value_11 = _fdiv_full_11;
                }
                smem_v5[first_1 + 3] = value_11;
                unsigned int raw_0_11 = __as_u32(value_11);
                unsigned int key_1_11 = ((raw_0_11 >> 31 != 0) ? ~raw_0_11 : raw_0_11 | 2147483648u);
                unsigned int z_key_11 = key_1_11;
                z_top = ((z_key_11 > z_top) ? z_key_11 : z_top);
            }
        }
    }
    int first_2 = (3072 + tid) * 4;
    if (first_2 < 12504) {
        float _vec_load_3[4];
        {
            unsigned _v4_3_0;
            unsigned _v4_3_1;
            unsigned _v4_3_2;
            unsigned _v4_3_3;
            asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                : "=r"(_v4_3_0), "=r"(_v4_3_1), "=r"(_v4_3_2), "=r"(_v4_3_3) : "l"((const void*)(Logits + ((unsigned long long)(row * 12512 + first_2)))) : "memory");
            _vec_load_3[0 + 0] = __uint_as_float(_v4_3_0);
            _vec_load_3[0 + 1] = __uint_as_float(_v4_3_1);
            _vec_load_3[0 + 2] = __uint_as_float(_v4_3_2);
            _vec_load_3[0 + 3] = __uint_as_float(_v4_3_3);
        }
        if (first_2 < 12504) {
            float value_12 = _vec_load_3[0];
            __nv_bfloat16 _cvt_bf16_12 = __float2bfloat16(value_12);
            float _cvt_f32_12 = __bfloat162float(_cvt_bf16_12);
            value_12 = _cvt_f32_12;
            unsigned int index_12 = (unsigned int)(vocab_offset + first_2);
            unsigned int raw_12 = __as_u32(value_12);
            unsigned int key_13 = ((raw_12 >> 31 != 0) ? ~raw_12 : raw_12 | 2147483648u);
            unsigned long long key_0_12 = (unsigned long long)key_13 << 18 | (unsigned long long)(262143 - index_12);
            best = ((key_0_12 > best) ? key_0_12 : best);
            if (sampled != 0) {
                if (temperature_bits != 1065353216) {
                    float _fdiv_full_12;
                    asm volatile("div.full.f32 %0, %1, %2;" : "=f"(_fdiv_full_12) : "f"(value_12), "f"(temperature));
                    value_12 = _fdiv_full_12;
                }
                smem_v5[first_2] = value_12;
                unsigned int raw_0_12 = __as_u32(value_12);
                unsigned int key_1_12 = ((raw_0_12 >> 31 != 0) ? ~raw_0_12 : raw_0_12 | 2147483648u);
                unsigned int z_key_12 = key_1_12;
                z_top = ((z_key_12 > z_top) ? z_key_12 : z_top);
            }
        }
        if (first_2 + 1 < 12504) {
            float value_13 = _vec_load_3[1];
            __nv_bfloat16 _cvt_bf16_13 = __float2bfloat16(value_13);
            float _cvt_f32_13 = __bfloat162float(_cvt_bf16_13);
            value_13 = _cvt_f32_13;
            unsigned int index_13 = (unsigned int)(vocab_offset + first_2 + 1);
            unsigned int raw_13 = __as_u32(value_13);
            unsigned int key_14 = ((raw_13 >> 31 != 0) ? ~raw_13 : raw_13 | 2147483648u);
            unsigned long long key_0_13 = (unsigned long long)key_14 << 18 | (unsigned long long)(262143 - index_13);
            best = ((key_0_13 > best) ? key_0_13 : best);
            if (sampled != 0) {
                if (temperature_bits != 1065353216) {
                    float _fdiv_full_13;
                    asm volatile("div.full.f32 %0, %1, %2;" : "=f"(_fdiv_full_13) : "f"(value_13), "f"(temperature));
                    value_13 = _fdiv_full_13;
                }
                smem_v5[first_2 + 1] = value_13;
                unsigned int raw_0_13 = __as_u32(value_13);
                unsigned int key_1_13 = ((raw_0_13 >> 31 != 0) ? ~raw_0_13 : raw_0_13 | 2147483648u);
                unsigned int z_key_13 = key_1_13;
                z_top = ((z_key_13 > z_top) ? z_key_13 : z_top);
            }
        }
        if (first_2 + 2 < 12504) {
            float value_14 = _vec_load_3[2];
            __nv_bfloat16 _cvt_bf16_14 = __float2bfloat16(value_14);
            float _cvt_f32_14 = __bfloat162float(_cvt_bf16_14);
            value_14 = _cvt_f32_14;
            unsigned int index_14 = (unsigned int)(vocab_offset + first_2 + 2);
            unsigned int raw_14 = __as_u32(value_14);
            unsigned int key_15 = ((raw_14 >> 31 != 0) ? ~raw_14 : raw_14 | 2147483648u);
            unsigned long long key_0_14 = (unsigned long long)key_15 << 18 | (unsigned long long)(262143 - index_14);
            best = ((key_0_14 > best) ? key_0_14 : best);
            if (sampled != 0) {
                if (temperature_bits != 1065353216) {
                    float _fdiv_full_14;
                    asm volatile("div.full.f32 %0, %1, %2;" : "=f"(_fdiv_full_14) : "f"(value_14), "f"(temperature));
                    value_14 = _fdiv_full_14;
                }
                smem_v5[first_2 + 2] = value_14;
                unsigned int raw_0_14 = __as_u32(value_14);
                unsigned int key_1_14 = ((raw_0_14 >> 31 != 0) ? ~raw_0_14 : raw_0_14 | 2147483648u);
                unsigned int z_key_14 = key_1_14;
                z_top = ((z_key_14 > z_top) ? z_key_14 : z_top);
            }
        }
        if (first_2 + 3 < 12504) {
            float value_15 = _vec_load_3[3];
            __nv_bfloat16 _cvt_bf16_15 = __float2bfloat16(value_15);
            float _cvt_f32_15 = __bfloat162float(_cvt_bf16_15);
            value_15 = _cvt_f32_15;
            unsigned int index_15 = (unsigned int)(vocab_offset + first_2 + 3);
            unsigned int raw_15 = __as_u32(value_15);
            unsigned int key_16 = ((raw_15 >> 31 != 0) ? ~raw_15 : raw_15 | 2147483648u);
            unsigned long long key_0_15 = (unsigned long long)key_16 << 18 | (unsigned long long)(262143 - index_15);
            best = ((key_0_15 > best) ? key_0_15 : best);
            if (sampled != 0) {
                if (temperature_bits != 1065353216) {
                    float _fdiv_full_15;
                    asm volatile("div.full.f32 %0, %1, %2;" : "=f"(_fdiv_full_15) : "f"(value_15), "f"(temperature));
                    value_15 = _fdiv_full_15;
                }
                smem_v5[first_2 + 3] = value_15;
                unsigned int raw_0_15 = __as_u32(value_15);
                unsigned int key_1_15 = ((raw_0_15 >> 31 != 0) ? ~raw_0_15 : raw_0_15 | 2147483648u);
                unsigned int z_key_15 = key_1_15;
                z_top = ((z_key_15 > z_top) ? z_key_15 : z_top);
            }
        }
    }
    unsigned long long best_3 = best;
    unsigned long long _shfl_xor_0 = __shfl_xor_sync(0xFFFFFFFF, best_3, 16);
    unsigned long long other = _shfl_xor_0;
    best_3 = ((other > best_3) ? other : best_3);
    unsigned long long _shfl_xor_1 = __shfl_xor_sync(0xFFFFFFFF, best_3, 8);
    unsigned long long other_4 = _shfl_xor_1;
    best_3 = ((other_4 > best_3) ? other_4 : best_3);
    unsigned long long _shfl_xor_2 = __shfl_xor_sync(0xFFFFFFFF, best_3, 4);
    unsigned long long other_5 = _shfl_xor_2;
    best_3 = ((other_5 > best_3) ? other_5 : best_3);
    unsigned long long _shfl_xor_3 = __shfl_xor_sync(0xFFFFFFFF, best_3, 2);
    unsigned long long other_6 = _shfl_xor_3;
    best_3 = ((other_6 > best_3) ? other_6 : best_3);
    unsigned long long _shfl_xor_4 = __shfl_xor_sync(0xFFFFFFFF, best_3, 1);
    unsigned long long other_7 = _shfl_xor_4;
    best_3 = ((other_7 > best_3) ? other_7 : best_3);
    best = best_3;
    unsigned int best_8 = z_top;
    unsigned int _shfl_xor_5 = __shfl_xor_sync(0xFFFFFFFF, best_8, 16);
    unsigned int other_9 = _shfl_xor_5;
    best_8 = ((other_9 > best_8) ? other_9 : best_8);
    unsigned int _shfl_xor_6 = __shfl_xor_sync(0xFFFFFFFF, best_8, 8);
    unsigned int other_10 = _shfl_xor_6;
    best_8 = ((other_10 > best_8) ? other_10 : best_8);
    unsigned int _shfl_xor_7 = __shfl_xor_sync(0xFFFFFFFF, best_8, 4);
    unsigned int other_11 = _shfl_xor_7;
    best_8 = ((other_11 > best_8) ? other_11 : best_8);
    unsigned int _shfl_xor_8 = __shfl_xor_sync(0xFFFFFFFF, best_8, 2);
    unsigned int other_12 = _shfl_xor_8;
    best_8 = ((other_12 > best_8) ? other_12 : best_8);
    unsigned int _shfl_xor_9 = __shfl_xor_sync(0xFFFFFFFF, best_8, 1);
    unsigned int other_13 = _shfl_xor_9;
    best_8 = ((other_13 > best_8) ? other_13 : best_8);
    z_top = best_8;
    if (lane == 0) {
        warp64[warp] = best;
        warp32[warp] = z_top;
    }
    __syncthreads();
    unsigned long long best_14 = warp64[lane];
    unsigned long long _shfl_xor_10 = __shfl_xor_sync(0xFFFFFFFF, best_14, 16);
    unsigned long long other_15 = _shfl_xor_10;
    best_14 = ((other_15 > best_14) ? other_15 : best_14);
    unsigned long long _shfl_xor_11 = __shfl_xor_sync(0xFFFFFFFF, best_14, 8);
    unsigned long long other_16 = _shfl_xor_11;
    best_14 = ((other_16 > best_14) ? other_16 : best_14);
    unsigned long long _shfl_xor_12 = __shfl_xor_sync(0xFFFFFFFF, best_14, 4);
    unsigned long long other_17 = _shfl_xor_12;
    best_14 = ((other_17 > best_14) ? other_17 : best_14);
    unsigned long long _shfl_xor_13 = __shfl_xor_sync(0xFFFFFFFF, best_14, 2);
    unsigned long long other_18 = _shfl_xor_13;
    best_14 = ((other_18 > best_14) ? other_18 : best_14);
    unsigned long long _shfl_xor_14 = __shfl_xor_sync(0xFFFFFFFF, best_14, 1);
    unsigned long long other_19 = _shfl_xor_14;
    best_14 = ((other_19 > best_14) ? other_19 : best_14);
    unsigned long long local_key = best_14;
    unsigned int best_20 = warp32[lane];
    unsigned int _shfl_xor_15 = __shfl_xor_sync(0xFFFFFFFF, best_20, 16);
    unsigned int other_21 = _shfl_xor_15;
    best_20 = ((other_21 > best_20) ? other_21 : best_20);
    unsigned int _shfl_xor_16 = __shfl_xor_sync(0xFFFFFFFF, best_20, 8);
    unsigned int other_22 = _shfl_xor_16;
    best_20 = ((other_22 > best_20) ? other_22 : best_20);
    unsigned int _shfl_xor_17 = __shfl_xor_sync(0xFFFFFFFF, best_20, 4);
    unsigned int other_23 = _shfl_xor_17;
    best_20 = ((other_23 > best_20) ? other_23 : best_20);
    unsigned int _shfl_xor_18 = __shfl_xor_sync(0xFFFFFFFF, best_20, 2);
    unsigned int other_24 = _shfl_xor_18;
    best_20 = ((other_24 > best_20) ? other_24 : best_20);
    unsigned int _shfl_xor_19 = __shfl_xor_sync(0xFFFFFFFF, best_20, 1);
    unsigned int other_25 = _shfl_xor_19;
    best_20 = ((other_25 > best_20) ? other_25 : best_20);
    z_top = best_20;
    __syncthreads();
    if (tid < 16) {
        unsigned long long base = peers[0];
        if (tid == 1) {
            base = peers[1];
        }
        if (tid == 2) {
            base = peers[2];
        }
        if (tid == 3) {
            base = peers[3];
        }
        if (tid == 4) {
            base = peers[4];
        }
        if (tid == 5) {
            base = peers[5];
        }
        if (tid == 6) {
            base = peers[6];
        }
        if (tid == 7) {
            base = peers[7];
        }
        if (tid == 8) {
            base = peers[8];
        }
        if (tid == 9) {
            base = peers[9];
        }
        if (tid == 10) {
            base = peers[10];
        }
        if (tid == 11) {
            base = peers[11];
        }
        if (tid == 12) {
            base = peers[12];
        }
        if (tid == 13) {
            base = peers[13];
        }
        if (tid == 14) {
            base = peers[14];
        }
        if (tid == 15) {
            base = peers[15];
        }
        peer_smem[tid] = base;
    }
    if (tid == 0) {
        s32[14] = tag;
        s32[15] = (unsigned int)parity;
        s32[16] = top_p_bits;
    }
    __syncthreads();
    unsigned long long own = peer_smem[peer_rank];
    if (sampled == 0) {
        if (warp == 0) {
            if (lane < 16) {
                unsigned int typed = s32[15];
                int value_16 = (int)typed;
                unsigned long long base_1 = peer_smem[lane];
                unsigned int value_0 = s32[14];
                unsigned long long word = (unsigned long long)value_0 << 32 | (unsigned long long)(unsigned int)local_key;
                reinterpret_cast<volatile unsigned long long*>(base_1 + (unsigned long long)(((value_16 * 4 + row) * 16 + peer_rank) * 520 + 6) * 8)[0] = word;
                unsigned int typed_1 = s32[15];
                int value_2_1 = (int)typed_1;
                unsigned long long base_3 = peer_smem[lane];
                unsigned int value_4_1 = s32[14];
                unsigned long long word_5 = (unsigned long long)value_4_1 << 32 | (unsigned long long)(unsigned int)(local_key >> 32);
                reinterpret_cast<volatile unsigned long long*>(base_3 + (unsigned long long)(((value_2_1 * 4 + row) * 16 + peer_rank) * 520 + 7) * 8)[0] = word_5;
            }
            unsigned long long source_key = 0;
            if (lane < 16) {
                unsigned int typed_2 = s32[15];
                int value_17 = (int)typed_2;
                unsigned long long address = own + (unsigned long long)(((value_17 * 4 + row) * 16 + lane) * 520 + 6) * 8;
                unsigned int value_0_1 = s32[14];
                unsigned int expected = value_0_1;
                unsigned long long polled = 0;
                for (int _poll = 0; _poll < 1; _poll += 0) {
                    unsigned long long word_1 = reinterpret_cast<volatile unsigned long long*>(address)[0];
                    polled = word_1;
                    if ((unsigned int)(polled >> 32) == expected) {
                        break;
                    }
                }
                unsigned int payload = (unsigned int)polled;
                unsigned int low = payload;
                unsigned int typed_1_1 = s32[15];
                int value_2_2 = (int)typed_1_1;
                unsigned long long address_3 = own + (unsigned long long)(((value_2_2 * 4 + row) * 16 + lane) * 520 + 7) * 8;
                unsigned int value_4_2 = s32[14];
                unsigned int expected_5 = value_4_2;
                unsigned long long polled_6 = 0;
                for (int _poll_1 = 0; _poll_1 < 1; _poll_1 += 0) {
                    unsigned long long word_2 = reinterpret_cast<volatile unsigned long long*>(address_3)[0];
                    polled_6 = word_2;
                    if ((unsigned int)(polled_6 >> 32) == expected_5) {
                        break;
                    }
                }
                unsigned int payload_7 = (unsigned int)polled_6;
                unsigned int high = payload_7;
                source_key = (unsigned long long)low | (unsigned long long)high << 32;
            }
            unsigned long long best_0 = source_key;
            unsigned long long _shfl_xor_20 = __shfl_xor_sync(0xFFFFFFFF, best_0, 16);
            unsigned long long other_1 = _shfl_xor_20;
            best_0 = ((other_1 > best_0) ? other_1 : best_0);
            unsigned long long _shfl_xor_21 = __shfl_xor_sync(0xFFFFFFFF, best_0, 8);
            unsigned long long other_2 = _shfl_xor_21;
            best_0 = ((other_2 > best_0) ? other_2 : best_0);
            unsigned long long _shfl_xor_22 = __shfl_xor_sync(0xFFFFFFFF, best_0, 4);
            unsigned long long other_3 = _shfl_xor_22;
            best_0 = ((other_3 > best_0) ? other_3 : best_0);
            unsigned long long _shfl_xor_23 = __shfl_xor_sync(0xFFFFFFFF, best_0, 2);
            unsigned long long other_8 = _shfl_xor_23;
            best_0 = ((other_8 > best_0) ? other_8 : best_0);
            unsigned long long _shfl_xor_24 = __shfl_xor_sync(0xFFFFFFFF, best_0, 1);
            unsigned long long other_14 = _shfl_xor_24;
            best_0 = ((other_14 > best_0) ? other_14 : best_0);
            unsigned long long winner = best_0;
            int token = (int)(262143 - ((unsigned int)winner & 262143));
            int argmax = token;
            if (tid == 0) {
                int base_index = row * ((0) ? 48 : 8);
                RowStats[base_index] = argmax;
                RowStats[base_index + 1] = argmax;
                RowStats[base_index + 2] = argmax;
                RowStats[base_index + 3] = 0;
                RowStats[base_index + 4] = 1;
                RowStats[base_index + 5] = (int)(supported == 0) * 4;
                RowStats[base_index + 6] = 0;
                RowStats[base_index + 7] = 0;
            }
        }
    }
    if (sampled != 0) {
        if (tid < 256) {
            hist_count[tid] = 0;
        }
        if (tid == 0) {
            s32[2] = 0;
            s32[20] = 0;
            s32[17] = 255;
            s32[18] = 0;
            s32[19] = 0;
            s32[21] = 0;
        }
        __syncthreads();
        unsigned int local_max = z_top;
        unsigned int bits = ((local_max >> 31 != 0) ? local_max ^ 2147483648u : ~local_max);
        float value_18 = __uint_as_float(bits);
        float m_local = value_18;
        unsigned long long mass_local = 0;
        #pragma unroll 1
        for (int j = 0; j < 13; j++) {
            int column = j * 1024 + tid;
            int c_a = column;
            int bin_a = 255;
            if (c_a < 12504) {
                float z_a = smem_v5[c_a];
                float _exp_0 = expf(z_a - m_local);
                float weight = _exp_0;
                float scaled = weight * 1099511627776.0f;
                unsigned long long mass = 0;
                if (weight > 0.0f) {
                    mass = (unsigned long long)scaled;
                }
                mass_local = mass_local + mass;
                float scaled_0 = (z_a - m_local) * -8.0f;
                int bin_ = 255;
                if (scaled_0 < 255.0f) {
                    bin_ = (int)scaled_0;
                }
                bin_a = bin_;
            }
            unsigned int _vote_0 = __ballot_sync(0xFFFFFFFF, (int)(bin_a < 255) != 0);
            unsigned int remaining = _vote_0;
            if (remaining != 0) {
                int _ffs_0 = __ffs(remaining);
                int leader = _ffs_0 - 1;
                int _shfl_0 = __shfl_sync(0xFFFFFFFF, bin_a, leader);
                int leader_digit = _shfl_0;
                unsigned int mine = remaining >> (unsigned int)lane & 1;
                unsigned int _vote_1 = __ballot_sync(0xFFFFFFFF, mine != 0 && bin_a == leader_digit);
                unsigned int same = _vote_1;
                if (lane == leader) {
                    int _popc_0 = __popc(same);
                    atomicAdd(&hist_count[leader_digit], (unsigned int)_popc_0);
                }
                remaining = remaining & ~same;
            }
            if (remaining != 0) {
                int _ffs_1 = __ffs(remaining);
                int leader_1 = _ffs_1 - 1;
                int _shfl_1 = __shfl_sync(0xFFFFFFFF, bin_a, leader_1);
                int leader_digit_1 = _shfl_1;
                unsigned int mine_1 = remaining >> (unsigned int)lane & 1;
                unsigned int _vote_2 = __ballot_sync(0xFFFFFFFF, mine_1 != 0 && bin_a == leader_digit_1);
                unsigned int same_1 = _vote_2;
                if (lane == leader_1) {
                    int _popc_1 = __popc(same_1);
                    atomicAdd(&hist_count[leader_digit_1], (unsigned int)_popc_1);
                }
                remaining = remaining & ~same_1;
            }
            if ((remaining >> (unsigned int)lane & 1) != 0) {
                atomicAdd(&hist_count[bin_a], 1);
            }
        }
        unsigned long long total = mass_local;
        unsigned long long _shfl_xor_25 = __shfl_xor_sync(0xFFFFFFFF, total, 16);
        total = total + _shfl_xor_25;
        unsigned long long _shfl_xor_26 = __shfl_xor_sync(0xFFFFFFFF, total, 8);
        total = total + _shfl_xor_26;
        unsigned long long _shfl_xor_27 = __shfl_xor_sync(0xFFFFFFFF, total, 4);
        total = total + _shfl_xor_27;
        unsigned long long _shfl_xor_28 = __shfl_xor_sync(0xFFFFFFFF, total, 2);
        total = total + _shfl_xor_28;
        unsigned long long _shfl_xor_29 = __shfl_xor_sync(0xFFFFFFFF, total, 1);
        total = total + _shfl_xor_29;
        unsigned long long total_0 = total;
        if (lane == 0) {
            warp64[warp] = total_0;
        }
        __syncthreads();
        unsigned long long total_1 = warp64[lane];
        unsigned long long _shfl_xor_30 = __shfl_xor_sync(0xFFFFFFFF, total_1, 16);
        total_1 = total_1 + _shfl_xor_30;
        unsigned long long _shfl_xor_31 = __shfl_xor_sync(0xFFFFFFFF, total_1, 8);
        total_1 = total_1 + _shfl_xor_31;
        unsigned long long _shfl_xor_32 = __shfl_xor_sync(0xFFFFFFFF, total_1, 4);
        total_1 = total_1 + _shfl_xor_32;
        unsigned long long _shfl_xor_33 = __shfl_xor_sync(0xFFFFFFFF, total_1, 2);
        total_1 = total_1 + _shfl_xor_33;
        unsigned long long _shfl_xor_34 = __shfl_xor_sync(0xFFFFFFFF, total_1, 1);
        total_1 = total_1 + _shfl_xor_34;
        total_0 = total_1;
        __syncthreads();
        mass_local = total_0;
        if (warp == 0) {
            unsigned int need_s = 257;
            unsigned int lane_bins = 0;
            unsigned int typed_3 = hist_count[8 * lane];
            lane_bins = lane_bins + typed_3;
            unsigned int typed_0 = hist_count[8 * lane + 1];
            lane_bins = lane_bins + typed_0;
            unsigned int typed_1_2 = hist_count[8 * lane + 2];
            lane_bins = lane_bins + typed_1_2;
            unsigned int typed_2_1 = hist_count[8 * lane + 3];
            lane_bins = lane_bins + typed_2_1;
            unsigned int typed_3_1 = hist_count[8 * lane + 4];
            lane_bins = lane_bins + typed_3_1;
            unsigned int typed_4 = hist_count[8 * lane + 5];
            lane_bins = lane_bins + typed_4;
            unsigned int typed_5 = hist_count[8 * lane + 6];
            lane_bins = lane_bins + typed_5;
            unsigned int typed_6 = hist_count[8 * lane + 7];
            lane_bins = lane_bins + typed_6;
            uint32_t _warp_scan_sum_u32_0 = lane_bins;
            asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_0) : "r"(1));
            asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_0) : "r"(2));
            asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_0) : "r"(4));
            asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_0) : "r"(8));
            asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_0) : "r"(16));
            unsigned int before_s = _warp_scan_sum_u32_0 - lane_bins;
            unsigned int count_s = hist_count[8 * lane];
            if (before_s < need_s && need_s <= before_s + count_s) {
                s32[17] = (unsigned int)(8 * lane);
                s32[18] = need_s - before_s;
                s32[19] = count_s;
            }
            before_s = before_s + count_s;
            unsigned int count_s_7 = hist_count[8 * lane + 1];
            if (before_s < need_s && need_s <= before_s + count_s_7) {
                s32[17] = (unsigned int)(8 * lane + 1);
                s32[18] = need_s - before_s;
                s32[19] = count_s_7;
            }
            before_s = before_s + count_s_7;
            unsigned int count_s_8 = hist_count[8 * lane + 2];
            if (before_s < need_s && need_s <= before_s + count_s_8) {
                s32[17] = (unsigned int)(8 * lane + 2);
                s32[18] = need_s - before_s;
                s32[19] = count_s_8;
            }
            before_s = before_s + count_s_8;
            unsigned int count_s_9 = hist_count[8 * lane + 3];
            if (before_s < need_s && need_s <= before_s + count_s_9) {
                s32[17] = (unsigned int)(8 * lane + 3);
                s32[18] = need_s - before_s;
                s32[19] = count_s_9;
            }
            before_s = before_s + count_s_9;
            unsigned int count_s_10 = hist_count[8 * lane + 4];
            if (before_s < need_s && need_s <= before_s + count_s_10) {
                s32[17] = (unsigned int)(8 * lane + 4);
                s32[18] = need_s - before_s;
                s32[19] = count_s_10;
            }
            before_s = before_s + count_s_10;
            unsigned int count_s_11 = hist_count[8 * lane + 5];
            if (before_s < need_s && need_s <= before_s + count_s_11) {
                s32[17] = (unsigned int)(8 * lane + 5);
                s32[18] = need_s - before_s;
                s32[19] = count_s_11;
            }
            before_s = before_s + count_s_11;
            unsigned int count_s_12 = hist_count[8 * lane + 6];
            if (before_s < need_s && need_s <= before_s + count_s_12) {
                s32[17] = (unsigned int)(8 * lane + 6);
                s32[18] = need_s - before_s;
                s32[19] = count_s_12;
            }
            before_s = before_s + count_s_12;
            unsigned int count_s_13 = hist_count[8 * lane + 7];
            if (before_s < need_s && need_s <= before_s + count_s_13) {
                s32[17] = (unsigned int)(8 * lane + 7);
                s32[18] = need_s - before_s;
                s32[19] = count_s_13;
            }
            before_s = before_s + count_s_13;
        }
        __syncthreads();
        unsigned int typed_7 = s32[17];
        int sel_bin = (int)typed_7;
        unsigned int sel_need = s32[18];
        unsigned int sel_dup = s32[19];
        unsigned int bound_key = 0;
        if (sel_bin < 255 && sel_dup <= 256) {
            #pragma unroll 1
            for (int j_1 = 0; j_1 < 13; j_1++) {
                int column_1 = j_1 * 1024 + tid;
                int c_b = column_1;
                int bin_b = 255;
                unsigned int key_b = 0;
                if (c_b < 12504) {
                    float z_b = smem_v5[c_b];
                    unsigned int raw_16 = __as_u32(z_b);
                    unsigned int key_17 = ((raw_16 >> 31 != 0) ? ~raw_16 : raw_16 | 2147483648u);
                    key_b = key_17;
                    float scaled_1 = (z_b - m_local) * -8.0f;
                    int bin__1 = 255;
                    if (scaled_1 < 255.0f) {
                        bin__1 = (int)scaled_1;
                    }
                    bin_b = bin__1;
                }
                unsigned int token_1 = (unsigned int)(vocab_offset + c_b);
                unsigned int _vote_3 = __ballot_sync(0xFFFFFFFF, (int)(bin_b < sel_bin) != 0);
                unsigned int ballot_a = _vote_3;
                unsigned int base_a = 0;
                if (lane == 0 && ballot_a != 0) {
                    int _popc_2 = __popc(ballot_a);
                    uint32_t _shared_atomic_old_0;
                    asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_0) : "r"(static_cast<uint32_t>((s32_addr + 4 * (2)))), "r"(static_cast<uint32_t>((unsigned int)_popc_2)) : "memory");
                    base_a = _shared_atomic_old_0;
                }
                unsigned int _shfl_2 = __shfl_sync(0xFFFFFFFF, base_a, 0);
                base_a = _shfl_2;
                if ((int)(bin_b < sel_bin) != 0) {
                    unsigned int below_a = (1 << (unsigned int)lane) - 1;
                    int _popc_3 = __popc(ballot_a & below_a);
                    unsigned int slot_a = base_a + (unsigned int)_popc_3;
                    ckey[slot_a] = key_b;
                    cid[slot_a] = token_1;
                }
                unsigned int token_0 = (unsigned int)(vocab_offset + c_b);
                unsigned int _vote_4 = __ballot_sync(0xFFFFFFFF, (int)(bin_b == sel_bin) != 0);
                unsigned int ballot_a_1 = _vote_4;
                unsigned int base_a_2 = 0;
                if (lane == 0 && ballot_a_1 != 0) {
                    int _popc_4 = __popc(ballot_a_1);
                    uint32_t _shared_atomic_old_1;
                    asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_1) : "r"(static_cast<uint32_t>((s32_addr + 4 * (20)))), "r"(static_cast<uint32_t>((unsigned int)_popc_4)) : "memory");
                    base_a_2 = _shared_atomic_old_1;
                }
                unsigned int _shfl_3 = __shfl_sync(0xFFFFFFFF, base_a_2, 0);
                base_a_2 = _shfl_3;
                if ((int)(bin_b == sel_bin) != 0) {
                    unsigned int below_a_1 = (1 << (unsigned int)lane) - 1;
                    int _popc_5 = __popc(ballot_a_1 & below_a_1);
                    unsigned int slot_a_1 = base_a_2 + (unsigned int)_popc_5;
                    mkey[slot_a_1] = key_b;
                    mid[slot_a_1] = token_0;
                }
            }
            __syncthreads();
            if (tid < (int)sel_dup) {
                unsigned int mine_2 = mkey[tid];
                unsigned int greater = 0;
                unsigned int at_least = 0;
                for (int t = 0; t < sel_dup; t++) {
                    unsigned int listed = mkey[t];
                    greater = greater + (unsigned int)(listed > mine_2);
                    at_least = at_least + (unsigned int)(listed >= mine_2);
                }
                if (greater < sel_need && sel_need <= at_least) {
                    s32[21] = mine_2;
                }
            }
            __syncthreads();
            bound_key = s32[21];
            int near = 0;
            unsigned int near_key = 0;
            unsigned int near_id = 0;
            if (tid < (int)sel_dup) {
                near_key = mkey[tid];
                near_id = mid[tid];
                near = (int)(near_key > bound_key);
            }
            unsigned int _vote_5 = __ballot_sync(0xFFFFFFFF, near != 0);
            unsigned int ballot_a_2 = _vote_5;
            unsigned int base_a_1 = 0;
            if (lane == 0 && ballot_a_2 != 0) {
                int _popc_6 = __popc(ballot_a_2);
                uint32_t _shared_atomic_old_2;
                asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_2) : "r"(static_cast<uint32_t>((s32_addr + 4 * (2)))), "r"(static_cast<uint32_t>((unsigned int)_popc_6)) : "memory");
                base_a_1 = _shared_atomic_old_2;
            }
            unsigned int _shfl_4 = __shfl_sync(0xFFFFFFFF, base_a_1, 0);
            base_a_1 = _shfl_4;
            if (near != 0) {
                unsigned int below_a_2 = (1 << (unsigned int)lane) - 1;
                int _popc_7 = __popc(ballot_a_2 & below_a_2);
                unsigned int slot_a_2 = base_a_1 + (unsigned int)_popc_7;
                ckey[slot_a_2] = near_key;
                cid[slot_a_2] = near_id;
            }
        } else {
            unsigned int prefix = 0;
            unsigned int need = 257;
            if (tid < 256) {
                hist_count[tid] = 0;
            }
            __syncthreads();
            #pragma unroll 1
            for (int j_2 = 0; j_2 < 13; j_2++) {
                int column_2 = j_2 * 1024 + tid;
                int c_sel = column_2;
                unsigned int key_e = 0;
                if (c_sel < 12504) {
                    float typed_0_1 = smem_v5[c_sel];
                    unsigned int raw_17 = __as_u32(typed_0_1);
                    unsigned int key_18 = ((raw_17 >> 31 != 0) ? ~raw_17 : raw_17 | 2147483648u);
                    key_e = key_18;
                }
                int hit_e = (int)(c_sel < 12504 && (key_e & 0) == prefix);
                unsigned int _vote_6 = __ballot_sync(0xFFFFFFFF, hit_e != 0);
                unsigned int remaining_1 = _vote_6;
                if (remaining_1 != 0) {
                    int _ffs_2 = __ffs(remaining_1);
                    int leader_2 = _ffs_2 - 1;
                    int _shfl_5 = __shfl_sync(0xFFFFFFFF, (int)(key_e >> 24 & 255), leader_2);
                    int leader_digit_2 = _shfl_5;
                    unsigned int mine_3 = remaining_1 >> (unsigned int)lane & 1;
                    unsigned int _vote_7 = __ballot_sync(0xFFFFFFFF, mine_3 != 0 && (int)(key_e >> 24 & 255) == leader_digit_2);
                    unsigned int same_2 = _vote_7;
                    if (lane == leader_2) {
                        int _popc_8 = __popc(same_2);
                        atomicAdd(&hist_count[leader_digit_2], (unsigned int)_popc_8);
                    }
                    remaining_1 = remaining_1 & ~same_2;
                }
                if (remaining_1 != 0) {
                    int _ffs_3 = __ffs(remaining_1);
                    int leader_3 = _ffs_3 - 1;
                    int _shfl_6 = __shfl_sync(0xFFFFFFFF, (int)(key_e >> 24 & 255), leader_3);
                    int leader_digit_3 = _shfl_6;
                    unsigned int mine_4 = remaining_1 >> (unsigned int)lane & 1;
                    unsigned int _vote_8 = __ballot_sync(0xFFFFFFFF, mine_4 != 0 && (int)(key_e >> 24 & 255) == leader_digit_3);
                    unsigned int same_3 = _vote_8;
                    if (lane == leader_3) {
                        int _popc_9 = __popc(same_3);
                        atomicAdd(&hist_count[leader_digit_3], (unsigned int)_popc_9);
                    }
                    remaining_1 = remaining_1 & ~same_3;
                }
                if ((remaining_1 >> (unsigned int)lane & 1) != 0) {
                    atomicAdd(&hist_count[(int)(key_e >> 24 & 255)], 1);
                }
            }
            __syncthreads();
            if (warp == 0) {
                unsigned int lane_total = 0;
                unsigned int typed_0_2 = hist_count[255 - 8 * lane];
                lane_total = lane_total + typed_0_2;
                unsigned int typed_1_3 = hist_count[255 - 8 * lane - 1];
                lane_total = lane_total + typed_1_3;
                unsigned int typed_2_2 = hist_count[255 - 8 * lane - 2];
                lane_total = lane_total + typed_2_2;
                unsigned int typed_3_2 = hist_count[255 - 8 * lane - 3];
                lane_total = lane_total + typed_3_2;
                unsigned int typed_4_1 = hist_count[255 - 8 * lane - 4];
                lane_total = lane_total + typed_4_1;
                unsigned int typed_5_1 = hist_count[255 - 8 * lane - 5];
                lane_total = lane_total + typed_5_1;
                unsigned int typed_6_1 = hist_count[255 - 8 * lane - 6];
                lane_total = lane_total + typed_6_1;
                unsigned int typed_7_1 = hist_count[255 - 8 * lane - 7];
                lane_total = lane_total + typed_7_1;
                uint32_t _warp_scan_sum_u32_1 = lane_total;
                asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_1) : "r"(1));
                asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_1) : "r"(2));
                asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_1) : "r"(4));
                asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_1) : "r"(8));
                asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_1) : "r"(16));
                unsigned int above = _warp_scan_sum_u32_1 - lane_total;
                unsigned int count_j = hist_count[255 - 8 * lane];
                if (above < need && need <= above + count_j) {
                    s32[0] = (unsigned int)(255 - 8 * lane);
                    s32[1] = need - above;
                }
                above = above + count_j;
                unsigned int count_j_8 = hist_count[255 - 8 * lane - 1];
                if (above < need && need <= above + count_j_8) {
                    s32[0] = (unsigned int)(255 - 8 * lane - 1);
                    s32[1] = need - above;
                }
                above = above + count_j_8;
                unsigned int count_j_9 = hist_count[255 - 8 * lane - 2];
                if (above < need && need <= above + count_j_9) {
                    s32[0] = (unsigned int)(255 - 8 * lane - 2);
                    s32[1] = need - above;
                }
                above = above + count_j_9;
                unsigned int count_j_10 = hist_count[255 - 8 * lane - 3];
                if (above < need && need <= above + count_j_10) {
                    s32[0] = (unsigned int)(255 - 8 * lane - 3);
                    s32[1] = need - above;
                }
                above = above + count_j_10;
                unsigned int count_j_11 = hist_count[255 - 8 * lane - 4];
                if (above < need && need <= above + count_j_11) {
                    s32[0] = (unsigned int)(255 - 8 * lane - 4);
                    s32[1] = need - above;
                }
                above = above + count_j_11;
                unsigned int count_j_12 = hist_count[255 - 8 * lane - 5];
                if (above < need && need <= above + count_j_12) {
                    s32[0] = (unsigned int)(255 - 8 * lane - 5);
                    s32[1] = need - above;
                }
                above = above + count_j_12;
                unsigned int count_j_13 = hist_count[255 - 8 * lane - 6];
                if (above < need && need <= above + count_j_13) {
                    s32[0] = (unsigned int)(255 - 8 * lane - 6);
                    s32[1] = need - above;
                }
                above = above + count_j_13;
                unsigned int count_j_14 = hist_count[255 - 8 * lane - 7];
                if (above < need && need <= above + count_j_14) {
                    s32[0] = (unsigned int)(255 - 8 * lane - 7);
                    s32[1] = need - above;
                }
                above = above + count_j_14;
            }
            __syncthreads();
            unsigned int typed_0_3 = s32[0];
            prefix = prefix | typed_0_3 << 24;
            need = s32[1];
            __syncthreads();
            if (tid < 256) {
                hist_count[tid] = 0;
            }
            __syncthreads();
            #pragma unroll 1
            for (int j_3 = 0; j_3 < 13; j_3++) {
                int column_3 = j_3 * 1024 + tid;
                int c_sel_1 = column_3;
                unsigned int key_e_1 = 0;
                if (c_sel_1 < 12504) {
                    float typed_1_4 = smem_v5[c_sel_1];
                    unsigned int raw_18 = __as_u32(typed_1_4);
                    unsigned int key_19 = ((raw_18 >> 31 != 0) ? ~raw_18 : raw_18 | 2147483648u);
                    key_e_1 = key_19;
                }
                int hit_e_1 = (int)(c_sel_1 < 12504 && (key_e_1 & 4278190080u) == prefix);
                unsigned int _vote_9 = __ballot_sync(0xFFFFFFFF, hit_e_1 != 0);
                unsigned int remaining_2 = _vote_9;
                if (remaining_2 != 0) {
                    int _ffs_4 = __ffs(remaining_2);
                    int leader_4 = _ffs_4 - 1;
                    int _shfl_7 = __shfl_sync(0xFFFFFFFF, (int)(key_e_1 >> 16 & 255), leader_4);
                    int leader_digit_4 = _shfl_7;
                    unsigned int mine_5 = remaining_2 >> (unsigned int)lane & 1;
                    unsigned int _vote_10 = __ballot_sync(0xFFFFFFFF, mine_5 != 0 && (int)(key_e_1 >> 16 & 255) == leader_digit_4);
                    unsigned int same_4 = _vote_10;
                    if (lane == leader_4) {
                        int _popc_10 = __popc(same_4);
                        atomicAdd(&hist_count[leader_digit_4], (unsigned int)_popc_10);
                    }
                    remaining_2 = remaining_2 & ~same_4;
                }
                if (remaining_2 != 0) {
                    int _ffs_5 = __ffs(remaining_2);
                    int leader_5 = _ffs_5 - 1;
                    int _shfl_8 = __shfl_sync(0xFFFFFFFF, (int)(key_e_1 >> 16 & 255), leader_5);
                    int leader_digit_5 = _shfl_8;
                    unsigned int mine_6 = remaining_2 >> (unsigned int)lane & 1;
                    unsigned int _vote_11 = __ballot_sync(0xFFFFFFFF, mine_6 != 0 && (int)(key_e_1 >> 16 & 255) == leader_digit_5);
                    unsigned int same_5 = _vote_11;
                    if (lane == leader_5) {
                        int _popc_11 = __popc(same_5);
                        atomicAdd(&hist_count[leader_digit_5], (unsigned int)_popc_11);
                    }
                    remaining_2 = remaining_2 & ~same_5;
                }
                if ((remaining_2 >> (unsigned int)lane & 1) != 0) {
                    atomicAdd(&hist_count[(int)(key_e_1 >> 16 & 255)], 1);
                }
            }
            __syncthreads();
            if (warp == 0) {
                unsigned int lane_total_1 = 0;
                unsigned int typed_1_5 = hist_count[255 - 8 * lane];
                lane_total_1 = lane_total_1 + typed_1_5;
                unsigned int typed_2_3 = hist_count[255 - 8 * lane - 1];
                lane_total_1 = lane_total_1 + typed_2_3;
                unsigned int typed_3_3 = hist_count[255 - 8 * lane - 2];
                lane_total_1 = lane_total_1 + typed_3_3;
                unsigned int typed_4_2 = hist_count[255 - 8 * lane - 3];
                lane_total_1 = lane_total_1 + typed_4_2;
                unsigned int typed_5_2 = hist_count[255 - 8 * lane - 4];
                lane_total_1 = lane_total_1 + typed_5_2;
                unsigned int typed_6_2 = hist_count[255 - 8 * lane - 5];
                lane_total_1 = lane_total_1 + typed_6_2;
                unsigned int typed_7_2 = hist_count[255 - 8 * lane - 6];
                lane_total_1 = lane_total_1 + typed_7_2;
                unsigned int typed_8 = hist_count[255 - 8 * lane - 7];
                lane_total_1 = lane_total_1 + typed_8;
                uint32_t _warp_scan_sum_u32_2 = lane_total_1;
                asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_2) : "r"(1));
                asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_2) : "r"(2));
                asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_2) : "r"(4));
                asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_2) : "r"(8));
                asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_2) : "r"(16));
                unsigned int above_1 = _warp_scan_sum_u32_2 - lane_total_1;
                unsigned int count_j_1 = hist_count[255 - 8 * lane];
                if (above_1 < need && need <= above_1 + count_j_1) {
                    s32[0] = (unsigned int)(255 - 8 * lane);
                    s32[1] = need - above_1;
                }
                above_1 = above_1 + count_j_1;
                unsigned int count_j_9_1 = hist_count[255 - 8 * lane - 1];
                if (above_1 < need && need <= above_1 + count_j_9_1) {
                    s32[0] = (unsigned int)(255 - 8 * lane - 1);
                    s32[1] = need - above_1;
                }
                above_1 = above_1 + count_j_9_1;
                unsigned int count_j_10_1 = hist_count[255 - 8 * lane - 2];
                if (above_1 < need && need <= above_1 + count_j_10_1) {
                    s32[0] = (unsigned int)(255 - 8 * lane - 2);
                    s32[1] = need - above_1;
                }
                above_1 = above_1 + count_j_10_1;
                unsigned int count_j_11_1 = hist_count[255 - 8 * lane - 3];
                if (above_1 < need && need <= above_1 + count_j_11_1) {
                    s32[0] = (unsigned int)(255 - 8 * lane - 3);
                    s32[1] = need - above_1;
                }
                above_1 = above_1 + count_j_11_1;
                unsigned int count_j_12_1 = hist_count[255 - 8 * lane - 4];
                if (above_1 < need && need <= above_1 + count_j_12_1) {
                    s32[0] = (unsigned int)(255 - 8 * lane - 4);
                    s32[1] = need - above_1;
                }
                above_1 = above_1 + count_j_12_1;
                unsigned int count_j_13_1 = hist_count[255 - 8 * lane - 5];
                if (above_1 < need && need <= above_1 + count_j_13_1) {
                    s32[0] = (unsigned int)(255 - 8 * lane - 5);
                    s32[1] = need - above_1;
                }
                above_1 = above_1 + count_j_13_1;
                unsigned int count_j_14_1 = hist_count[255 - 8 * lane - 6];
                if (above_1 < need && need <= above_1 + count_j_14_1) {
                    s32[0] = (unsigned int)(255 - 8 * lane - 6);
                    s32[1] = need - above_1;
                }
                above_1 = above_1 + count_j_14_1;
                unsigned int count_j_15 = hist_count[255 - 8 * lane - 7];
                if (above_1 < need && need <= above_1 + count_j_15) {
                    s32[0] = (unsigned int)(255 - 8 * lane - 7);
                    s32[1] = need - above_1;
                }
                above_1 = above_1 + count_j_15;
            }
            __syncthreads();
            unsigned int typed_1_6 = s32[0];
            prefix = prefix | typed_1_6 << 16;
            need = s32[1];
            __syncthreads();
            if (tid < 256) {
                hist_count[tid] = 0;
            }
            __syncthreads();
            #pragma unroll 1
            for (int j_4 = 0; j_4 < 13; j_4++) {
                int column_4 = j_4 * 1024 + tid;
                int c_sel_2 = column_4;
                unsigned int key_e_2 = 0;
                if (c_sel_2 < 12504) {
                    float typed_2_4 = smem_v5[c_sel_2];
                    unsigned int raw_19 = __as_u32(typed_2_4);
                    unsigned int key_20 = ((raw_19 >> 31 != 0) ? ~raw_19 : raw_19 | 2147483648u);
                    key_e_2 = key_20;
                }
                int hit_e_2 = (int)(c_sel_2 < 12504 && (key_e_2 & 4294901760u) == prefix);
                unsigned int _vote_12 = __ballot_sync(0xFFFFFFFF, hit_e_2 != 0);
                unsigned int remaining_3 = _vote_12;
                if (remaining_3 != 0) {
                    int _ffs_6 = __ffs(remaining_3);
                    int leader_6 = _ffs_6 - 1;
                    int _shfl_9 = __shfl_sync(0xFFFFFFFF, (int)(key_e_2 >> 8 & 255), leader_6);
                    int leader_digit_6 = _shfl_9;
                    unsigned int mine_7 = remaining_3 >> (unsigned int)lane & 1;
                    unsigned int _vote_13 = __ballot_sync(0xFFFFFFFF, mine_7 != 0 && (int)(key_e_2 >> 8 & 255) == leader_digit_6);
                    unsigned int same_6 = _vote_13;
                    if (lane == leader_6) {
                        int _popc_12 = __popc(same_6);
                        atomicAdd(&hist_count[leader_digit_6], (unsigned int)_popc_12);
                    }
                    remaining_3 = remaining_3 & ~same_6;
                }
                if (remaining_3 != 0) {
                    int _ffs_7 = __ffs(remaining_3);
                    int leader_7 = _ffs_7 - 1;
                    int _shfl_10 = __shfl_sync(0xFFFFFFFF, (int)(key_e_2 >> 8 & 255), leader_7);
                    int leader_digit_7 = _shfl_10;
                    unsigned int mine_8 = remaining_3 >> (unsigned int)lane & 1;
                    unsigned int _vote_14 = __ballot_sync(0xFFFFFFFF, mine_8 != 0 && (int)(key_e_2 >> 8 & 255) == leader_digit_7);
                    unsigned int same_7 = _vote_14;
                    if (lane == leader_7) {
                        int _popc_13 = __popc(same_7);
                        atomicAdd(&hist_count[leader_digit_7], (unsigned int)_popc_13);
                    }
                    remaining_3 = remaining_3 & ~same_7;
                }
                if ((remaining_3 >> (unsigned int)lane & 1) != 0) {
                    atomicAdd(&hist_count[(int)(key_e_2 >> 8 & 255)], 1);
                }
            }
            __syncthreads();
            if (warp == 0) {
                unsigned int lane_total_2 = 0;
                unsigned int typed_2_5 = hist_count[255 - 8 * lane];
                lane_total_2 = lane_total_2 + typed_2_5;
                unsigned int typed_3_4 = hist_count[255 - 8 * lane - 1];
                lane_total_2 = lane_total_2 + typed_3_4;
                unsigned int typed_4_3 = hist_count[255 - 8 * lane - 2];
                lane_total_2 = lane_total_2 + typed_4_3;
                unsigned int typed_5_3 = hist_count[255 - 8 * lane - 3];
                lane_total_2 = lane_total_2 + typed_5_3;
                unsigned int typed_6_3 = hist_count[255 - 8 * lane - 4];
                lane_total_2 = lane_total_2 + typed_6_3;
                unsigned int typed_7_3 = hist_count[255 - 8 * lane - 5];
                lane_total_2 = lane_total_2 + typed_7_3;
                unsigned int typed_8_1 = hist_count[255 - 8 * lane - 6];
                lane_total_2 = lane_total_2 + typed_8_1;
                unsigned int typed_9 = hist_count[255 - 8 * lane - 7];
                lane_total_2 = lane_total_2 + typed_9;
                uint32_t _warp_scan_sum_u32_3 = lane_total_2;
                asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_3) : "r"(1));
                asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_3) : "r"(2));
                asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_3) : "r"(4));
                asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_3) : "r"(8));
                asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_3) : "r"(16));
                unsigned int above_2 = _warp_scan_sum_u32_3 - lane_total_2;
                unsigned int count_j_2 = hist_count[255 - 8 * lane];
                if (above_2 < need && need <= above_2 + count_j_2) {
                    s32[0] = (unsigned int)(255 - 8 * lane);
                    s32[1] = need - above_2;
                }
                above_2 = above_2 + count_j_2;
                unsigned int count_j_10_2 = hist_count[255 - 8 * lane - 1];
                if (above_2 < need && need <= above_2 + count_j_10_2) {
                    s32[0] = (unsigned int)(255 - 8 * lane - 1);
                    s32[1] = need - above_2;
                }
                above_2 = above_2 + count_j_10_2;
                unsigned int count_j_11_2 = hist_count[255 - 8 * lane - 2];
                if (above_2 < need && need <= above_2 + count_j_11_2) {
                    s32[0] = (unsigned int)(255 - 8 * lane - 2);
                    s32[1] = need - above_2;
                }
                above_2 = above_2 + count_j_11_2;
                unsigned int count_j_12_2 = hist_count[255 - 8 * lane - 3];
                if (above_2 < need && need <= above_2 + count_j_12_2) {
                    s32[0] = (unsigned int)(255 - 8 * lane - 3);
                    s32[1] = need - above_2;
                }
                above_2 = above_2 + count_j_12_2;
                unsigned int count_j_13_2 = hist_count[255 - 8 * lane - 4];
                if (above_2 < need && need <= above_2 + count_j_13_2) {
                    s32[0] = (unsigned int)(255 - 8 * lane - 4);
                    s32[1] = need - above_2;
                }
                above_2 = above_2 + count_j_13_2;
                unsigned int count_j_14_2 = hist_count[255 - 8 * lane - 5];
                if (above_2 < need && need <= above_2 + count_j_14_2) {
                    s32[0] = (unsigned int)(255 - 8 * lane - 5);
                    s32[1] = need - above_2;
                }
                above_2 = above_2 + count_j_14_2;
                unsigned int count_j_15_1 = hist_count[255 - 8 * lane - 6];
                if (above_2 < need && need <= above_2 + count_j_15_1) {
                    s32[0] = (unsigned int)(255 - 8 * lane - 6);
                    s32[1] = need - above_2;
                }
                above_2 = above_2 + count_j_15_1;
                unsigned int count_j_16 = hist_count[255 - 8 * lane - 7];
                if (above_2 < need && need <= above_2 + count_j_16) {
                    s32[0] = (unsigned int)(255 - 8 * lane - 7);
                    s32[1] = need - above_2;
                }
                above_2 = above_2 + count_j_16;
            }
            __syncthreads();
            unsigned int typed_2_6 = s32[0];
            prefix = prefix | typed_2_6 << 8;
            need = s32[1];
            __syncthreads();
            if (tid < 256) {
                hist_count[tid] = 0;
            }
            __syncthreads();
            #pragma unroll 1
            for (int j_5 = 0; j_5 < 13; j_5++) {
                int column_5 = j_5 * 1024 + tid;
                int c_sel_3 = column_5;
                unsigned int key_e_3 = 0;
                if (c_sel_3 < 12504) {
                    float typed_3_5 = smem_v5[c_sel_3];
                    unsigned int raw_20 = __as_u32(typed_3_5);
                    unsigned int key_21 = ((raw_20 >> 31 != 0) ? ~raw_20 : raw_20 | 2147483648u);
                    key_e_3 = key_21;
                }
                int hit_e_3 = (int)(c_sel_3 < 12504 && (key_e_3 & 4294967040u) == prefix);
                unsigned int _vote_15 = __ballot_sync(0xFFFFFFFF, hit_e_3 != 0);
                unsigned int remaining_4 = _vote_15;
                if (remaining_4 != 0) {
                    int _ffs_8 = __ffs(remaining_4);
                    int leader_8 = _ffs_8 - 1;
                    int _shfl_11 = __shfl_sync(0xFFFFFFFF, (int)(key_e_3 & 255), leader_8);
                    int leader_digit_8 = _shfl_11;
                    unsigned int mine_9 = remaining_4 >> (unsigned int)lane & 1;
                    unsigned int _vote_16 = __ballot_sync(0xFFFFFFFF, mine_9 != 0 && (int)(key_e_3 & 255) == leader_digit_8);
                    unsigned int same_8 = _vote_16;
                    if (lane == leader_8) {
                        int _popc_14 = __popc(same_8);
                        atomicAdd(&hist_count[leader_digit_8], (unsigned int)_popc_14);
                    }
                    remaining_4 = remaining_4 & ~same_8;
                }
                if (remaining_4 != 0) {
                    int _ffs_9 = __ffs(remaining_4);
                    int leader_9 = _ffs_9 - 1;
                    int _shfl_12 = __shfl_sync(0xFFFFFFFF, (int)(key_e_3 & 255), leader_9);
                    int leader_digit_9 = _shfl_12;
                    unsigned int mine_10 = remaining_4 >> (unsigned int)lane & 1;
                    unsigned int _vote_17 = __ballot_sync(0xFFFFFFFF, mine_10 != 0 && (int)(key_e_3 & 255) == leader_digit_9);
                    unsigned int same_9 = _vote_17;
                    if (lane == leader_9) {
                        int _popc_15 = __popc(same_9);
                        atomicAdd(&hist_count[leader_digit_9], (unsigned int)_popc_15);
                    }
                    remaining_4 = remaining_4 & ~same_9;
                }
                if ((remaining_4 >> (unsigned int)lane & 1) != 0) {
                    atomicAdd(&hist_count[(int)(key_e_3 & 255)], 1);
                }
            }
            __syncthreads();
            if (warp == 0) {
                unsigned int lane_total_3 = 0;
                unsigned int typed_3_6 = hist_count[255 - 8 * lane];
                lane_total_3 = lane_total_3 + typed_3_6;
                unsigned int typed_4_4 = hist_count[255 - 8 * lane - 1];
                lane_total_3 = lane_total_3 + typed_4_4;
                unsigned int typed_5_4 = hist_count[255 - 8 * lane - 2];
                lane_total_3 = lane_total_3 + typed_5_4;
                unsigned int typed_6_4 = hist_count[255 - 8 * lane - 3];
                lane_total_3 = lane_total_3 + typed_6_4;
                unsigned int typed_7_4 = hist_count[255 - 8 * lane - 4];
                lane_total_3 = lane_total_3 + typed_7_4;
                unsigned int typed_8_2 = hist_count[255 - 8 * lane - 5];
                lane_total_3 = lane_total_3 + typed_8_2;
                unsigned int typed_9_1 = hist_count[255 - 8 * lane - 6];
                lane_total_3 = lane_total_3 + typed_9_1;
                unsigned int typed_10 = hist_count[255 - 8 * lane - 7];
                lane_total_3 = lane_total_3 + typed_10;
                uint32_t _warp_scan_sum_u32_4 = lane_total_3;
                asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_4) : "r"(1));
                asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_4) : "r"(2));
                asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_4) : "r"(4));
                asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_4) : "r"(8));
                asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_4) : "r"(16));
                unsigned int above_3 = _warp_scan_sum_u32_4 - lane_total_3;
                unsigned int count_j_3 = hist_count[255 - 8 * lane];
                if (above_3 < need && need <= above_3 + count_j_3) {
                    s32[0] = (unsigned int)(255 - 8 * lane);
                    s32[1] = need - above_3;
                }
                above_3 = above_3 + count_j_3;
                unsigned int count_j_11_3 = hist_count[255 - 8 * lane - 1];
                if (above_3 < need && need <= above_3 + count_j_11_3) {
                    s32[0] = (unsigned int)(255 - 8 * lane - 1);
                    s32[1] = need - above_3;
                }
                above_3 = above_3 + count_j_11_3;
                unsigned int count_j_12_3 = hist_count[255 - 8 * lane - 2];
                if (above_3 < need && need <= above_3 + count_j_12_3) {
                    s32[0] = (unsigned int)(255 - 8 * lane - 2);
                    s32[1] = need - above_3;
                }
                above_3 = above_3 + count_j_12_3;
                unsigned int count_j_13_3 = hist_count[255 - 8 * lane - 3];
                if (above_3 < need && need <= above_3 + count_j_13_3) {
                    s32[0] = (unsigned int)(255 - 8 * lane - 3);
                    s32[1] = need - above_3;
                }
                above_3 = above_3 + count_j_13_3;
                unsigned int count_j_14_3 = hist_count[255 - 8 * lane - 4];
                if (above_3 < need && need <= above_3 + count_j_14_3) {
                    s32[0] = (unsigned int)(255 - 8 * lane - 4);
                    s32[1] = need - above_3;
                }
                above_3 = above_3 + count_j_14_3;
                unsigned int count_j_15_2 = hist_count[255 - 8 * lane - 5];
                if (above_3 < need && need <= above_3 + count_j_15_2) {
                    s32[0] = (unsigned int)(255 - 8 * lane - 5);
                    s32[1] = need - above_3;
                }
                above_3 = above_3 + count_j_15_2;
                unsigned int count_j_16_1 = hist_count[255 - 8 * lane - 6];
                if (above_3 < need && need <= above_3 + count_j_16_1) {
                    s32[0] = (unsigned int)(255 - 8 * lane - 6);
                    s32[1] = need - above_3;
                }
                above_3 = above_3 + count_j_16_1;
                unsigned int count_j_17 = hist_count[255 - 8 * lane - 7];
                if (above_3 < need && need <= above_3 + count_j_17) {
                    s32[0] = (unsigned int)(255 - 8 * lane - 7);
                    s32[1] = need - above_3;
                }
                above_3 = above_3 + count_j_17;
            }
            __syncthreads();
            unsigned int typed_3_7 = s32[0];
            prefix = prefix | typed_3_7;
            need = s32[1];
            __syncthreads();
            bound_key = prefix;
            if (tid == 0) {
                s32[2] = 0;
            }
            __syncthreads();
            #pragma unroll 1
            for (int j_6 = 0; j_6 < 13; j_6++) {
                int column_6 = j_6 * 1024 + tid;
                int c_take = column_6;
                int take = 0;
                unsigned int take_key = 0;
                if (c_take < 12504) {
                    float typed_4_5 = smem_v5[c_take];
                    unsigned int raw_21 = __as_u32(typed_4_5);
                    unsigned int key_22 = ((raw_21 >> 31 != 0) ? ~raw_21 : raw_21 | 2147483648u);
                    take_key = key_22;
                    take = (int)(take_key > bound_key);
                }
                unsigned int _vote_18 = __ballot_sync(0xFFFFFFFF, take != 0);
                unsigned int ballot = _vote_18;
                unsigned int base_slot = 0;
                if (lane == 0 && ballot != 0) {
                    int _popc_16 = __popc(ballot);
                    uint32_t _shared_atomic_old_3;
                    asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_3) : "r"(static_cast<uint32_t>((s32_addr + 4 * (2)))), "r"(static_cast<uint32_t>((unsigned int)_popc_16)) : "memory");
                    base_slot = _shared_atomic_old_3;
                }
                unsigned int _shfl_13 = __shfl_sync(0xFFFFFFFF, base_slot, 0);
                base_slot = _shfl_13;
                if (take != 0) {
                    unsigned int below = (1 << (unsigned int)lane) - 1;
                    int _popc_17 = __popc(ballot & below);
                    unsigned int slot = base_slot + (unsigned int)_popc_17;
                    ckey[slot] = take_key;
                    unsigned int token_2 = (unsigned int)(vocab_offset + c_take);
                    cid[slot] = token_2;
                }
            }
        }
        if (tid == 0) {
            unsigned int draft_key = 0;
            if (has_draft != 0) {
                int local_draft = draft - vocab_offset;
                if (local_draft >= 0 && local_draft < 12504) {
                    uint32_t _relaxed_ld_6;
                    asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_relaxed_ld_6) : "l"(reinterpret_cast<unsigned int*>(Logits + (row * 12512 + local_draft))) : "memory");
                    float drafted = __uint_as_float(_relaxed_ld_6);
                    __nv_bfloat16 _cvt_bf16_16 = __float2bfloat16(drafted);
                    float _cvt_f32_16 = __bfloat162float(_cvt_bf16_16);
                    drafted = _cvt_f32_16;
                    if (temperature_bits != 1065353216) {
                        float _fdiv_full_16;
                        asm volatile("div.full.f32 %0, %1, %2;" : "=f"(_fdiv_full_16) : "f"(drafted), "f"(temperature));
                        drafted = _fdiv_full_16;
                    }
                    unsigned int raw_22 = __as_u32(drafted);
                    unsigned int key_23 = ((raw_22 >> 31 != 0) ? ~raw_22 : raw_22 | 2147483648u);
                    draft_key = key_23;
                }
            }
            s32[11] = draft_key;
        }
        __syncthreads();
        unsigned int count = s32[2];
        #pragma unroll 1
        for (int r = 0; r < 9; r++) {
            int flat = tid + r * 1024;
            if (flat < 8320) {
                int target = flat / 520;
                int word_3 = flat % 520;
                if (word_3 < 8 + 2 * (int)count) {
                    unsigned int payload_1 = 0;
                    if (word_3 == 0) {
                        payload_1 = local_max;
                    }
                    if (word_3 == 1) {
                        payload_1 = (unsigned int)mass_local;
                    }
                    if (word_3 == 2) {
                        payload_1 = (unsigned int)(mass_local >> 32);
                    }
                    if (word_3 == 3) {
                        payload_1 = bound_key;
                    }
                    if (word_3 == 4) {
                        payload_1 = count;
                    }
                    if (word_3 == 5) {
                        payload_1 = s32[11];
                    }
                    if (word_3 == 6) {
                        payload_1 = (unsigned int)local_key;
                    }
                    if (word_3 == 7) {
                        payload_1 = (unsigned int)(local_key >> 32);
                    }
                    if (word_3 >= 8) {
                        int entry = (word_3 - 8) / 2;
                        unsigned int entry_key = ckey[entry];
                        unsigned int entry_id = cid[entry];
                        payload_1 = (((word_3 - 8) % 2 == 0) ? entry_key : entry_id);
                    }
                    unsigned int typed_0_4 = s32[15];
                    int value_1_1 = (int)typed_0_4;
                    unsigned long long base_2 = peer_smem[target];
                    unsigned int value_2_3 = s32[14];
                    unsigned long long word_3_1 = (unsigned long long)value_2_3 << 32 | (unsigned long long)payload_1;
                    reinterpret_cast<volatile unsigned long long*>(base_2 + (unsigned long long)(((value_1_1 * 4 + row) * 16 + peer_rank) * 520 + word_3) * 8)[0] = word_3_1;
                }
            }
        }
        #pragma unroll 1
        for (int r_1 = 0; r_1 < 1; r_1++) {
            int flat_h = tid + r_1 * 1024;
            if (flat_h < 128) {
                unsigned int typed_0_5 = s32[15];
                int value_1_2 = (int)typed_0_5;
                unsigned long long address_1 = own + (unsigned long long)(((value_1_2 * 4 + row) * 16 + flat_h / 8) * 520 + flat_h % 8) * 8;
                unsigned int value_2_4 = s32[14];
                unsigned int expected_1 = value_2_4;
                unsigned long long polled_1 = 0;
                for (int _poll_2 = 0; _poll_2 < 1; _poll_2 += 0) {
                    unsigned long long word_4 = reinterpret_cast<volatile unsigned long long*>(address_1)[0];
                    polled_1 = word_4;
                    if ((unsigned int)(polled_1 >> 32) == expected_1) {
                        break;
                    }
                }
                unsigned int payload_2 = (unsigned int)polled_1;
                hdr[flat_h] = payload_2;
            }
        }
        __syncthreads();
        #pragma unroll 1
        for (int r_2 = 0; r_2 < 8; r_2++) {
            int flat_e = tid + r_2 * 1024;
            int source_e = flat_e / 512;
            int word_e = flat_e % 512;
            unsigned int typed_0_6 = hdr[source_e * 8 + 4];
            if (word_e < 2 * (int)typed_0_6) {
                unsigned int typed_1_7 = s32[15];
                int value_2_5 = (int)typed_1_7;
                unsigned long long address_2 = own + (unsigned long long)(((value_2_5 * 4 + row) * 16 + source_e) * 520 + (8 + word_e)) * 8;
                unsigned int value_3_1 = s32[14];
                unsigned int expected_2 = value_3_1;
                unsigned long long polled_2 = 0;
                for (int _poll_3 = 0; _poll_3 < 1; _poll_3 += 0) {
                    unsigned long long word_6 = reinterpret_cast<volatile unsigned long long*>(address_2)[0];
                    polled_2 = word_6;
                    if ((unsigned int)(polled_2 >> 32) == expected_2) {
                        break;
                    }
                }
                unsigned int payload_3 = (unsigned int)polled_2;
                unsigned int received = payload_3;
                int slot_e = source_e * 256 + word_e / 2;
                if (word_e % 2 == 0) {
                    mkey[slot_e] = received;
                } else {
                    mid[slot_e] = received;
                }
            }
        }
        __syncthreads();
        if (warp == 0) {
            unsigned int lane_m = 0;
            unsigned int lane_b = 0;
            unsigned long long lane_k = 0;
            if (lane < 16) {
                lane_m = hdr[lane * 8];
                lane_b = hdr[lane * 8 + 3];
                unsigned int typed_0_7 = hdr[lane * 8 + 6];
                unsigned int typed_1_8 = hdr[lane * 8 + 7];
                lane_k = (unsigned long long)typed_0_7 | (unsigned long long)typed_1_8 << 32;
            }
            unsigned int best_0_1 = lane_m;
            unsigned int _shfl_xor_35 = __shfl_xor_sync(0xFFFFFFFF, best_0_1, 16);
            unsigned int other_1_1 = _shfl_xor_35;
            best_0_1 = ((other_1_1 > best_0_1) ? other_1_1 : best_0_1);
            unsigned int _shfl_xor_36 = __shfl_xor_sync(0xFFFFFFFF, best_0_1, 8);
            unsigned int other_2_1 = _shfl_xor_36;
            best_0_1 = ((other_2_1 > best_0_1) ? other_2_1 : best_0_1);
            unsigned int _shfl_xor_37 = __shfl_xor_sync(0xFFFFFFFF, best_0_1, 4);
            unsigned int other_3_1 = _shfl_xor_37;
            best_0_1 = ((other_3_1 > best_0_1) ? other_3_1 : best_0_1);
            unsigned int _shfl_xor_38 = __shfl_xor_sync(0xFFFFFFFF, best_0_1, 2);
            unsigned int other_8_1 = _shfl_xor_38;
            best_0_1 = ((other_8_1 > best_0_1) ? other_8_1 : best_0_1);
            unsigned int _shfl_xor_39 = __shfl_xor_sync(0xFFFFFFFF, best_0_1, 1);
            unsigned int other_14_1 = _shfl_xor_39;
            best_0_1 = ((other_14_1 > best_0_1) ? other_14_1 : best_0_1);
            unsigned int top_m = best_0_1;
            unsigned int best_15 = lane_b;
            unsigned int _shfl_xor_40 = __shfl_xor_sync(0xFFFFFFFF, best_15, 16);
            unsigned int other_20 = _shfl_xor_40;
            best_15 = ((other_20 > best_15) ? other_20 : best_15);
            unsigned int _shfl_xor_41 = __shfl_xor_sync(0xFFFFFFFF, best_15, 8);
            unsigned int other_26 = _shfl_xor_41;
            best_15 = ((other_26 > best_15) ? other_26 : best_15);
            unsigned int _shfl_xor_42 = __shfl_xor_sync(0xFFFFFFFF, best_15, 4);
            unsigned int other_27 = _shfl_xor_42;
            best_15 = ((other_27 > best_15) ? other_27 : best_15);
            unsigned int _shfl_xor_43 = __shfl_xor_sync(0xFFFFFFFF, best_15, 2);
            unsigned int other_28 = _shfl_xor_43;
            best_15 = ((other_28 > best_15) ? other_28 : best_15);
            unsigned int _shfl_xor_44 = __shfl_xor_sync(0xFFFFFFFF, best_15, 1);
            unsigned int other_29 = _shfl_xor_44;
            best_15 = ((other_29 > best_15) ? other_29 : best_15);
            unsigned int top_b = best_15;
            unsigned long long best_30 = lane_k;
            unsigned long long _shfl_xor_45 = __shfl_xor_sync(0xFFFFFFFF, best_30, 16);
            unsigned long long other_31 = _shfl_xor_45;
            best_30 = ((other_31 > best_30) ? other_31 : best_30);
            unsigned long long _shfl_xor_46 = __shfl_xor_sync(0xFFFFFFFF, best_30, 8);
            unsigned long long other_32 = _shfl_xor_46;
            best_30 = ((other_32 > best_30) ? other_32 : best_30);
            unsigned long long _shfl_xor_47 = __shfl_xor_sync(0xFFFFFFFF, best_30, 4);
            unsigned long long other_33 = _shfl_xor_47;
            best_30 = ((other_33 > best_30) ? other_33 : best_30);
            unsigned long long _shfl_xor_48 = __shfl_xor_sync(0xFFFFFFFF, best_30, 2);
            unsigned long long other_34 = _shfl_xor_48;
            best_30 = ((other_34 > best_30) ? other_34 : best_30);
            unsigned long long _shfl_xor_49 = __shfl_xor_sync(0xFFFFFFFF, best_30, 1);
            unsigned long long other_35 = _shfl_xor_49;
            best_30 = ((other_35 > best_30) ? other_35 : best_30);
            unsigned long long top_k_key = best_30;
            if (lane == 0) {
                unsigned int bits_0 = ((top_m >> 31 != 0) ? top_m ^ 2147483648u : ~top_m);
                float value_1_3 = __uint_as_float(bits_0);
                float big_m = value_1_3;
                float z_total = 0.0f;
                unsigned int typed_2_7 = hdr[1];
                unsigned int typed_3_8 = hdr[2];
                unsigned long long source_mass = (unsigned long long)typed_2_7 | (unsigned long long)typed_3_8 << 32;
                unsigned int typed_4_6 = hdr[0];
                unsigned int bits_5 = ((typed_4_6 >> 31 != 0) ? typed_4_6 ^ 2147483648u : ~typed_4_6);
                float value_6_1 = __uint_as_float(bits_5);
                float _exp_1 = expf(value_6_1 - big_m);
                float scale = _exp_1;
                float _fma_0 = __fmaf_rn((float)source_mass, scale, z_total);
                z_total = _fma_0;
                unsigned int typed_7_5 = hdr[9];
                unsigned int typed_8_3 = hdr[10];
                unsigned long long source_mass_9 = (unsigned long long)typed_7_5 | (unsigned long long)typed_8_3 << 32;
                unsigned int typed_10_1 = hdr[8];
                unsigned int bits_11 = ((typed_10_1 >> 31 != 0) ? typed_10_1 ^ 2147483648u : ~typed_10_1);
                float value_12_1 = __uint_as_float(bits_11);
                float _exp_2 = expf(value_12_1 - big_m);
                float scale_13 = _exp_2;
                float _fma_1 = __fmaf_rn((float)source_mass_9, scale_13, z_total);
                z_total = _fma_1;
                unsigned int typed_14 = hdr[17];
                unsigned int typed_15 = hdr[18];
                unsigned long long source_mass_16 = (unsigned long long)typed_14 | (unsigned long long)typed_15 << 32;
                unsigned int typed_17 = hdr[16];
                unsigned int bits_18 = ((typed_17 >> 31 != 0) ? typed_17 ^ 2147483648u : ~typed_17);
                float value_19 = __uint_as_float(bits_18);
                float _exp_3 = expf(value_19 - big_m);
                float scale_20 = _exp_3;
                float _fma_2 = __fmaf_rn((float)source_mass_16, scale_20, z_total);
                z_total = _fma_2;
                unsigned int typed_21 = hdr[25];
                unsigned int typed_22 = hdr[26];
                unsigned long long source_mass_23 = (unsigned long long)typed_21 | (unsigned long long)typed_22 << 32;
                unsigned int typed_24 = hdr[24];
                unsigned int bits_25 = ((typed_24 >> 31 != 0) ? typed_24 ^ 2147483648u : ~typed_24);
                float value_26 = __uint_as_float(bits_25);
                float _exp_4 = expf(value_26 - big_m);
                float scale_27 = _exp_4;
                float _fma_3 = __fmaf_rn((float)source_mass_23, scale_27, z_total);
                z_total = _fma_3;
                unsigned int typed_28 = hdr[33];
                unsigned int typed_29 = hdr[34];
                unsigned long long source_mass_30 = (unsigned long long)typed_28 | (unsigned long long)typed_29 << 32;
                unsigned int typed_31 = hdr[32];
                unsigned int bits_32 = ((typed_31 >> 31 != 0) ? typed_31 ^ 2147483648u : ~typed_31);
                float value_33 = __uint_as_float(bits_32);
                float _exp_5 = expf(value_33 - big_m);
                float scale_34 = _exp_5;
                float _fma_4 = __fmaf_rn((float)source_mass_30, scale_34, z_total);
                z_total = _fma_4;
                unsigned int typed_35 = hdr[41];
                unsigned int typed_36 = hdr[42];
                unsigned long long source_mass_37 = (unsigned long long)typed_35 | (unsigned long long)typed_36 << 32;
                unsigned int typed_38 = hdr[40];
                unsigned int bits_39 = ((typed_38 >> 31 != 0) ? typed_38 ^ 2147483648u : ~typed_38);
                float value_40 = __uint_as_float(bits_39);
                float _exp_6 = expf(value_40 - big_m);
                float scale_41 = _exp_6;
                float _fma_5 = __fmaf_rn((float)source_mass_37, scale_41, z_total);
                z_total = _fma_5;
                unsigned int typed_42 = hdr[49];
                unsigned int typed_43 = hdr[50];
                unsigned long long source_mass_44 = (unsigned long long)typed_42 | (unsigned long long)typed_43 << 32;
                unsigned int typed_45 = hdr[48];
                unsigned int bits_46 = ((typed_45 >> 31 != 0) ? typed_45 ^ 2147483648u : ~typed_45);
                float value_47 = __uint_as_float(bits_46);
                float _exp_7 = expf(value_47 - big_m);
                float scale_48 = _exp_7;
                float _fma_6 = __fmaf_rn((float)source_mass_44, scale_48, z_total);
                z_total = _fma_6;
                unsigned int typed_49 = hdr[57];
                unsigned int typed_50 = hdr[58];
                unsigned long long source_mass_51 = (unsigned long long)typed_49 | (unsigned long long)typed_50 << 32;
                unsigned int typed_52 = hdr[56];
                unsigned int bits_53 = ((typed_52 >> 31 != 0) ? typed_52 ^ 2147483648u : ~typed_52);
                float value_54 = __uint_as_float(bits_53);
                float _exp_8 = expf(value_54 - big_m);
                float scale_55 = _exp_8;
                float _fma_7 = __fmaf_rn((float)source_mass_51, scale_55, z_total);
                z_total = _fma_7;
                unsigned int typed_56 = hdr[65];
                unsigned int typed_57 = hdr[66];
                unsigned long long source_mass_58 = (unsigned long long)typed_56 | (unsigned long long)typed_57 << 32;
                unsigned int typed_59 = hdr[64];
                unsigned int bits_60 = ((typed_59 >> 31 != 0) ? typed_59 ^ 2147483648u : ~typed_59);
                float value_61 = __uint_as_float(bits_60);
                float _exp_9 = expf(value_61 - big_m);
                float scale_62 = _exp_9;
                float _fma_8 = __fmaf_rn((float)source_mass_58, scale_62, z_total);
                z_total = _fma_8;
                unsigned int typed_63 = hdr[73];
                unsigned int typed_64 = hdr[74];
                unsigned long long source_mass_65 = (unsigned long long)typed_63 | (unsigned long long)typed_64 << 32;
                unsigned int typed_66 = hdr[72];
                unsigned int bits_67 = ((typed_66 >> 31 != 0) ? typed_66 ^ 2147483648u : ~typed_66);
                float value_68 = __uint_as_float(bits_67);
                float _exp_10 = expf(value_68 - big_m);
                float scale_69 = _exp_10;
                float _fma_9 = __fmaf_rn((float)source_mass_65, scale_69, z_total);
                z_total = _fma_9;
                unsigned int typed_70 = hdr[81];
                unsigned int typed_71 = hdr[82];
                unsigned long long source_mass_72 = (unsigned long long)typed_70 | (unsigned long long)typed_71 << 32;
                unsigned int typed_73 = hdr[80];
                unsigned int bits_74 = ((typed_73 >> 31 != 0) ? typed_73 ^ 2147483648u : ~typed_73);
                float value_75 = __uint_as_float(bits_74);
                float _exp_11 = expf(value_75 - big_m);
                float scale_76 = _exp_11;
                float _fma_10 = __fmaf_rn((float)source_mass_72, scale_76, z_total);
                z_total = _fma_10;
                unsigned int typed_77 = hdr[89];
                unsigned int typed_78 = hdr[90];
                unsigned long long source_mass_79 = (unsigned long long)typed_77 | (unsigned long long)typed_78 << 32;
                unsigned int typed_80 = hdr[88];
                unsigned int bits_81 = ((typed_80 >> 31 != 0) ? typed_80 ^ 2147483648u : ~typed_80);
                float value_82 = __uint_as_float(bits_81);
                float _exp_12 = expf(value_82 - big_m);
                float scale_83 = _exp_12;
                float _fma_11 = __fmaf_rn((float)source_mass_79, scale_83, z_total);
                z_total = _fma_11;
                unsigned int typed_84 = hdr[97];
                unsigned int typed_85 = hdr[98];
                unsigned long long source_mass_86 = (unsigned long long)typed_84 | (unsigned long long)typed_85 << 32;
                unsigned int typed_87 = hdr[96];
                unsigned int bits_88 = ((typed_87 >> 31 != 0) ? typed_87 ^ 2147483648u : ~typed_87);
                float value_89 = __uint_as_float(bits_88);
                float _exp_13 = expf(value_89 - big_m);
                float scale_90 = _exp_13;
                float _fma_12 = __fmaf_rn((float)source_mass_86, scale_90, z_total);
                z_total = _fma_12;
                unsigned int typed_91 = hdr[105];
                unsigned int typed_92 = hdr[106];
                unsigned long long source_mass_93 = (unsigned long long)typed_91 | (unsigned long long)typed_92 << 32;
                unsigned int typed_94 = hdr[104];
                unsigned int bits_95 = ((typed_94 >> 31 != 0) ? typed_94 ^ 2147483648u : ~typed_94);
                float value_96 = __uint_as_float(bits_95);
                float _exp_14 = expf(value_96 - big_m);
                float scale_97 = _exp_14;
                float _fma_13 = __fmaf_rn((float)source_mass_93, scale_97, z_total);
                z_total = _fma_13;
                unsigned int typed_98 = hdr[113];
                unsigned int typed_99 = hdr[114];
                unsigned long long source_mass_100 = (unsigned long long)typed_98 | (unsigned long long)typed_99 << 32;
                unsigned int typed_101 = hdr[112];
                unsigned int bits_102 = ((typed_101 >> 31 != 0) ? typed_101 ^ 2147483648u : ~typed_101);
                float value_103 = __uint_as_float(bits_102);
                float _exp_15 = expf(value_103 - big_m);
                float scale_104 = _exp_15;
                float _fma_14 = __fmaf_rn((float)source_mass_100, scale_104, z_total);
                z_total = _fma_14;
                unsigned int typed_105 = hdr[121];
                unsigned int typed_106 = hdr[122];
                unsigned long long source_mass_107 = (unsigned long long)typed_105 | (unsigned long long)typed_106 << 32;
                unsigned int typed_108 = hdr[120];
                unsigned int bits_109 = ((typed_108 >> 31 != 0) ? typed_108 ^ 2147483648u : ~typed_108);
                float value_110 = __uint_as_float(bits_109);
                float _exp_16 = expf(value_110 - big_m);
                float scale_111 = _exp_16;
                float _fma_15 = __fmaf_rn((float)source_mass_107, scale_111, z_total);
                z_total = _fma_15;
                unsigned int typed_112 = s32[16];
                float product = __uint_as_float(typed_112) * z_total;
                unsigned long long threshold = (unsigned long long)product;
                if (threshold == 0) {
                    threshold = 1;
                }
                s32[8] = top_m;
                s32[9] = top_b;
                s32[10] = __as_u32(z_total);
                s64[2] = threshold;
                s64[4] = top_k_key;
                int owner = draft / 12504;
                unsigned int zd = 0;
                if (has_draft != 0) {
                    zd = hdr[owner * 8 + 5];
                }
                s32[11] = zd;
            }
        }
        __syncthreads();
        unsigned int typed_2_8 = s32[8];
        unsigned int bits_3 = ((typed_2_8 >> 31 != 0) ? typed_2_8 ^ 2147483648u : ~typed_2_8);
        float value_4_3 = __uint_as_float(bits_3);
        float big_m_all = value_4_3;
        unsigned int bound_all = s32[9];
        unsigned int typed_5_5 = s32[10];
        float z_sum = __uint_as_float(typed_5_5);
        unsigned long long thr = s64[2];
        unsigned long long typed_6_5 = s64[4];
        int token_3 = (int)(262143 - ((unsigned int)typed_6_5 & 262143));
        int argmax_1 = token_3;
        unsigned int typed_7_6 = s32[11];
        unsigned int bits_8 = ((typed_7_6 >> 31 != 0) ? typed_7_6 ^ 2147483648u : ~typed_7_6);
        float value_9_1 = __uint_as_float(bits_8);
        float _exp_17 = expf(value_9_1 - big_m_all);
        float weight_1 = _exp_17;
        float scaled_2 = weight_1 * 1099511627776.0f;
        unsigned long long mass_1 = 0;
        if (weight_1 > 0.0f) {
            mass_1 = (unsigned long long)scaled_2;
        }
        unsigned long long draft_mass = mass_1;
        unsigned long long cand_total = 0;
        unsigned int total_candidates = 0;
        unsigned int typed_10_2 = hdr[4];
        total_candidates = total_candidates + typed_10_2;
        unsigned int typed_11 = hdr[12];
        total_candidates = total_candidates + typed_11;
        unsigned int typed_12 = hdr[20];
        total_candidates = total_candidates + typed_12;
        unsigned int typed_13 = hdr[28];
        total_candidates = total_candidates + typed_13;
        unsigned int typed_14_1 = hdr[36];
        total_candidates = total_candidates + typed_14_1;
        unsigned int typed_15_1 = hdr[44];
        total_candidates = total_candidates + typed_15_1;
        unsigned int typed_16 = hdr[52];
        total_candidates = total_candidates + typed_16;
        unsigned int typed_17_1 = hdr[60];
        total_candidates = total_candidates + typed_17_1;
        unsigned int typed_18 = hdr[68];
        total_candidates = total_candidates + typed_18;
        unsigned int typed_19 = hdr[76];
        total_candidates = total_candidates + typed_19;
        unsigned int typed_20 = hdr[84];
        total_candidates = total_candidates + typed_20;
        unsigned int typed_21_1 = hdr[92];
        total_candidates = total_candidates + typed_21_1;
        unsigned int typed_22_1 = hdr[100];
        total_candidates = total_candidates + typed_22_1;
        unsigned int typed_23 = hdr[108];
        total_candidates = total_candidates + typed_23;
        unsigned int typed_24_1 = hdr[116];
        total_candidates = total_candidates + typed_24_1;
        unsigned int typed_25 = hdr[124];
        total_candidates = total_candidates + typed_25;
        int path = 2;
        unsigned int cut_key = 0;
        unsigned long long cut_above = 0;
        unsigned int cut_count_above = 0;
        unsigned int cut_dup = 0;
        unsigned int cut_keep = 0;
        unsigned long long cut_weight = 0;
        unsigned int typed_26 = s32[16];
        float top_p_now = __uint_as_float(typed_26);
        if (top_p_now < 1.0f) {
            path = 1;
            if (total_candidates > 0) {
                int decided = 0;
                int state_g = 0;
                unsigned long long below_g = 4294967296;
                unsigned long long above_g = 0;
                unsigned int count_above_g = 0;
                unsigned int key_g = 0;
                unsigned int dup_g = 0;
                unsigned long long weight_g = 0;
                int buffer_g = 0;
                int walked_g = 0;
                for (int _group = 0; _group < 16; _group++) {
                    unsigned int group_key = 0;
                    unsigned int group_count = 0;
                    int slot_g = tid;
                    if (slot_g < 4096) {
                        unsigned int typed_0_8 = hdr[slot_g / 256 * 8 + 4];
                        if (slot_g % 256 < (int)typed_0_8) {
                            unsigned int key_q = mkey[slot_g];
                            if (below_g > (unsigned long long)key_q) {
                                group_count = ((key_q == group_key) ? group_count + 1 : group_count);
                                group_count = ((key_q > group_key) ? 1 : group_count);
                                group_key = ((key_q > group_key) ? key_q : group_key);
                            }
                        }
                    }
                    int slot_g_0 = tid + 1024;
                    if (slot_g_0 < 4096) {
                        unsigned int typed_0_9 = hdr[slot_g_0 / 256 * 8 + 4];
                        if (slot_g_0 % 256 < (int)typed_0_9) {
                            unsigned int key_q_1 = mkey[slot_g_0];
                            if (below_g > (unsigned long long)key_q_1) {
                                group_count = ((key_q_1 == group_key) ? group_count + 1 : group_count);
                                group_count = ((key_q_1 > group_key) ? 1 : group_count);
                                group_key = ((key_q_1 > group_key) ? key_q_1 : group_key);
                            }
                        }
                    }
                    int slot_g_1 = tid + 2048;
                    if (slot_g_1 < 4096) {
                        unsigned int typed_0_10 = hdr[slot_g_1 / 256 * 8 + 4];
                        if (slot_g_1 % 256 < (int)typed_0_10) {
                            unsigned int key_q_2 = mkey[slot_g_1];
                            if (below_g > (unsigned long long)key_q_2) {
                                group_count = ((key_q_2 == group_key) ? group_count + 1 : group_count);
                                group_count = ((key_q_2 > group_key) ? 1 : group_count);
                                group_key = ((key_q_2 > group_key) ? key_q_2 : group_key);
                            }
                        }
                    }
                    int slot_g_2 = tid + 3072;
                    if (slot_g_2 < 4096) {
                        unsigned int typed_0_11 = hdr[slot_g_2 / 256 * 8 + 4];
                        if (slot_g_2 % 256 < (int)typed_0_11) {
                            unsigned int key_q_3 = mkey[slot_g_2];
                            if (below_g > (unsigned long long)key_q_3) {
                                group_count = ((key_q_3 == group_key) ? group_count + 1 : group_count);
                                group_count = ((key_q_3 > group_key) ? 1 : group_count);
                                group_key = ((key_q_3 > group_key) ? key_q_3 : group_key);
                            }
                        }
                    }
                    unsigned int best_key = group_key;
                    unsigned int best_count = group_count;
                    unsigned int _shfl_xor_50 = __shfl_xor_sync(0xFFFFFFFF, best_key, 16);
                    unsigned int other_key = _shfl_xor_50;
                    unsigned int _shfl_xor_51 = __shfl_xor_sync(0xFFFFFFFF, best_count, 16);
                    unsigned int other_count = _shfl_xor_51;
                    unsigned int merged = ((other_key == best_key) ? best_count + other_count : best_count);
                    best_count = ((other_key > best_key) ? other_count : merged);
                    best_key = ((other_key > best_key) ? other_key : best_key);
                    unsigned int _shfl_xor_52 = __shfl_xor_sync(0xFFFFFFFF, best_key, 8);
                    unsigned int other_key_3 = _shfl_xor_52;
                    unsigned int _shfl_xor_53 = __shfl_xor_sync(0xFFFFFFFF, best_count, 8);
                    unsigned int other_count_4 = _shfl_xor_53;
                    unsigned int merged_5 = ((other_key_3 == best_key) ? best_count + other_count_4 : best_count);
                    best_count = ((other_key_3 > best_key) ? other_count_4 : merged_5);
                    best_key = ((other_key_3 > best_key) ? other_key_3 : best_key);
                    unsigned int _shfl_xor_54 = __shfl_xor_sync(0xFFFFFFFF, best_key, 4);
                    unsigned int other_key_6 = _shfl_xor_54;
                    unsigned int _shfl_xor_55 = __shfl_xor_sync(0xFFFFFFFF, best_count, 4);
                    unsigned int other_count_7 = _shfl_xor_55;
                    unsigned int merged_8 = ((other_key_6 == best_key) ? best_count + other_count_7 : best_count);
                    best_count = ((other_key_6 > best_key) ? other_count_7 : merged_8);
                    best_key = ((other_key_6 > best_key) ? other_key_6 : best_key);
                    unsigned int _shfl_xor_56 = __shfl_xor_sync(0xFFFFFFFF, best_key, 2);
                    unsigned int other_key_9 = _shfl_xor_56;
                    unsigned int _shfl_xor_57 = __shfl_xor_sync(0xFFFFFFFF, best_count, 2);
                    unsigned int other_count_10 = _shfl_xor_57;
                    unsigned int merged_11 = ((other_key_9 == best_key) ? best_count + other_count_10 : best_count);
                    best_count = ((other_key_9 > best_key) ? other_count_10 : merged_11);
                    best_key = ((other_key_9 > best_key) ? other_key_9 : best_key);
                    unsigned int _shfl_xor_58 = __shfl_xor_sync(0xFFFFFFFF, best_key, 1);
                    unsigned int other_key_12 = _shfl_xor_58;
                    unsigned int _shfl_xor_59 = __shfl_xor_sync(0xFFFFFFFF, best_count, 1);
                    unsigned int other_count_13 = _shfl_xor_59;
                    unsigned int merged_14 = ((other_key_12 == best_key) ? best_count + other_count_13 : best_count);
                    best_count = ((other_key_12 > best_key) ? other_count_13 : merged_14);
                    best_key = ((other_key_12 > best_key) ? other_key_12 : best_key);
                    group_key = best_key;
                    group_count = best_count;
                    if (lane == 0) {
                        pcount[buffer_g + warp] = group_key;
                        pcount[buffer_g + 32 + warp] = group_count;
                    }
                    __syncthreads();
                    group_key = pcount[buffer_g + lane];
                    group_count = pcount[buffer_g + 32 + lane];
                    unsigned int best_key_15 = group_key;
                    unsigned int best_count_16 = group_count;
                    unsigned int _shfl_xor_60 = __shfl_xor_sync(0xFFFFFFFF, best_key_15, 16);
                    unsigned int other_key_17 = _shfl_xor_60;
                    unsigned int _shfl_xor_61 = __shfl_xor_sync(0xFFFFFFFF, best_count_16, 16);
                    unsigned int other_count_18 = _shfl_xor_61;
                    unsigned int merged_19 = ((other_key_17 == best_key_15) ? best_count_16 + other_count_18 : best_count_16);
                    best_count_16 = ((other_key_17 > best_key_15) ? other_count_18 : merged_19);
                    best_key_15 = ((other_key_17 > best_key_15) ? other_key_17 : best_key_15);
                    unsigned int _shfl_xor_62 = __shfl_xor_sync(0xFFFFFFFF, best_key_15, 8);
                    unsigned int other_key_20 = _shfl_xor_62;
                    unsigned int _shfl_xor_63 = __shfl_xor_sync(0xFFFFFFFF, best_count_16, 8);
                    unsigned int other_count_21 = _shfl_xor_63;
                    unsigned int merged_22 = ((other_key_20 == best_key_15) ? best_count_16 + other_count_21 : best_count_16);
                    best_count_16 = ((other_key_20 > best_key_15) ? other_count_21 : merged_22);
                    best_key_15 = ((other_key_20 > best_key_15) ? other_key_20 : best_key_15);
                    unsigned int _shfl_xor_64 = __shfl_xor_sync(0xFFFFFFFF, best_key_15, 4);
                    unsigned int other_key_23 = _shfl_xor_64;
                    unsigned int _shfl_xor_65 = __shfl_xor_sync(0xFFFFFFFF, best_count_16, 4);
                    unsigned int other_count_24 = _shfl_xor_65;
                    unsigned int merged_25 = ((other_key_23 == best_key_15) ? best_count_16 + other_count_24 : best_count_16);
                    best_count_16 = ((other_key_23 > best_key_15) ? other_count_24 : merged_25);
                    best_key_15 = ((other_key_23 > best_key_15) ? other_key_23 : best_key_15);
                    unsigned int _shfl_xor_66 = __shfl_xor_sync(0xFFFFFFFF, best_key_15, 2);
                    unsigned int other_key_26 = _shfl_xor_66;
                    unsigned int _shfl_xor_67 = __shfl_xor_sync(0xFFFFFFFF, best_count_16, 2);
                    unsigned int other_count_27 = _shfl_xor_67;
                    unsigned int merged_28 = ((other_key_26 == best_key_15) ? best_count_16 + other_count_27 : best_count_16);
                    best_count_16 = ((other_key_26 > best_key_15) ? other_count_27 : merged_28);
                    best_key_15 = ((other_key_26 > best_key_15) ? other_key_26 : best_key_15);
                    unsigned int _shfl_xor_68 = __shfl_xor_sync(0xFFFFFFFF, best_key_15, 1);
                    unsigned int other_key_29 = _shfl_xor_68;
                    unsigned int _shfl_xor_69 = __shfl_xor_sync(0xFFFFFFFF, best_count_16, 1);
                    unsigned int other_count_30 = _shfl_xor_69;
                    unsigned int merged_31 = ((other_key_29 == best_key_15) ? best_count_16 + other_count_30 : best_count_16);
                    best_count_16 = ((other_key_29 > best_key_15) ? other_count_30 : merged_31);
                    best_key_15 = ((other_key_29 > best_key_15) ? other_key_29 : best_key_15);
                    group_key = best_key_15;
                    group_count = best_count_16;
                    buffer_g = 64 - buffer_g;
                    if (group_count == 0) {
                        break;
                    }
                    if (group_key <= bound_all) {
                        state_g = 2;
                        break;
                    }
                    unsigned int bits_32_1 = ((group_key >> 31 != 0) ? group_key ^ 2147483648u : ~group_key);
                    float value_33_1 = __uint_as_float(bits_32_1);
                    float _exp_18 = expf(value_33_1 - big_m_all);
                    float weight_34 = _exp_18;
                    float scaled_35 = weight_34 * 1099511627776.0f;
                    unsigned long long mass_36 = 0;
                    if (weight_34 > 0.0f) {
                        mass_36 = (unsigned long long)scaled_35;
                    }
                    unsigned long long group_weight = mass_36;
                    unsigned long long group_mass = (unsigned long long)group_count * group_weight;
                    if (thr <= above_g + group_mass) {
                        state_g = 1;
                        key_g = group_key;
                        dup_g = group_count;
                        weight_g = group_weight;
                        break;
                    }
                    above_g = above_g + group_mass;
                    count_above_g = count_above_g + group_count;
                    below_g = (unsigned long long)group_key;
                    walked_g = walked_g + 1;
                    if (walked_g == 4) {
                        unsigned long long mass_check = 0;
                        int slot_check = tid;
                        if (slot_check < 4096) {
                            unsigned int typed_0_12 = hdr[slot_check / 256 * 8 + 4];
                            if (slot_check % 256 < (int)typed_0_12) {
                                unsigned int key_check = mkey[slot_check];
                                if (key_check > bound_all) {
                                    unsigned int bits_0_1 = ((key_check >> 31 != 0) ? key_check ^ 2147483648u : ~key_check);
                                    float value_1_4 = __uint_as_float(bits_0_1);
                                    float _exp_19 = expf(value_1_4 - big_m_all);
                                    float weight_2 = _exp_19;
                                    float scaled_3 = weight_2 * 1099511627776.0f;
                                    unsigned long long mass_4 = 0;
                                    if (weight_2 > 0.0f) {
                                        mass_4 = (unsigned long long)scaled_3;
                                    }
                                    mass_check = mass_check + mass_4;
                                }
                            }
                        }
                        int slot_check_0 = tid + 1024;
                        if (slot_check_0 < 4096) {
                            unsigned int typed_0_13 = hdr[slot_check_0 / 256 * 8 + 4];
                            if (slot_check_0 % 256 < (int)typed_0_13) {
                                unsigned int key_check_1 = mkey[slot_check_0];
                                if (key_check_1 > bound_all) {
                                    unsigned int bits_0_2 = ((key_check_1 >> 31 != 0) ? key_check_1 ^ 2147483648u : ~key_check_1);
                                    float value_1_5 = __uint_as_float(bits_0_2);
                                    float _exp_20 = expf(value_1_5 - big_m_all);
                                    float weight_2_1 = _exp_20;
                                    float scaled_3_1 = weight_2_1 * 1099511627776.0f;
                                    unsigned long long mass_4_1 = 0;
                                    if (weight_2_1 > 0.0f) {
                                        mass_4_1 = (unsigned long long)scaled_3_1;
                                    }
                                    mass_check = mass_check + mass_4_1;
                                }
                            }
                        }
                        int slot_check_1 = tid + 2048;
                        if (slot_check_1 < 4096) {
                            unsigned int typed_0_14 = hdr[slot_check_1 / 256 * 8 + 4];
                            if (slot_check_1 % 256 < (int)typed_0_14) {
                                unsigned int key_check_2 = mkey[slot_check_1];
                                if (key_check_2 > bound_all) {
                                    unsigned int bits_0_3 = ((key_check_2 >> 31 != 0) ? key_check_2 ^ 2147483648u : ~key_check_2);
                                    float value_1_6 = __uint_as_float(bits_0_3);
                                    float _exp_21 = expf(value_1_6 - big_m_all);
                                    float weight_2_2 = _exp_21;
                                    float scaled_3_2 = weight_2_2 * 1099511627776.0f;
                                    unsigned long long mass_4_2 = 0;
                                    if (weight_2_2 > 0.0f) {
                                        mass_4_2 = (unsigned long long)scaled_3_2;
                                    }
                                    mass_check = mass_check + mass_4_2;
                                }
                            }
                        }
                        int slot_check_2 = tid + 3072;
                        if (slot_check_2 < 4096) {
                            unsigned int typed_0_15 = hdr[slot_check_2 / 256 * 8 + 4];
                            if (slot_check_2 % 256 < (int)typed_0_15) {
                                unsigned int key_check_3 = mkey[slot_check_2];
                                if (key_check_3 > bound_all) {
                                    unsigned int bits_0_4 = ((key_check_3 >> 31 != 0) ? key_check_3 ^ 2147483648u : ~key_check_3);
                                    float value_1_7 = __uint_as_float(bits_0_4);
                                    float _exp_22 = expf(value_1_7 - big_m_all);
                                    float weight_2_3 = _exp_22;
                                    float scaled_3_3 = weight_2_3 * 1099511627776.0f;
                                    unsigned long long mass_4_3 = 0;
                                    if (weight_2_3 > 0.0f) {
                                        mass_4_3 = (unsigned long long)scaled_3_3;
                                    }
                                    mass_check = mass_check + mass_4_3;
                                }
                            }
                        }
                        unsigned long long total_3 = mass_check;
                        unsigned long long _shfl_xor_70 = __shfl_xor_sync(0xFFFFFFFF, total_3, 16);
                        total_3 = total_3 + _shfl_xor_70;
                        unsigned long long _shfl_xor_71 = __shfl_xor_sync(0xFFFFFFFF, total_3, 8);
                        total_3 = total_3 + _shfl_xor_71;
                        unsigned long long _shfl_xor_72 = __shfl_xor_sync(0xFFFFFFFF, total_3, 4);
                        total_3 = total_3 + _shfl_xor_72;
                        unsigned long long _shfl_xor_73 = __shfl_xor_sync(0xFFFFFFFF, total_3, 2);
                        total_3 = total_3 + _shfl_xor_73;
                        unsigned long long _shfl_xor_74 = __shfl_xor_sync(0xFFFFFFFF, total_3, 1);
                        total_3 = total_3 + _shfl_xor_74;
                        unsigned long long total_4 = total_3;
                        if (lane == 0) {
                            warp64[warp] = total_4;
                        }
                        __syncthreads();
                        unsigned long long total_5 = warp64[lane];
                        unsigned long long _shfl_xor_75 = __shfl_xor_sync(0xFFFFFFFF, total_5, 16);
                        total_5 = total_5 + _shfl_xor_75;
                        unsigned long long _shfl_xor_76 = __shfl_xor_sync(0xFFFFFFFF, total_5, 8);
                        total_5 = total_5 + _shfl_xor_76;
                        unsigned long long _shfl_xor_77 = __shfl_xor_sync(0xFFFFFFFF, total_5, 4);
                        total_5 = total_5 + _shfl_xor_77;
                        unsigned long long _shfl_xor_78 = __shfl_xor_sync(0xFFFFFFFF, total_5, 2);
                        total_5 = total_5 + _shfl_xor_78;
                        unsigned long long _shfl_xor_79 = __shfl_xor_sync(0xFFFFFFFF, total_5, 1);
                        total_5 = total_5 + _shfl_xor_79;
                        total_4 = total_5;
                        __syncthreads();
                        mass_check = total_4;
                        if (mass_check < thr) {
                            state_g = 2;
                            break;
                        }
                    }
                }
                unsigned int keep_g = dup_g;
                if (weight_g != 0) {
                    unsigned long long needed_g = (thr - above_g + weight_g - 1) / weight_g;
                    if (needed_g < (unsigned long long)dup_g) {
                        keep_g = (unsigned int)needed_g;
                    }
                }
                decided = state_g;
                cut_key = key_g;
                cut_above = above_g;
                cut_count_above = count_above_g;
                cut_dup = dup_g;
                cut_keep = keep_g;
                cut_weight = weight_g;
                if (decided == 1) {
                    path = 0;
                }
                if (decided == 0) {
                    unsigned long long cand_sum = 0;
                    int slot_m = tid;
                    if (slot_m < 4096) {
                        unsigned int typed_0_16 = hdr[slot_m / 256 * 8 + 4];
                        if (slot_m % 256 < (int)typed_0_16) {
                            unsigned int typed_1_9 = mkey[slot_m];
                            unsigned int bits_2 = ((typed_1_9 >> 31 != 0) ? typed_1_9 ^ 2147483648u : ~typed_1_9);
                            float value_3_2 = __uint_as_float(bits_2);
                            float _exp_23 = expf(value_3_2 - big_m_all);
                            float weight_4 = _exp_23;
                            float scaled_5 = weight_4 * 1099511627776.0f;
                            unsigned long long mass_6 = 0;
                            if (weight_4 > 0.0f) {
                                mass_6 = (unsigned long long)scaled_5;
                            }
                            unsigned long long cand_mass = mass_6;
                            mmass[slot_m] = cand_mass;
                            cand_sum = cand_sum + cand_mass;
                        }
                    }
                    int slot_m_0 = tid + 1024;
                    if (slot_m_0 < 4096) {
                        unsigned int typed_0_17 = hdr[slot_m_0 / 256 * 8 + 4];
                        if (slot_m_0 % 256 < (int)typed_0_17) {
                            unsigned int typed_1_10 = mkey[slot_m_0];
                            unsigned int bits_2_1 = ((typed_1_10 >> 31 != 0) ? typed_1_10 ^ 2147483648u : ~typed_1_10);
                            float value_3_3 = __uint_as_float(bits_2_1);
                            float _exp_24 = expf(value_3_3 - big_m_all);
                            float weight_4_1 = _exp_24;
                            float scaled_5_1 = weight_4_1 * 1099511627776.0f;
                            unsigned long long mass_6_1 = 0;
                            if (weight_4_1 > 0.0f) {
                                mass_6_1 = (unsigned long long)scaled_5_1;
                            }
                            unsigned long long cand_mass_1 = mass_6_1;
                            mmass[slot_m_0] = cand_mass_1;
                            cand_sum = cand_sum + cand_mass_1;
                        }
                    }
                    int slot_m_1 = tid + 2048;
                    if (slot_m_1 < 4096) {
                        unsigned int typed_0_18 = hdr[slot_m_1 / 256 * 8 + 4];
                        if (slot_m_1 % 256 < (int)typed_0_18) {
                            unsigned int typed_1_11 = mkey[slot_m_1];
                            unsigned int bits_2_2 = ((typed_1_11 >> 31 != 0) ? typed_1_11 ^ 2147483648u : ~typed_1_11);
                            float value_3_4 = __uint_as_float(bits_2_2);
                            float _exp_25 = expf(value_3_4 - big_m_all);
                            float weight_4_2 = _exp_25;
                            float scaled_5_2 = weight_4_2 * 1099511627776.0f;
                            unsigned long long mass_6_2 = 0;
                            if (weight_4_2 > 0.0f) {
                                mass_6_2 = (unsigned long long)scaled_5_2;
                            }
                            unsigned long long cand_mass_2 = mass_6_2;
                            mmass[slot_m_1] = cand_mass_2;
                            cand_sum = cand_sum + cand_mass_2;
                        }
                    }
                    int slot_m_2 = tid + 3072;
                    if (slot_m_2 < 4096) {
                        unsigned int typed_0_19 = hdr[slot_m_2 / 256 * 8 + 4];
                        if (slot_m_2 % 256 < (int)typed_0_19) {
                            unsigned int typed_1_12 = mkey[slot_m_2];
                            unsigned int bits_2_3 = ((typed_1_12 >> 31 != 0) ? typed_1_12 ^ 2147483648u : ~typed_1_12);
                            float value_3_5 = __uint_as_float(bits_2_3);
                            float _exp_26 = expf(value_3_5 - big_m_all);
                            float weight_4_3 = _exp_26;
                            float scaled_5_3 = weight_4_3 * 1099511627776.0f;
                            unsigned long long mass_6_3 = 0;
                            if (weight_4_3 > 0.0f) {
                                mass_6_3 = (unsigned long long)scaled_5_3;
                            }
                            unsigned long long cand_mass_3 = mass_6_3;
                            mmass[slot_m_2] = cand_mass_3;
                            cand_sum = cand_sum + cand_mass_3;
                        }
                    }
                    unsigned long long total_3_1 = cand_sum;
                    unsigned long long _shfl_xor_80 = __shfl_xor_sync(0xFFFFFFFF, total_3_1, 16);
                    total_3_1 = total_3_1 + _shfl_xor_80;
                    unsigned long long _shfl_xor_81 = __shfl_xor_sync(0xFFFFFFFF, total_3_1, 8);
                    total_3_1 = total_3_1 + _shfl_xor_81;
                    unsigned long long _shfl_xor_82 = __shfl_xor_sync(0xFFFFFFFF, total_3_1, 4);
                    total_3_1 = total_3_1 + _shfl_xor_82;
                    unsigned long long _shfl_xor_83 = __shfl_xor_sync(0xFFFFFFFF, total_3_1, 2);
                    total_3_1 = total_3_1 + _shfl_xor_83;
                    unsigned long long _shfl_xor_84 = __shfl_xor_sync(0xFFFFFFFF, total_3_1, 1);
                    total_3_1 = total_3_1 + _shfl_xor_84;
                    unsigned long long total_4_1 = total_3_1;
                    if (lane == 0) {
                        warp64[warp] = total_4_1;
                    }
                    __syncthreads();
                    unsigned long long total_5_1 = warp64[lane];
                    unsigned long long _shfl_xor_85 = __shfl_xor_sync(0xFFFFFFFF, total_5_1, 16);
                    total_5_1 = total_5_1 + _shfl_xor_85;
                    unsigned long long _shfl_xor_86 = __shfl_xor_sync(0xFFFFFFFF, total_5_1, 8);
                    total_5_1 = total_5_1 + _shfl_xor_86;
                    unsigned long long _shfl_xor_87 = __shfl_xor_sync(0xFFFFFFFF, total_5_1, 4);
                    total_5_1 = total_5_1 + _shfl_xor_87;
                    unsigned long long _shfl_xor_88 = __shfl_xor_sync(0xFFFFFFFF, total_5_1, 2);
                    total_5_1 = total_5_1 + _shfl_xor_88;
                    unsigned long long _shfl_xor_89 = __shfl_xor_sync(0xFFFFFFFF, total_5_1, 1);
                    total_5_1 = total_5_1 + _shfl_xor_89;
                    total_4_1 = total_5_1;
                    __syncthreads();
                    cand_sum = total_4_1;
                    cand_total = cand_sum;
                    unsigned int prefix_c = 0;
                    unsigned long long above_c = 0;
                    unsigned int count_above = 0;
                    if (tid < 256) {
                        hist_count[tid] = 0;
                        hist_low[tid] = 0;
                        hist_high[tid] = 0;
                    }
                    __syncthreads();
                    int slot_q = tid;
                    unsigned int key_q_4 = 0;
                    unsigned long long mass_q = 0;
                    int live_q = 0;
                    if (slot_q < 4096) {
                        unsigned int typed_0_20 = hdr[slot_q / 256 * 8 + 4];
                        if (slot_q % 256 < (int)typed_0_20) {
                            key_q_4 = mkey[slot_q];
                            mass_q = mmass[slot_q];
                            live_q = (int)((key_q_4 & 0) == prefix_c);
                        }
                    }
                    unsigned int _vote_19 = __ballot_sync(0xFFFFFFFF, live_q != 0);
                    unsigned int remaining_5 = _vote_19;
                    if (remaining_5 != 0) {
                        int _ffs_10 = __ffs(remaining_5);
                        int leader_10 = _ffs_10 - 1;
                        int _shfl_14 = __shfl_sync(0xFFFFFFFF, (int)(key_q_4 >> 24 & 255), leader_10);
                        int leader_digit_10 = _shfl_14;
                        unsigned int mine_11 = remaining_5 >> (unsigned int)lane & 1;
                        unsigned int _vote_20 = __ballot_sync(0xFFFFFFFF, mine_11 != 0 && (int)(key_q_4 >> 24 & 255) == leader_digit_10);
                        unsigned int same_10 = _vote_20;
                        unsigned long long part = 0;
                        if ((same_10 >> (unsigned int)lane & 1) != 0) {
                            part = mass_q;
                        }
                        unsigned long long total_2 = part;
                        unsigned long long _shfl_xor_90 = __shfl_xor_sync(0xFFFFFFFF, total_2, 16);
                        total_2 = total_2 + _shfl_xor_90;
                        unsigned long long _shfl_xor_91 = __shfl_xor_sync(0xFFFFFFFF, total_2, 8);
                        total_2 = total_2 + _shfl_xor_91;
                        unsigned long long _shfl_xor_92 = __shfl_xor_sync(0xFFFFFFFF, total_2, 4);
                        total_2 = total_2 + _shfl_xor_92;
                        unsigned long long _shfl_xor_93 = __shfl_xor_sync(0xFFFFFFFF, total_2, 2);
                        total_2 = total_2 + _shfl_xor_93;
                        unsigned long long _shfl_xor_94 = __shfl_xor_sync(0xFFFFFFFF, total_2, 1);
                        total_2 = total_2 + _shfl_xor_94;
                        unsigned long long group_mass_1 = total_2;
                        if (lane == leader_10) {
                            int _popc_18 = __popc(same_10);
                            atomicAdd(&hist_count[leader_digit_10], (unsigned int)_popc_18);
                            unsigned int low_1 = (unsigned int)group_mass_1;
                            uint32_t _shared_atomic_old_4;
                            asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_4) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * (leader_digit_10)))), "r"(static_cast<uint32_t>(low_1)) : "memory");
                            unsigned int old = _shared_atomic_old_4;
                            unsigned int carry = (unsigned int)(old > old + low_1);
                            atomicAdd(&hist_high[leader_digit_10], (unsigned int)(group_mass_1 >> 32) + carry);
                        }
                        remaining_5 = remaining_5 & ~same_10;
                    }
                    if (remaining_5 != 0) {
                        int _ffs_11 = __ffs(remaining_5);
                        int leader_11 = _ffs_11 - 1;
                        int _shfl_15 = __shfl_sync(0xFFFFFFFF, (int)(key_q_4 >> 24 & 255), leader_11);
                        int leader_digit_11 = _shfl_15;
                        unsigned int mine_12 = remaining_5 >> (unsigned int)lane & 1;
                        unsigned int _vote_21 = __ballot_sync(0xFFFFFFFF, mine_12 != 0 && (int)(key_q_4 >> 24 & 255) == leader_digit_11);
                        unsigned int same_11 = _vote_21;
                        unsigned long long part_1 = 0;
                        if ((same_11 >> (unsigned int)lane & 1) != 0) {
                            part_1 = mass_q;
                        }
                        unsigned long long total_2_1 = part_1;
                        unsigned long long _shfl_xor_95 = __shfl_xor_sync(0xFFFFFFFF, total_2_1, 16);
                        total_2_1 = total_2_1 + _shfl_xor_95;
                        unsigned long long _shfl_xor_96 = __shfl_xor_sync(0xFFFFFFFF, total_2_1, 8);
                        total_2_1 = total_2_1 + _shfl_xor_96;
                        unsigned long long _shfl_xor_97 = __shfl_xor_sync(0xFFFFFFFF, total_2_1, 4);
                        total_2_1 = total_2_1 + _shfl_xor_97;
                        unsigned long long _shfl_xor_98 = __shfl_xor_sync(0xFFFFFFFF, total_2_1, 2);
                        total_2_1 = total_2_1 + _shfl_xor_98;
                        unsigned long long _shfl_xor_99 = __shfl_xor_sync(0xFFFFFFFF, total_2_1, 1);
                        total_2_1 = total_2_1 + _shfl_xor_99;
                        unsigned long long group_mass_2 = total_2_1;
                        if (lane == leader_11) {
                            int _popc_19 = __popc(same_11);
                            atomicAdd(&hist_count[leader_digit_11], (unsigned int)_popc_19);
                            unsigned int low_2 = (unsigned int)group_mass_2;
                            uint32_t _shared_atomic_old_5;
                            asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_5) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * (leader_digit_11)))), "r"(static_cast<uint32_t>(low_2)) : "memory");
                            unsigned int old_1 = _shared_atomic_old_5;
                            unsigned int carry_1 = (unsigned int)(old_1 > old_1 + low_2);
                            atomicAdd(&hist_high[leader_digit_11], (unsigned int)(group_mass_2 >> 32) + carry_1);
                        }
                        remaining_5 = remaining_5 & ~same_11;
                    }
                    if ((remaining_5 >> (unsigned int)lane & 1) != 0) {
                        atomicAdd(&hist_count[(int)(key_q_4 >> 24 & 255)], 1);
                        unsigned int low_3 = (unsigned int)mass_q;
                        uint32_t _shared_atomic_old_6;
                        asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_6) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * ((int)(key_q_4 >> 24 & 255))))), "r"(static_cast<uint32_t>(low_3)) : "memory");
                        unsigned int old_2 = _shared_atomic_old_6;
                        unsigned int carry_2 = (unsigned int)(old_2 > old_2 + low_3);
                        atomicAdd(&hist_high[(int)(key_q_4 >> 24 & 255)], (unsigned int)(mass_q >> 32) + carry_2);
                    }
                    int slot_q_6 = tid + 1024;
                    unsigned int key_q_7 = 0;
                    unsigned long long mass_q_8 = 0;
                    int live_q_9 = 0;
                    if (slot_q_6 < 4096) {
                        unsigned int typed_0_21 = hdr[slot_q_6 / 256 * 8 + 4];
                        if (slot_q_6 % 256 < (int)typed_0_21) {
                            key_q_7 = mkey[slot_q_6];
                            mass_q_8 = mmass[slot_q_6];
                            live_q_9 = (int)((key_q_7 & 0) == prefix_c);
                        }
                    }
                    unsigned int _vote_22 = __ballot_sync(0xFFFFFFFF, live_q_9 != 0);
                    unsigned int remaining_10 = _vote_22;
                    if (remaining_10 != 0) {
                        int _ffs_12 = __ffs(remaining_10);
                        int leader_12 = _ffs_12 - 1;
                        int _shfl_16 = __shfl_sync(0xFFFFFFFF, (int)(key_q_7 >> 24 & 255), leader_12);
                        int leader_digit_12 = _shfl_16;
                        unsigned int mine_13 = remaining_10 >> (unsigned int)lane & 1;
                        unsigned int _vote_23 = __ballot_sync(0xFFFFFFFF, mine_13 != 0 && (int)(key_q_7 >> 24 & 255) == leader_digit_12);
                        unsigned int same_12 = _vote_23;
                        unsigned long long part_2 = 0;
                        if ((same_12 >> (unsigned int)lane & 1) != 0) {
                            part_2 = mass_q_8;
                        }
                        unsigned long long total_2_2 = part_2;
                        unsigned long long _shfl_xor_100 = __shfl_xor_sync(0xFFFFFFFF, total_2_2, 16);
                        total_2_2 = total_2_2 + _shfl_xor_100;
                        unsigned long long _shfl_xor_101 = __shfl_xor_sync(0xFFFFFFFF, total_2_2, 8);
                        total_2_2 = total_2_2 + _shfl_xor_101;
                        unsigned long long _shfl_xor_102 = __shfl_xor_sync(0xFFFFFFFF, total_2_2, 4);
                        total_2_2 = total_2_2 + _shfl_xor_102;
                        unsigned long long _shfl_xor_103 = __shfl_xor_sync(0xFFFFFFFF, total_2_2, 2);
                        total_2_2 = total_2_2 + _shfl_xor_103;
                        unsigned long long _shfl_xor_104 = __shfl_xor_sync(0xFFFFFFFF, total_2_2, 1);
                        total_2_2 = total_2_2 + _shfl_xor_104;
                        unsigned long long group_mass_3 = total_2_2;
                        if (lane == leader_12) {
                            int _popc_20 = __popc(same_12);
                            atomicAdd(&hist_count[leader_digit_12], (unsigned int)_popc_20);
                            unsigned int low_4 = (unsigned int)group_mass_3;
                            uint32_t _shared_atomic_old_7;
                            asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_7) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * (leader_digit_12)))), "r"(static_cast<uint32_t>(low_4)) : "memory");
                            unsigned int old_3 = _shared_atomic_old_7;
                            unsigned int carry_3 = (unsigned int)(old_3 > old_3 + low_4);
                            atomicAdd(&hist_high[leader_digit_12], (unsigned int)(group_mass_3 >> 32) + carry_3);
                        }
                        remaining_10 = remaining_10 & ~same_12;
                    }
                    if (remaining_10 != 0) {
                        int _ffs_13 = __ffs(remaining_10);
                        int leader_13 = _ffs_13 - 1;
                        int _shfl_17 = __shfl_sync(0xFFFFFFFF, (int)(key_q_7 >> 24 & 255), leader_13);
                        int leader_digit_13 = _shfl_17;
                        unsigned int mine_14 = remaining_10 >> (unsigned int)lane & 1;
                        unsigned int _vote_24 = __ballot_sync(0xFFFFFFFF, mine_14 != 0 && (int)(key_q_7 >> 24 & 255) == leader_digit_13);
                        unsigned int same_13 = _vote_24;
                        unsigned long long part_3 = 0;
                        if ((same_13 >> (unsigned int)lane & 1) != 0) {
                            part_3 = mass_q_8;
                        }
                        unsigned long long total_2_3 = part_3;
                        unsigned long long _shfl_xor_105 = __shfl_xor_sync(0xFFFFFFFF, total_2_3, 16);
                        total_2_3 = total_2_3 + _shfl_xor_105;
                        unsigned long long _shfl_xor_106 = __shfl_xor_sync(0xFFFFFFFF, total_2_3, 8);
                        total_2_3 = total_2_3 + _shfl_xor_106;
                        unsigned long long _shfl_xor_107 = __shfl_xor_sync(0xFFFFFFFF, total_2_3, 4);
                        total_2_3 = total_2_3 + _shfl_xor_107;
                        unsigned long long _shfl_xor_108 = __shfl_xor_sync(0xFFFFFFFF, total_2_3, 2);
                        total_2_3 = total_2_3 + _shfl_xor_108;
                        unsigned long long _shfl_xor_109 = __shfl_xor_sync(0xFFFFFFFF, total_2_3, 1);
                        total_2_3 = total_2_3 + _shfl_xor_109;
                        unsigned long long group_mass_4 = total_2_3;
                        if (lane == leader_13) {
                            int _popc_21 = __popc(same_13);
                            atomicAdd(&hist_count[leader_digit_13], (unsigned int)_popc_21);
                            unsigned int low_5 = (unsigned int)group_mass_4;
                            uint32_t _shared_atomic_old_8;
                            asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_8) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * (leader_digit_13)))), "r"(static_cast<uint32_t>(low_5)) : "memory");
                            unsigned int old_4 = _shared_atomic_old_8;
                            unsigned int carry_4 = (unsigned int)(old_4 > old_4 + low_5);
                            atomicAdd(&hist_high[leader_digit_13], (unsigned int)(group_mass_4 >> 32) + carry_4);
                        }
                        remaining_10 = remaining_10 & ~same_13;
                    }
                    if ((remaining_10 >> (unsigned int)lane & 1) != 0) {
                        atomicAdd(&hist_count[(int)(key_q_7 >> 24 & 255)], 1);
                        unsigned int low_6 = (unsigned int)mass_q_8;
                        uint32_t _shared_atomic_old_9;
                        asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_9) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * ((int)(key_q_7 >> 24 & 255))))), "r"(static_cast<uint32_t>(low_6)) : "memory");
                        unsigned int old_5 = _shared_atomic_old_9;
                        unsigned int carry_5 = (unsigned int)(old_5 > old_5 + low_6);
                        atomicAdd(&hist_high[(int)(key_q_7 >> 24 & 255)], (unsigned int)(mass_q_8 >> 32) + carry_5);
                    }
                    int slot_q_11 = tid + 2048;
                    unsigned int key_q_12 = 0;
                    unsigned long long mass_q_13 = 0;
                    int live_q_14 = 0;
                    if (slot_q_11 < 4096) {
                        unsigned int typed_0_22 = hdr[slot_q_11 / 256 * 8 + 4];
                        if (slot_q_11 % 256 < (int)typed_0_22) {
                            key_q_12 = mkey[slot_q_11];
                            mass_q_13 = mmass[slot_q_11];
                            live_q_14 = (int)((key_q_12 & 0) == prefix_c);
                        }
                    }
                    unsigned int _vote_25 = __ballot_sync(0xFFFFFFFF, live_q_14 != 0);
                    unsigned int remaining_15 = _vote_25;
                    if (remaining_15 != 0) {
                        int _ffs_14 = __ffs(remaining_15);
                        int leader_14 = _ffs_14 - 1;
                        int _shfl_18 = __shfl_sync(0xFFFFFFFF, (int)(key_q_12 >> 24 & 255), leader_14);
                        int leader_digit_14 = _shfl_18;
                        unsigned int mine_15 = remaining_15 >> (unsigned int)lane & 1;
                        unsigned int _vote_26 = __ballot_sync(0xFFFFFFFF, mine_15 != 0 && (int)(key_q_12 >> 24 & 255) == leader_digit_14);
                        unsigned int same_14 = _vote_26;
                        unsigned long long part_4 = 0;
                        if ((same_14 >> (unsigned int)lane & 1) != 0) {
                            part_4 = mass_q_13;
                        }
                        unsigned long long total_2_4 = part_4;
                        unsigned long long _shfl_xor_110 = __shfl_xor_sync(0xFFFFFFFF, total_2_4, 16);
                        total_2_4 = total_2_4 + _shfl_xor_110;
                        unsigned long long _shfl_xor_111 = __shfl_xor_sync(0xFFFFFFFF, total_2_4, 8);
                        total_2_4 = total_2_4 + _shfl_xor_111;
                        unsigned long long _shfl_xor_112 = __shfl_xor_sync(0xFFFFFFFF, total_2_4, 4);
                        total_2_4 = total_2_4 + _shfl_xor_112;
                        unsigned long long _shfl_xor_113 = __shfl_xor_sync(0xFFFFFFFF, total_2_4, 2);
                        total_2_4 = total_2_4 + _shfl_xor_113;
                        unsigned long long _shfl_xor_114 = __shfl_xor_sync(0xFFFFFFFF, total_2_4, 1);
                        total_2_4 = total_2_4 + _shfl_xor_114;
                        unsigned long long group_mass_5 = total_2_4;
                        if (lane == leader_14) {
                            int _popc_22 = __popc(same_14);
                            atomicAdd(&hist_count[leader_digit_14], (unsigned int)_popc_22);
                            unsigned int low_7 = (unsigned int)group_mass_5;
                            uint32_t _shared_atomic_old_10;
                            asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_10) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * (leader_digit_14)))), "r"(static_cast<uint32_t>(low_7)) : "memory");
                            unsigned int old_6 = _shared_atomic_old_10;
                            unsigned int carry_6 = (unsigned int)(old_6 > old_6 + low_7);
                            atomicAdd(&hist_high[leader_digit_14], (unsigned int)(group_mass_5 >> 32) + carry_6);
                        }
                        remaining_15 = remaining_15 & ~same_14;
                    }
                    if (remaining_15 != 0) {
                        int _ffs_15 = __ffs(remaining_15);
                        int leader_15 = _ffs_15 - 1;
                        int _shfl_19 = __shfl_sync(0xFFFFFFFF, (int)(key_q_12 >> 24 & 255), leader_15);
                        int leader_digit_15 = _shfl_19;
                        unsigned int mine_16 = remaining_15 >> (unsigned int)lane & 1;
                        unsigned int _vote_27 = __ballot_sync(0xFFFFFFFF, mine_16 != 0 && (int)(key_q_12 >> 24 & 255) == leader_digit_15);
                        unsigned int same_15 = _vote_27;
                        unsigned long long part_5 = 0;
                        if ((same_15 >> (unsigned int)lane & 1) != 0) {
                            part_5 = mass_q_13;
                        }
                        unsigned long long total_2_5 = part_5;
                        unsigned long long _shfl_xor_115 = __shfl_xor_sync(0xFFFFFFFF, total_2_5, 16);
                        total_2_5 = total_2_5 + _shfl_xor_115;
                        unsigned long long _shfl_xor_116 = __shfl_xor_sync(0xFFFFFFFF, total_2_5, 8);
                        total_2_5 = total_2_5 + _shfl_xor_116;
                        unsigned long long _shfl_xor_117 = __shfl_xor_sync(0xFFFFFFFF, total_2_5, 4);
                        total_2_5 = total_2_5 + _shfl_xor_117;
                        unsigned long long _shfl_xor_118 = __shfl_xor_sync(0xFFFFFFFF, total_2_5, 2);
                        total_2_5 = total_2_5 + _shfl_xor_118;
                        unsigned long long _shfl_xor_119 = __shfl_xor_sync(0xFFFFFFFF, total_2_5, 1);
                        total_2_5 = total_2_5 + _shfl_xor_119;
                        unsigned long long group_mass_6 = total_2_5;
                        if (lane == leader_15) {
                            int _popc_23 = __popc(same_15);
                            atomicAdd(&hist_count[leader_digit_15], (unsigned int)_popc_23);
                            unsigned int low_8 = (unsigned int)group_mass_6;
                            uint32_t _shared_atomic_old_11;
                            asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_11) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * (leader_digit_15)))), "r"(static_cast<uint32_t>(low_8)) : "memory");
                            unsigned int old_7 = _shared_atomic_old_11;
                            unsigned int carry_7 = (unsigned int)(old_7 > old_7 + low_8);
                            atomicAdd(&hist_high[leader_digit_15], (unsigned int)(group_mass_6 >> 32) + carry_7);
                        }
                        remaining_15 = remaining_15 & ~same_15;
                    }
                    if ((remaining_15 >> (unsigned int)lane & 1) != 0) {
                        atomicAdd(&hist_count[(int)(key_q_12 >> 24 & 255)], 1);
                        unsigned int low_9 = (unsigned int)mass_q_13;
                        uint32_t _shared_atomic_old_12;
                        asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_12) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * ((int)(key_q_12 >> 24 & 255))))), "r"(static_cast<uint32_t>(low_9)) : "memory");
                        unsigned int old_8 = _shared_atomic_old_12;
                        unsigned int carry_8 = (unsigned int)(old_8 > old_8 + low_9);
                        atomicAdd(&hist_high[(int)(key_q_12 >> 24 & 255)], (unsigned int)(mass_q_13 >> 32) + carry_8);
                    }
                    int slot_q_16 = tid + 3072;
                    unsigned int key_q_17 = 0;
                    unsigned long long mass_q_18 = 0;
                    int live_q_19 = 0;
                    if (slot_q_16 < 4096) {
                        unsigned int typed_0_23 = hdr[slot_q_16 / 256 * 8 + 4];
                        if (slot_q_16 % 256 < (int)typed_0_23) {
                            key_q_17 = mkey[slot_q_16];
                            mass_q_18 = mmass[slot_q_16];
                            live_q_19 = (int)((key_q_17 & 0) == prefix_c);
                        }
                    }
                    unsigned int _vote_28 = __ballot_sync(0xFFFFFFFF, live_q_19 != 0);
                    unsigned int remaining_20 = _vote_28;
                    if (remaining_20 != 0) {
                        int _ffs_16 = __ffs(remaining_20);
                        int leader_16 = _ffs_16 - 1;
                        int _shfl_20 = __shfl_sync(0xFFFFFFFF, (int)(key_q_17 >> 24 & 255), leader_16);
                        int leader_digit_16 = _shfl_20;
                        unsigned int mine_17 = remaining_20 >> (unsigned int)lane & 1;
                        unsigned int _vote_29 = __ballot_sync(0xFFFFFFFF, mine_17 != 0 && (int)(key_q_17 >> 24 & 255) == leader_digit_16);
                        unsigned int same_16 = _vote_29;
                        unsigned long long part_6 = 0;
                        if ((same_16 >> (unsigned int)lane & 1) != 0) {
                            part_6 = mass_q_18;
                        }
                        unsigned long long total_2_6 = part_6;
                        unsigned long long _shfl_xor_120 = __shfl_xor_sync(0xFFFFFFFF, total_2_6, 16);
                        total_2_6 = total_2_6 + _shfl_xor_120;
                        unsigned long long _shfl_xor_121 = __shfl_xor_sync(0xFFFFFFFF, total_2_6, 8);
                        total_2_6 = total_2_6 + _shfl_xor_121;
                        unsigned long long _shfl_xor_122 = __shfl_xor_sync(0xFFFFFFFF, total_2_6, 4);
                        total_2_6 = total_2_6 + _shfl_xor_122;
                        unsigned long long _shfl_xor_123 = __shfl_xor_sync(0xFFFFFFFF, total_2_6, 2);
                        total_2_6 = total_2_6 + _shfl_xor_123;
                        unsigned long long _shfl_xor_124 = __shfl_xor_sync(0xFFFFFFFF, total_2_6, 1);
                        total_2_6 = total_2_6 + _shfl_xor_124;
                        unsigned long long group_mass_7 = total_2_6;
                        if (lane == leader_16) {
                            int _popc_24 = __popc(same_16);
                            atomicAdd(&hist_count[leader_digit_16], (unsigned int)_popc_24);
                            unsigned int low_10 = (unsigned int)group_mass_7;
                            uint32_t _shared_atomic_old_13;
                            asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_13) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * (leader_digit_16)))), "r"(static_cast<uint32_t>(low_10)) : "memory");
                            unsigned int old_9 = _shared_atomic_old_13;
                            unsigned int carry_9 = (unsigned int)(old_9 > old_9 + low_10);
                            atomicAdd(&hist_high[leader_digit_16], (unsigned int)(group_mass_7 >> 32) + carry_9);
                        }
                        remaining_20 = remaining_20 & ~same_16;
                    }
                    if (remaining_20 != 0) {
                        int _ffs_17 = __ffs(remaining_20);
                        int leader_17 = _ffs_17 - 1;
                        int _shfl_21 = __shfl_sync(0xFFFFFFFF, (int)(key_q_17 >> 24 & 255), leader_17);
                        int leader_digit_17 = _shfl_21;
                        unsigned int mine_18 = remaining_20 >> (unsigned int)lane & 1;
                        unsigned int _vote_30 = __ballot_sync(0xFFFFFFFF, mine_18 != 0 && (int)(key_q_17 >> 24 & 255) == leader_digit_17);
                        unsigned int same_17 = _vote_30;
                        unsigned long long part_7 = 0;
                        if ((same_17 >> (unsigned int)lane & 1) != 0) {
                            part_7 = mass_q_18;
                        }
                        unsigned long long total_2_7 = part_7;
                        unsigned long long _shfl_xor_125 = __shfl_xor_sync(0xFFFFFFFF, total_2_7, 16);
                        total_2_7 = total_2_7 + _shfl_xor_125;
                        unsigned long long _shfl_xor_126 = __shfl_xor_sync(0xFFFFFFFF, total_2_7, 8);
                        total_2_7 = total_2_7 + _shfl_xor_126;
                        unsigned long long _shfl_xor_127 = __shfl_xor_sync(0xFFFFFFFF, total_2_7, 4);
                        total_2_7 = total_2_7 + _shfl_xor_127;
                        unsigned long long _shfl_xor_128 = __shfl_xor_sync(0xFFFFFFFF, total_2_7, 2);
                        total_2_7 = total_2_7 + _shfl_xor_128;
                        unsigned long long _shfl_xor_129 = __shfl_xor_sync(0xFFFFFFFF, total_2_7, 1);
                        total_2_7 = total_2_7 + _shfl_xor_129;
                        unsigned long long group_mass_8 = total_2_7;
                        if (lane == leader_17) {
                            int _popc_25 = __popc(same_17);
                            atomicAdd(&hist_count[leader_digit_17], (unsigned int)_popc_25);
                            unsigned int low_11 = (unsigned int)group_mass_8;
                            uint32_t _shared_atomic_old_14;
                            asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_14) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * (leader_digit_17)))), "r"(static_cast<uint32_t>(low_11)) : "memory");
                            unsigned int old_10 = _shared_atomic_old_14;
                            unsigned int carry_10 = (unsigned int)(old_10 > old_10 + low_11);
                            atomicAdd(&hist_high[leader_digit_17], (unsigned int)(group_mass_8 >> 32) + carry_10);
                        }
                        remaining_20 = remaining_20 & ~same_17;
                    }
                    if ((remaining_20 >> (unsigned int)lane & 1) != 0) {
                        atomicAdd(&hist_count[(int)(key_q_17 >> 24 & 255)], 1);
                        unsigned int low_12 = (unsigned int)mass_q_18;
                        uint32_t _shared_atomic_old_15;
                        asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_15) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * ((int)(key_q_17 >> 24 & 255))))), "r"(static_cast<uint32_t>(low_12)) : "memory");
                        unsigned int old_11 = _shared_atomic_old_15;
                        unsigned int carry_11 = (unsigned int)(old_11 > old_11 + low_12);
                        atomicAdd(&hist_high[(int)(key_q_17 >> 24 & 255)], (unsigned int)(mass_q_18 >> 32) + carry_11);
                    }
                    __syncthreads();
                    if (warp == 0) {
                        unsigned long long lane_mass = 0;
                        unsigned int lane_count = 0;
                        unsigned int typed_0_24 = hist_low[255 - 8 * lane];
                        unsigned int typed_1_13 = hist_high[255 - 8 * lane];
                        unsigned long long value_2_6 = (unsigned long long)typed_0_24 | (unsigned long long)typed_1_13 << 32;
                        lane_mass = lane_mass + value_2_6;
                        unsigned int typed_3_9 = hist_count[255 - 8 * lane];
                        lane_count = lane_count + typed_3_9;
                        unsigned int typed_4_7 = hist_low[255 - 8 * lane - 1];
                        unsigned int typed_8_4 = hist_high[255 - 8 * lane - 1];
                        unsigned long long value_10_1 = (unsigned long long)typed_4_7 | (unsigned long long)typed_8_4 << 32;
                        lane_mass = lane_mass + value_10_1;
                        unsigned int typed_27 = hist_count[255 - 8 * lane - 1];
                        lane_count = lane_count + typed_27;
                        unsigned int typed_28_1 = hist_low[255 - 8 * lane - 2];
                        unsigned int typed_29_1 = hist_high[255 - 8 * lane - 2];
                        unsigned long long value_30 = (unsigned long long)typed_28_1 | (unsigned long long)typed_29_1 << 32;
                        lane_mass = lane_mass + value_30;
                        unsigned int typed_31_1 = hist_count[255 - 8 * lane - 2];
                        lane_count = lane_count + typed_31_1;
                        unsigned int typed_32 = hist_low[255 - 8 * lane - 3];
                        unsigned int typed_33 = hist_high[255 - 8 * lane - 3];
                        unsigned long long value_34 = (unsigned long long)typed_32 | (unsigned long long)typed_33 << 32;
                        lane_mass = lane_mass + value_34;
                        unsigned int typed_35_1 = hist_count[255 - 8 * lane - 3];
                        lane_count = lane_count + typed_35_1;
                        unsigned int typed_36_1 = hist_low[255 - 8 * lane - 4];
                        unsigned int typed_37 = hist_high[255 - 8 * lane - 4];
                        unsigned long long value_38 = (unsigned long long)typed_36_1 | (unsigned long long)typed_37 << 32;
                        lane_mass = lane_mass + value_38;
                        unsigned int typed_39 = hist_count[255 - 8 * lane - 4];
                        lane_count = lane_count + typed_39;
                        unsigned int typed_40 = hist_low[255 - 8 * lane - 5];
                        unsigned int typed_41 = hist_high[255 - 8 * lane - 5];
                        unsigned long long value_42 = (unsigned long long)typed_40 | (unsigned long long)typed_41 << 32;
                        lane_mass = lane_mass + value_42;
                        unsigned int typed_43_1 = hist_count[255 - 8 * lane - 5];
                        lane_count = lane_count + typed_43_1;
                        unsigned int typed_44 = hist_low[255 - 8 * lane - 6];
                        unsigned int typed_45_1 = hist_high[255 - 8 * lane - 6];
                        unsigned long long value_46 = (unsigned long long)typed_44 | (unsigned long long)typed_45_1 << 32;
                        lane_mass = lane_mass + value_46;
                        unsigned int typed_47 = hist_count[255 - 8 * lane - 6];
                        lane_count = lane_count + typed_47;
                        unsigned int typed_48 = hist_low[255 - 8 * lane - 7];
                        unsigned int typed_49_1 = hist_high[255 - 8 * lane - 7];
                        unsigned long long value_50 = (unsigned long long)typed_48 | (unsigned long long)typed_49_1 << 32;
                        lane_mass = lane_mass + value_50;
                        unsigned int typed_51 = hist_count[255 - 8 * lane - 7];
                        lane_count = lane_count + typed_51;
                        unsigned long long inclusive = lane_mass;
                        unsigned long long _shfl_up_0 = __shfl_up_sync(0xFFFFFFFF, inclusive, 1, 32);
                        unsigned long long carried = _shfl_up_0;
                        if (lane >= 1) {
                            inclusive = inclusive + carried;
                        }
                        unsigned long long _shfl_up_1 = __shfl_up_sync(0xFFFFFFFF, inclusive, 2, 32);
                        unsigned long long carried_52 = _shfl_up_1;
                        if (lane >= 2) {
                            inclusive = inclusive + carried_52;
                        }
                        unsigned long long _shfl_up_2 = __shfl_up_sync(0xFFFFFFFF, inclusive, 4, 32);
                        unsigned long long carried_53 = _shfl_up_2;
                        if (lane >= 4) {
                            inclusive = inclusive + carried_53;
                        }
                        unsigned long long _shfl_up_3 = __shfl_up_sync(0xFFFFFFFF, inclusive, 8, 32);
                        unsigned long long carried_54 = _shfl_up_3;
                        if (lane >= 8) {
                            inclusive = inclusive + carried_54;
                        }
                        unsigned long long _shfl_up_4 = __shfl_up_sync(0xFFFFFFFF, inclusive, 16, 32);
                        unsigned long long carried_55 = _shfl_up_4;
                        if (lane >= 16) {
                            inclusive = inclusive + carried_55;
                        }
                        unsigned long long exclusive = inclusive - lane_mass;
                        unsigned long long running = above_c + exclusive;
                        uint32_t _warp_scan_sum_u32_5 = lane_count;
                        asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_5) : "r"(1));
                        asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_5) : "r"(2));
                        asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_5) : "r"(4));
                        asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_5) : "r"(8));
                        asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_5) : "r"(16));
                        unsigned int running_count = count_above + _warp_scan_sum_u32_5 - lane_count;
                        int chosen = -1;
                        unsigned long long chosen_above = 0;
                        unsigned int chosen_count_above = 0;
                        unsigned int chosen_count = 0;
                        unsigned long long chosen_mass = 0;
                        unsigned int bin_count = hist_count[255 - 8 * lane];
                        unsigned int typed_56_1 = hist_low[255 - 8 * lane];
                        unsigned int typed_57_1 = hist_high[255 - 8 * lane];
                        unsigned long long value_58 = (unsigned long long)typed_56_1 | (unsigned long long)typed_57_1 << 32;
                        unsigned long long bin_mass = value_58;
                        if (bin_count > 0 && running < thr) {
                            chosen = 8 * lane;
                            chosen_above = running;
                            chosen_count_above = running_count;
                            chosen_count = bin_count;
                            chosen_mass = bin_mass;
                        }
                        running = running + bin_mass;
                        running_count = running_count + bin_count;
                        unsigned int bin_count_59 = hist_count[255 - 8 * lane - 1];
                        unsigned int typed_60 = hist_low[255 - 8 * lane - 1];
                        unsigned int typed_61 = hist_high[255 - 8 * lane - 1];
                        unsigned long long value_62 = (unsigned long long)typed_60 | (unsigned long long)typed_61 << 32;
                        unsigned long long bin_mass_63 = value_62;
                        if (bin_count_59 > 0 && running < thr) {
                            chosen = 8 * lane + 1;
                            chosen_above = running;
                            chosen_count_above = running_count;
                            chosen_count = bin_count_59;
                            chosen_mass = bin_mass_63;
                        }
                        running = running + bin_mass_63;
                        running_count = running_count + bin_count_59;
                        unsigned int bin_count_64 = hist_count[255 - 8 * lane - 2];
                        unsigned int typed_65 = hist_low[255 - 8 * lane - 2];
                        unsigned int typed_66_1 = hist_high[255 - 8 * lane - 2];
                        unsigned long long value_67 = (unsigned long long)typed_65 | (unsigned long long)typed_66_1 << 32;
                        unsigned long long bin_mass_68 = value_67;
                        if (bin_count_64 > 0 && running < thr) {
                            chosen = 8 * lane + 2;
                            chosen_above = running;
                            chosen_count_above = running_count;
                            chosen_count = bin_count_64;
                            chosen_mass = bin_mass_68;
                        }
                        running = running + bin_mass_68;
                        running_count = running_count + bin_count_64;
                        unsigned int bin_count_69 = hist_count[255 - 8 * lane - 3];
                        unsigned int typed_70_1 = hist_low[255 - 8 * lane - 3];
                        unsigned int typed_71_1 = hist_high[255 - 8 * lane - 3];
                        unsigned long long value_72 = (unsigned long long)typed_70_1 | (unsigned long long)typed_71_1 << 32;
                        unsigned long long bin_mass_73 = value_72;
                        if (bin_count_69 > 0 && running < thr) {
                            chosen = 8 * lane + 3;
                            chosen_above = running;
                            chosen_count_above = running_count;
                            chosen_count = bin_count_69;
                            chosen_mass = bin_mass_73;
                        }
                        running = running + bin_mass_73;
                        running_count = running_count + bin_count_69;
                        unsigned int bin_count_74 = hist_count[255 - 8 * lane - 4];
                        unsigned int typed_75 = hist_low[255 - 8 * lane - 4];
                        unsigned int typed_76 = hist_high[255 - 8 * lane - 4];
                        unsigned long long value_77 = (unsigned long long)typed_75 | (unsigned long long)typed_76 << 32;
                        unsigned long long bin_mass_78 = value_77;
                        if (bin_count_74 > 0 && running < thr) {
                            chosen = 8 * lane + 4;
                            chosen_above = running;
                            chosen_count_above = running_count;
                            chosen_count = bin_count_74;
                            chosen_mass = bin_mass_78;
                        }
                        running = running + bin_mass_78;
                        running_count = running_count + bin_count_74;
                        unsigned int bin_count_79 = hist_count[255 - 8 * lane - 5];
                        unsigned int typed_80_1 = hist_low[255 - 8 * lane - 5];
                        unsigned int typed_81 = hist_high[255 - 8 * lane - 5];
                        unsigned long long value_82_1 = (unsigned long long)typed_80_1 | (unsigned long long)typed_81 << 32;
                        unsigned long long bin_mass_83 = value_82_1;
                        if (bin_count_79 > 0 && running < thr) {
                            chosen = 8 * lane + 5;
                            chosen_above = running;
                            chosen_count_above = running_count;
                            chosen_count = bin_count_79;
                            chosen_mass = bin_mass_83;
                        }
                        running = running + bin_mass_83;
                        running_count = running_count + bin_count_79;
                        unsigned int bin_count_84 = hist_count[255 - 8 * lane - 6];
                        unsigned int typed_85_1 = hist_low[255 - 8 * lane - 6];
                        unsigned int typed_86 = hist_high[255 - 8 * lane - 6];
                        unsigned long long value_87 = (unsigned long long)typed_85_1 | (unsigned long long)typed_86 << 32;
                        unsigned long long bin_mass_88 = value_87;
                        if (bin_count_84 > 0 && running < thr) {
                            chosen = 8 * lane + 6;
                            chosen_above = running;
                            chosen_count_above = running_count;
                            chosen_count = bin_count_84;
                            chosen_mass = bin_mass_88;
                        }
                        running = running + bin_mass_88;
                        running_count = running_count + bin_count_84;
                        unsigned int bin_count_89 = hist_count[255 - 8 * lane - 7];
                        unsigned int typed_90 = hist_low[255 - 8 * lane - 7];
                        unsigned int typed_91_1 = hist_high[255 - 8 * lane - 7];
                        unsigned long long value_92 = (unsigned long long)typed_90 | (unsigned long long)typed_91_1 << 32;
                        unsigned long long bin_mass_93 = value_92;
                        if (bin_count_89 > 0 && running < thr) {
                            chosen = 8 * lane + 7;
                            chosen_above = running;
                            chosen_count_above = running_count;
                            chosen_count = bin_count_89;
                            chosen_mass = bin_mass_93;
                        }
                        running = running + bin_mass_93;
                        running_count = running_count + bin_count_89;
                        int best_94 = chosen;
                        int _shfl_xor_130 = __shfl_xor_sync(0xFFFFFFFF, best_94, 16);
                        int other_95 = _shfl_xor_130;
                        best_94 = ((other_95 > best_94) ? other_95 : best_94);
                        int _shfl_xor_131 = __shfl_xor_sync(0xFFFFFFFF, best_94, 8);
                        int other_96 = _shfl_xor_131;
                        best_94 = ((other_96 > best_94) ? other_96 : best_94);
                        int _shfl_xor_132 = __shfl_xor_sync(0xFFFFFFFF, best_94, 4);
                        int other_97 = _shfl_xor_132;
                        best_94 = ((other_97 > best_94) ? other_97 : best_94);
                        int _shfl_xor_133 = __shfl_xor_sync(0xFFFFFFFF, best_94, 2);
                        int other_98 = _shfl_xor_133;
                        best_94 = ((other_98 > best_94) ? other_98 : best_94);
                        int _shfl_xor_134 = __shfl_xor_sync(0xFFFFFFFF, best_94, 1);
                        int other_99 = _shfl_xor_134;
                        best_94 = ((other_99 > best_94) ? other_99 : best_94);
                        int lowest = best_94;
                        if (chosen == lowest && chosen >= 0) {
                            s32[0] = (unsigned int)(255 - chosen);
                            s32[3] = chosen_count_above;
                            s32[4] = chosen_count;
                            s64[0] = chosen_above;
                            s64[9] = chosen_mass;
                        }
                    }
                    __syncthreads();
                    unsigned int typed_27_1 = s32[0];
                    prefix_c = prefix_c | typed_27_1 << 24;
                    above_c = s64[0];
                    count_above = s32[3];
                    __syncthreads();
                    if (tid < 256) {
                        hist_count[tid] = 0;
                        hist_low[tid] = 0;
                        hist_high[tid] = 0;
                    }
                    __syncthreads();
                    int slot_q_28 = tid;
                    unsigned int key_q_29 = 0;
                    unsigned long long mass_q_30 = 0;
                    int live_q_31 = 0;
                    if (slot_q_28 < 4096) {
                        unsigned int typed_0_25 = hdr[slot_q_28 / 256 * 8 + 4];
                        if (slot_q_28 % 256 < (int)typed_0_25) {
                            key_q_29 = mkey[slot_q_28];
                            mass_q_30 = mmass[slot_q_28];
                            live_q_31 = (int)((key_q_29 & 4278190080u) == prefix_c);
                        }
                    }
                    unsigned int _vote_31 = __ballot_sync(0xFFFFFFFF, live_q_31 != 0);
                    unsigned int remaining_32 = _vote_31;
                    if (remaining_32 != 0) {
                        int _ffs_18 = __ffs(remaining_32);
                        int leader_18 = _ffs_18 - 1;
                        int _shfl_22 = __shfl_sync(0xFFFFFFFF, (int)(key_q_29 >> 16 & 255), leader_18);
                        int leader_digit_18 = _shfl_22;
                        unsigned int mine_19 = remaining_32 >> (unsigned int)lane & 1;
                        unsigned int _vote_32 = __ballot_sync(0xFFFFFFFF, mine_19 != 0 && (int)(key_q_29 >> 16 & 255) == leader_digit_18);
                        unsigned int same_18 = _vote_32;
                        unsigned long long part_8 = 0;
                        if ((same_18 >> (unsigned int)lane & 1) != 0) {
                            part_8 = mass_q_30;
                        }
                        unsigned long long total_2_8 = part_8;
                        unsigned long long _shfl_xor_135 = __shfl_xor_sync(0xFFFFFFFF, total_2_8, 16);
                        total_2_8 = total_2_8 + _shfl_xor_135;
                        unsigned long long _shfl_xor_136 = __shfl_xor_sync(0xFFFFFFFF, total_2_8, 8);
                        total_2_8 = total_2_8 + _shfl_xor_136;
                        unsigned long long _shfl_xor_137 = __shfl_xor_sync(0xFFFFFFFF, total_2_8, 4);
                        total_2_8 = total_2_8 + _shfl_xor_137;
                        unsigned long long _shfl_xor_138 = __shfl_xor_sync(0xFFFFFFFF, total_2_8, 2);
                        total_2_8 = total_2_8 + _shfl_xor_138;
                        unsigned long long _shfl_xor_139 = __shfl_xor_sync(0xFFFFFFFF, total_2_8, 1);
                        total_2_8 = total_2_8 + _shfl_xor_139;
                        unsigned long long group_mass_9 = total_2_8;
                        if (lane == leader_18) {
                            int _popc_26 = __popc(same_18);
                            atomicAdd(&hist_count[leader_digit_18], (unsigned int)_popc_26);
                            unsigned int low_13 = (unsigned int)group_mass_9;
                            uint32_t _shared_atomic_old_16;
                            asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_16) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * (leader_digit_18)))), "r"(static_cast<uint32_t>(low_13)) : "memory");
                            unsigned int old_12 = _shared_atomic_old_16;
                            unsigned int carry_12 = (unsigned int)(old_12 > old_12 + low_13);
                            atomicAdd(&hist_high[leader_digit_18], (unsigned int)(group_mass_9 >> 32) + carry_12);
                        }
                        remaining_32 = remaining_32 & ~same_18;
                    }
                    if (remaining_32 != 0) {
                        int _ffs_19 = __ffs(remaining_32);
                        int leader_19 = _ffs_19 - 1;
                        int _shfl_23 = __shfl_sync(0xFFFFFFFF, (int)(key_q_29 >> 16 & 255), leader_19);
                        int leader_digit_19 = _shfl_23;
                        unsigned int mine_20 = remaining_32 >> (unsigned int)lane & 1;
                        unsigned int _vote_33 = __ballot_sync(0xFFFFFFFF, mine_20 != 0 && (int)(key_q_29 >> 16 & 255) == leader_digit_19);
                        unsigned int same_19 = _vote_33;
                        unsigned long long part_9 = 0;
                        if ((same_19 >> (unsigned int)lane & 1) != 0) {
                            part_9 = mass_q_30;
                        }
                        unsigned long long total_2_9 = part_9;
                        unsigned long long _shfl_xor_140 = __shfl_xor_sync(0xFFFFFFFF, total_2_9, 16);
                        total_2_9 = total_2_9 + _shfl_xor_140;
                        unsigned long long _shfl_xor_141 = __shfl_xor_sync(0xFFFFFFFF, total_2_9, 8);
                        total_2_9 = total_2_9 + _shfl_xor_141;
                        unsigned long long _shfl_xor_142 = __shfl_xor_sync(0xFFFFFFFF, total_2_9, 4);
                        total_2_9 = total_2_9 + _shfl_xor_142;
                        unsigned long long _shfl_xor_143 = __shfl_xor_sync(0xFFFFFFFF, total_2_9, 2);
                        total_2_9 = total_2_9 + _shfl_xor_143;
                        unsigned long long _shfl_xor_144 = __shfl_xor_sync(0xFFFFFFFF, total_2_9, 1);
                        total_2_9 = total_2_9 + _shfl_xor_144;
                        unsigned long long group_mass_10 = total_2_9;
                        if (lane == leader_19) {
                            int _popc_27 = __popc(same_19);
                            atomicAdd(&hist_count[leader_digit_19], (unsigned int)_popc_27);
                            unsigned int low_14 = (unsigned int)group_mass_10;
                            uint32_t _shared_atomic_old_17;
                            asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_17) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * (leader_digit_19)))), "r"(static_cast<uint32_t>(low_14)) : "memory");
                            unsigned int old_13 = _shared_atomic_old_17;
                            unsigned int carry_13 = (unsigned int)(old_13 > old_13 + low_14);
                            atomicAdd(&hist_high[leader_digit_19], (unsigned int)(group_mass_10 >> 32) + carry_13);
                        }
                        remaining_32 = remaining_32 & ~same_19;
                    }
                    if ((remaining_32 >> (unsigned int)lane & 1) != 0) {
                        atomicAdd(&hist_count[(int)(key_q_29 >> 16 & 255)], 1);
                        unsigned int low_15 = (unsigned int)mass_q_30;
                        uint32_t _shared_atomic_old_18;
                        asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_18) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * ((int)(key_q_29 >> 16 & 255))))), "r"(static_cast<uint32_t>(low_15)) : "memory");
                        unsigned int old_14 = _shared_atomic_old_18;
                        unsigned int carry_14 = (unsigned int)(old_14 > old_14 + low_15);
                        atomicAdd(&hist_high[(int)(key_q_29 >> 16 & 255)], (unsigned int)(mass_q_30 >> 32) + carry_14);
                    }
                    int slot_q_33 = tid + 1024;
                    unsigned int key_q_34 = 0;
                    unsigned long long mass_q_35 = 0;
                    int live_q_36 = 0;
                    if (slot_q_33 < 4096) {
                        unsigned int typed_0_26 = hdr[slot_q_33 / 256 * 8 + 4];
                        if (slot_q_33 % 256 < (int)typed_0_26) {
                            key_q_34 = mkey[slot_q_33];
                            mass_q_35 = mmass[slot_q_33];
                            live_q_36 = (int)((key_q_34 & 4278190080u) == prefix_c);
                        }
                    }
                    unsigned int _vote_34 = __ballot_sync(0xFFFFFFFF, live_q_36 != 0);
                    unsigned int remaining_37 = _vote_34;
                    if (remaining_37 != 0) {
                        int _ffs_20 = __ffs(remaining_37);
                        int leader_20 = _ffs_20 - 1;
                        int _shfl_24 = __shfl_sync(0xFFFFFFFF, (int)(key_q_34 >> 16 & 255), leader_20);
                        int leader_digit_20 = _shfl_24;
                        unsigned int mine_21 = remaining_37 >> (unsigned int)lane & 1;
                        unsigned int _vote_35 = __ballot_sync(0xFFFFFFFF, mine_21 != 0 && (int)(key_q_34 >> 16 & 255) == leader_digit_20);
                        unsigned int same_20 = _vote_35;
                        unsigned long long part_10 = 0;
                        if ((same_20 >> (unsigned int)lane & 1) != 0) {
                            part_10 = mass_q_35;
                        }
                        unsigned long long total_2_10 = part_10;
                        unsigned long long _shfl_xor_145 = __shfl_xor_sync(0xFFFFFFFF, total_2_10, 16);
                        total_2_10 = total_2_10 + _shfl_xor_145;
                        unsigned long long _shfl_xor_146 = __shfl_xor_sync(0xFFFFFFFF, total_2_10, 8);
                        total_2_10 = total_2_10 + _shfl_xor_146;
                        unsigned long long _shfl_xor_147 = __shfl_xor_sync(0xFFFFFFFF, total_2_10, 4);
                        total_2_10 = total_2_10 + _shfl_xor_147;
                        unsigned long long _shfl_xor_148 = __shfl_xor_sync(0xFFFFFFFF, total_2_10, 2);
                        total_2_10 = total_2_10 + _shfl_xor_148;
                        unsigned long long _shfl_xor_149 = __shfl_xor_sync(0xFFFFFFFF, total_2_10, 1);
                        total_2_10 = total_2_10 + _shfl_xor_149;
                        unsigned long long group_mass_11 = total_2_10;
                        if (lane == leader_20) {
                            int _popc_28 = __popc(same_20);
                            atomicAdd(&hist_count[leader_digit_20], (unsigned int)_popc_28);
                            unsigned int low_16 = (unsigned int)group_mass_11;
                            uint32_t _shared_atomic_old_19;
                            asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_19) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * (leader_digit_20)))), "r"(static_cast<uint32_t>(low_16)) : "memory");
                            unsigned int old_15 = _shared_atomic_old_19;
                            unsigned int carry_15 = (unsigned int)(old_15 > old_15 + low_16);
                            atomicAdd(&hist_high[leader_digit_20], (unsigned int)(group_mass_11 >> 32) + carry_15);
                        }
                        remaining_37 = remaining_37 & ~same_20;
                    }
                    if (remaining_37 != 0) {
                        int _ffs_21 = __ffs(remaining_37);
                        int leader_21 = _ffs_21 - 1;
                        int _shfl_25 = __shfl_sync(0xFFFFFFFF, (int)(key_q_34 >> 16 & 255), leader_21);
                        int leader_digit_21 = _shfl_25;
                        unsigned int mine_22 = remaining_37 >> (unsigned int)lane & 1;
                        unsigned int _vote_36 = __ballot_sync(0xFFFFFFFF, mine_22 != 0 && (int)(key_q_34 >> 16 & 255) == leader_digit_21);
                        unsigned int same_21 = _vote_36;
                        unsigned long long part_11 = 0;
                        if ((same_21 >> (unsigned int)lane & 1) != 0) {
                            part_11 = mass_q_35;
                        }
                        unsigned long long total_2_11 = part_11;
                        unsigned long long _shfl_xor_150 = __shfl_xor_sync(0xFFFFFFFF, total_2_11, 16);
                        total_2_11 = total_2_11 + _shfl_xor_150;
                        unsigned long long _shfl_xor_151 = __shfl_xor_sync(0xFFFFFFFF, total_2_11, 8);
                        total_2_11 = total_2_11 + _shfl_xor_151;
                        unsigned long long _shfl_xor_152 = __shfl_xor_sync(0xFFFFFFFF, total_2_11, 4);
                        total_2_11 = total_2_11 + _shfl_xor_152;
                        unsigned long long _shfl_xor_153 = __shfl_xor_sync(0xFFFFFFFF, total_2_11, 2);
                        total_2_11 = total_2_11 + _shfl_xor_153;
                        unsigned long long _shfl_xor_154 = __shfl_xor_sync(0xFFFFFFFF, total_2_11, 1);
                        total_2_11 = total_2_11 + _shfl_xor_154;
                        unsigned long long group_mass_12 = total_2_11;
                        if (lane == leader_21) {
                            int _popc_29 = __popc(same_21);
                            atomicAdd(&hist_count[leader_digit_21], (unsigned int)_popc_29);
                            unsigned int low_17 = (unsigned int)group_mass_12;
                            uint32_t _shared_atomic_old_20;
                            asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_20) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * (leader_digit_21)))), "r"(static_cast<uint32_t>(low_17)) : "memory");
                            unsigned int old_16 = _shared_atomic_old_20;
                            unsigned int carry_16 = (unsigned int)(old_16 > old_16 + low_17);
                            atomicAdd(&hist_high[leader_digit_21], (unsigned int)(group_mass_12 >> 32) + carry_16);
                        }
                        remaining_37 = remaining_37 & ~same_21;
                    }
                    if ((remaining_37 >> (unsigned int)lane & 1) != 0) {
                        atomicAdd(&hist_count[(int)(key_q_34 >> 16 & 255)], 1);
                        unsigned int low_18 = (unsigned int)mass_q_35;
                        uint32_t _shared_atomic_old_21;
                        asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_21) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * ((int)(key_q_34 >> 16 & 255))))), "r"(static_cast<uint32_t>(low_18)) : "memory");
                        unsigned int old_17 = _shared_atomic_old_21;
                        unsigned int carry_17 = (unsigned int)(old_17 > old_17 + low_18);
                        atomicAdd(&hist_high[(int)(key_q_34 >> 16 & 255)], (unsigned int)(mass_q_35 >> 32) + carry_17);
                    }
                    int slot_q_38 = tid + 2048;
                    unsigned int key_q_39 = 0;
                    unsigned long long mass_q_40 = 0;
                    int live_q_41 = 0;
                    if (slot_q_38 < 4096) {
                        unsigned int typed_0_27 = hdr[slot_q_38 / 256 * 8 + 4];
                        if (slot_q_38 % 256 < (int)typed_0_27) {
                            key_q_39 = mkey[slot_q_38];
                            mass_q_40 = mmass[slot_q_38];
                            live_q_41 = (int)((key_q_39 & 4278190080u) == prefix_c);
                        }
                    }
                    unsigned int _vote_37 = __ballot_sync(0xFFFFFFFF, live_q_41 != 0);
                    unsigned int remaining_42 = _vote_37;
                    if (remaining_42 != 0) {
                        int _ffs_22 = __ffs(remaining_42);
                        int leader_22 = _ffs_22 - 1;
                        int _shfl_26 = __shfl_sync(0xFFFFFFFF, (int)(key_q_39 >> 16 & 255), leader_22);
                        int leader_digit_22 = _shfl_26;
                        unsigned int mine_23 = remaining_42 >> (unsigned int)lane & 1;
                        unsigned int _vote_38 = __ballot_sync(0xFFFFFFFF, mine_23 != 0 && (int)(key_q_39 >> 16 & 255) == leader_digit_22);
                        unsigned int same_22 = _vote_38;
                        unsigned long long part_12 = 0;
                        if ((same_22 >> (unsigned int)lane & 1) != 0) {
                            part_12 = mass_q_40;
                        }
                        unsigned long long total_2_12 = part_12;
                        unsigned long long _shfl_xor_155 = __shfl_xor_sync(0xFFFFFFFF, total_2_12, 16);
                        total_2_12 = total_2_12 + _shfl_xor_155;
                        unsigned long long _shfl_xor_156 = __shfl_xor_sync(0xFFFFFFFF, total_2_12, 8);
                        total_2_12 = total_2_12 + _shfl_xor_156;
                        unsigned long long _shfl_xor_157 = __shfl_xor_sync(0xFFFFFFFF, total_2_12, 4);
                        total_2_12 = total_2_12 + _shfl_xor_157;
                        unsigned long long _shfl_xor_158 = __shfl_xor_sync(0xFFFFFFFF, total_2_12, 2);
                        total_2_12 = total_2_12 + _shfl_xor_158;
                        unsigned long long _shfl_xor_159 = __shfl_xor_sync(0xFFFFFFFF, total_2_12, 1);
                        total_2_12 = total_2_12 + _shfl_xor_159;
                        unsigned long long group_mass_13 = total_2_12;
                        if (lane == leader_22) {
                            int _popc_30 = __popc(same_22);
                            atomicAdd(&hist_count[leader_digit_22], (unsigned int)_popc_30);
                            unsigned int low_19 = (unsigned int)group_mass_13;
                            uint32_t _shared_atomic_old_22;
                            asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_22) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * (leader_digit_22)))), "r"(static_cast<uint32_t>(low_19)) : "memory");
                            unsigned int old_18 = _shared_atomic_old_22;
                            unsigned int carry_18 = (unsigned int)(old_18 > old_18 + low_19);
                            atomicAdd(&hist_high[leader_digit_22], (unsigned int)(group_mass_13 >> 32) + carry_18);
                        }
                        remaining_42 = remaining_42 & ~same_22;
                    }
                    if (remaining_42 != 0) {
                        int _ffs_23 = __ffs(remaining_42);
                        int leader_23 = _ffs_23 - 1;
                        int _shfl_27 = __shfl_sync(0xFFFFFFFF, (int)(key_q_39 >> 16 & 255), leader_23);
                        int leader_digit_23 = _shfl_27;
                        unsigned int mine_24 = remaining_42 >> (unsigned int)lane & 1;
                        unsigned int _vote_39 = __ballot_sync(0xFFFFFFFF, mine_24 != 0 && (int)(key_q_39 >> 16 & 255) == leader_digit_23);
                        unsigned int same_23 = _vote_39;
                        unsigned long long part_13 = 0;
                        if ((same_23 >> (unsigned int)lane & 1) != 0) {
                            part_13 = mass_q_40;
                        }
                        unsigned long long total_2_13 = part_13;
                        unsigned long long _shfl_xor_160 = __shfl_xor_sync(0xFFFFFFFF, total_2_13, 16);
                        total_2_13 = total_2_13 + _shfl_xor_160;
                        unsigned long long _shfl_xor_161 = __shfl_xor_sync(0xFFFFFFFF, total_2_13, 8);
                        total_2_13 = total_2_13 + _shfl_xor_161;
                        unsigned long long _shfl_xor_162 = __shfl_xor_sync(0xFFFFFFFF, total_2_13, 4);
                        total_2_13 = total_2_13 + _shfl_xor_162;
                        unsigned long long _shfl_xor_163 = __shfl_xor_sync(0xFFFFFFFF, total_2_13, 2);
                        total_2_13 = total_2_13 + _shfl_xor_163;
                        unsigned long long _shfl_xor_164 = __shfl_xor_sync(0xFFFFFFFF, total_2_13, 1);
                        total_2_13 = total_2_13 + _shfl_xor_164;
                        unsigned long long group_mass_14 = total_2_13;
                        if (lane == leader_23) {
                            int _popc_31 = __popc(same_23);
                            atomicAdd(&hist_count[leader_digit_23], (unsigned int)_popc_31);
                            unsigned int low_20 = (unsigned int)group_mass_14;
                            uint32_t _shared_atomic_old_23;
                            asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_23) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * (leader_digit_23)))), "r"(static_cast<uint32_t>(low_20)) : "memory");
                            unsigned int old_19 = _shared_atomic_old_23;
                            unsigned int carry_19 = (unsigned int)(old_19 > old_19 + low_20);
                            atomicAdd(&hist_high[leader_digit_23], (unsigned int)(group_mass_14 >> 32) + carry_19);
                        }
                        remaining_42 = remaining_42 & ~same_23;
                    }
                    if ((remaining_42 >> (unsigned int)lane & 1) != 0) {
                        atomicAdd(&hist_count[(int)(key_q_39 >> 16 & 255)], 1);
                        unsigned int low_21 = (unsigned int)mass_q_40;
                        uint32_t _shared_atomic_old_24;
                        asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_24) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * ((int)(key_q_39 >> 16 & 255))))), "r"(static_cast<uint32_t>(low_21)) : "memory");
                        unsigned int old_20 = _shared_atomic_old_24;
                        unsigned int carry_20 = (unsigned int)(old_20 > old_20 + low_21);
                        atomicAdd(&hist_high[(int)(key_q_39 >> 16 & 255)], (unsigned int)(mass_q_40 >> 32) + carry_20);
                    }
                    int slot_q_43 = tid + 3072;
                    unsigned int key_q_44 = 0;
                    unsigned long long mass_q_45 = 0;
                    int live_q_46 = 0;
                    if (slot_q_43 < 4096) {
                        unsigned int typed_0_28 = hdr[slot_q_43 / 256 * 8 + 4];
                        if (slot_q_43 % 256 < (int)typed_0_28) {
                            key_q_44 = mkey[slot_q_43];
                            mass_q_45 = mmass[slot_q_43];
                            live_q_46 = (int)((key_q_44 & 4278190080u) == prefix_c);
                        }
                    }
                    unsigned int _vote_40 = __ballot_sync(0xFFFFFFFF, live_q_46 != 0);
                    unsigned int remaining_47 = _vote_40;
                    if (remaining_47 != 0) {
                        int _ffs_24 = __ffs(remaining_47);
                        int leader_24 = _ffs_24 - 1;
                        int _shfl_28 = __shfl_sync(0xFFFFFFFF, (int)(key_q_44 >> 16 & 255), leader_24);
                        int leader_digit_24 = _shfl_28;
                        unsigned int mine_25 = remaining_47 >> (unsigned int)lane & 1;
                        unsigned int _vote_41 = __ballot_sync(0xFFFFFFFF, mine_25 != 0 && (int)(key_q_44 >> 16 & 255) == leader_digit_24);
                        unsigned int same_24 = _vote_41;
                        unsigned long long part_14 = 0;
                        if ((same_24 >> (unsigned int)lane & 1) != 0) {
                            part_14 = mass_q_45;
                        }
                        unsigned long long total_2_14 = part_14;
                        unsigned long long _shfl_xor_165 = __shfl_xor_sync(0xFFFFFFFF, total_2_14, 16);
                        total_2_14 = total_2_14 + _shfl_xor_165;
                        unsigned long long _shfl_xor_166 = __shfl_xor_sync(0xFFFFFFFF, total_2_14, 8);
                        total_2_14 = total_2_14 + _shfl_xor_166;
                        unsigned long long _shfl_xor_167 = __shfl_xor_sync(0xFFFFFFFF, total_2_14, 4);
                        total_2_14 = total_2_14 + _shfl_xor_167;
                        unsigned long long _shfl_xor_168 = __shfl_xor_sync(0xFFFFFFFF, total_2_14, 2);
                        total_2_14 = total_2_14 + _shfl_xor_168;
                        unsigned long long _shfl_xor_169 = __shfl_xor_sync(0xFFFFFFFF, total_2_14, 1);
                        total_2_14 = total_2_14 + _shfl_xor_169;
                        unsigned long long group_mass_15 = total_2_14;
                        if (lane == leader_24) {
                            int _popc_32 = __popc(same_24);
                            atomicAdd(&hist_count[leader_digit_24], (unsigned int)_popc_32);
                            unsigned int low_22 = (unsigned int)group_mass_15;
                            uint32_t _shared_atomic_old_25;
                            asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_25) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * (leader_digit_24)))), "r"(static_cast<uint32_t>(low_22)) : "memory");
                            unsigned int old_21 = _shared_atomic_old_25;
                            unsigned int carry_21 = (unsigned int)(old_21 > old_21 + low_22);
                            atomicAdd(&hist_high[leader_digit_24], (unsigned int)(group_mass_15 >> 32) + carry_21);
                        }
                        remaining_47 = remaining_47 & ~same_24;
                    }
                    if (remaining_47 != 0) {
                        int _ffs_25 = __ffs(remaining_47);
                        int leader_25 = _ffs_25 - 1;
                        int _shfl_29 = __shfl_sync(0xFFFFFFFF, (int)(key_q_44 >> 16 & 255), leader_25);
                        int leader_digit_25 = _shfl_29;
                        unsigned int mine_26 = remaining_47 >> (unsigned int)lane & 1;
                        unsigned int _vote_42 = __ballot_sync(0xFFFFFFFF, mine_26 != 0 && (int)(key_q_44 >> 16 & 255) == leader_digit_25);
                        unsigned int same_25 = _vote_42;
                        unsigned long long part_15 = 0;
                        if ((same_25 >> (unsigned int)lane & 1) != 0) {
                            part_15 = mass_q_45;
                        }
                        unsigned long long total_2_15 = part_15;
                        unsigned long long _shfl_xor_170 = __shfl_xor_sync(0xFFFFFFFF, total_2_15, 16);
                        total_2_15 = total_2_15 + _shfl_xor_170;
                        unsigned long long _shfl_xor_171 = __shfl_xor_sync(0xFFFFFFFF, total_2_15, 8);
                        total_2_15 = total_2_15 + _shfl_xor_171;
                        unsigned long long _shfl_xor_172 = __shfl_xor_sync(0xFFFFFFFF, total_2_15, 4);
                        total_2_15 = total_2_15 + _shfl_xor_172;
                        unsigned long long _shfl_xor_173 = __shfl_xor_sync(0xFFFFFFFF, total_2_15, 2);
                        total_2_15 = total_2_15 + _shfl_xor_173;
                        unsigned long long _shfl_xor_174 = __shfl_xor_sync(0xFFFFFFFF, total_2_15, 1);
                        total_2_15 = total_2_15 + _shfl_xor_174;
                        unsigned long long group_mass_16 = total_2_15;
                        if (lane == leader_25) {
                            int _popc_33 = __popc(same_25);
                            atomicAdd(&hist_count[leader_digit_25], (unsigned int)_popc_33);
                            unsigned int low_23 = (unsigned int)group_mass_16;
                            uint32_t _shared_atomic_old_26;
                            asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_26) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * (leader_digit_25)))), "r"(static_cast<uint32_t>(low_23)) : "memory");
                            unsigned int old_22 = _shared_atomic_old_26;
                            unsigned int carry_22 = (unsigned int)(old_22 > old_22 + low_23);
                            atomicAdd(&hist_high[leader_digit_25], (unsigned int)(group_mass_16 >> 32) + carry_22);
                        }
                        remaining_47 = remaining_47 & ~same_25;
                    }
                    if ((remaining_47 >> (unsigned int)lane & 1) != 0) {
                        atomicAdd(&hist_count[(int)(key_q_44 >> 16 & 255)], 1);
                        unsigned int low_24 = (unsigned int)mass_q_45;
                        uint32_t _shared_atomic_old_27;
                        asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_27) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * ((int)(key_q_44 >> 16 & 255))))), "r"(static_cast<uint32_t>(low_24)) : "memory");
                        unsigned int old_23 = _shared_atomic_old_27;
                        unsigned int carry_23 = (unsigned int)(old_23 > old_23 + low_24);
                        atomicAdd(&hist_high[(int)(key_q_44 >> 16 & 255)], (unsigned int)(mass_q_45 >> 32) + carry_23);
                    }
                    __syncthreads();
                    if (warp == 0) {
                        unsigned long long lane_mass_1 = 0;
                        unsigned int lane_count_1 = 0;
                        unsigned int typed_0_29 = hist_low[255 - 8 * lane];
                        unsigned int typed_1_14 = hist_high[255 - 8 * lane];
                        unsigned long long value_2_7 = (unsigned long long)typed_0_29 | (unsigned long long)typed_1_14 << 32;
                        lane_mass_1 = lane_mass_1 + value_2_7;
                        unsigned int typed_3_10 = hist_count[255 - 8 * lane];
                        lane_count_1 = lane_count_1 + typed_3_10;
                        unsigned int typed_4_8 = hist_low[255 - 8 * lane - 1];
                        unsigned int typed_8_5 = hist_high[255 - 8 * lane - 1];
                        unsigned long long value_10_2 = (unsigned long long)typed_4_8 | (unsigned long long)typed_8_5 << 32;
                        lane_mass_1 = lane_mass_1 + value_10_2;
                        unsigned int typed_28_2 = hist_count[255 - 8 * lane - 1];
                        lane_count_1 = lane_count_1 + typed_28_2;
                        unsigned int typed_29_2 = hist_low[255 - 8 * lane - 2];
                        unsigned int typed_30 = hist_high[255 - 8 * lane - 2];
                        unsigned long long value_31 = (unsigned long long)typed_29_2 | (unsigned long long)typed_30 << 32;
                        lane_mass_1 = lane_mass_1 + value_31;
                        unsigned int typed_32_1 = hist_count[255 - 8 * lane - 2];
                        lane_count_1 = lane_count_1 + typed_32_1;
                        unsigned int typed_33_1 = hist_low[255 - 8 * lane - 3];
                        unsigned int typed_34 = hist_high[255 - 8 * lane - 3];
                        unsigned long long value_35 = (unsigned long long)typed_33_1 | (unsigned long long)typed_34 << 32;
                        lane_mass_1 = lane_mass_1 + value_35;
                        unsigned int typed_36_2 = hist_count[255 - 8 * lane - 3];
                        lane_count_1 = lane_count_1 + typed_36_2;
                        unsigned int typed_37_1 = hist_low[255 - 8 * lane - 4];
                        unsigned int typed_38_1 = hist_high[255 - 8 * lane - 4];
                        unsigned long long value_39 = (unsigned long long)typed_37_1 | (unsigned long long)typed_38_1 << 32;
                        lane_mass_1 = lane_mass_1 + value_39;
                        unsigned int typed_40_1 = hist_count[255 - 8 * lane - 4];
                        lane_count_1 = lane_count_1 + typed_40_1;
                        unsigned int typed_41_1 = hist_low[255 - 8 * lane - 5];
                        unsigned int typed_42_1 = hist_high[255 - 8 * lane - 5];
                        unsigned long long value_43 = (unsigned long long)typed_41_1 | (unsigned long long)typed_42_1 << 32;
                        lane_mass_1 = lane_mass_1 + value_43;
                        unsigned int typed_44_1 = hist_count[255 - 8 * lane - 5];
                        lane_count_1 = lane_count_1 + typed_44_1;
                        unsigned int typed_45_2 = hist_low[255 - 8 * lane - 6];
                        unsigned int typed_46 = hist_high[255 - 8 * lane - 6];
                        unsigned long long value_47_1 = (unsigned long long)typed_45_2 | (unsigned long long)typed_46 << 32;
                        lane_mass_1 = lane_mass_1 + value_47_1;
                        unsigned int typed_48_1 = hist_count[255 - 8 * lane - 6];
                        lane_count_1 = lane_count_1 + typed_48_1;
                        unsigned int typed_49_2 = hist_low[255 - 8 * lane - 7];
                        unsigned int typed_50_1 = hist_high[255 - 8 * lane - 7];
                        unsigned long long value_51 = (unsigned long long)typed_49_2 | (unsigned long long)typed_50_1 << 32;
                        lane_mass_1 = lane_mass_1 + value_51;
                        unsigned int typed_52_1 = hist_count[255 - 8 * lane - 7];
                        lane_count_1 = lane_count_1 + typed_52_1;
                        unsigned long long inclusive_1 = lane_mass_1;
                        unsigned long long _shfl_up_5 = __shfl_up_sync(0xFFFFFFFF, inclusive_1, 1, 32);
                        unsigned long long carried_1 = _shfl_up_5;
                        if (lane >= 1) {
                            inclusive_1 = inclusive_1 + carried_1;
                        }
                        unsigned long long _shfl_up_6 = __shfl_up_sync(0xFFFFFFFF, inclusive_1, 2, 32);
                        unsigned long long carried_53_1 = _shfl_up_6;
                        if (lane >= 2) {
                            inclusive_1 = inclusive_1 + carried_53_1;
                        }
                        unsigned long long _shfl_up_7 = __shfl_up_sync(0xFFFFFFFF, inclusive_1, 4, 32);
                        unsigned long long carried_54_1 = _shfl_up_7;
                        if (lane >= 4) {
                            inclusive_1 = inclusive_1 + carried_54_1;
                        }
                        unsigned long long _shfl_up_8 = __shfl_up_sync(0xFFFFFFFF, inclusive_1, 8, 32);
                        unsigned long long carried_55_1 = _shfl_up_8;
                        if (lane >= 8) {
                            inclusive_1 = inclusive_1 + carried_55_1;
                        }
                        unsigned long long _shfl_up_9 = __shfl_up_sync(0xFFFFFFFF, inclusive_1, 16, 32);
                        unsigned long long carried_56 = _shfl_up_9;
                        if (lane >= 16) {
                            inclusive_1 = inclusive_1 + carried_56;
                        }
                        unsigned long long exclusive_1 = inclusive_1 - lane_mass_1;
                        unsigned long long running_1 = above_c + exclusive_1;
                        uint32_t _warp_scan_sum_u32_6 = lane_count_1;
                        asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_6) : "r"(1));
                        asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_6) : "r"(2));
                        asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_6) : "r"(4));
                        asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_6) : "r"(8));
                        asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_6) : "r"(16));
                        unsigned int running_count_1 = count_above + _warp_scan_sum_u32_6 - lane_count_1;
                        int chosen_1 = -1;
                        unsigned long long chosen_above_1 = 0;
                        unsigned int chosen_count_above_1 = 0;
                        unsigned int chosen_count_1 = 0;
                        unsigned long long chosen_mass_1 = 0;
                        unsigned int bin_count_1 = hist_count[255 - 8 * lane];
                        unsigned int typed_57_2 = hist_low[255 - 8 * lane];
                        unsigned int typed_58 = hist_high[255 - 8 * lane];
                        unsigned long long value_59 = (unsigned long long)typed_57_2 | (unsigned long long)typed_58 << 32;
                        unsigned long long bin_mass_1 = value_59;
                        if (bin_count_1 > 0 && running_1 < thr) {
                            chosen_1 = 8 * lane;
                            chosen_above_1 = running_1;
                            chosen_count_above_1 = running_count_1;
                            chosen_count_1 = bin_count_1;
                            chosen_mass_1 = bin_mass_1;
                        }
                        running_1 = running_1 + bin_mass_1;
                        running_count_1 = running_count_1 + bin_count_1;
                        unsigned int bin_count_60 = hist_count[255 - 8 * lane - 1];
                        unsigned int typed_61_1 = hist_low[255 - 8 * lane - 1];
                        unsigned int typed_62 = hist_high[255 - 8 * lane - 1];
                        unsigned long long value_63 = (unsigned long long)typed_61_1 | (unsigned long long)typed_62 << 32;
                        unsigned long long bin_mass_64 = value_63;
                        if (bin_count_60 > 0 && running_1 < thr) {
                            chosen_1 = 8 * lane + 1;
                            chosen_above_1 = running_1;
                            chosen_count_above_1 = running_count_1;
                            chosen_count_1 = bin_count_60;
                            chosen_mass_1 = bin_mass_64;
                        }
                        running_1 = running_1 + bin_mass_64;
                        running_count_1 = running_count_1 + bin_count_60;
                        unsigned int bin_count_65 = hist_count[255 - 8 * lane - 2];
                        unsigned int typed_66_2 = hist_low[255 - 8 * lane - 2];
                        unsigned int typed_67 = hist_high[255 - 8 * lane - 2];
                        unsigned long long value_68_1 = (unsigned long long)typed_66_2 | (unsigned long long)typed_67 << 32;
                        unsigned long long bin_mass_69 = value_68_1;
                        if (bin_count_65 > 0 && running_1 < thr) {
                            chosen_1 = 8 * lane + 2;
                            chosen_above_1 = running_1;
                            chosen_count_above_1 = running_count_1;
                            chosen_count_1 = bin_count_65;
                            chosen_mass_1 = bin_mass_69;
                        }
                        running_1 = running_1 + bin_mass_69;
                        running_count_1 = running_count_1 + bin_count_65;
                        unsigned int bin_count_70 = hist_count[255 - 8 * lane - 3];
                        unsigned int typed_71_2 = hist_low[255 - 8 * lane - 3];
                        unsigned int typed_72 = hist_high[255 - 8 * lane - 3];
                        unsigned long long value_73 = (unsigned long long)typed_71_2 | (unsigned long long)typed_72 << 32;
                        unsigned long long bin_mass_74 = value_73;
                        if (bin_count_70 > 0 && running_1 < thr) {
                            chosen_1 = 8 * lane + 3;
                            chosen_above_1 = running_1;
                            chosen_count_above_1 = running_count_1;
                            chosen_count_1 = bin_count_70;
                            chosen_mass_1 = bin_mass_74;
                        }
                        running_1 = running_1 + bin_mass_74;
                        running_count_1 = running_count_1 + bin_count_70;
                        unsigned int bin_count_75 = hist_count[255 - 8 * lane - 4];
                        unsigned int typed_76_1 = hist_low[255 - 8 * lane - 4];
                        unsigned int typed_77_1 = hist_high[255 - 8 * lane - 4];
                        unsigned long long value_78 = (unsigned long long)typed_76_1 | (unsigned long long)typed_77_1 << 32;
                        unsigned long long bin_mass_79 = value_78;
                        if (bin_count_75 > 0 && running_1 < thr) {
                            chosen_1 = 8 * lane + 4;
                            chosen_above_1 = running_1;
                            chosen_count_above_1 = running_count_1;
                            chosen_count_1 = bin_count_75;
                            chosen_mass_1 = bin_mass_79;
                        }
                        running_1 = running_1 + bin_mass_79;
                        running_count_1 = running_count_1 + bin_count_75;
                        unsigned int bin_count_80 = hist_count[255 - 8 * lane - 5];
                        unsigned int typed_81_1 = hist_low[255 - 8 * lane - 5];
                        unsigned int typed_82 = hist_high[255 - 8 * lane - 5];
                        unsigned long long value_83 = (unsigned long long)typed_81_1 | (unsigned long long)typed_82 << 32;
                        unsigned long long bin_mass_84 = value_83;
                        if (bin_count_80 > 0 && running_1 < thr) {
                            chosen_1 = 8 * lane + 5;
                            chosen_above_1 = running_1;
                            chosen_count_above_1 = running_count_1;
                            chosen_count_1 = bin_count_80;
                            chosen_mass_1 = bin_mass_84;
                        }
                        running_1 = running_1 + bin_mass_84;
                        running_count_1 = running_count_1 + bin_count_80;
                        unsigned int bin_count_85 = hist_count[255 - 8 * lane - 6];
                        unsigned int typed_86_1 = hist_low[255 - 8 * lane - 6];
                        unsigned int typed_87_1 = hist_high[255 - 8 * lane - 6];
                        unsigned long long value_88 = (unsigned long long)typed_86_1 | (unsigned long long)typed_87_1 << 32;
                        unsigned long long bin_mass_89 = value_88;
                        if (bin_count_85 > 0 && running_1 < thr) {
                            chosen_1 = 8 * lane + 6;
                            chosen_above_1 = running_1;
                            chosen_count_above_1 = running_count_1;
                            chosen_count_1 = bin_count_85;
                            chosen_mass_1 = bin_mass_89;
                        }
                        running_1 = running_1 + bin_mass_89;
                        running_count_1 = running_count_1 + bin_count_85;
                        unsigned int bin_count_90 = hist_count[255 - 8 * lane - 7];
                        unsigned int typed_91_2 = hist_low[255 - 8 * lane - 7];
                        unsigned int typed_92_1 = hist_high[255 - 8 * lane - 7];
                        unsigned long long value_93 = (unsigned long long)typed_91_2 | (unsigned long long)typed_92_1 << 32;
                        unsigned long long bin_mass_94 = value_93;
                        if (bin_count_90 > 0 && running_1 < thr) {
                            chosen_1 = 8 * lane + 7;
                            chosen_above_1 = running_1;
                            chosen_count_above_1 = running_count_1;
                            chosen_count_1 = bin_count_90;
                            chosen_mass_1 = bin_mass_94;
                        }
                        running_1 = running_1 + bin_mass_94;
                        running_count_1 = running_count_1 + bin_count_90;
                        int best_95 = chosen_1;
                        int _shfl_xor_175 = __shfl_xor_sync(0xFFFFFFFF, best_95, 16);
                        int other_96_1 = _shfl_xor_175;
                        best_95 = ((other_96_1 > best_95) ? other_96_1 : best_95);
                        int _shfl_xor_176 = __shfl_xor_sync(0xFFFFFFFF, best_95, 8);
                        int other_97_1 = _shfl_xor_176;
                        best_95 = ((other_97_1 > best_95) ? other_97_1 : best_95);
                        int _shfl_xor_177 = __shfl_xor_sync(0xFFFFFFFF, best_95, 4);
                        int other_98_1 = _shfl_xor_177;
                        best_95 = ((other_98_1 > best_95) ? other_98_1 : best_95);
                        int _shfl_xor_178 = __shfl_xor_sync(0xFFFFFFFF, best_95, 2);
                        int other_99_1 = _shfl_xor_178;
                        best_95 = ((other_99_1 > best_95) ? other_99_1 : best_95);
                        int _shfl_xor_179 = __shfl_xor_sync(0xFFFFFFFF, best_95, 1);
                        int other_100 = _shfl_xor_179;
                        best_95 = ((other_100 > best_95) ? other_100 : best_95);
                        int lowest_1 = best_95;
                        if (chosen_1 == lowest_1 && chosen_1 >= 0) {
                            s32[0] = (unsigned int)(255 - chosen_1);
                            s32[3] = chosen_count_above_1;
                            s32[4] = chosen_count_1;
                            s64[0] = chosen_above_1;
                            s64[9] = chosen_mass_1;
                        }
                    }
                    __syncthreads();
                    unsigned int typed_48_2 = s32[0];
                    prefix_c = prefix_c | typed_48_2 << 16;
                    above_c = s64[0];
                    count_above = s32[3];
                    __syncthreads();
                    if (tid < 256) {
                        hist_count[tid] = 0;
                        hist_low[tid] = 0;
                        hist_high[tid] = 0;
                    }
                    __syncthreads();
                    int slot_q_49 = tid;
                    unsigned int key_q_50 = 0;
                    unsigned long long mass_q_51 = 0;
                    int live_q_52 = 0;
                    if (slot_q_49 < 4096) {
                        unsigned int typed_0_30 = hdr[slot_q_49 / 256 * 8 + 4];
                        if (slot_q_49 % 256 < (int)typed_0_30) {
                            key_q_50 = mkey[slot_q_49];
                            mass_q_51 = mmass[slot_q_49];
                            live_q_52 = (int)((key_q_50 & 4294901760u) == prefix_c);
                        }
                    }
                    unsigned int _vote_43 = __ballot_sync(0xFFFFFFFF, live_q_52 != 0);
                    unsigned int remaining_53 = _vote_43;
                    if (remaining_53 != 0) {
                        int _ffs_26 = __ffs(remaining_53);
                        int leader_26 = _ffs_26 - 1;
                        int _shfl_30 = __shfl_sync(0xFFFFFFFF, (int)(key_q_50 >> 8 & 255), leader_26);
                        int leader_digit_26 = _shfl_30;
                        unsigned int mine_27 = remaining_53 >> (unsigned int)lane & 1;
                        unsigned int _vote_44 = __ballot_sync(0xFFFFFFFF, mine_27 != 0 && (int)(key_q_50 >> 8 & 255) == leader_digit_26);
                        unsigned int same_26 = _vote_44;
                        unsigned long long part_16 = 0;
                        if ((same_26 >> (unsigned int)lane & 1) != 0) {
                            part_16 = mass_q_51;
                        }
                        unsigned long long total_2_16 = part_16;
                        unsigned long long _shfl_xor_180 = __shfl_xor_sync(0xFFFFFFFF, total_2_16, 16);
                        total_2_16 = total_2_16 + _shfl_xor_180;
                        unsigned long long _shfl_xor_181 = __shfl_xor_sync(0xFFFFFFFF, total_2_16, 8);
                        total_2_16 = total_2_16 + _shfl_xor_181;
                        unsigned long long _shfl_xor_182 = __shfl_xor_sync(0xFFFFFFFF, total_2_16, 4);
                        total_2_16 = total_2_16 + _shfl_xor_182;
                        unsigned long long _shfl_xor_183 = __shfl_xor_sync(0xFFFFFFFF, total_2_16, 2);
                        total_2_16 = total_2_16 + _shfl_xor_183;
                        unsigned long long _shfl_xor_184 = __shfl_xor_sync(0xFFFFFFFF, total_2_16, 1);
                        total_2_16 = total_2_16 + _shfl_xor_184;
                        unsigned long long group_mass_17 = total_2_16;
                        if (lane == leader_26) {
                            int _popc_34 = __popc(same_26);
                            atomicAdd(&hist_count[leader_digit_26], (unsigned int)_popc_34);
                            unsigned int low_25 = (unsigned int)group_mass_17;
                            uint32_t _shared_atomic_old_28;
                            asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_28) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * (leader_digit_26)))), "r"(static_cast<uint32_t>(low_25)) : "memory");
                            unsigned int old_24 = _shared_atomic_old_28;
                            unsigned int carry_24 = (unsigned int)(old_24 > old_24 + low_25);
                            atomicAdd(&hist_high[leader_digit_26], (unsigned int)(group_mass_17 >> 32) + carry_24);
                        }
                        remaining_53 = remaining_53 & ~same_26;
                    }
                    if (remaining_53 != 0) {
                        int _ffs_27 = __ffs(remaining_53);
                        int leader_27 = _ffs_27 - 1;
                        int _shfl_31 = __shfl_sync(0xFFFFFFFF, (int)(key_q_50 >> 8 & 255), leader_27);
                        int leader_digit_27 = _shfl_31;
                        unsigned int mine_28 = remaining_53 >> (unsigned int)lane & 1;
                        unsigned int _vote_45 = __ballot_sync(0xFFFFFFFF, mine_28 != 0 && (int)(key_q_50 >> 8 & 255) == leader_digit_27);
                        unsigned int same_27 = _vote_45;
                        unsigned long long part_17 = 0;
                        if ((same_27 >> (unsigned int)lane & 1) != 0) {
                            part_17 = mass_q_51;
                        }
                        unsigned long long total_2_17 = part_17;
                        unsigned long long _shfl_xor_185 = __shfl_xor_sync(0xFFFFFFFF, total_2_17, 16);
                        total_2_17 = total_2_17 + _shfl_xor_185;
                        unsigned long long _shfl_xor_186 = __shfl_xor_sync(0xFFFFFFFF, total_2_17, 8);
                        total_2_17 = total_2_17 + _shfl_xor_186;
                        unsigned long long _shfl_xor_187 = __shfl_xor_sync(0xFFFFFFFF, total_2_17, 4);
                        total_2_17 = total_2_17 + _shfl_xor_187;
                        unsigned long long _shfl_xor_188 = __shfl_xor_sync(0xFFFFFFFF, total_2_17, 2);
                        total_2_17 = total_2_17 + _shfl_xor_188;
                        unsigned long long _shfl_xor_189 = __shfl_xor_sync(0xFFFFFFFF, total_2_17, 1);
                        total_2_17 = total_2_17 + _shfl_xor_189;
                        unsigned long long group_mass_18 = total_2_17;
                        if (lane == leader_27) {
                            int _popc_35 = __popc(same_27);
                            atomicAdd(&hist_count[leader_digit_27], (unsigned int)_popc_35);
                            unsigned int low_26 = (unsigned int)group_mass_18;
                            uint32_t _shared_atomic_old_29;
                            asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_29) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * (leader_digit_27)))), "r"(static_cast<uint32_t>(low_26)) : "memory");
                            unsigned int old_25 = _shared_atomic_old_29;
                            unsigned int carry_25 = (unsigned int)(old_25 > old_25 + low_26);
                            atomicAdd(&hist_high[leader_digit_27], (unsigned int)(group_mass_18 >> 32) + carry_25);
                        }
                        remaining_53 = remaining_53 & ~same_27;
                    }
                    if ((remaining_53 >> (unsigned int)lane & 1) != 0) {
                        atomicAdd(&hist_count[(int)(key_q_50 >> 8 & 255)], 1);
                        unsigned int low_27 = (unsigned int)mass_q_51;
                        uint32_t _shared_atomic_old_30;
                        asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_30) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * ((int)(key_q_50 >> 8 & 255))))), "r"(static_cast<uint32_t>(low_27)) : "memory");
                        unsigned int old_26 = _shared_atomic_old_30;
                        unsigned int carry_26 = (unsigned int)(old_26 > old_26 + low_27);
                        atomicAdd(&hist_high[(int)(key_q_50 >> 8 & 255)], (unsigned int)(mass_q_51 >> 32) + carry_26);
                    }
                    int slot_q_54 = tid + 1024;
                    unsigned int key_q_55 = 0;
                    unsigned long long mass_q_56 = 0;
                    int live_q_57 = 0;
                    if (slot_q_54 < 4096) {
                        unsigned int typed_0_31 = hdr[slot_q_54 / 256 * 8 + 4];
                        if (slot_q_54 % 256 < (int)typed_0_31) {
                            key_q_55 = mkey[slot_q_54];
                            mass_q_56 = mmass[slot_q_54];
                            live_q_57 = (int)((key_q_55 & 4294901760u) == prefix_c);
                        }
                    }
                    unsigned int _vote_46 = __ballot_sync(0xFFFFFFFF, live_q_57 != 0);
                    unsigned int remaining_58 = _vote_46;
                    if (remaining_58 != 0) {
                        int _ffs_28 = __ffs(remaining_58);
                        int leader_28 = _ffs_28 - 1;
                        int _shfl_32 = __shfl_sync(0xFFFFFFFF, (int)(key_q_55 >> 8 & 255), leader_28);
                        int leader_digit_28 = _shfl_32;
                        unsigned int mine_29 = remaining_58 >> (unsigned int)lane & 1;
                        unsigned int _vote_47 = __ballot_sync(0xFFFFFFFF, mine_29 != 0 && (int)(key_q_55 >> 8 & 255) == leader_digit_28);
                        unsigned int same_28 = _vote_47;
                        unsigned long long part_18 = 0;
                        if ((same_28 >> (unsigned int)lane & 1) != 0) {
                            part_18 = mass_q_56;
                        }
                        unsigned long long total_2_18 = part_18;
                        unsigned long long _shfl_xor_190 = __shfl_xor_sync(0xFFFFFFFF, total_2_18, 16);
                        total_2_18 = total_2_18 + _shfl_xor_190;
                        unsigned long long _shfl_xor_191 = __shfl_xor_sync(0xFFFFFFFF, total_2_18, 8);
                        total_2_18 = total_2_18 + _shfl_xor_191;
                        unsigned long long _shfl_xor_192 = __shfl_xor_sync(0xFFFFFFFF, total_2_18, 4);
                        total_2_18 = total_2_18 + _shfl_xor_192;
                        unsigned long long _shfl_xor_193 = __shfl_xor_sync(0xFFFFFFFF, total_2_18, 2);
                        total_2_18 = total_2_18 + _shfl_xor_193;
                        unsigned long long _shfl_xor_194 = __shfl_xor_sync(0xFFFFFFFF, total_2_18, 1);
                        total_2_18 = total_2_18 + _shfl_xor_194;
                        unsigned long long group_mass_19 = total_2_18;
                        if (lane == leader_28) {
                            int _popc_36 = __popc(same_28);
                            atomicAdd(&hist_count[leader_digit_28], (unsigned int)_popc_36);
                            unsigned int low_28 = (unsigned int)group_mass_19;
                            uint32_t _shared_atomic_old_31;
                            asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_31) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * (leader_digit_28)))), "r"(static_cast<uint32_t>(low_28)) : "memory");
                            unsigned int old_27 = _shared_atomic_old_31;
                            unsigned int carry_27 = (unsigned int)(old_27 > old_27 + low_28);
                            atomicAdd(&hist_high[leader_digit_28], (unsigned int)(group_mass_19 >> 32) + carry_27);
                        }
                        remaining_58 = remaining_58 & ~same_28;
                    }
                    if (remaining_58 != 0) {
                        int _ffs_29 = __ffs(remaining_58);
                        int leader_29 = _ffs_29 - 1;
                        int _shfl_33 = __shfl_sync(0xFFFFFFFF, (int)(key_q_55 >> 8 & 255), leader_29);
                        int leader_digit_29 = _shfl_33;
                        unsigned int mine_30 = remaining_58 >> (unsigned int)lane & 1;
                        unsigned int _vote_48 = __ballot_sync(0xFFFFFFFF, mine_30 != 0 && (int)(key_q_55 >> 8 & 255) == leader_digit_29);
                        unsigned int same_29 = _vote_48;
                        unsigned long long part_19 = 0;
                        if ((same_29 >> (unsigned int)lane & 1) != 0) {
                            part_19 = mass_q_56;
                        }
                        unsigned long long total_2_19 = part_19;
                        unsigned long long _shfl_xor_195 = __shfl_xor_sync(0xFFFFFFFF, total_2_19, 16);
                        total_2_19 = total_2_19 + _shfl_xor_195;
                        unsigned long long _shfl_xor_196 = __shfl_xor_sync(0xFFFFFFFF, total_2_19, 8);
                        total_2_19 = total_2_19 + _shfl_xor_196;
                        unsigned long long _shfl_xor_197 = __shfl_xor_sync(0xFFFFFFFF, total_2_19, 4);
                        total_2_19 = total_2_19 + _shfl_xor_197;
                        unsigned long long _shfl_xor_198 = __shfl_xor_sync(0xFFFFFFFF, total_2_19, 2);
                        total_2_19 = total_2_19 + _shfl_xor_198;
                        unsigned long long _shfl_xor_199 = __shfl_xor_sync(0xFFFFFFFF, total_2_19, 1);
                        total_2_19 = total_2_19 + _shfl_xor_199;
                        unsigned long long group_mass_20 = total_2_19;
                        if (lane == leader_29) {
                            int _popc_37 = __popc(same_29);
                            atomicAdd(&hist_count[leader_digit_29], (unsigned int)_popc_37);
                            unsigned int low_29 = (unsigned int)group_mass_20;
                            uint32_t _shared_atomic_old_32;
                            asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_32) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * (leader_digit_29)))), "r"(static_cast<uint32_t>(low_29)) : "memory");
                            unsigned int old_28 = _shared_atomic_old_32;
                            unsigned int carry_28 = (unsigned int)(old_28 > old_28 + low_29);
                            atomicAdd(&hist_high[leader_digit_29], (unsigned int)(group_mass_20 >> 32) + carry_28);
                        }
                        remaining_58 = remaining_58 & ~same_29;
                    }
                    if ((remaining_58 >> (unsigned int)lane & 1) != 0) {
                        atomicAdd(&hist_count[(int)(key_q_55 >> 8 & 255)], 1);
                        unsigned int low_30 = (unsigned int)mass_q_56;
                        uint32_t _shared_atomic_old_33;
                        asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_33) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * ((int)(key_q_55 >> 8 & 255))))), "r"(static_cast<uint32_t>(low_30)) : "memory");
                        unsigned int old_29 = _shared_atomic_old_33;
                        unsigned int carry_29 = (unsigned int)(old_29 > old_29 + low_30);
                        atomicAdd(&hist_high[(int)(key_q_55 >> 8 & 255)], (unsigned int)(mass_q_56 >> 32) + carry_29);
                    }
                    int slot_q_59 = tid + 2048;
                    unsigned int key_q_60 = 0;
                    unsigned long long mass_q_61 = 0;
                    int live_q_62 = 0;
                    if (slot_q_59 < 4096) {
                        unsigned int typed_0_32 = hdr[slot_q_59 / 256 * 8 + 4];
                        if (slot_q_59 % 256 < (int)typed_0_32) {
                            key_q_60 = mkey[slot_q_59];
                            mass_q_61 = mmass[slot_q_59];
                            live_q_62 = (int)((key_q_60 & 4294901760u) == prefix_c);
                        }
                    }
                    unsigned int _vote_49 = __ballot_sync(0xFFFFFFFF, live_q_62 != 0);
                    unsigned int remaining_63 = _vote_49;
                    if (remaining_63 != 0) {
                        int _ffs_30 = __ffs(remaining_63);
                        int leader_30 = _ffs_30 - 1;
                        int _shfl_34 = __shfl_sync(0xFFFFFFFF, (int)(key_q_60 >> 8 & 255), leader_30);
                        int leader_digit_30 = _shfl_34;
                        unsigned int mine_31 = remaining_63 >> (unsigned int)lane & 1;
                        unsigned int _vote_50 = __ballot_sync(0xFFFFFFFF, mine_31 != 0 && (int)(key_q_60 >> 8 & 255) == leader_digit_30);
                        unsigned int same_30 = _vote_50;
                        unsigned long long part_20 = 0;
                        if ((same_30 >> (unsigned int)lane & 1) != 0) {
                            part_20 = mass_q_61;
                        }
                        unsigned long long total_2_20 = part_20;
                        unsigned long long _shfl_xor_200 = __shfl_xor_sync(0xFFFFFFFF, total_2_20, 16);
                        total_2_20 = total_2_20 + _shfl_xor_200;
                        unsigned long long _shfl_xor_201 = __shfl_xor_sync(0xFFFFFFFF, total_2_20, 8);
                        total_2_20 = total_2_20 + _shfl_xor_201;
                        unsigned long long _shfl_xor_202 = __shfl_xor_sync(0xFFFFFFFF, total_2_20, 4);
                        total_2_20 = total_2_20 + _shfl_xor_202;
                        unsigned long long _shfl_xor_203 = __shfl_xor_sync(0xFFFFFFFF, total_2_20, 2);
                        total_2_20 = total_2_20 + _shfl_xor_203;
                        unsigned long long _shfl_xor_204 = __shfl_xor_sync(0xFFFFFFFF, total_2_20, 1);
                        total_2_20 = total_2_20 + _shfl_xor_204;
                        unsigned long long group_mass_21 = total_2_20;
                        if (lane == leader_30) {
                            int _popc_38 = __popc(same_30);
                            atomicAdd(&hist_count[leader_digit_30], (unsigned int)_popc_38);
                            unsigned int low_31 = (unsigned int)group_mass_21;
                            uint32_t _shared_atomic_old_34;
                            asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_34) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * (leader_digit_30)))), "r"(static_cast<uint32_t>(low_31)) : "memory");
                            unsigned int old_30 = _shared_atomic_old_34;
                            unsigned int carry_30 = (unsigned int)(old_30 > old_30 + low_31);
                            atomicAdd(&hist_high[leader_digit_30], (unsigned int)(group_mass_21 >> 32) + carry_30);
                        }
                        remaining_63 = remaining_63 & ~same_30;
                    }
                    if (remaining_63 != 0) {
                        int _ffs_31 = __ffs(remaining_63);
                        int leader_31 = _ffs_31 - 1;
                        int _shfl_35 = __shfl_sync(0xFFFFFFFF, (int)(key_q_60 >> 8 & 255), leader_31);
                        int leader_digit_31 = _shfl_35;
                        unsigned int mine_32 = remaining_63 >> (unsigned int)lane & 1;
                        unsigned int _vote_51 = __ballot_sync(0xFFFFFFFF, mine_32 != 0 && (int)(key_q_60 >> 8 & 255) == leader_digit_31);
                        unsigned int same_31 = _vote_51;
                        unsigned long long part_21 = 0;
                        if ((same_31 >> (unsigned int)lane & 1) != 0) {
                            part_21 = mass_q_61;
                        }
                        unsigned long long total_2_21 = part_21;
                        unsigned long long _shfl_xor_205 = __shfl_xor_sync(0xFFFFFFFF, total_2_21, 16);
                        total_2_21 = total_2_21 + _shfl_xor_205;
                        unsigned long long _shfl_xor_206 = __shfl_xor_sync(0xFFFFFFFF, total_2_21, 8);
                        total_2_21 = total_2_21 + _shfl_xor_206;
                        unsigned long long _shfl_xor_207 = __shfl_xor_sync(0xFFFFFFFF, total_2_21, 4);
                        total_2_21 = total_2_21 + _shfl_xor_207;
                        unsigned long long _shfl_xor_208 = __shfl_xor_sync(0xFFFFFFFF, total_2_21, 2);
                        total_2_21 = total_2_21 + _shfl_xor_208;
                        unsigned long long _shfl_xor_209 = __shfl_xor_sync(0xFFFFFFFF, total_2_21, 1);
                        total_2_21 = total_2_21 + _shfl_xor_209;
                        unsigned long long group_mass_22 = total_2_21;
                        if (lane == leader_31) {
                            int _popc_39 = __popc(same_31);
                            atomicAdd(&hist_count[leader_digit_31], (unsigned int)_popc_39);
                            unsigned int low_32 = (unsigned int)group_mass_22;
                            uint32_t _shared_atomic_old_35;
                            asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_35) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * (leader_digit_31)))), "r"(static_cast<uint32_t>(low_32)) : "memory");
                            unsigned int old_31 = _shared_atomic_old_35;
                            unsigned int carry_31 = (unsigned int)(old_31 > old_31 + low_32);
                            atomicAdd(&hist_high[leader_digit_31], (unsigned int)(group_mass_22 >> 32) + carry_31);
                        }
                        remaining_63 = remaining_63 & ~same_31;
                    }
                    if ((remaining_63 >> (unsigned int)lane & 1) != 0) {
                        atomicAdd(&hist_count[(int)(key_q_60 >> 8 & 255)], 1);
                        unsigned int low_33 = (unsigned int)mass_q_61;
                        uint32_t _shared_atomic_old_36;
                        asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_36) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * ((int)(key_q_60 >> 8 & 255))))), "r"(static_cast<uint32_t>(low_33)) : "memory");
                        unsigned int old_32 = _shared_atomic_old_36;
                        unsigned int carry_32 = (unsigned int)(old_32 > old_32 + low_33);
                        atomicAdd(&hist_high[(int)(key_q_60 >> 8 & 255)], (unsigned int)(mass_q_61 >> 32) + carry_32);
                    }
                    int slot_q_64 = tid + 3072;
                    unsigned int key_q_65 = 0;
                    unsigned long long mass_q_66 = 0;
                    int live_q_67 = 0;
                    if (slot_q_64 < 4096) {
                        unsigned int typed_0_33 = hdr[slot_q_64 / 256 * 8 + 4];
                        if (slot_q_64 % 256 < (int)typed_0_33) {
                            key_q_65 = mkey[slot_q_64];
                            mass_q_66 = mmass[slot_q_64];
                            live_q_67 = (int)((key_q_65 & 4294901760u) == prefix_c);
                        }
                    }
                    unsigned int _vote_52 = __ballot_sync(0xFFFFFFFF, live_q_67 != 0);
                    unsigned int remaining_68 = _vote_52;
                    if (remaining_68 != 0) {
                        int _ffs_32 = __ffs(remaining_68);
                        int leader_32 = _ffs_32 - 1;
                        int _shfl_36 = __shfl_sync(0xFFFFFFFF, (int)(key_q_65 >> 8 & 255), leader_32);
                        int leader_digit_32 = _shfl_36;
                        unsigned int mine_33 = remaining_68 >> (unsigned int)lane & 1;
                        unsigned int _vote_53 = __ballot_sync(0xFFFFFFFF, mine_33 != 0 && (int)(key_q_65 >> 8 & 255) == leader_digit_32);
                        unsigned int same_32 = _vote_53;
                        unsigned long long part_22 = 0;
                        if ((same_32 >> (unsigned int)lane & 1) != 0) {
                            part_22 = mass_q_66;
                        }
                        unsigned long long total_2_22 = part_22;
                        unsigned long long _shfl_xor_210 = __shfl_xor_sync(0xFFFFFFFF, total_2_22, 16);
                        total_2_22 = total_2_22 + _shfl_xor_210;
                        unsigned long long _shfl_xor_211 = __shfl_xor_sync(0xFFFFFFFF, total_2_22, 8);
                        total_2_22 = total_2_22 + _shfl_xor_211;
                        unsigned long long _shfl_xor_212 = __shfl_xor_sync(0xFFFFFFFF, total_2_22, 4);
                        total_2_22 = total_2_22 + _shfl_xor_212;
                        unsigned long long _shfl_xor_213 = __shfl_xor_sync(0xFFFFFFFF, total_2_22, 2);
                        total_2_22 = total_2_22 + _shfl_xor_213;
                        unsigned long long _shfl_xor_214 = __shfl_xor_sync(0xFFFFFFFF, total_2_22, 1);
                        total_2_22 = total_2_22 + _shfl_xor_214;
                        unsigned long long group_mass_23 = total_2_22;
                        if (lane == leader_32) {
                            int _popc_40 = __popc(same_32);
                            atomicAdd(&hist_count[leader_digit_32], (unsigned int)_popc_40);
                            unsigned int low_34 = (unsigned int)group_mass_23;
                            uint32_t _shared_atomic_old_37;
                            asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_37) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * (leader_digit_32)))), "r"(static_cast<uint32_t>(low_34)) : "memory");
                            unsigned int old_33 = _shared_atomic_old_37;
                            unsigned int carry_33 = (unsigned int)(old_33 > old_33 + low_34);
                            atomicAdd(&hist_high[leader_digit_32], (unsigned int)(group_mass_23 >> 32) + carry_33);
                        }
                        remaining_68 = remaining_68 & ~same_32;
                    }
                    if (remaining_68 != 0) {
                        int _ffs_33 = __ffs(remaining_68);
                        int leader_33 = _ffs_33 - 1;
                        int _shfl_37 = __shfl_sync(0xFFFFFFFF, (int)(key_q_65 >> 8 & 255), leader_33);
                        int leader_digit_33 = _shfl_37;
                        unsigned int mine_34 = remaining_68 >> (unsigned int)lane & 1;
                        unsigned int _vote_54 = __ballot_sync(0xFFFFFFFF, mine_34 != 0 && (int)(key_q_65 >> 8 & 255) == leader_digit_33);
                        unsigned int same_33 = _vote_54;
                        unsigned long long part_23 = 0;
                        if ((same_33 >> (unsigned int)lane & 1) != 0) {
                            part_23 = mass_q_66;
                        }
                        unsigned long long total_2_23 = part_23;
                        unsigned long long _shfl_xor_215 = __shfl_xor_sync(0xFFFFFFFF, total_2_23, 16);
                        total_2_23 = total_2_23 + _shfl_xor_215;
                        unsigned long long _shfl_xor_216 = __shfl_xor_sync(0xFFFFFFFF, total_2_23, 8);
                        total_2_23 = total_2_23 + _shfl_xor_216;
                        unsigned long long _shfl_xor_217 = __shfl_xor_sync(0xFFFFFFFF, total_2_23, 4);
                        total_2_23 = total_2_23 + _shfl_xor_217;
                        unsigned long long _shfl_xor_218 = __shfl_xor_sync(0xFFFFFFFF, total_2_23, 2);
                        total_2_23 = total_2_23 + _shfl_xor_218;
                        unsigned long long _shfl_xor_219 = __shfl_xor_sync(0xFFFFFFFF, total_2_23, 1);
                        total_2_23 = total_2_23 + _shfl_xor_219;
                        unsigned long long group_mass_24 = total_2_23;
                        if (lane == leader_33) {
                            int _popc_41 = __popc(same_33);
                            atomicAdd(&hist_count[leader_digit_33], (unsigned int)_popc_41);
                            unsigned int low_35 = (unsigned int)group_mass_24;
                            uint32_t _shared_atomic_old_38;
                            asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_38) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * (leader_digit_33)))), "r"(static_cast<uint32_t>(low_35)) : "memory");
                            unsigned int old_34 = _shared_atomic_old_38;
                            unsigned int carry_34 = (unsigned int)(old_34 > old_34 + low_35);
                            atomicAdd(&hist_high[leader_digit_33], (unsigned int)(group_mass_24 >> 32) + carry_34);
                        }
                        remaining_68 = remaining_68 & ~same_33;
                    }
                    if ((remaining_68 >> (unsigned int)lane & 1) != 0) {
                        atomicAdd(&hist_count[(int)(key_q_65 >> 8 & 255)], 1);
                        unsigned int low_36 = (unsigned int)mass_q_66;
                        uint32_t _shared_atomic_old_39;
                        asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_39) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * ((int)(key_q_65 >> 8 & 255))))), "r"(static_cast<uint32_t>(low_36)) : "memory");
                        unsigned int old_35 = _shared_atomic_old_39;
                        unsigned int carry_35 = (unsigned int)(old_35 > old_35 + low_36);
                        atomicAdd(&hist_high[(int)(key_q_65 >> 8 & 255)], (unsigned int)(mass_q_66 >> 32) + carry_35);
                    }
                    __syncthreads();
                    if (warp == 0) {
                        unsigned long long lane_mass_2 = 0;
                        unsigned int lane_count_2 = 0;
                        unsigned int typed_0_34 = hist_low[255 - 8 * lane];
                        unsigned int typed_1_15 = hist_high[255 - 8 * lane];
                        unsigned long long value_2_8 = (unsigned long long)typed_0_34 | (unsigned long long)typed_1_15 << 32;
                        lane_mass_2 = lane_mass_2 + value_2_8;
                        unsigned int typed_3_11 = hist_count[255 - 8 * lane];
                        lane_count_2 = lane_count_2 + typed_3_11;
                        unsigned int typed_4_9 = hist_low[255 - 8 * lane - 1];
                        unsigned int typed_8_6 = hist_high[255 - 8 * lane - 1];
                        unsigned long long value_10_3 = (unsigned long long)typed_4_9 | (unsigned long long)typed_8_6 << 32;
                        lane_mass_2 = lane_mass_2 + value_10_3;
                        unsigned int typed_28_3 = hist_count[255 - 8 * lane - 1];
                        lane_count_2 = lane_count_2 + typed_28_3;
                        unsigned int typed_29_3 = hist_low[255 - 8 * lane - 2];
                        unsigned int typed_30_1 = hist_high[255 - 8 * lane - 2];
                        unsigned long long value_31_1 = (unsigned long long)typed_29_3 | (unsigned long long)typed_30_1 << 32;
                        lane_mass_2 = lane_mass_2 + value_31_1;
                        unsigned int typed_32_2 = hist_count[255 - 8 * lane - 2];
                        lane_count_2 = lane_count_2 + typed_32_2;
                        unsigned int typed_33_2 = hist_low[255 - 8 * lane - 3];
                        unsigned int typed_34_1 = hist_high[255 - 8 * lane - 3];
                        unsigned long long value_35_1 = (unsigned long long)typed_33_2 | (unsigned long long)typed_34_1 << 32;
                        lane_mass_2 = lane_mass_2 + value_35_1;
                        unsigned int typed_36_3 = hist_count[255 - 8 * lane - 3];
                        lane_count_2 = lane_count_2 + typed_36_3;
                        unsigned int typed_37_2 = hist_low[255 - 8 * lane - 4];
                        unsigned int typed_38_2 = hist_high[255 - 8 * lane - 4];
                        unsigned long long value_39_1 = (unsigned long long)typed_37_2 | (unsigned long long)typed_38_2 << 32;
                        lane_mass_2 = lane_mass_2 + value_39_1;
                        unsigned int typed_40_2 = hist_count[255 - 8 * lane - 4];
                        lane_count_2 = lane_count_2 + typed_40_2;
                        unsigned int typed_41_2 = hist_low[255 - 8 * lane - 5];
                        unsigned int typed_42_2 = hist_high[255 - 8 * lane - 5];
                        unsigned long long value_43_1 = (unsigned long long)typed_41_2 | (unsigned long long)typed_42_2 << 32;
                        lane_mass_2 = lane_mass_2 + value_43_1;
                        unsigned int typed_44_2 = hist_count[255 - 8 * lane - 5];
                        lane_count_2 = lane_count_2 + typed_44_2;
                        unsigned int typed_45_3 = hist_low[255 - 8 * lane - 6];
                        unsigned int typed_46_1 = hist_high[255 - 8 * lane - 6];
                        unsigned long long value_47_2 = (unsigned long long)typed_45_3 | (unsigned long long)typed_46_1 << 32;
                        lane_mass_2 = lane_mass_2 + value_47_2;
                        unsigned int typed_49_3 = hist_count[255 - 8 * lane - 6];
                        lane_count_2 = lane_count_2 + typed_49_3;
                        unsigned int typed_50_2 = hist_low[255 - 8 * lane - 7];
                        unsigned int typed_51_1 = hist_high[255 - 8 * lane - 7];
                        unsigned long long value_52 = (unsigned long long)typed_50_2 | (unsigned long long)typed_51_1 << 32;
                        lane_mass_2 = lane_mass_2 + value_52;
                        unsigned int typed_53 = hist_count[255 - 8 * lane - 7];
                        lane_count_2 = lane_count_2 + typed_53;
                        unsigned long long inclusive_2 = lane_mass_2;
                        unsigned long long _shfl_up_10 = __shfl_up_sync(0xFFFFFFFF, inclusive_2, 1, 32);
                        unsigned long long carried_2 = _shfl_up_10;
                        if (lane >= 1) {
                            inclusive_2 = inclusive_2 + carried_2;
                        }
                        unsigned long long _shfl_up_11 = __shfl_up_sync(0xFFFFFFFF, inclusive_2, 2, 32);
                        unsigned long long carried_54_2 = _shfl_up_11;
                        if (lane >= 2) {
                            inclusive_2 = inclusive_2 + carried_54_2;
                        }
                        unsigned long long _shfl_up_12 = __shfl_up_sync(0xFFFFFFFF, inclusive_2, 4, 32);
                        unsigned long long carried_55_2 = _shfl_up_12;
                        if (lane >= 4) {
                            inclusive_2 = inclusive_2 + carried_55_2;
                        }
                        unsigned long long _shfl_up_13 = __shfl_up_sync(0xFFFFFFFF, inclusive_2, 8, 32);
                        unsigned long long carried_56_1 = _shfl_up_13;
                        if (lane >= 8) {
                            inclusive_2 = inclusive_2 + carried_56_1;
                        }
                        unsigned long long _shfl_up_14 = __shfl_up_sync(0xFFFFFFFF, inclusive_2, 16, 32);
                        unsigned long long carried_57 = _shfl_up_14;
                        if (lane >= 16) {
                            inclusive_2 = inclusive_2 + carried_57;
                        }
                        unsigned long long exclusive_2 = inclusive_2 - lane_mass_2;
                        unsigned long long running_2 = above_c + exclusive_2;
                        uint32_t _warp_scan_sum_u32_7 = lane_count_2;
                        asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_7) : "r"(1));
                        asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_7) : "r"(2));
                        asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_7) : "r"(4));
                        asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_7) : "r"(8));
                        asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_7) : "r"(16));
                        unsigned int running_count_2 = count_above + _warp_scan_sum_u32_7 - lane_count_2;
                        int chosen_2 = -1;
                        unsigned long long chosen_above_2 = 0;
                        unsigned int chosen_count_above_2 = 0;
                        unsigned int chosen_count_2 = 0;
                        unsigned long long chosen_mass_2 = 0;
                        unsigned int bin_count_2 = hist_count[255 - 8 * lane];
                        unsigned int typed_58_1 = hist_low[255 - 8 * lane];
                        unsigned int typed_59_1 = hist_high[255 - 8 * lane];
                        unsigned long long value_60 = (unsigned long long)typed_58_1 | (unsigned long long)typed_59_1 << 32;
                        unsigned long long bin_mass_2 = value_60;
                        if (bin_count_2 > 0 && running_2 < thr) {
                            chosen_2 = 8 * lane;
                            chosen_above_2 = running_2;
                            chosen_count_above_2 = running_count_2;
                            chosen_count_2 = bin_count_2;
                            chosen_mass_2 = bin_mass_2;
                        }
                        running_2 = running_2 + bin_mass_2;
                        running_count_2 = running_count_2 + bin_count_2;
                        unsigned int bin_count_61 = hist_count[255 - 8 * lane - 1];
                        unsigned int typed_62_1 = hist_low[255 - 8 * lane - 1];
                        unsigned int typed_63_1 = hist_high[255 - 8 * lane - 1];
                        unsigned long long value_64 = (unsigned long long)typed_62_1 | (unsigned long long)typed_63_1 << 32;
                        unsigned long long bin_mass_65 = value_64;
                        if (bin_count_61 > 0 && running_2 < thr) {
                            chosen_2 = 8 * lane + 1;
                            chosen_above_2 = running_2;
                            chosen_count_above_2 = running_count_2;
                            chosen_count_2 = bin_count_61;
                            chosen_mass_2 = bin_mass_65;
                        }
                        running_2 = running_2 + bin_mass_65;
                        running_count_2 = running_count_2 + bin_count_61;
                        unsigned int bin_count_66 = hist_count[255 - 8 * lane - 2];
                        unsigned int typed_67_1 = hist_low[255 - 8 * lane - 2];
                        unsigned int typed_68 = hist_high[255 - 8 * lane - 2];
                        unsigned long long value_69 = (unsigned long long)typed_67_1 | (unsigned long long)typed_68 << 32;
                        unsigned long long bin_mass_70 = value_69;
                        if (bin_count_66 > 0 && running_2 < thr) {
                            chosen_2 = 8 * lane + 2;
                            chosen_above_2 = running_2;
                            chosen_count_above_2 = running_count_2;
                            chosen_count_2 = bin_count_66;
                            chosen_mass_2 = bin_mass_70;
                        }
                        running_2 = running_2 + bin_mass_70;
                        running_count_2 = running_count_2 + bin_count_66;
                        unsigned int bin_count_71 = hist_count[255 - 8 * lane - 3];
                        unsigned int typed_72_1 = hist_low[255 - 8 * lane - 3];
                        unsigned int typed_73_1 = hist_high[255 - 8 * lane - 3];
                        unsigned long long value_74 = (unsigned long long)typed_72_1 | (unsigned long long)typed_73_1 << 32;
                        unsigned long long bin_mass_75 = value_74;
                        if (bin_count_71 > 0 && running_2 < thr) {
                            chosen_2 = 8 * lane + 3;
                            chosen_above_2 = running_2;
                            chosen_count_above_2 = running_count_2;
                            chosen_count_2 = bin_count_71;
                            chosen_mass_2 = bin_mass_75;
                        }
                        running_2 = running_2 + bin_mass_75;
                        running_count_2 = running_count_2 + bin_count_71;
                        unsigned int bin_count_76 = hist_count[255 - 8 * lane - 4];
                        unsigned int typed_77_2 = hist_low[255 - 8 * lane - 4];
                        unsigned int typed_78_1 = hist_high[255 - 8 * lane - 4];
                        unsigned long long value_79 = (unsigned long long)typed_77_2 | (unsigned long long)typed_78_1 << 32;
                        unsigned long long bin_mass_80 = value_79;
                        if (bin_count_76 > 0 && running_2 < thr) {
                            chosen_2 = 8 * lane + 4;
                            chosen_above_2 = running_2;
                            chosen_count_above_2 = running_count_2;
                            chosen_count_2 = bin_count_76;
                            chosen_mass_2 = bin_mass_80;
                        }
                        running_2 = running_2 + bin_mass_80;
                        running_count_2 = running_count_2 + bin_count_76;
                        unsigned int bin_count_81 = hist_count[255 - 8 * lane - 5];
                        unsigned int typed_82_1 = hist_low[255 - 8 * lane - 5];
                        unsigned int typed_83 = hist_high[255 - 8 * lane - 5];
                        unsigned long long value_84 = (unsigned long long)typed_82_1 | (unsigned long long)typed_83 << 32;
                        unsigned long long bin_mass_85 = value_84;
                        if (bin_count_81 > 0 && running_2 < thr) {
                            chosen_2 = 8 * lane + 5;
                            chosen_above_2 = running_2;
                            chosen_count_above_2 = running_count_2;
                            chosen_count_2 = bin_count_81;
                            chosen_mass_2 = bin_mass_85;
                        }
                        running_2 = running_2 + bin_mass_85;
                        running_count_2 = running_count_2 + bin_count_81;
                        unsigned int bin_count_86 = hist_count[255 - 8 * lane - 6];
                        unsigned int typed_87_2 = hist_low[255 - 8 * lane - 6];
                        unsigned int typed_88 = hist_high[255 - 8 * lane - 6];
                        unsigned long long value_89_1 = (unsigned long long)typed_87_2 | (unsigned long long)typed_88 << 32;
                        unsigned long long bin_mass_90 = value_89_1;
                        if (bin_count_86 > 0 && running_2 < thr) {
                            chosen_2 = 8 * lane + 6;
                            chosen_above_2 = running_2;
                            chosen_count_above_2 = running_count_2;
                            chosen_count_2 = bin_count_86;
                            chosen_mass_2 = bin_mass_90;
                        }
                        running_2 = running_2 + bin_mass_90;
                        running_count_2 = running_count_2 + bin_count_86;
                        unsigned int bin_count_91 = hist_count[255 - 8 * lane - 7];
                        unsigned int typed_92_2 = hist_low[255 - 8 * lane - 7];
                        unsigned int typed_93 = hist_high[255 - 8 * lane - 7];
                        unsigned long long value_94 = (unsigned long long)typed_92_2 | (unsigned long long)typed_93 << 32;
                        unsigned long long bin_mass_95 = value_94;
                        if (bin_count_91 > 0 && running_2 < thr) {
                            chosen_2 = 8 * lane + 7;
                            chosen_above_2 = running_2;
                            chosen_count_above_2 = running_count_2;
                            chosen_count_2 = bin_count_91;
                            chosen_mass_2 = bin_mass_95;
                        }
                        running_2 = running_2 + bin_mass_95;
                        running_count_2 = running_count_2 + bin_count_91;
                        int best_96 = chosen_2;
                        int _shfl_xor_220 = __shfl_xor_sync(0xFFFFFFFF, best_96, 16);
                        int other_97_2 = _shfl_xor_220;
                        best_96 = ((other_97_2 > best_96) ? other_97_2 : best_96);
                        int _shfl_xor_221 = __shfl_xor_sync(0xFFFFFFFF, best_96, 8);
                        int other_98_2 = _shfl_xor_221;
                        best_96 = ((other_98_2 > best_96) ? other_98_2 : best_96);
                        int _shfl_xor_222 = __shfl_xor_sync(0xFFFFFFFF, best_96, 4);
                        int other_99_2 = _shfl_xor_222;
                        best_96 = ((other_99_2 > best_96) ? other_99_2 : best_96);
                        int _shfl_xor_223 = __shfl_xor_sync(0xFFFFFFFF, best_96, 2);
                        int other_100_1 = _shfl_xor_223;
                        best_96 = ((other_100_1 > best_96) ? other_100_1 : best_96);
                        int _shfl_xor_224 = __shfl_xor_sync(0xFFFFFFFF, best_96, 1);
                        int other_101 = _shfl_xor_224;
                        best_96 = ((other_101 > best_96) ? other_101 : best_96);
                        int lowest_2 = best_96;
                        if (chosen_2 == lowest_2 && chosen_2 >= 0) {
                            s32[0] = (unsigned int)(255 - chosen_2);
                            s32[3] = chosen_count_above_2;
                            s32[4] = chosen_count_2;
                            s64[0] = chosen_above_2;
                            s64[9] = chosen_mass_2;
                        }
                    }
                    __syncthreads();
                    unsigned int typed_69 = s32[0];
                    prefix_c = prefix_c | typed_69 << 8;
                    above_c = s64[0];
                    count_above = s32[3];
                    __syncthreads();
                    if (tid < 256) {
                        hist_count[tid] = 0;
                        hist_low[tid] = 0;
                        hist_high[tid] = 0;
                    }
                    __syncthreads();
                    int slot_q_70 = tid;
                    unsigned int key_q_71 = 0;
                    unsigned long long mass_q_72 = 0;
                    int live_q_73 = 0;
                    if (slot_q_70 < 4096) {
                        unsigned int typed_0_35 = hdr[slot_q_70 / 256 * 8 + 4];
                        if (slot_q_70 % 256 < (int)typed_0_35) {
                            key_q_71 = mkey[slot_q_70];
                            mass_q_72 = mmass[slot_q_70];
                            live_q_73 = (int)((key_q_71 & 4294967040u) == prefix_c);
                        }
                    }
                    unsigned int _vote_55 = __ballot_sync(0xFFFFFFFF, live_q_73 != 0);
                    unsigned int remaining_74 = _vote_55;
                    if (remaining_74 != 0) {
                        int _ffs_34 = __ffs(remaining_74);
                        int leader_34 = _ffs_34 - 1;
                        int _shfl_38 = __shfl_sync(0xFFFFFFFF, (int)(key_q_71 & 255), leader_34);
                        int leader_digit_34 = _shfl_38;
                        unsigned int mine_35 = remaining_74 >> (unsigned int)lane & 1;
                        unsigned int _vote_56 = __ballot_sync(0xFFFFFFFF, mine_35 != 0 && (int)(key_q_71 & 255) == leader_digit_34);
                        unsigned int same_34 = _vote_56;
                        unsigned long long part_24 = 0;
                        if ((same_34 >> (unsigned int)lane & 1) != 0) {
                            part_24 = mass_q_72;
                        }
                        unsigned long long total_2_24 = part_24;
                        unsigned long long _shfl_xor_225 = __shfl_xor_sync(0xFFFFFFFF, total_2_24, 16);
                        total_2_24 = total_2_24 + _shfl_xor_225;
                        unsigned long long _shfl_xor_226 = __shfl_xor_sync(0xFFFFFFFF, total_2_24, 8);
                        total_2_24 = total_2_24 + _shfl_xor_226;
                        unsigned long long _shfl_xor_227 = __shfl_xor_sync(0xFFFFFFFF, total_2_24, 4);
                        total_2_24 = total_2_24 + _shfl_xor_227;
                        unsigned long long _shfl_xor_228 = __shfl_xor_sync(0xFFFFFFFF, total_2_24, 2);
                        total_2_24 = total_2_24 + _shfl_xor_228;
                        unsigned long long _shfl_xor_229 = __shfl_xor_sync(0xFFFFFFFF, total_2_24, 1);
                        total_2_24 = total_2_24 + _shfl_xor_229;
                        unsigned long long group_mass_25 = total_2_24;
                        if (lane == leader_34) {
                            int _popc_42 = __popc(same_34);
                            atomicAdd(&hist_count[leader_digit_34], (unsigned int)_popc_42);
                            unsigned int low_37 = (unsigned int)group_mass_25;
                            uint32_t _shared_atomic_old_40;
                            asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_40) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * (leader_digit_34)))), "r"(static_cast<uint32_t>(low_37)) : "memory");
                            unsigned int old_36 = _shared_atomic_old_40;
                            unsigned int carry_36 = (unsigned int)(old_36 > old_36 + low_37);
                            atomicAdd(&hist_high[leader_digit_34], (unsigned int)(group_mass_25 >> 32) + carry_36);
                        }
                        remaining_74 = remaining_74 & ~same_34;
                    }
                    if (remaining_74 != 0) {
                        int _ffs_35 = __ffs(remaining_74);
                        int leader_35 = _ffs_35 - 1;
                        int _shfl_39 = __shfl_sync(0xFFFFFFFF, (int)(key_q_71 & 255), leader_35);
                        int leader_digit_35 = _shfl_39;
                        unsigned int mine_36 = remaining_74 >> (unsigned int)lane & 1;
                        unsigned int _vote_57 = __ballot_sync(0xFFFFFFFF, mine_36 != 0 && (int)(key_q_71 & 255) == leader_digit_35);
                        unsigned int same_35 = _vote_57;
                        unsigned long long part_25 = 0;
                        if ((same_35 >> (unsigned int)lane & 1) != 0) {
                            part_25 = mass_q_72;
                        }
                        unsigned long long total_2_25 = part_25;
                        unsigned long long _shfl_xor_230 = __shfl_xor_sync(0xFFFFFFFF, total_2_25, 16);
                        total_2_25 = total_2_25 + _shfl_xor_230;
                        unsigned long long _shfl_xor_231 = __shfl_xor_sync(0xFFFFFFFF, total_2_25, 8);
                        total_2_25 = total_2_25 + _shfl_xor_231;
                        unsigned long long _shfl_xor_232 = __shfl_xor_sync(0xFFFFFFFF, total_2_25, 4);
                        total_2_25 = total_2_25 + _shfl_xor_232;
                        unsigned long long _shfl_xor_233 = __shfl_xor_sync(0xFFFFFFFF, total_2_25, 2);
                        total_2_25 = total_2_25 + _shfl_xor_233;
                        unsigned long long _shfl_xor_234 = __shfl_xor_sync(0xFFFFFFFF, total_2_25, 1);
                        total_2_25 = total_2_25 + _shfl_xor_234;
                        unsigned long long group_mass_26 = total_2_25;
                        if (lane == leader_35) {
                            int _popc_43 = __popc(same_35);
                            atomicAdd(&hist_count[leader_digit_35], (unsigned int)_popc_43);
                            unsigned int low_38 = (unsigned int)group_mass_26;
                            uint32_t _shared_atomic_old_41;
                            asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_41) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * (leader_digit_35)))), "r"(static_cast<uint32_t>(low_38)) : "memory");
                            unsigned int old_37 = _shared_atomic_old_41;
                            unsigned int carry_37 = (unsigned int)(old_37 > old_37 + low_38);
                            atomicAdd(&hist_high[leader_digit_35], (unsigned int)(group_mass_26 >> 32) + carry_37);
                        }
                        remaining_74 = remaining_74 & ~same_35;
                    }
                    if ((remaining_74 >> (unsigned int)lane & 1) != 0) {
                        atomicAdd(&hist_count[(int)(key_q_71 & 255)], 1);
                        unsigned int low_39 = (unsigned int)mass_q_72;
                        uint32_t _shared_atomic_old_42;
                        asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_42) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * ((int)(key_q_71 & 255))))), "r"(static_cast<uint32_t>(low_39)) : "memory");
                        unsigned int old_38 = _shared_atomic_old_42;
                        unsigned int carry_38 = (unsigned int)(old_38 > old_38 + low_39);
                        atomicAdd(&hist_high[(int)(key_q_71 & 255)], (unsigned int)(mass_q_72 >> 32) + carry_38);
                    }
                    int slot_q_75 = tid + 1024;
                    unsigned int key_q_76 = 0;
                    unsigned long long mass_q_77 = 0;
                    int live_q_78 = 0;
                    if (slot_q_75 < 4096) {
                        unsigned int typed_0_36 = hdr[slot_q_75 / 256 * 8 + 4];
                        if (slot_q_75 % 256 < (int)typed_0_36) {
                            key_q_76 = mkey[slot_q_75];
                            mass_q_77 = mmass[slot_q_75];
                            live_q_78 = (int)((key_q_76 & 4294967040u) == prefix_c);
                        }
                    }
                    unsigned int _vote_58 = __ballot_sync(0xFFFFFFFF, live_q_78 != 0);
                    unsigned int remaining_79 = _vote_58;
                    if (remaining_79 != 0) {
                        int _ffs_36 = __ffs(remaining_79);
                        int leader_36 = _ffs_36 - 1;
                        int _shfl_40 = __shfl_sync(0xFFFFFFFF, (int)(key_q_76 & 255), leader_36);
                        int leader_digit_36 = _shfl_40;
                        unsigned int mine_37 = remaining_79 >> (unsigned int)lane & 1;
                        unsigned int _vote_59 = __ballot_sync(0xFFFFFFFF, mine_37 != 0 && (int)(key_q_76 & 255) == leader_digit_36);
                        unsigned int same_36 = _vote_59;
                        unsigned long long part_26 = 0;
                        if ((same_36 >> (unsigned int)lane & 1) != 0) {
                            part_26 = mass_q_77;
                        }
                        unsigned long long total_2_26 = part_26;
                        unsigned long long _shfl_xor_235 = __shfl_xor_sync(0xFFFFFFFF, total_2_26, 16);
                        total_2_26 = total_2_26 + _shfl_xor_235;
                        unsigned long long _shfl_xor_236 = __shfl_xor_sync(0xFFFFFFFF, total_2_26, 8);
                        total_2_26 = total_2_26 + _shfl_xor_236;
                        unsigned long long _shfl_xor_237 = __shfl_xor_sync(0xFFFFFFFF, total_2_26, 4);
                        total_2_26 = total_2_26 + _shfl_xor_237;
                        unsigned long long _shfl_xor_238 = __shfl_xor_sync(0xFFFFFFFF, total_2_26, 2);
                        total_2_26 = total_2_26 + _shfl_xor_238;
                        unsigned long long _shfl_xor_239 = __shfl_xor_sync(0xFFFFFFFF, total_2_26, 1);
                        total_2_26 = total_2_26 + _shfl_xor_239;
                        unsigned long long group_mass_27 = total_2_26;
                        if (lane == leader_36) {
                            int _popc_44 = __popc(same_36);
                            atomicAdd(&hist_count[leader_digit_36], (unsigned int)_popc_44);
                            unsigned int low_40 = (unsigned int)group_mass_27;
                            uint32_t _shared_atomic_old_43;
                            asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_43) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * (leader_digit_36)))), "r"(static_cast<uint32_t>(low_40)) : "memory");
                            unsigned int old_39 = _shared_atomic_old_43;
                            unsigned int carry_39 = (unsigned int)(old_39 > old_39 + low_40);
                            atomicAdd(&hist_high[leader_digit_36], (unsigned int)(group_mass_27 >> 32) + carry_39);
                        }
                        remaining_79 = remaining_79 & ~same_36;
                    }
                    if (remaining_79 != 0) {
                        int _ffs_37 = __ffs(remaining_79);
                        int leader_37 = _ffs_37 - 1;
                        int _shfl_41 = __shfl_sync(0xFFFFFFFF, (int)(key_q_76 & 255), leader_37);
                        int leader_digit_37 = _shfl_41;
                        unsigned int mine_38 = remaining_79 >> (unsigned int)lane & 1;
                        unsigned int _vote_60 = __ballot_sync(0xFFFFFFFF, mine_38 != 0 && (int)(key_q_76 & 255) == leader_digit_37);
                        unsigned int same_37 = _vote_60;
                        unsigned long long part_27 = 0;
                        if ((same_37 >> (unsigned int)lane & 1) != 0) {
                            part_27 = mass_q_77;
                        }
                        unsigned long long total_2_27 = part_27;
                        unsigned long long _shfl_xor_240 = __shfl_xor_sync(0xFFFFFFFF, total_2_27, 16);
                        total_2_27 = total_2_27 + _shfl_xor_240;
                        unsigned long long _shfl_xor_241 = __shfl_xor_sync(0xFFFFFFFF, total_2_27, 8);
                        total_2_27 = total_2_27 + _shfl_xor_241;
                        unsigned long long _shfl_xor_242 = __shfl_xor_sync(0xFFFFFFFF, total_2_27, 4);
                        total_2_27 = total_2_27 + _shfl_xor_242;
                        unsigned long long _shfl_xor_243 = __shfl_xor_sync(0xFFFFFFFF, total_2_27, 2);
                        total_2_27 = total_2_27 + _shfl_xor_243;
                        unsigned long long _shfl_xor_244 = __shfl_xor_sync(0xFFFFFFFF, total_2_27, 1);
                        total_2_27 = total_2_27 + _shfl_xor_244;
                        unsigned long long group_mass_28 = total_2_27;
                        if (lane == leader_37) {
                            int _popc_45 = __popc(same_37);
                            atomicAdd(&hist_count[leader_digit_37], (unsigned int)_popc_45);
                            unsigned int low_41 = (unsigned int)group_mass_28;
                            uint32_t _shared_atomic_old_44;
                            asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_44) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * (leader_digit_37)))), "r"(static_cast<uint32_t>(low_41)) : "memory");
                            unsigned int old_40 = _shared_atomic_old_44;
                            unsigned int carry_40 = (unsigned int)(old_40 > old_40 + low_41);
                            atomicAdd(&hist_high[leader_digit_37], (unsigned int)(group_mass_28 >> 32) + carry_40);
                        }
                        remaining_79 = remaining_79 & ~same_37;
                    }
                    if ((remaining_79 >> (unsigned int)lane & 1) != 0) {
                        atomicAdd(&hist_count[(int)(key_q_76 & 255)], 1);
                        unsigned int low_42 = (unsigned int)mass_q_77;
                        uint32_t _shared_atomic_old_45;
                        asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_45) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * ((int)(key_q_76 & 255))))), "r"(static_cast<uint32_t>(low_42)) : "memory");
                        unsigned int old_41 = _shared_atomic_old_45;
                        unsigned int carry_41 = (unsigned int)(old_41 > old_41 + low_42);
                        atomicAdd(&hist_high[(int)(key_q_76 & 255)], (unsigned int)(mass_q_77 >> 32) + carry_41);
                    }
                    int slot_q_80 = tid + 2048;
                    unsigned int key_q_81 = 0;
                    unsigned long long mass_q_82 = 0;
                    int live_q_83 = 0;
                    if (slot_q_80 < 4096) {
                        unsigned int typed_0_37 = hdr[slot_q_80 / 256 * 8 + 4];
                        if (slot_q_80 % 256 < (int)typed_0_37) {
                            key_q_81 = mkey[slot_q_80];
                            mass_q_82 = mmass[slot_q_80];
                            live_q_83 = (int)((key_q_81 & 4294967040u) == prefix_c);
                        }
                    }
                    unsigned int _vote_61 = __ballot_sync(0xFFFFFFFF, live_q_83 != 0);
                    unsigned int remaining_84 = _vote_61;
                    if (remaining_84 != 0) {
                        int _ffs_38 = __ffs(remaining_84);
                        int leader_38 = _ffs_38 - 1;
                        int _shfl_42 = __shfl_sync(0xFFFFFFFF, (int)(key_q_81 & 255), leader_38);
                        int leader_digit_38 = _shfl_42;
                        unsigned int mine_39 = remaining_84 >> (unsigned int)lane & 1;
                        unsigned int _vote_62 = __ballot_sync(0xFFFFFFFF, mine_39 != 0 && (int)(key_q_81 & 255) == leader_digit_38);
                        unsigned int same_38 = _vote_62;
                        unsigned long long part_28 = 0;
                        if ((same_38 >> (unsigned int)lane & 1) != 0) {
                            part_28 = mass_q_82;
                        }
                        unsigned long long total_2_28 = part_28;
                        unsigned long long _shfl_xor_245 = __shfl_xor_sync(0xFFFFFFFF, total_2_28, 16);
                        total_2_28 = total_2_28 + _shfl_xor_245;
                        unsigned long long _shfl_xor_246 = __shfl_xor_sync(0xFFFFFFFF, total_2_28, 8);
                        total_2_28 = total_2_28 + _shfl_xor_246;
                        unsigned long long _shfl_xor_247 = __shfl_xor_sync(0xFFFFFFFF, total_2_28, 4);
                        total_2_28 = total_2_28 + _shfl_xor_247;
                        unsigned long long _shfl_xor_248 = __shfl_xor_sync(0xFFFFFFFF, total_2_28, 2);
                        total_2_28 = total_2_28 + _shfl_xor_248;
                        unsigned long long _shfl_xor_249 = __shfl_xor_sync(0xFFFFFFFF, total_2_28, 1);
                        total_2_28 = total_2_28 + _shfl_xor_249;
                        unsigned long long group_mass_29 = total_2_28;
                        if (lane == leader_38) {
                            int _popc_46 = __popc(same_38);
                            atomicAdd(&hist_count[leader_digit_38], (unsigned int)_popc_46);
                            unsigned int low_43 = (unsigned int)group_mass_29;
                            uint32_t _shared_atomic_old_46;
                            asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_46) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * (leader_digit_38)))), "r"(static_cast<uint32_t>(low_43)) : "memory");
                            unsigned int old_42 = _shared_atomic_old_46;
                            unsigned int carry_42 = (unsigned int)(old_42 > old_42 + low_43);
                            atomicAdd(&hist_high[leader_digit_38], (unsigned int)(group_mass_29 >> 32) + carry_42);
                        }
                        remaining_84 = remaining_84 & ~same_38;
                    }
                    if (remaining_84 != 0) {
                        int _ffs_39 = __ffs(remaining_84);
                        int leader_39 = _ffs_39 - 1;
                        int _shfl_43 = __shfl_sync(0xFFFFFFFF, (int)(key_q_81 & 255), leader_39);
                        int leader_digit_39 = _shfl_43;
                        unsigned int mine_40 = remaining_84 >> (unsigned int)lane & 1;
                        unsigned int _vote_63 = __ballot_sync(0xFFFFFFFF, mine_40 != 0 && (int)(key_q_81 & 255) == leader_digit_39);
                        unsigned int same_39 = _vote_63;
                        unsigned long long part_29 = 0;
                        if ((same_39 >> (unsigned int)lane & 1) != 0) {
                            part_29 = mass_q_82;
                        }
                        unsigned long long total_2_29 = part_29;
                        unsigned long long _shfl_xor_250 = __shfl_xor_sync(0xFFFFFFFF, total_2_29, 16);
                        total_2_29 = total_2_29 + _shfl_xor_250;
                        unsigned long long _shfl_xor_251 = __shfl_xor_sync(0xFFFFFFFF, total_2_29, 8);
                        total_2_29 = total_2_29 + _shfl_xor_251;
                        unsigned long long _shfl_xor_252 = __shfl_xor_sync(0xFFFFFFFF, total_2_29, 4);
                        total_2_29 = total_2_29 + _shfl_xor_252;
                        unsigned long long _shfl_xor_253 = __shfl_xor_sync(0xFFFFFFFF, total_2_29, 2);
                        total_2_29 = total_2_29 + _shfl_xor_253;
                        unsigned long long _shfl_xor_254 = __shfl_xor_sync(0xFFFFFFFF, total_2_29, 1);
                        total_2_29 = total_2_29 + _shfl_xor_254;
                        unsigned long long group_mass_30 = total_2_29;
                        if (lane == leader_39) {
                            int _popc_47 = __popc(same_39);
                            atomicAdd(&hist_count[leader_digit_39], (unsigned int)_popc_47);
                            unsigned int low_44 = (unsigned int)group_mass_30;
                            uint32_t _shared_atomic_old_47;
                            asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_47) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * (leader_digit_39)))), "r"(static_cast<uint32_t>(low_44)) : "memory");
                            unsigned int old_43 = _shared_atomic_old_47;
                            unsigned int carry_43 = (unsigned int)(old_43 > old_43 + low_44);
                            atomicAdd(&hist_high[leader_digit_39], (unsigned int)(group_mass_30 >> 32) + carry_43);
                        }
                        remaining_84 = remaining_84 & ~same_39;
                    }
                    if ((remaining_84 >> (unsigned int)lane & 1) != 0) {
                        atomicAdd(&hist_count[(int)(key_q_81 & 255)], 1);
                        unsigned int low_45 = (unsigned int)mass_q_82;
                        uint32_t _shared_atomic_old_48;
                        asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_48) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * ((int)(key_q_81 & 255))))), "r"(static_cast<uint32_t>(low_45)) : "memory");
                        unsigned int old_44 = _shared_atomic_old_48;
                        unsigned int carry_44 = (unsigned int)(old_44 > old_44 + low_45);
                        atomicAdd(&hist_high[(int)(key_q_81 & 255)], (unsigned int)(mass_q_82 >> 32) + carry_44);
                    }
                    int slot_q_85 = tid + 3072;
                    unsigned int key_q_86 = 0;
                    unsigned long long mass_q_87 = 0;
                    int live_q_88 = 0;
                    if (slot_q_85 < 4096) {
                        unsigned int typed_0_38 = hdr[slot_q_85 / 256 * 8 + 4];
                        if (slot_q_85 % 256 < (int)typed_0_38) {
                            key_q_86 = mkey[slot_q_85];
                            mass_q_87 = mmass[slot_q_85];
                            live_q_88 = (int)((key_q_86 & 4294967040u) == prefix_c);
                        }
                    }
                    unsigned int _vote_64 = __ballot_sync(0xFFFFFFFF, live_q_88 != 0);
                    unsigned int remaining_89 = _vote_64;
                    if (remaining_89 != 0) {
                        int _ffs_40 = __ffs(remaining_89);
                        int leader_40 = _ffs_40 - 1;
                        int _shfl_44 = __shfl_sync(0xFFFFFFFF, (int)(key_q_86 & 255), leader_40);
                        int leader_digit_40 = _shfl_44;
                        unsigned int mine_41 = remaining_89 >> (unsigned int)lane & 1;
                        unsigned int _vote_65 = __ballot_sync(0xFFFFFFFF, mine_41 != 0 && (int)(key_q_86 & 255) == leader_digit_40);
                        unsigned int same_40 = _vote_65;
                        unsigned long long part_30 = 0;
                        if ((same_40 >> (unsigned int)lane & 1) != 0) {
                            part_30 = mass_q_87;
                        }
                        unsigned long long total_2_30 = part_30;
                        unsigned long long _shfl_xor_255 = __shfl_xor_sync(0xFFFFFFFF, total_2_30, 16);
                        total_2_30 = total_2_30 + _shfl_xor_255;
                        unsigned long long _shfl_xor_256 = __shfl_xor_sync(0xFFFFFFFF, total_2_30, 8);
                        total_2_30 = total_2_30 + _shfl_xor_256;
                        unsigned long long _shfl_xor_257 = __shfl_xor_sync(0xFFFFFFFF, total_2_30, 4);
                        total_2_30 = total_2_30 + _shfl_xor_257;
                        unsigned long long _shfl_xor_258 = __shfl_xor_sync(0xFFFFFFFF, total_2_30, 2);
                        total_2_30 = total_2_30 + _shfl_xor_258;
                        unsigned long long _shfl_xor_259 = __shfl_xor_sync(0xFFFFFFFF, total_2_30, 1);
                        total_2_30 = total_2_30 + _shfl_xor_259;
                        unsigned long long group_mass_31 = total_2_30;
                        if (lane == leader_40) {
                            int _popc_48 = __popc(same_40);
                            atomicAdd(&hist_count[leader_digit_40], (unsigned int)_popc_48);
                            unsigned int low_46 = (unsigned int)group_mass_31;
                            uint32_t _shared_atomic_old_49;
                            asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_49) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * (leader_digit_40)))), "r"(static_cast<uint32_t>(low_46)) : "memory");
                            unsigned int old_45 = _shared_atomic_old_49;
                            unsigned int carry_45 = (unsigned int)(old_45 > old_45 + low_46);
                            atomicAdd(&hist_high[leader_digit_40], (unsigned int)(group_mass_31 >> 32) + carry_45);
                        }
                        remaining_89 = remaining_89 & ~same_40;
                    }
                    if (remaining_89 != 0) {
                        int _ffs_41 = __ffs(remaining_89);
                        int leader_41 = _ffs_41 - 1;
                        int _shfl_45 = __shfl_sync(0xFFFFFFFF, (int)(key_q_86 & 255), leader_41);
                        int leader_digit_41 = _shfl_45;
                        unsigned int mine_42 = remaining_89 >> (unsigned int)lane & 1;
                        unsigned int _vote_66 = __ballot_sync(0xFFFFFFFF, mine_42 != 0 && (int)(key_q_86 & 255) == leader_digit_41);
                        unsigned int same_41 = _vote_66;
                        unsigned long long part_31 = 0;
                        if ((same_41 >> (unsigned int)lane & 1) != 0) {
                            part_31 = mass_q_87;
                        }
                        unsigned long long total_2_31 = part_31;
                        unsigned long long _shfl_xor_260 = __shfl_xor_sync(0xFFFFFFFF, total_2_31, 16);
                        total_2_31 = total_2_31 + _shfl_xor_260;
                        unsigned long long _shfl_xor_261 = __shfl_xor_sync(0xFFFFFFFF, total_2_31, 8);
                        total_2_31 = total_2_31 + _shfl_xor_261;
                        unsigned long long _shfl_xor_262 = __shfl_xor_sync(0xFFFFFFFF, total_2_31, 4);
                        total_2_31 = total_2_31 + _shfl_xor_262;
                        unsigned long long _shfl_xor_263 = __shfl_xor_sync(0xFFFFFFFF, total_2_31, 2);
                        total_2_31 = total_2_31 + _shfl_xor_263;
                        unsigned long long _shfl_xor_264 = __shfl_xor_sync(0xFFFFFFFF, total_2_31, 1);
                        total_2_31 = total_2_31 + _shfl_xor_264;
                        unsigned long long group_mass_32 = total_2_31;
                        if (lane == leader_41) {
                            int _popc_49 = __popc(same_41);
                            atomicAdd(&hist_count[leader_digit_41], (unsigned int)_popc_49);
                            unsigned int low_47 = (unsigned int)group_mass_32;
                            uint32_t _shared_atomic_old_50;
                            asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_50) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * (leader_digit_41)))), "r"(static_cast<uint32_t>(low_47)) : "memory");
                            unsigned int old_46 = _shared_atomic_old_50;
                            unsigned int carry_46 = (unsigned int)(old_46 > old_46 + low_47);
                            atomicAdd(&hist_high[leader_digit_41], (unsigned int)(group_mass_32 >> 32) + carry_46);
                        }
                        remaining_89 = remaining_89 & ~same_41;
                    }
                    if ((remaining_89 >> (unsigned int)lane & 1) != 0) {
                        atomicAdd(&hist_count[(int)(key_q_86 & 255)], 1);
                        unsigned int low_48 = (unsigned int)mass_q_87;
                        uint32_t _shared_atomic_old_51;
                        asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_51) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * ((int)(key_q_86 & 255))))), "r"(static_cast<uint32_t>(low_48)) : "memory");
                        unsigned int old_47 = _shared_atomic_old_51;
                        unsigned int carry_47 = (unsigned int)(old_47 > old_47 + low_48);
                        atomicAdd(&hist_high[(int)(key_q_86 & 255)], (unsigned int)(mass_q_87 >> 32) + carry_47);
                    }
                    __syncthreads();
                    if (warp == 0) {
                        unsigned long long lane_mass_3 = 0;
                        unsigned int lane_count_3 = 0;
                        unsigned int typed_0_39 = hist_low[255 - 8 * lane];
                        unsigned int typed_1_16 = hist_high[255 - 8 * lane];
                        unsigned long long value_2_9 = (unsigned long long)typed_0_39 | (unsigned long long)typed_1_16 << 32;
                        lane_mass_3 = lane_mass_3 + value_2_9;
                        unsigned int typed_3_12 = hist_count[255 - 8 * lane];
                        lane_count_3 = lane_count_3 + typed_3_12;
                        unsigned int typed_4_10 = hist_low[255 - 8 * lane - 1];
                        unsigned int typed_8_7 = hist_high[255 - 8 * lane - 1];
                        unsigned long long value_10_4 = (unsigned long long)typed_4_10 | (unsigned long long)typed_8_7 << 32;
                        lane_mass_3 = lane_mass_3 + value_10_4;
                        unsigned int typed_28_4 = hist_count[255 - 8 * lane - 1];
                        lane_count_3 = lane_count_3 + typed_28_4;
                        unsigned int typed_29_4 = hist_low[255 - 8 * lane - 2];
                        unsigned int typed_30_2 = hist_high[255 - 8 * lane - 2];
                        unsigned long long value_31_2 = (unsigned long long)typed_29_4 | (unsigned long long)typed_30_2 << 32;
                        lane_mass_3 = lane_mass_3 + value_31_2;
                        unsigned int typed_32_3 = hist_count[255 - 8 * lane - 2];
                        lane_count_3 = lane_count_3 + typed_32_3;
                        unsigned int typed_33_3 = hist_low[255 - 8 * lane - 3];
                        unsigned int typed_34_2 = hist_high[255 - 8 * lane - 3];
                        unsigned long long value_35_2 = (unsigned long long)typed_33_3 | (unsigned long long)typed_34_2 << 32;
                        lane_mass_3 = lane_mass_3 + value_35_2;
                        unsigned int typed_36_4 = hist_count[255 - 8 * lane - 3];
                        lane_count_3 = lane_count_3 + typed_36_4;
                        unsigned int typed_37_3 = hist_low[255 - 8 * lane - 4];
                        unsigned int typed_38_3 = hist_high[255 - 8 * lane - 4];
                        unsigned long long value_39_2 = (unsigned long long)typed_37_3 | (unsigned long long)typed_38_3 << 32;
                        lane_mass_3 = lane_mass_3 + value_39_2;
                        unsigned int typed_40_3 = hist_count[255 - 8 * lane - 4];
                        lane_count_3 = lane_count_3 + typed_40_3;
                        unsigned int typed_41_3 = hist_low[255 - 8 * lane - 5];
                        unsigned int typed_42_3 = hist_high[255 - 8 * lane - 5];
                        unsigned long long value_43_2 = (unsigned long long)typed_41_3 | (unsigned long long)typed_42_3 << 32;
                        lane_mass_3 = lane_mass_3 + value_43_2;
                        unsigned int typed_44_3 = hist_count[255 - 8 * lane - 5];
                        lane_count_3 = lane_count_3 + typed_44_3;
                        unsigned int typed_45_4 = hist_low[255 - 8 * lane - 6];
                        unsigned int typed_46_2 = hist_high[255 - 8 * lane - 6];
                        unsigned long long value_47_3 = (unsigned long long)typed_45_4 | (unsigned long long)typed_46_2 << 32;
                        lane_mass_3 = lane_mass_3 + value_47_3;
                        unsigned int typed_49_4 = hist_count[255 - 8 * lane - 6];
                        lane_count_3 = lane_count_3 + typed_49_4;
                        unsigned int typed_50_3 = hist_low[255 - 8 * lane - 7];
                        unsigned int typed_51_2 = hist_high[255 - 8 * lane - 7];
                        unsigned long long value_52_1 = (unsigned long long)typed_50_3 | (unsigned long long)typed_51_2 << 32;
                        lane_mass_3 = lane_mass_3 + value_52_1;
                        unsigned int typed_53_1 = hist_count[255 - 8 * lane - 7];
                        lane_count_3 = lane_count_3 + typed_53_1;
                        unsigned long long inclusive_3 = lane_mass_3;
                        unsigned long long _shfl_up_15 = __shfl_up_sync(0xFFFFFFFF, inclusive_3, 1, 32);
                        unsigned long long carried_3 = _shfl_up_15;
                        if (lane >= 1) {
                            inclusive_3 = inclusive_3 + carried_3;
                        }
                        unsigned long long _shfl_up_16 = __shfl_up_sync(0xFFFFFFFF, inclusive_3, 2, 32);
                        unsigned long long carried_54_3 = _shfl_up_16;
                        if (lane >= 2) {
                            inclusive_3 = inclusive_3 + carried_54_3;
                        }
                        unsigned long long _shfl_up_17 = __shfl_up_sync(0xFFFFFFFF, inclusive_3, 4, 32);
                        unsigned long long carried_55_3 = _shfl_up_17;
                        if (lane >= 4) {
                            inclusive_3 = inclusive_3 + carried_55_3;
                        }
                        unsigned long long _shfl_up_18 = __shfl_up_sync(0xFFFFFFFF, inclusive_3, 8, 32);
                        unsigned long long carried_56_2 = _shfl_up_18;
                        if (lane >= 8) {
                            inclusive_3 = inclusive_3 + carried_56_2;
                        }
                        unsigned long long _shfl_up_19 = __shfl_up_sync(0xFFFFFFFF, inclusive_3, 16, 32);
                        unsigned long long carried_57_1 = _shfl_up_19;
                        if (lane >= 16) {
                            inclusive_3 = inclusive_3 + carried_57_1;
                        }
                        unsigned long long exclusive_3 = inclusive_3 - lane_mass_3;
                        unsigned long long running_3 = above_c + exclusive_3;
                        uint32_t _warp_scan_sum_u32_8 = lane_count_3;
                        asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_8) : "r"(1));
                        asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_8) : "r"(2));
                        asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_8) : "r"(4));
                        asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_8) : "r"(8));
                        asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_8) : "r"(16));
                        unsigned int running_count_3 = count_above + _warp_scan_sum_u32_8 - lane_count_3;
                        int chosen_3 = -1;
                        unsigned long long chosen_above_3 = 0;
                        unsigned int chosen_count_above_3 = 0;
                        unsigned int chosen_count_3 = 0;
                        unsigned long long chosen_mass_3 = 0;
                        unsigned int bin_count_3 = hist_count[255 - 8 * lane];
                        unsigned int typed_58_2 = hist_low[255 - 8 * lane];
                        unsigned int typed_59_2 = hist_high[255 - 8 * lane];
                        unsigned long long value_60_1 = (unsigned long long)typed_58_2 | (unsigned long long)typed_59_2 << 32;
                        unsigned long long bin_mass_3 = value_60_1;
                        if (bin_count_3 > 0 && running_3 < thr) {
                            chosen_3 = 8 * lane;
                            chosen_above_3 = running_3;
                            chosen_count_above_3 = running_count_3;
                            chosen_count_3 = bin_count_3;
                            chosen_mass_3 = bin_mass_3;
                        }
                        running_3 = running_3 + bin_mass_3;
                        running_count_3 = running_count_3 + bin_count_3;
                        unsigned int bin_count_61_1 = hist_count[255 - 8 * lane - 1];
                        unsigned int typed_62_2 = hist_low[255 - 8 * lane - 1];
                        unsigned int typed_63_2 = hist_high[255 - 8 * lane - 1];
                        unsigned long long value_64_1 = (unsigned long long)typed_62_2 | (unsigned long long)typed_63_2 << 32;
                        unsigned long long bin_mass_65_1 = value_64_1;
                        if (bin_count_61_1 > 0 && running_3 < thr) {
                            chosen_3 = 8 * lane + 1;
                            chosen_above_3 = running_3;
                            chosen_count_above_3 = running_count_3;
                            chosen_count_3 = bin_count_61_1;
                            chosen_mass_3 = bin_mass_65_1;
                        }
                        running_3 = running_3 + bin_mass_65_1;
                        running_count_3 = running_count_3 + bin_count_61_1;
                        unsigned int bin_count_66_1 = hist_count[255 - 8 * lane - 2];
                        unsigned int typed_67_2 = hist_low[255 - 8 * lane - 2];
                        unsigned int typed_68_1 = hist_high[255 - 8 * lane - 2];
                        unsigned long long value_69_1 = (unsigned long long)typed_67_2 | (unsigned long long)typed_68_1 << 32;
                        unsigned long long bin_mass_70_1 = value_69_1;
                        if (bin_count_66_1 > 0 && running_3 < thr) {
                            chosen_3 = 8 * lane + 2;
                            chosen_above_3 = running_3;
                            chosen_count_above_3 = running_count_3;
                            chosen_count_3 = bin_count_66_1;
                            chosen_mass_3 = bin_mass_70_1;
                        }
                        running_3 = running_3 + bin_mass_70_1;
                        running_count_3 = running_count_3 + bin_count_66_1;
                        unsigned int bin_count_71_1 = hist_count[255 - 8 * lane - 3];
                        unsigned int typed_72_2 = hist_low[255 - 8 * lane - 3];
                        unsigned int typed_73_2 = hist_high[255 - 8 * lane - 3];
                        unsigned long long value_74_1 = (unsigned long long)typed_72_2 | (unsigned long long)typed_73_2 << 32;
                        unsigned long long bin_mass_75_1 = value_74_1;
                        if (bin_count_71_1 > 0 && running_3 < thr) {
                            chosen_3 = 8 * lane + 3;
                            chosen_above_3 = running_3;
                            chosen_count_above_3 = running_count_3;
                            chosen_count_3 = bin_count_71_1;
                            chosen_mass_3 = bin_mass_75_1;
                        }
                        running_3 = running_3 + bin_mass_75_1;
                        running_count_3 = running_count_3 + bin_count_71_1;
                        unsigned int bin_count_76_1 = hist_count[255 - 8 * lane - 4];
                        unsigned int typed_77_3 = hist_low[255 - 8 * lane - 4];
                        unsigned int typed_78_2 = hist_high[255 - 8 * lane - 4];
                        unsigned long long value_79_1 = (unsigned long long)typed_77_3 | (unsigned long long)typed_78_2 << 32;
                        unsigned long long bin_mass_80_1 = value_79_1;
                        if (bin_count_76_1 > 0 && running_3 < thr) {
                            chosen_3 = 8 * lane + 4;
                            chosen_above_3 = running_3;
                            chosen_count_above_3 = running_count_3;
                            chosen_count_3 = bin_count_76_1;
                            chosen_mass_3 = bin_mass_80_1;
                        }
                        running_3 = running_3 + bin_mass_80_1;
                        running_count_3 = running_count_3 + bin_count_76_1;
                        unsigned int bin_count_81_1 = hist_count[255 - 8 * lane - 5];
                        unsigned int typed_82_2 = hist_low[255 - 8 * lane - 5];
                        unsigned int typed_83_1 = hist_high[255 - 8 * lane - 5];
                        unsigned long long value_84_1 = (unsigned long long)typed_82_2 | (unsigned long long)typed_83_1 << 32;
                        unsigned long long bin_mass_85_1 = value_84_1;
                        if (bin_count_81_1 > 0 && running_3 < thr) {
                            chosen_3 = 8 * lane + 5;
                            chosen_above_3 = running_3;
                            chosen_count_above_3 = running_count_3;
                            chosen_count_3 = bin_count_81_1;
                            chosen_mass_3 = bin_mass_85_1;
                        }
                        running_3 = running_3 + bin_mass_85_1;
                        running_count_3 = running_count_3 + bin_count_81_1;
                        unsigned int bin_count_86_1 = hist_count[255 - 8 * lane - 6];
                        unsigned int typed_87_3 = hist_low[255 - 8 * lane - 6];
                        unsigned int typed_88_1 = hist_high[255 - 8 * lane - 6];
                        unsigned long long value_89_2 = (unsigned long long)typed_87_3 | (unsigned long long)typed_88_1 << 32;
                        unsigned long long bin_mass_90_1 = value_89_2;
                        if (bin_count_86_1 > 0 && running_3 < thr) {
                            chosen_3 = 8 * lane + 6;
                            chosen_above_3 = running_3;
                            chosen_count_above_3 = running_count_3;
                            chosen_count_3 = bin_count_86_1;
                            chosen_mass_3 = bin_mass_90_1;
                        }
                        running_3 = running_3 + bin_mass_90_1;
                        running_count_3 = running_count_3 + bin_count_86_1;
                        unsigned int bin_count_91_1 = hist_count[255 - 8 * lane - 7];
                        unsigned int typed_92_3 = hist_low[255 - 8 * lane - 7];
                        unsigned int typed_93_1 = hist_high[255 - 8 * lane - 7];
                        unsigned long long value_94_1 = (unsigned long long)typed_92_3 | (unsigned long long)typed_93_1 << 32;
                        unsigned long long bin_mass_95_1 = value_94_1;
                        if (bin_count_91_1 > 0 && running_3 < thr) {
                            chosen_3 = 8 * lane + 7;
                            chosen_above_3 = running_3;
                            chosen_count_above_3 = running_count_3;
                            chosen_count_3 = bin_count_91_1;
                            chosen_mass_3 = bin_mass_95_1;
                        }
                        running_3 = running_3 + bin_mass_95_1;
                        running_count_3 = running_count_3 + bin_count_91_1;
                        int best_96_1 = chosen_3;
                        int _shfl_xor_265 = __shfl_xor_sync(0xFFFFFFFF, best_96_1, 16);
                        int other_97_3 = _shfl_xor_265;
                        best_96_1 = ((other_97_3 > best_96_1) ? other_97_3 : best_96_1);
                        int _shfl_xor_266 = __shfl_xor_sync(0xFFFFFFFF, best_96_1, 8);
                        int other_98_3 = _shfl_xor_266;
                        best_96_1 = ((other_98_3 > best_96_1) ? other_98_3 : best_96_1);
                        int _shfl_xor_267 = __shfl_xor_sync(0xFFFFFFFF, best_96_1, 4);
                        int other_99_3 = _shfl_xor_267;
                        best_96_1 = ((other_99_3 > best_96_1) ? other_99_3 : best_96_1);
                        int _shfl_xor_268 = __shfl_xor_sync(0xFFFFFFFF, best_96_1, 2);
                        int other_100_2 = _shfl_xor_268;
                        best_96_1 = ((other_100_2 > best_96_1) ? other_100_2 : best_96_1);
                        int _shfl_xor_269 = __shfl_xor_sync(0xFFFFFFFF, best_96_1, 1);
                        int other_101_1 = _shfl_xor_269;
                        best_96_1 = ((other_101_1 > best_96_1) ? other_101_1 : best_96_1);
                        int lowest_3 = best_96_1;
                        if (chosen_3 == lowest_3 && chosen_3 >= 0) {
                            s32[0] = (unsigned int)(255 - chosen_3);
                            s32[3] = chosen_count_above_3;
                            s32[4] = chosen_count_3;
                            s64[0] = chosen_above_3;
                            s64[9] = chosen_mass_3;
                        }
                    }
                    __syncthreads();
                    unsigned int typed_90_1 = s32[0];
                    prefix_c = prefix_c | typed_90_1;
                    above_c = s64[0];
                    count_above = s32[3];
                    __syncthreads();
                    unsigned int numdup = s32[4];
                    unsigned long long typed_91_3 = s64[9];
                    unsigned long long weight_92 = typed_91_3 / (unsigned long long)numdup;
                    unsigned int numkeep = numdup;
                    if (weight_92 != 0) {
                        unsigned long long needed = (thr - above_c + weight_92 - 1) / weight_92;
                        if (needed < (unsigned long long)numdup) {
                            numkeep = (unsigned int)needed;
                        }
                    }
                    cut_key = prefix_c;
                    cut_above = above_c;
                    cut_count_above = count_above;
                    cut_dup = numdup;
                    cut_keep = numkeep;
                    cut_weight = weight_92;
                    unsigned int kept_undecided = cut_count_above + cut_keep;
                    if (cut_key > bound_all && (kept_undecided < total_candidates || cand_total >= thr)) {
                        path = 0;
                    }
                }
            }
        }
        int flags = 0;
        if (path == 1) {
            flags = 1;
        }
        if (path == 1) {
            unsigned int prefix_c_1 = 0;
            unsigned long long above_c_1 = 0;
            unsigned int count_above_1 = 0;
            if (tid < 256) {
                hist_count[tid] = 0;
                hist_low[tid] = 0;
                hist_high[tid] = 0;
            }
            __syncthreads();
            #pragma unroll 1
            for (int j_7 = 0; j_7 < 13; j_7++) {
                int column_7 = j_7 * 1024 + tid;
                int c_v = column_7;
                unsigned int key_v = 0;
                unsigned long long mass_v = 0;
                int live_v = 0;
                if (c_v < 12504) {
                    float z_v = smem_v5[c_v];
                    unsigned int raw_23 = __as_u32(z_v);
                    unsigned int key_24 = ((raw_23 >> 31 != 0) ? ~raw_23 : raw_23 | 2147483648u);
                    key_v = key_24;
                    live_v = (int)((key_v & 0) == prefix_c_1);
                    if (live_v != 0) {
                        float _exp_27 = expf(z_v - big_m_all);
                        float weight_0 = _exp_27;
                        float scaled_1_1 = weight_0 * 1099511627776.0f;
                        unsigned long long mass_2 = 0;
                        if (weight_0 > 0.0f) {
                            mass_2 = (unsigned long long)scaled_1_1;
                        }
                        mass_v = mass_2;
                    }
                }
                unsigned int _vote_67 = __ballot_sync(0xFFFFFFFF, live_v != 0);
                unsigned int remaining_6 = _vote_67;
                if (remaining_6 != 0) {
                    int _ffs_42 = __ffs(remaining_6);
                    int leader_42 = _ffs_42 - 1;
                    int _shfl_46 = __shfl_sync(0xFFFFFFFF, (int)(key_v >> 24 & 255), leader_42);
                    int leader_digit_42 = _shfl_46;
                    unsigned int mine_43 = remaining_6 >> (unsigned int)lane & 1;
                    unsigned int _vote_68 = __ballot_sync(0xFFFFFFFF, mine_43 != 0 && (int)(key_v >> 24 & 255) == leader_digit_42);
                    unsigned int same_42 = _vote_68;
                    unsigned long long part_32 = 0;
                    if ((same_42 >> (unsigned int)lane & 1) != 0) {
                        part_32 = mass_v;
                    }
                    unsigned long long total_2_32 = part_32;
                    unsigned long long _shfl_xor_270 = __shfl_xor_sync(0xFFFFFFFF, total_2_32, 16);
                    total_2_32 = total_2_32 + _shfl_xor_270;
                    unsigned long long _shfl_xor_271 = __shfl_xor_sync(0xFFFFFFFF, total_2_32, 8);
                    total_2_32 = total_2_32 + _shfl_xor_271;
                    unsigned long long _shfl_xor_272 = __shfl_xor_sync(0xFFFFFFFF, total_2_32, 4);
                    total_2_32 = total_2_32 + _shfl_xor_272;
                    unsigned long long _shfl_xor_273 = __shfl_xor_sync(0xFFFFFFFF, total_2_32, 2);
                    total_2_32 = total_2_32 + _shfl_xor_273;
                    unsigned long long _shfl_xor_274 = __shfl_xor_sync(0xFFFFFFFF, total_2_32, 1);
                    total_2_32 = total_2_32 + _shfl_xor_274;
                    unsigned long long group_mass_33 = total_2_32;
                    if (lane == leader_42) {
                        int _popc_50 = __popc(same_42);
                        atomicAdd(&hist_count[leader_digit_42], (unsigned int)_popc_50);
                        unsigned int low_49 = (unsigned int)group_mass_33;
                        uint32_t _shared_atomic_old_52;
                        asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_52) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * (leader_digit_42)))), "r"(static_cast<uint32_t>(low_49)) : "memory");
                        unsigned int old_48 = _shared_atomic_old_52;
                        unsigned int carry_48 = (unsigned int)(old_48 > old_48 + low_49);
                        atomicAdd(&hist_high[leader_digit_42], (unsigned int)(group_mass_33 >> 32) + carry_48);
                    }
                    remaining_6 = remaining_6 & ~same_42;
                }
                if (remaining_6 != 0) {
                    int _ffs_43 = __ffs(remaining_6);
                    int leader_43 = _ffs_43 - 1;
                    int _shfl_47 = __shfl_sync(0xFFFFFFFF, (int)(key_v >> 24 & 255), leader_43);
                    int leader_digit_43 = _shfl_47;
                    unsigned int mine_44 = remaining_6 >> (unsigned int)lane & 1;
                    unsigned int _vote_69 = __ballot_sync(0xFFFFFFFF, mine_44 != 0 && (int)(key_v >> 24 & 255) == leader_digit_43);
                    unsigned int same_43 = _vote_69;
                    unsigned long long part_33 = 0;
                    if ((same_43 >> (unsigned int)lane & 1) != 0) {
                        part_33 = mass_v;
                    }
                    unsigned long long total_2_33 = part_33;
                    unsigned long long _shfl_xor_275 = __shfl_xor_sync(0xFFFFFFFF, total_2_33, 16);
                    total_2_33 = total_2_33 + _shfl_xor_275;
                    unsigned long long _shfl_xor_276 = __shfl_xor_sync(0xFFFFFFFF, total_2_33, 8);
                    total_2_33 = total_2_33 + _shfl_xor_276;
                    unsigned long long _shfl_xor_277 = __shfl_xor_sync(0xFFFFFFFF, total_2_33, 4);
                    total_2_33 = total_2_33 + _shfl_xor_277;
                    unsigned long long _shfl_xor_278 = __shfl_xor_sync(0xFFFFFFFF, total_2_33, 2);
                    total_2_33 = total_2_33 + _shfl_xor_278;
                    unsigned long long _shfl_xor_279 = __shfl_xor_sync(0xFFFFFFFF, total_2_33, 1);
                    total_2_33 = total_2_33 + _shfl_xor_279;
                    unsigned long long group_mass_34 = total_2_33;
                    if (lane == leader_43) {
                        int _popc_51 = __popc(same_43);
                        atomicAdd(&hist_count[leader_digit_43], (unsigned int)_popc_51);
                        unsigned int low_50 = (unsigned int)group_mass_34;
                        uint32_t _shared_atomic_old_53;
                        asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_53) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * (leader_digit_43)))), "r"(static_cast<uint32_t>(low_50)) : "memory");
                        unsigned int old_49 = _shared_atomic_old_53;
                        unsigned int carry_49 = (unsigned int)(old_49 > old_49 + low_50);
                        atomicAdd(&hist_high[leader_digit_43], (unsigned int)(group_mass_34 >> 32) + carry_49);
                    }
                    remaining_6 = remaining_6 & ~same_43;
                }
                if ((remaining_6 >> (unsigned int)lane & 1) != 0) {
                    atomicAdd(&hist_count[(int)(key_v >> 24 & 255)], 1);
                    unsigned int low_51 = (unsigned int)mass_v;
                    uint32_t _shared_atomic_old_54;
                    asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_54) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * ((int)(key_v >> 24 & 255))))), "r"(static_cast<uint32_t>(low_51)) : "memory");
                    unsigned int old_50 = _shared_atomic_old_54;
                    unsigned int carry_50 = (unsigned int)(old_50 > old_50 + low_51);
                    atomicAdd(&hist_high[(int)(key_v >> 24 & 255)], (unsigned int)(mass_v >> 32) + carry_50);
                }
            }
            __syncthreads();
            #pragma unroll 1
            for (int r_3 = 0; r_3 < 12; r_3++) {
                int flat_r = tid + r_3 * 1024;
                if (flat_r < 12288) {
                    int target_r = flat_r / 768;
                    int within = flat_r % 768;
                    int bin_r = within / 3;
                    int field = within % 3;
                    unsigned int value_r = hist_count[bin_r];
                    if (field == 0) {
                        value_r = hist_low[bin_r];
                    }
                    if (field == 1) {
                        value_r = hist_high[bin_r];
                    }
                    unsigned int typed_0_40 = s32[15];
                    int value_1_8 = (int)typed_0_40;
                    unsigned long long base_4 = peer_smem[target_r];
                    unsigned int value_2_10 = s32[14];
                    unsigned long long word_7 = (unsigned long long)value_2_10 << 32 | (unsigned long long)value_r;
                    reinterpret_cast<volatile unsigned long long*>(base_4 + (unsigned long long)(66560 + (((value_1_8 * 4 + row) * 4 * 16 + peer_rank) * 256 + bin_r) * 3 + field) * 8)[0] = word_7;
                }
            }
            int bin_t = tid % 256;
            int quarter = tid / 256;
            unsigned int part_count = 0;
            unsigned long long part_mass = 0;
            int source_t = quarter;
            if (source_t < 16) {
                unsigned int typed_0_41 = s32[15];
                int value_1_9 = (int)typed_0_41;
                unsigned long long address_4 = own + (unsigned long long)(66560 + (((value_1_9 * 4 + row) * 4 * 16 + source_t) * 256 + bin_t) * 3) * 8;
                unsigned int value_2_11 = s32[14];
                unsigned int expected_3 = value_2_11;
                unsigned long long polled_3 = 0;
                for (int _poll_4 = 0; _poll_4 < 1; _poll_4 += 0) {
                    unsigned long long word_8 = reinterpret_cast<volatile unsigned long long*>(address_4)[0];
                    polled_3 = word_8;
                    if ((unsigned int)(polled_3 >> 32) == expected_3) {
                        break;
                    }
                }
                unsigned int payload_4 = (unsigned int)polled_3;
                unsigned int mass_lo = payload_4;
                unsigned int typed_3_13 = s32[15];
                int value_5_1 = (int)typed_3_13;
                unsigned long long address_6 = own + (unsigned long long)(66560 + (((value_5_1 * 4 + row) * 4 * 16 + source_t) * 256 + bin_t) * 3 + 1) * 8;
                unsigned int value_7_1 = s32[14];
                unsigned int expected_8 = value_7_1;
                unsigned long long polled_9 = 0;
                for (int _poll_5 = 0; _poll_5 < 1; _poll_5 += 0) {
                    unsigned long long word_9 = reinterpret_cast<volatile unsigned long long*>(address_6)[0];
                    polled_9 = word_9;
                    if ((unsigned int)(polled_9 >> 32) == expected_8) {
                        break;
                    }
                }
                unsigned int payload_10 = (unsigned int)polled_9;
                unsigned int mass_hi = payload_10;
                unsigned int typed_27_2 = s32[15];
                int value_28 = (int)typed_27_2;
                unsigned long long address_29 = own + (unsigned long long)(66560 + (((value_28 * 4 + row) * 4 * 16 + source_t) * 256 + bin_t) * 3 + 2) * 8;
                unsigned int value_30_1 = s32[14];
                unsigned int expected_31 = value_30_1;
                unsigned long long polled_32 = 0;
                for (int _poll_6 = 0; _poll_6 < 1; _poll_6 += 0) {
                    unsigned long long word_10 = reinterpret_cast<volatile unsigned long long*>(address_29)[0];
                    polled_32 = word_10;
                    if ((unsigned int)(polled_32 >> 32) == expected_31) {
                        break;
                    }
                }
                unsigned int payload_33 = (unsigned int)polled_32;
                unsigned int count_t = payload_33;
                part_mass = part_mass + ((unsigned long long)mass_lo | (unsigned long long)mass_hi << 32);
                part_count = part_count + count_t;
                scount[source_t * 256 + bin_t] = count_t;
            }
            int source_t_0 = quarter + 4;
            if (source_t_0 < 16) {
                unsigned int typed_0_42 = s32[15];
                int value_1_10 = (int)typed_0_42;
                unsigned long long address_5 = own + (unsigned long long)(66560 + (((value_1_10 * 4 + row) * 4 * 16 + source_t_0) * 256 + bin_t) * 3) * 8;
                unsigned int value_2_12 = s32[14];
                unsigned int expected_4 = value_2_12;
                unsigned long long polled_4 = 0;
                for (int _poll_7 = 0; _poll_7 < 1; _poll_7 += 0) {
                    unsigned long long word_11 = reinterpret_cast<volatile unsigned long long*>(address_5)[0];
                    polled_4 = word_11;
                    if ((unsigned int)(polled_4 >> 32) == expected_4) {
                        break;
                    }
                }
                unsigned int payload_5 = (unsigned int)polled_4;
                unsigned int mass_lo_1 = payload_5;
                unsigned int typed_3_14 = s32[15];
                int value_5_2 = (int)typed_3_14;
                unsigned long long address_6_1 = own + (unsigned long long)(66560 + (((value_5_2 * 4 + row) * 4 * 16 + source_t_0) * 256 + bin_t) * 3 + 1) * 8;
                unsigned int value_7_2 = s32[14];
                unsigned int expected_8_1 = value_7_2;
                unsigned long long polled_9_1 = 0;
                for (int _poll_8 = 0; _poll_8 < 1; _poll_8 += 0) {
                    unsigned long long word_12 = reinterpret_cast<volatile unsigned long long*>(address_6_1)[0];
                    polled_9_1 = word_12;
                    if ((unsigned int)(polled_9_1 >> 32) == expected_8_1) {
                        break;
                    }
                }
                unsigned int payload_10_1 = (unsigned int)polled_9_1;
                unsigned int mass_hi_1 = payload_10_1;
                unsigned int typed_27_3 = s32[15];
                int value_28_1 = (int)typed_27_3;
                unsigned long long address_29_1 = own + (unsigned long long)(66560 + (((value_28_1 * 4 + row) * 4 * 16 + source_t_0) * 256 + bin_t) * 3 + 2) * 8;
                unsigned int value_30_2 = s32[14];
                unsigned int expected_31_1 = value_30_2;
                unsigned long long polled_32_1 = 0;
                for (int _poll_9 = 0; _poll_9 < 1; _poll_9 += 0) {
                    unsigned long long word_13 = reinterpret_cast<volatile unsigned long long*>(address_29_1)[0];
                    polled_32_1 = word_13;
                    if ((unsigned int)(polled_32_1 >> 32) == expected_31_1) {
                        break;
                    }
                }
                unsigned int payload_33_1 = (unsigned int)polled_32_1;
                unsigned int count_t_1 = payload_33_1;
                part_mass = part_mass + ((unsigned long long)mass_lo_1 | (unsigned long long)mass_hi_1 << 32);
                part_count = part_count + count_t_1;
                scount[source_t_0 * 256 + bin_t] = count_t_1;
            }
            int source_t_1 = quarter + 8;
            if (source_t_1 < 16) {
                unsigned int typed_0_43 = s32[15];
                int value_1_11 = (int)typed_0_43;
                unsigned long long address_7 = own + (unsigned long long)(66560 + (((value_1_11 * 4 + row) * 4 * 16 + source_t_1) * 256 + bin_t) * 3) * 8;
                unsigned int value_2_13 = s32[14];
                unsigned int expected_6 = value_2_13;
                unsigned long long polled_5 = 0;
                for (int _poll_10 = 0; _poll_10 < 1; _poll_10 += 0) {
                    unsigned long long word_14 = reinterpret_cast<volatile unsigned long long*>(address_7)[0];
                    polled_5 = word_14;
                    if ((unsigned int)(polled_5 >> 32) == expected_6) {
                        break;
                    }
                }
                unsigned int payload_6 = (unsigned int)polled_5;
                unsigned int mass_lo_2 = payload_6;
                unsigned int typed_3_15 = s32[15];
                int value_5_3 = (int)typed_3_15;
                unsigned long long address_6_2 = own + (unsigned long long)(66560 + (((value_5_3 * 4 + row) * 4 * 16 + source_t_1) * 256 + bin_t) * 3 + 1) * 8;
                unsigned int value_7_3 = s32[14];
                unsigned int expected_8_2 = value_7_3;
                unsigned long long polled_9_2 = 0;
                for (int _poll_11 = 0; _poll_11 < 1; _poll_11 += 0) {
                    unsigned long long word_15 = reinterpret_cast<volatile unsigned long long*>(address_6_2)[0];
                    polled_9_2 = word_15;
                    if ((unsigned int)(polled_9_2 >> 32) == expected_8_2) {
                        break;
                    }
                }
                unsigned int payload_10_2 = (unsigned int)polled_9_2;
                unsigned int mass_hi_2 = payload_10_2;
                unsigned int typed_27_4 = s32[15];
                int value_28_2 = (int)typed_27_4;
                unsigned long long address_29_2 = own + (unsigned long long)(66560 + (((value_28_2 * 4 + row) * 4 * 16 + source_t_1) * 256 + bin_t) * 3 + 2) * 8;
                unsigned int value_30_3 = s32[14];
                unsigned int expected_31_2 = value_30_3;
                unsigned long long polled_32_2 = 0;
                for (int _poll_12 = 0; _poll_12 < 1; _poll_12 += 0) {
                    unsigned long long word_16 = reinterpret_cast<volatile unsigned long long*>(address_29_2)[0];
                    polled_32_2 = word_16;
                    if ((unsigned int)(polled_32_2 >> 32) == expected_31_2) {
                        break;
                    }
                }
                unsigned int payload_33_2 = (unsigned int)polled_32_2;
                unsigned int count_t_2 = payload_33_2;
                part_mass = part_mass + ((unsigned long long)mass_lo_2 | (unsigned long long)mass_hi_2 << 32);
                part_count = part_count + count_t_2;
                scount[source_t_1 * 256 + bin_t] = count_t_2;
            }
            int source_t_2 = quarter + 12;
            if (source_t_2 < 16) {
                unsigned int typed_0_44 = s32[15];
                int value_1_12 = (int)typed_0_44;
                unsigned long long address_8 = own + (unsigned long long)(66560 + (((value_1_12 * 4 + row) * 4 * 16 + source_t_2) * 256 + bin_t) * 3) * 8;
                unsigned int value_2_14 = s32[14];
                unsigned int expected_7 = value_2_14;
                unsigned long long polled_7 = 0;
                for (int _poll_13 = 0; _poll_13 < 1; _poll_13 += 0) {
                    unsigned long long word_17 = reinterpret_cast<volatile unsigned long long*>(address_8)[0];
                    polled_7 = word_17;
                    if ((unsigned int)(polled_7 >> 32) == expected_7) {
                        break;
                    }
                }
                unsigned int payload_8 = (unsigned int)polled_7;
                unsigned int mass_lo_3 = payload_8;
                unsigned int typed_3_16 = s32[15];
                int value_5_4 = (int)typed_3_16;
                unsigned long long address_6_3 = own + (unsigned long long)(66560 + (((value_5_4 * 4 + row) * 4 * 16 + source_t_2) * 256 + bin_t) * 3 + 1) * 8;
                unsigned int value_7_4 = s32[14];
                unsigned int expected_8_3 = value_7_4;
                unsigned long long polled_9_3 = 0;
                for (int _poll_14 = 0; _poll_14 < 1; _poll_14 += 0) {
                    unsigned long long word_18 = reinterpret_cast<volatile unsigned long long*>(address_6_3)[0];
                    polled_9_3 = word_18;
                    if ((unsigned int)(polled_9_3 >> 32) == expected_8_3) {
                        break;
                    }
                }
                unsigned int payload_10_3 = (unsigned int)polled_9_3;
                unsigned int mass_hi_3 = payload_10_3;
                unsigned int typed_27_5 = s32[15];
                int value_28_3 = (int)typed_27_5;
                unsigned long long address_29_3 = own + (unsigned long long)(66560 + (((value_28_3 * 4 + row) * 4 * 16 + source_t_2) * 256 + bin_t) * 3 + 2) * 8;
                unsigned int value_30_4 = s32[14];
                unsigned int expected_31_3 = value_30_4;
                unsigned long long polled_32_3 = 0;
                for (int _poll_15 = 0; _poll_15 < 1; _poll_15 += 0) {
                    unsigned long long word_19 = reinterpret_cast<volatile unsigned long long*>(address_29_3)[0];
                    polled_32_3 = word_19;
                    if ((unsigned int)(polled_32_3 >> 32) == expected_31_3) {
                        break;
                    }
                }
                unsigned int payload_33_3 = (unsigned int)polled_32_3;
                unsigned int count_t_3 = payload_33_3;
                part_mass = part_mass + ((unsigned long long)mass_lo_3 | (unsigned long long)mass_hi_3 << 32);
                part_count = part_count + count_t_3;
                scount[source_t_2 * 256 + bin_t] = count_t_3;
            }
            pcount[tid] = part_count;
            pmass[tid] = part_mass;
            __syncthreads();
            if (tid < 256) {
                unsigned int sum_count = 0;
                unsigned long long sum_mass = 0;
                unsigned int typed_0_45 = pcount[tid];
                sum_count = sum_count + typed_0_45;
                unsigned long long typed_1_17 = pmass[tid];
                sum_mass = sum_mass + typed_1_17;
                unsigned int typed_3_17 = pcount[256 + tid];
                sum_count = sum_count + typed_3_17;
                unsigned long long typed_4_11 = pmass[256 + tid];
                sum_mass = sum_mass + typed_4_11;
                unsigned int typed_8_8 = pcount[512 + tid];
                sum_count = sum_count + typed_8_8;
                unsigned long long typed_9_2 = pmass[512 + tid];
                sum_mass = sum_mass + typed_9_2;
                unsigned int typed_27_6 = pcount[768 + tid];
                sum_count = sum_count + typed_27_6;
                unsigned long long typed_28_5 = pmass[768 + tid];
                sum_mass = sum_mass + typed_28_5;
                hist_count[tid] = sum_count;
                hist_low[tid] = (unsigned int)sum_mass;
                hist_high[tid] = (unsigned int)(sum_mass >> 32);
            }
            __syncthreads();
            if (warp == 0) {
                unsigned long long lane_mass_4 = 0;
                unsigned int lane_count_4 = 0;
                unsigned int typed_0_46 = hist_low[255 - 8 * lane];
                unsigned int typed_1_18 = hist_high[255 - 8 * lane];
                unsigned long long value_2_15 = (unsigned long long)typed_0_46 | (unsigned long long)typed_1_18 << 32;
                lane_mass_4 = lane_mass_4 + value_2_15;
                unsigned int typed_3_18 = hist_count[255 - 8 * lane];
                lane_count_4 = lane_count_4 + typed_3_18;
                unsigned int typed_4_12 = hist_low[255 - 8 * lane - 1];
                unsigned int typed_8_9 = hist_high[255 - 8 * lane - 1];
                unsigned long long value_10_5 = (unsigned long long)typed_4_12 | (unsigned long long)typed_8_9 << 32;
                lane_mass_4 = lane_mass_4 + value_10_5;
                unsigned int typed_27_7 = hist_count[255 - 8 * lane - 1];
                lane_count_4 = lane_count_4 + typed_27_7;
                unsigned int typed_28_6 = hist_low[255 - 8 * lane - 2];
                unsigned int typed_29_5 = hist_high[255 - 8 * lane - 2];
                unsigned long long value_30_5 = (unsigned long long)typed_28_6 | (unsigned long long)typed_29_5 << 32;
                lane_mass_4 = lane_mass_4 + value_30_5;
                unsigned int typed_31_2 = hist_count[255 - 8 * lane - 2];
                lane_count_4 = lane_count_4 + typed_31_2;
                unsigned int typed_32_4 = hist_low[255 - 8 * lane - 3];
                unsigned int typed_33_4 = hist_high[255 - 8 * lane - 3];
                unsigned long long value_34_1 = (unsigned long long)typed_32_4 | (unsigned long long)typed_33_4 << 32;
                lane_mass_4 = lane_mass_4 + value_34_1;
                unsigned int typed_35_2 = hist_count[255 - 8 * lane - 3];
                lane_count_4 = lane_count_4 + typed_35_2;
                unsigned int typed_36_5 = hist_low[255 - 8 * lane - 4];
                unsigned int typed_37_4 = hist_high[255 - 8 * lane - 4];
                unsigned long long value_38_1 = (unsigned long long)typed_36_5 | (unsigned long long)typed_37_4 << 32;
                lane_mass_4 = lane_mass_4 + value_38_1;
                unsigned int typed_39_1 = hist_count[255 - 8 * lane - 4];
                lane_count_4 = lane_count_4 + typed_39_1;
                unsigned int typed_40_4 = hist_low[255 - 8 * lane - 5];
                unsigned int typed_41_4 = hist_high[255 - 8 * lane - 5];
                unsigned long long value_42_1 = (unsigned long long)typed_40_4 | (unsigned long long)typed_41_4 << 32;
                lane_mass_4 = lane_mass_4 + value_42_1;
                unsigned int typed_43_2 = hist_count[255 - 8 * lane - 5];
                lane_count_4 = lane_count_4 + typed_43_2;
                unsigned int typed_44_4 = hist_low[255 - 8 * lane - 6];
                unsigned int typed_45_5 = hist_high[255 - 8 * lane - 6];
                unsigned long long value_46_1 = (unsigned long long)typed_44_4 | (unsigned long long)typed_45_5 << 32;
                lane_mass_4 = lane_mass_4 + value_46_1;
                unsigned int typed_47_1 = hist_count[255 - 8 * lane - 6];
                lane_count_4 = lane_count_4 + typed_47_1;
                unsigned int typed_48_3 = hist_low[255 - 8 * lane - 7];
                unsigned int typed_49_5 = hist_high[255 - 8 * lane - 7];
                unsigned long long value_50_1 = (unsigned long long)typed_48_3 | (unsigned long long)typed_49_5 << 32;
                lane_mass_4 = lane_mass_4 + value_50_1;
                unsigned int typed_51_3 = hist_count[255 - 8 * lane - 7];
                lane_count_4 = lane_count_4 + typed_51_3;
                unsigned long long inclusive_4 = lane_mass_4;
                unsigned long long _shfl_up_20 = __shfl_up_sync(0xFFFFFFFF, inclusive_4, 1, 32);
                unsigned long long carried_4 = _shfl_up_20;
                if (lane >= 1) {
                    inclusive_4 = inclusive_4 + carried_4;
                }
                unsigned long long _shfl_up_21 = __shfl_up_sync(0xFFFFFFFF, inclusive_4, 2, 32);
                unsigned long long carried_52_1 = _shfl_up_21;
                if (lane >= 2) {
                    inclusive_4 = inclusive_4 + carried_52_1;
                }
                unsigned long long _shfl_up_22 = __shfl_up_sync(0xFFFFFFFF, inclusive_4, 4, 32);
                unsigned long long carried_53_2 = _shfl_up_22;
                if (lane >= 4) {
                    inclusive_4 = inclusive_4 + carried_53_2;
                }
                unsigned long long _shfl_up_23 = __shfl_up_sync(0xFFFFFFFF, inclusive_4, 8, 32);
                unsigned long long carried_54_4 = _shfl_up_23;
                if (lane >= 8) {
                    inclusive_4 = inclusive_4 + carried_54_4;
                }
                unsigned long long _shfl_up_24 = __shfl_up_sync(0xFFFFFFFF, inclusive_4, 16, 32);
                unsigned long long carried_55_4 = _shfl_up_24;
                if (lane >= 16) {
                    inclusive_4 = inclusive_4 + carried_55_4;
                }
                unsigned long long exclusive_4 = inclusive_4 - lane_mass_4;
                unsigned long long running_4 = above_c_1 + exclusive_4;
                uint32_t _warp_scan_sum_u32_9 = lane_count_4;
                asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_9) : "r"(1));
                asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_9) : "r"(2));
                asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_9) : "r"(4));
                asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_9) : "r"(8));
                asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_9) : "r"(16));
                unsigned int running_count_4 = count_above_1 + _warp_scan_sum_u32_9 - lane_count_4;
                int chosen_4 = -1;
                unsigned long long chosen_above_4 = 0;
                unsigned int chosen_count_above_4 = 0;
                unsigned int chosen_count_4 = 0;
                unsigned long long chosen_mass_4 = 0;
                unsigned int bin_count_4 = hist_count[255 - 8 * lane];
                unsigned int typed_56_2 = hist_low[255 - 8 * lane];
                unsigned int typed_57_3 = hist_high[255 - 8 * lane];
                unsigned long long value_58_1 = (unsigned long long)typed_56_2 | (unsigned long long)typed_57_3 << 32;
                unsigned long long bin_mass_4 = value_58_1;
                if (bin_count_4 > 0 && running_4 < thr) {
                    chosen_4 = 8 * lane;
                    chosen_above_4 = running_4;
                    chosen_count_above_4 = running_count_4;
                    chosen_count_4 = bin_count_4;
                    chosen_mass_4 = bin_mass_4;
                }
                running_4 = running_4 + bin_mass_4;
                running_count_4 = running_count_4 + bin_count_4;
                unsigned int bin_count_59_1 = hist_count[255 - 8 * lane - 1];
                unsigned int typed_60_1 = hist_low[255 - 8 * lane - 1];
                unsigned int typed_61_2 = hist_high[255 - 8 * lane - 1];
                unsigned long long value_62_1 = (unsigned long long)typed_60_1 | (unsigned long long)typed_61_2 << 32;
                unsigned long long bin_mass_63_1 = value_62_1;
                if (bin_count_59_1 > 0 && running_4 < thr) {
                    chosen_4 = 8 * lane + 1;
                    chosen_above_4 = running_4;
                    chosen_count_above_4 = running_count_4;
                    chosen_count_4 = bin_count_59_1;
                    chosen_mass_4 = bin_mass_63_1;
                }
                running_4 = running_4 + bin_mass_63_1;
                running_count_4 = running_count_4 + bin_count_59_1;
                unsigned int bin_count_64_1 = hist_count[255 - 8 * lane - 2];
                unsigned int typed_65_1 = hist_low[255 - 8 * lane - 2];
                unsigned int typed_66_3 = hist_high[255 - 8 * lane - 2];
                unsigned long long value_67_1 = (unsigned long long)typed_65_1 | (unsigned long long)typed_66_3 << 32;
                unsigned long long bin_mass_68_1 = value_67_1;
                if (bin_count_64_1 > 0 && running_4 < thr) {
                    chosen_4 = 8 * lane + 2;
                    chosen_above_4 = running_4;
                    chosen_count_above_4 = running_count_4;
                    chosen_count_4 = bin_count_64_1;
                    chosen_mass_4 = bin_mass_68_1;
                }
                running_4 = running_4 + bin_mass_68_1;
                running_count_4 = running_count_4 + bin_count_64_1;
                unsigned int bin_count_69_1 = hist_count[255 - 8 * lane - 3];
                unsigned int typed_70_2 = hist_low[255 - 8 * lane - 3];
                unsigned int typed_71_3 = hist_high[255 - 8 * lane - 3];
                unsigned long long value_72_1 = (unsigned long long)typed_70_2 | (unsigned long long)typed_71_3 << 32;
                unsigned long long bin_mass_73_1 = value_72_1;
                if (bin_count_69_1 > 0 && running_4 < thr) {
                    chosen_4 = 8 * lane + 3;
                    chosen_above_4 = running_4;
                    chosen_count_above_4 = running_count_4;
                    chosen_count_4 = bin_count_69_1;
                    chosen_mass_4 = bin_mass_73_1;
                }
                running_4 = running_4 + bin_mass_73_1;
                running_count_4 = running_count_4 + bin_count_69_1;
                unsigned int bin_count_74_1 = hist_count[255 - 8 * lane - 4];
                unsigned int typed_75_1 = hist_low[255 - 8 * lane - 4];
                unsigned int typed_76_2 = hist_high[255 - 8 * lane - 4];
                unsigned long long value_77_1 = (unsigned long long)typed_75_1 | (unsigned long long)typed_76_2 << 32;
                unsigned long long bin_mass_78_1 = value_77_1;
                if (bin_count_74_1 > 0 && running_4 < thr) {
                    chosen_4 = 8 * lane + 4;
                    chosen_above_4 = running_4;
                    chosen_count_above_4 = running_count_4;
                    chosen_count_4 = bin_count_74_1;
                    chosen_mass_4 = bin_mass_78_1;
                }
                running_4 = running_4 + bin_mass_78_1;
                running_count_4 = running_count_4 + bin_count_74_1;
                unsigned int bin_count_79_1 = hist_count[255 - 8 * lane - 5];
                unsigned int typed_80_2 = hist_low[255 - 8 * lane - 5];
                unsigned int typed_81_2 = hist_high[255 - 8 * lane - 5];
                unsigned long long value_82_2 = (unsigned long long)typed_80_2 | (unsigned long long)typed_81_2 << 32;
                unsigned long long bin_mass_83_1 = value_82_2;
                if (bin_count_79_1 > 0 && running_4 < thr) {
                    chosen_4 = 8 * lane + 5;
                    chosen_above_4 = running_4;
                    chosen_count_above_4 = running_count_4;
                    chosen_count_4 = bin_count_79_1;
                    chosen_mass_4 = bin_mass_83_1;
                }
                running_4 = running_4 + bin_mass_83_1;
                running_count_4 = running_count_4 + bin_count_79_1;
                unsigned int bin_count_84_1 = hist_count[255 - 8 * lane - 6];
                unsigned int typed_85_2 = hist_low[255 - 8 * lane - 6];
                unsigned int typed_86_2 = hist_high[255 - 8 * lane - 6];
                unsigned long long value_87_1 = (unsigned long long)typed_85_2 | (unsigned long long)typed_86_2 << 32;
                unsigned long long bin_mass_88_1 = value_87_1;
                if (bin_count_84_1 > 0 && running_4 < thr) {
                    chosen_4 = 8 * lane + 6;
                    chosen_above_4 = running_4;
                    chosen_count_above_4 = running_count_4;
                    chosen_count_4 = bin_count_84_1;
                    chosen_mass_4 = bin_mass_88_1;
                }
                running_4 = running_4 + bin_mass_88_1;
                running_count_4 = running_count_4 + bin_count_84_1;
                unsigned int bin_count_89_1 = hist_count[255 - 8 * lane - 7];
                unsigned int typed_90_2 = hist_low[255 - 8 * lane - 7];
                unsigned int typed_91_4 = hist_high[255 - 8 * lane - 7];
                unsigned long long value_92_1 = (unsigned long long)typed_90_2 | (unsigned long long)typed_91_4 << 32;
                unsigned long long bin_mass_93_1 = value_92_1;
                if (bin_count_89_1 > 0 && running_4 < thr) {
                    chosen_4 = 8 * lane + 7;
                    chosen_above_4 = running_4;
                    chosen_count_above_4 = running_count_4;
                    chosen_count_4 = bin_count_89_1;
                    chosen_mass_4 = bin_mass_93_1;
                }
                running_4 = running_4 + bin_mass_93_1;
                running_count_4 = running_count_4 + bin_count_89_1;
                int best_94_1 = chosen_4;
                int _shfl_xor_280 = __shfl_xor_sync(0xFFFFFFFF, best_94_1, 16);
                int other_95_1 = _shfl_xor_280;
                best_94_1 = ((other_95_1 > best_94_1) ? other_95_1 : best_94_1);
                int _shfl_xor_281 = __shfl_xor_sync(0xFFFFFFFF, best_94_1, 8);
                int other_96_2 = _shfl_xor_281;
                best_94_1 = ((other_96_2 > best_94_1) ? other_96_2 : best_94_1);
                int _shfl_xor_282 = __shfl_xor_sync(0xFFFFFFFF, best_94_1, 4);
                int other_97_4 = _shfl_xor_282;
                best_94_1 = ((other_97_4 > best_94_1) ? other_97_4 : best_94_1);
                int _shfl_xor_283 = __shfl_xor_sync(0xFFFFFFFF, best_94_1, 2);
                int other_98_4 = _shfl_xor_283;
                best_94_1 = ((other_98_4 > best_94_1) ? other_98_4 : best_94_1);
                int _shfl_xor_284 = __shfl_xor_sync(0xFFFFFFFF, best_94_1, 1);
                int other_99_4 = _shfl_xor_284;
                best_94_1 = ((other_99_4 > best_94_1) ? other_99_4 : best_94_1);
                int lowest_4 = best_94_1;
                if (chosen_4 == lowest_4 && chosen_4 >= 0) {
                    s32[0] = (unsigned int)(255 - chosen_4);
                    s32[3] = chosen_count_above_4;
                    s32[4] = chosen_count_4;
                    s64[0] = chosen_above_4;
                    s64[9] = chosen_mass_4;
                }
            }
            __syncthreads();
            unsigned int typed_3_19 = s32[0];
            prefix_c_1 = prefix_c_1 | typed_3_19 << 24;
            above_c_1 = s64[0];
            count_above_1 = s32[3];
            __syncthreads();
            if (tid < 256) {
                hist_count[tid] = 0;
                hist_low[tid] = 0;
                hist_high[tid] = 0;
            }
            __syncthreads();
            #pragma unroll 1
            for (int j_8 = 0; j_8 < 13; j_8++) {
                int column_8 = j_8 * 1024 + tid;
                int c_v_1 = column_8;
                unsigned int key_v_1 = 0;
                unsigned long long mass_v_1 = 0;
                int live_v_1 = 0;
                if (c_v_1 < 12504) {
                    float z_v_1 = smem_v5[c_v_1];
                    unsigned int raw_24 = __as_u32(z_v_1);
                    unsigned int key_25 = ((raw_24 >> 31 != 0) ? ~raw_24 : raw_24 | 2147483648u);
                    key_v_1 = key_25;
                    live_v_1 = (int)((key_v_1 & 4278190080u) == prefix_c_1);
                    if (live_v_1 != 0) {
                        float _exp_28 = expf(z_v_1 - big_m_all);
                        float weight_0_1 = _exp_28;
                        float scaled_1_2 = weight_0_1 * 1099511627776.0f;
                        unsigned long long mass_2_1 = 0;
                        if (weight_0_1 > 0.0f) {
                            mass_2_1 = (unsigned long long)scaled_1_2;
                        }
                        mass_v_1 = mass_2_1;
                    }
                }
                unsigned int _vote_70 = __ballot_sync(0xFFFFFFFF, live_v_1 != 0);
                unsigned int remaining_7 = _vote_70;
                if (remaining_7 != 0) {
                    int _ffs_44 = __ffs(remaining_7);
                    int leader_44 = _ffs_44 - 1;
                    int _shfl_48 = __shfl_sync(0xFFFFFFFF, (int)(key_v_1 >> 16 & 255), leader_44);
                    int leader_digit_44 = _shfl_48;
                    unsigned int mine_45 = remaining_7 >> (unsigned int)lane & 1;
                    unsigned int _vote_71 = __ballot_sync(0xFFFFFFFF, mine_45 != 0 && (int)(key_v_1 >> 16 & 255) == leader_digit_44);
                    unsigned int same_44 = _vote_71;
                    unsigned long long part_34 = 0;
                    if ((same_44 >> (unsigned int)lane & 1) != 0) {
                        part_34 = mass_v_1;
                    }
                    unsigned long long total_2_34 = part_34;
                    unsigned long long _shfl_xor_285 = __shfl_xor_sync(0xFFFFFFFF, total_2_34, 16);
                    total_2_34 = total_2_34 + _shfl_xor_285;
                    unsigned long long _shfl_xor_286 = __shfl_xor_sync(0xFFFFFFFF, total_2_34, 8);
                    total_2_34 = total_2_34 + _shfl_xor_286;
                    unsigned long long _shfl_xor_287 = __shfl_xor_sync(0xFFFFFFFF, total_2_34, 4);
                    total_2_34 = total_2_34 + _shfl_xor_287;
                    unsigned long long _shfl_xor_288 = __shfl_xor_sync(0xFFFFFFFF, total_2_34, 2);
                    total_2_34 = total_2_34 + _shfl_xor_288;
                    unsigned long long _shfl_xor_289 = __shfl_xor_sync(0xFFFFFFFF, total_2_34, 1);
                    total_2_34 = total_2_34 + _shfl_xor_289;
                    unsigned long long group_mass_35 = total_2_34;
                    if (lane == leader_44) {
                        int _popc_52 = __popc(same_44);
                        atomicAdd(&hist_count[leader_digit_44], (unsigned int)_popc_52);
                        unsigned int low_52 = (unsigned int)group_mass_35;
                        uint32_t _shared_atomic_old_55;
                        asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_55) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * (leader_digit_44)))), "r"(static_cast<uint32_t>(low_52)) : "memory");
                        unsigned int old_51 = _shared_atomic_old_55;
                        unsigned int carry_51 = (unsigned int)(old_51 > old_51 + low_52);
                        atomicAdd(&hist_high[leader_digit_44], (unsigned int)(group_mass_35 >> 32) + carry_51);
                    }
                    remaining_7 = remaining_7 & ~same_44;
                }
                if (remaining_7 != 0) {
                    int _ffs_45 = __ffs(remaining_7);
                    int leader_45 = _ffs_45 - 1;
                    int _shfl_49 = __shfl_sync(0xFFFFFFFF, (int)(key_v_1 >> 16 & 255), leader_45);
                    int leader_digit_45 = _shfl_49;
                    unsigned int mine_46 = remaining_7 >> (unsigned int)lane & 1;
                    unsigned int _vote_72 = __ballot_sync(0xFFFFFFFF, mine_46 != 0 && (int)(key_v_1 >> 16 & 255) == leader_digit_45);
                    unsigned int same_45 = _vote_72;
                    unsigned long long part_35 = 0;
                    if ((same_45 >> (unsigned int)lane & 1) != 0) {
                        part_35 = mass_v_1;
                    }
                    unsigned long long total_2_35 = part_35;
                    unsigned long long _shfl_xor_290 = __shfl_xor_sync(0xFFFFFFFF, total_2_35, 16);
                    total_2_35 = total_2_35 + _shfl_xor_290;
                    unsigned long long _shfl_xor_291 = __shfl_xor_sync(0xFFFFFFFF, total_2_35, 8);
                    total_2_35 = total_2_35 + _shfl_xor_291;
                    unsigned long long _shfl_xor_292 = __shfl_xor_sync(0xFFFFFFFF, total_2_35, 4);
                    total_2_35 = total_2_35 + _shfl_xor_292;
                    unsigned long long _shfl_xor_293 = __shfl_xor_sync(0xFFFFFFFF, total_2_35, 2);
                    total_2_35 = total_2_35 + _shfl_xor_293;
                    unsigned long long _shfl_xor_294 = __shfl_xor_sync(0xFFFFFFFF, total_2_35, 1);
                    total_2_35 = total_2_35 + _shfl_xor_294;
                    unsigned long long group_mass_36 = total_2_35;
                    if (lane == leader_45) {
                        int _popc_53 = __popc(same_45);
                        atomicAdd(&hist_count[leader_digit_45], (unsigned int)_popc_53);
                        unsigned int low_53 = (unsigned int)group_mass_36;
                        uint32_t _shared_atomic_old_56;
                        asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_56) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * (leader_digit_45)))), "r"(static_cast<uint32_t>(low_53)) : "memory");
                        unsigned int old_52 = _shared_atomic_old_56;
                        unsigned int carry_52 = (unsigned int)(old_52 > old_52 + low_53);
                        atomicAdd(&hist_high[leader_digit_45], (unsigned int)(group_mass_36 >> 32) + carry_52);
                    }
                    remaining_7 = remaining_7 & ~same_45;
                }
                if ((remaining_7 >> (unsigned int)lane & 1) != 0) {
                    atomicAdd(&hist_count[(int)(key_v_1 >> 16 & 255)], 1);
                    unsigned int low_54 = (unsigned int)mass_v_1;
                    uint32_t _shared_atomic_old_57;
                    asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_57) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * ((int)(key_v_1 >> 16 & 255))))), "r"(static_cast<uint32_t>(low_54)) : "memory");
                    unsigned int old_53 = _shared_atomic_old_57;
                    unsigned int carry_53 = (unsigned int)(old_53 > old_53 + low_54);
                    atomicAdd(&hist_high[(int)(key_v_1 >> 16 & 255)], (unsigned int)(mass_v_1 >> 32) + carry_53);
                }
            }
            __syncthreads();
            #pragma unroll 1
            for (int r_4 = 0; r_4 < 12; r_4++) {
                int flat_r_1 = tid + r_4 * 1024;
                if (flat_r_1 < 12288) {
                    int target_r_1 = flat_r_1 / 768;
                    int within_1 = flat_r_1 % 768;
                    int bin_r_1 = within_1 / 3;
                    int field_1 = within_1 % 3;
                    unsigned int value_r_1 = hist_count[bin_r_1];
                    if (field_1 == 0) {
                        value_r_1 = hist_low[bin_r_1];
                    }
                    if (field_1 == 1) {
                        value_r_1 = hist_high[bin_r_1];
                    }
                    unsigned int typed_0_47 = s32[15];
                    int value_1_13 = (int)typed_0_47;
                    unsigned long long base_5 = peer_smem[target_r_1];
                    unsigned int value_2_16 = s32[14];
                    unsigned long long word_20 = (unsigned long long)value_2_16 << 32 | (unsigned long long)value_r_1;
                    reinterpret_cast<volatile unsigned long long*>(base_5 + (unsigned long long)(66560 + ((((value_1_13 * 4 + row) * 4 + 1) * 16 + peer_rank) * 256 + bin_r_1) * 3 + field_1) * 8)[0] = word_20;
                }
            }
            int bin_t_4 = tid % 256;
            int quarter_5 = tid / 256;
            unsigned int part_count_6 = 0;
            unsigned long long part_mass_7 = 0;
            int source_t_8 = quarter_5;
            if (source_t_8 < 16) {
                unsigned int typed_0_48 = s32[15];
                int value_1_14 = (int)typed_0_48;
                unsigned long long address_9 = own + (unsigned long long)(66560 + ((((value_1_14 * 4 + row) * 4 + 1) * 16 + source_t_8) * 256 + bin_t_4) * 3) * 8;
                unsigned int value_2_17 = s32[14];
                unsigned int expected_9 = value_2_17;
                unsigned long long polled_8 = 0;
                for (int _poll_16 = 0; _poll_16 < 1; _poll_16 += 0) {
                    unsigned long long word_21 = reinterpret_cast<volatile unsigned long long*>(address_9)[0];
                    polled_8 = word_21;
                    if ((unsigned int)(polled_8 >> 32) == expected_9) {
                        break;
                    }
                }
                unsigned int payload_9 = (unsigned int)polled_8;
                unsigned int mass_lo_4 = payload_9;
                unsigned int typed_4_13 = s32[15];
                int value_5_5 = (int)typed_4_13;
                unsigned long long address_6_4 = own + (unsigned long long)(66560 + ((((value_5_5 * 4 + row) * 4 + 1) * 16 + source_t_8) * 256 + bin_t_4) * 3 + 1) * 8;
                unsigned int value_7_5 = s32[14];
                unsigned int expected_8_4 = value_7_5;
                unsigned long long polled_9_4 = 0;
                for (int _poll_17 = 0; _poll_17 < 1; _poll_17 += 0) {
                    unsigned long long word_22 = reinterpret_cast<volatile unsigned long long*>(address_6_4)[0];
                    polled_9_4 = word_22;
                    if ((unsigned int)(polled_9_4 >> 32) == expected_8_4) {
                        break;
                    }
                }
                unsigned int payload_10_4 = (unsigned int)polled_9_4;
                unsigned int mass_hi_4 = payload_10_4;
                unsigned int typed_27_8 = s32[15];
                int value_28_4 = (int)typed_27_8;
                unsigned long long address_29_4 = own + (unsigned long long)(66560 + ((((value_28_4 * 4 + row) * 4 + 1) * 16 + source_t_8) * 256 + bin_t_4) * 3 + 2) * 8;
                unsigned int value_30_6 = s32[14];
                unsigned int expected_31_4 = value_30_6;
                unsigned long long polled_32_4 = 0;
                for (int _poll_18 = 0; _poll_18 < 1; _poll_18 += 0) {
                    unsigned long long word_23 = reinterpret_cast<volatile unsigned long long*>(address_29_4)[0];
                    polled_32_4 = word_23;
                    if ((unsigned int)(polled_32_4 >> 32) == expected_31_4) {
                        break;
                    }
                }
                unsigned int payload_33_4 = (unsigned int)polled_32_4;
                unsigned int count_t_4 = payload_33_4;
                part_mass_7 = part_mass_7 + ((unsigned long long)mass_lo_4 | (unsigned long long)mass_hi_4 << 32);
                part_count_6 = part_count_6 + count_t_4;
                scount[source_t_8 * 256 + bin_t_4] = count_t_4;
            }
            int source_t_9 = quarter_5 + 4;
            if (source_t_9 < 16) {
                unsigned int typed_0_49 = s32[15];
                int value_1_15 = (int)typed_0_49;
                unsigned long long address_10 = own + (unsigned long long)(66560 + ((((value_1_15 * 4 + row) * 4 + 1) * 16 + source_t_9) * 256 + bin_t_4) * 3) * 8;
                unsigned int value_2_18 = s32[14];
                unsigned int expected_10 = value_2_18;
                unsigned long long polled_10 = 0;
                for (int _poll_19 = 0; _poll_19 < 1; _poll_19 += 0) {
                    unsigned long long word_24 = reinterpret_cast<volatile unsigned long long*>(address_10)[0];
                    polled_10 = word_24;
                    if ((unsigned int)(polled_10 >> 32) == expected_10) {
                        break;
                    }
                }
                unsigned int payload_11 = (unsigned int)polled_10;
                unsigned int mass_lo_5 = payload_11;
                unsigned int typed_4_14 = s32[15];
                int value_5_6 = (int)typed_4_14;
                unsigned long long address_6_5 = own + (unsigned long long)(66560 + ((((value_5_6 * 4 + row) * 4 + 1) * 16 + source_t_9) * 256 + bin_t_4) * 3 + 1) * 8;
                unsigned int value_7_6 = s32[14];
                unsigned int expected_8_5 = value_7_6;
                unsigned long long polled_9_5 = 0;
                for (int _poll_20 = 0; _poll_20 < 1; _poll_20 += 0) {
                    unsigned long long word_25 = reinterpret_cast<volatile unsigned long long*>(address_6_5)[0];
                    polled_9_5 = word_25;
                    if ((unsigned int)(polled_9_5 >> 32) == expected_8_5) {
                        break;
                    }
                }
                unsigned int payload_10_5 = (unsigned int)polled_9_5;
                unsigned int mass_hi_5 = payload_10_5;
                unsigned int typed_27_9 = s32[15];
                int value_28_5 = (int)typed_27_9;
                unsigned long long address_29_5 = own + (unsigned long long)(66560 + ((((value_28_5 * 4 + row) * 4 + 1) * 16 + source_t_9) * 256 + bin_t_4) * 3 + 2) * 8;
                unsigned int value_30_7 = s32[14];
                unsigned int expected_31_5 = value_30_7;
                unsigned long long polled_32_5 = 0;
                for (int _poll_21 = 0; _poll_21 < 1; _poll_21 += 0) {
                    unsigned long long word_26 = reinterpret_cast<volatile unsigned long long*>(address_29_5)[0];
                    polled_32_5 = word_26;
                    if ((unsigned int)(polled_32_5 >> 32) == expected_31_5) {
                        break;
                    }
                }
                unsigned int payload_33_5 = (unsigned int)polled_32_5;
                unsigned int count_t_5 = payload_33_5;
                part_mass_7 = part_mass_7 + ((unsigned long long)mass_lo_5 | (unsigned long long)mass_hi_5 << 32);
                part_count_6 = part_count_6 + count_t_5;
                scount[source_t_9 * 256 + bin_t_4] = count_t_5;
            }
            int source_t_10 = quarter_5 + 8;
            if (source_t_10 < 16) {
                unsigned int typed_0_50 = s32[15];
                int value_1_16 = (int)typed_0_50;
                unsigned long long address_11 = own + (unsigned long long)(66560 + ((((value_1_16 * 4 + row) * 4 + 1) * 16 + source_t_10) * 256 + bin_t_4) * 3) * 8;
                unsigned int value_2_19 = s32[14];
                unsigned int expected_11 = value_2_19;
                unsigned long long polled_11 = 0;
                for (int _poll_22 = 0; _poll_22 < 1; _poll_22 += 0) {
                    unsigned long long word_27 = reinterpret_cast<volatile unsigned long long*>(address_11)[0];
                    polled_11 = word_27;
                    if ((unsigned int)(polled_11 >> 32) == expected_11) {
                        break;
                    }
                }
                unsigned int payload_12 = (unsigned int)polled_11;
                unsigned int mass_lo_6 = payload_12;
                unsigned int typed_4_15 = s32[15];
                int value_5_7 = (int)typed_4_15;
                unsigned long long address_6_6 = own + (unsigned long long)(66560 + ((((value_5_7 * 4 + row) * 4 + 1) * 16 + source_t_10) * 256 + bin_t_4) * 3 + 1) * 8;
                unsigned int value_7_7 = s32[14];
                unsigned int expected_8_6 = value_7_7;
                unsigned long long polled_9_6 = 0;
                for (int _poll_23 = 0; _poll_23 < 1; _poll_23 += 0) {
                    unsigned long long word_28 = reinterpret_cast<volatile unsigned long long*>(address_6_6)[0];
                    polled_9_6 = word_28;
                    if ((unsigned int)(polled_9_6 >> 32) == expected_8_6) {
                        break;
                    }
                }
                unsigned int payload_10_6 = (unsigned int)polled_9_6;
                unsigned int mass_hi_6 = payload_10_6;
                unsigned int typed_27_10 = s32[15];
                int value_28_6 = (int)typed_27_10;
                unsigned long long address_29_6 = own + (unsigned long long)(66560 + ((((value_28_6 * 4 + row) * 4 + 1) * 16 + source_t_10) * 256 + bin_t_4) * 3 + 2) * 8;
                unsigned int value_30_8 = s32[14];
                unsigned int expected_31_6 = value_30_8;
                unsigned long long polled_32_6 = 0;
                for (int _poll_24 = 0; _poll_24 < 1; _poll_24 += 0) {
                    unsigned long long word_29 = reinterpret_cast<volatile unsigned long long*>(address_29_6)[0];
                    polled_32_6 = word_29;
                    if ((unsigned int)(polled_32_6 >> 32) == expected_31_6) {
                        break;
                    }
                }
                unsigned int payload_33_6 = (unsigned int)polled_32_6;
                unsigned int count_t_6 = payload_33_6;
                part_mass_7 = part_mass_7 + ((unsigned long long)mass_lo_6 | (unsigned long long)mass_hi_6 << 32);
                part_count_6 = part_count_6 + count_t_6;
                scount[source_t_10 * 256 + bin_t_4] = count_t_6;
            }
            int source_t_11 = quarter_5 + 12;
            if (source_t_11 < 16) {
                unsigned int typed_0_51 = s32[15];
                int value_1_17 = (int)typed_0_51;
                unsigned long long address_12 = own + (unsigned long long)(66560 + ((((value_1_17 * 4 + row) * 4 + 1) * 16 + source_t_11) * 256 + bin_t_4) * 3) * 8;
                unsigned int value_2_20 = s32[14];
                unsigned int expected_12 = value_2_20;
                unsigned long long polled_12 = 0;
                for (int _poll_25 = 0; _poll_25 < 1; _poll_25 += 0) {
                    unsigned long long word_30 = reinterpret_cast<volatile unsigned long long*>(address_12)[0];
                    polled_12 = word_30;
                    if ((unsigned int)(polled_12 >> 32) == expected_12) {
                        break;
                    }
                }
                unsigned int payload_13 = (unsigned int)polled_12;
                unsigned int mass_lo_7 = payload_13;
                unsigned int typed_4_16 = s32[15];
                int value_5_8 = (int)typed_4_16;
                unsigned long long address_6_7 = own + (unsigned long long)(66560 + ((((value_5_8 * 4 + row) * 4 + 1) * 16 + source_t_11) * 256 + bin_t_4) * 3 + 1) * 8;
                unsigned int value_7_8 = s32[14];
                unsigned int expected_8_7 = value_7_8;
                unsigned long long polled_9_7 = 0;
                for (int _poll_26 = 0; _poll_26 < 1; _poll_26 += 0) {
                    unsigned long long word_31 = reinterpret_cast<volatile unsigned long long*>(address_6_7)[0];
                    polled_9_7 = word_31;
                    if ((unsigned int)(polled_9_7 >> 32) == expected_8_7) {
                        break;
                    }
                }
                unsigned int payload_10_7 = (unsigned int)polled_9_7;
                unsigned int mass_hi_7 = payload_10_7;
                unsigned int typed_27_11 = s32[15];
                int value_28_7 = (int)typed_27_11;
                unsigned long long address_29_7 = own + (unsigned long long)(66560 + ((((value_28_7 * 4 + row) * 4 + 1) * 16 + source_t_11) * 256 + bin_t_4) * 3 + 2) * 8;
                unsigned int value_30_9 = s32[14];
                unsigned int expected_31_7 = value_30_9;
                unsigned long long polled_32_7 = 0;
                for (int _poll_27 = 0; _poll_27 < 1; _poll_27 += 0) {
                    unsigned long long word_32 = reinterpret_cast<volatile unsigned long long*>(address_29_7)[0];
                    polled_32_7 = word_32;
                    if ((unsigned int)(polled_32_7 >> 32) == expected_31_7) {
                        break;
                    }
                }
                unsigned int payload_33_7 = (unsigned int)polled_32_7;
                unsigned int count_t_7 = payload_33_7;
                part_mass_7 = part_mass_7 + ((unsigned long long)mass_lo_7 | (unsigned long long)mass_hi_7 << 32);
                part_count_6 = part_count_6 + count_t_7;
                scount[source_t_11 * 256 + bin_t_4] = count_t_7;
            }
            pcount[tid] = part_count_6;
            pmass[tid] = part_mass_7;
            __syncthreads();
            if (tid < 256) {
                unsigned int sum_count_1 = 0;
                unsigned long long sum_mass_1 = 0;
                unsigned int typed_0_52 = pcount[tid];
                sum_count_1 = sum_count_1 + typed_0_52;
                unsigned long long typed_1_19 = pmass[tid];
                sum_mass_1 = sum_mass_1 + typed_1_19;
                unsigned int typed_4_17 = pcount[256 + tid];
                sum_count_1 = sum_count_1 + typed_4_17;
                unsigned long long typed_8_10 = pmass[256 + tid];
                sum_mass_1 = sum_mass_1 + typed_8_10;
                unsigned int typed_9_3 = pcount[512 + tid];
                sum_count_1 = sum_count_1 + typed_9_3;
                unsigned long long typed_27_12 = pmass[512 + tid];
                sum_mass_1 = sum_mass_1 + typed_27_12;
                unsigned int typed_28_7 = pcount[768 + tid];
                sum_count_1 = sum_count_1 + typed_28_7;
                unsigned long long typed_29_6 = pmass[768 + tid];
                sum_mass_1 = sum_mass_1 + typed_29_6;
                hist_count[tid] = sum_count_1;
                hist_low[tid] = (unsigned int)sum_mass_1;
                hist_high[tid] = (unsigned int)(sum_mass_1 >> 32);
            }
            __syncthreads();
            if (warp == 0) {
                unsigned long long lane_mass_5 = 0;
                unsigned int lane_count_5 = 0;
                unsigned int typed_0_53 = hist_low[255 - 8 * lane];
                unsigned int typed_1_20 = hist_high[255 - 8 * lane];
                unsigned long long value_2_21 = (unsigned long long)typed_0_53 | (unsigned long long)typed_1_20 << 32;
                lane_mass_5 = lane_mass_5 + value_2_21;
                unsigned int typed_4_18 = hist_count[255 - 8 * lane];
                lane_count_5 = lane_count_5 + typed_4_18;
                unsigned int typed_8_11 = hist_low[255 - 8 * lane - 1];
                unsigned int typed_9_4 = hist_high[255 - 8 * lane - 1];
                unsigned long long value_10_6 = (unsigned long long)typed_8_11 | (unsigned long long)typed_9_4 << 32;
                lane_mass_5 = lane_mass_5 + value_10_6;
                unsigned int typed_27_13 = hist_count[255 - 8 * lane - 1];
                lane_count_5 = lane_count_5 + typed_27_13;
                unsigned int typed_28_8 = hist_low[255 - 8 * lane - 2];
                unsigned int typed_29_7 = hist_high[255 - 8 * lane - 2];
                unsigned long long value_30_10 = (unsigned long long)typed_28_8 | (unsigned long long)typed_29_7 << 32;
                lane_mass_5 = lane_mass_5 + value_30_10;
                unsigned int typed_31_3 = hist_count[255 - 8 * lane - 2];
                lane_count_5 = lane_count_5 + typed_31_3;
                unsigned int typed_32_5 = hist_low[255 - 8 * lane - 3];
                unsigned int typed_33_5 = hist_high[255 - 8 * lane - 3];
                unsigned long long value_34_2 = (unsigned long long)typed_32_5 | (unsigned long long)typed_33_5 << 32;
                lane_mass_5 = lane_mass_5 + value_34_2;
                unsigned int typed_35_3 = hist_count[255 - 8 * lane - 3];
                lane_count_5 = lane_count_5 + typed_35_3;
                unsigned int typed_36_6 = hist_low[255 - 8 * lane - 4];
                unsigned int typed_37_5 = hist_high[255 - 8 * lane - 4];
                unsigned long long value_38_2 = (unsigned long long)typed_36_6 | (unsigned long long)typed_37_5 << 32;
                lane_mass_5 = lane_mass_5 + value_38_2;
                unsigned int typed_39_2 = hist_count[255 - 8 * lane - 4];
                lane_count_5 = lane_count_5 + typed_39_2;
                unsigned int typed_40_5 = hist_low[255 - 8 * lane - 5];
                unsigned int typed_41_5 = hist_high[255 - 8 * lane - 5];
                unsigned long long value_42_2 = (unsigned long long)typed_40_5 | (unsigned long long)typed_41_5 << 32;
                lane_mass_5 = lane_mass_5 + value_42_2;
                unsigned int typed_43_3 = hist_count[255 - 8 * lane - 5];
                lane_count_5 = lane_count_5 + typed_43_3;
                unsigned int typed_44_5 = hist_low[255 - 8 * lane - 6];
                unsigned int typed_45_6 = hist_high[255 - 8 * lane - 6];
                unsigned long long value_46_2 = (unsigned long long)typed_44_5 | (unsigned long long)typed_45_6 << 32;
                lane_mass_5 = lane_mass_5 + value_46_2;
                unsigned int typed_47_2 = hist_count[255 - 8 * lane - 6];
                lane_count_5 = lane_count_5 + typed_47_2;
                unsigned int typed_48_4 = hist_low[255 - 8 * lane - 7];
                unsigned int typed_49_6 = hist_high[255 - 8 * lane - 7];
                unsigned long long value_50_2 = (unsigned long long)typed_48_4 | (unsigned long long)typed_49_6 << 32;
                lane_mass_5 = lane_mass_5 + value_50_2;
                unsigned int typed_51_4 = hist_count[255 - 8 * lane - 7];
                lane_count_5 = lane_count_5 + typed_51_4;
                unsigned long long inclusive_5 = lane_mass_5;
                unsigned long long _shfl_up_25 = __shfl_up_sync(0xFFFFFFFF, inclusive_5, 1, 32);
                unsigned long long carried_5 = _shfl_up_25;
                if (lane >= 1) {
                    inclusive_5 = inclusive_5 + carried_5;
                }
                unsigned long long _shfl_up_26 = __shfl_up_sync(0xFFFFFFFF, inclusive_5, 2, 32);
                unsigned long long carried_52_2 = _shfl_up_26;
                if (lane >= 2) {
                    inclusive_5 = inclusive_5 + carried_52_2;
                }
                unsigned long long _shfl_up_27 = __shfl_up_sync(0xFFFFFFFF, inclusive_5, 4, 32);
                unsigned long long carried_53_3 = _shfl_up_27;
                if (lane >= 4) {
                    inclusive_5 = inclusive_5 + carried_53_3;
                }
                unsigned long long _shfl_up_28 = __shfl_up_sync(0xFFFFFFFF, inclusive_5, 8, 32);
                unsigned long long carried_54_5 = _shfl_up_28;
                if (lane >= 8) {
                    inclusive_5 = inclusive_5 + carried_54_5;
                }
                unsigned long long _shfl_up_29 = __shfl_up_sync(0xFFFFFFFF, inclusive_5, 16, 32);
                unsigned long long carried_55_5 = _shfl_up_29;
                if (lane >= 16) {
                    inclusive_5 = inclusive_5 + carried_55_5;
                }
                unsigned long long exclusive_5 = inclusive_5 - lane_mass_5;
                unsigned long long running_5 = above_c_1 + exclusive_5;
                uint32_t _warp_scan_sum_u32_10 = lane_count_5;
                asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_10) : "r"(1));
                asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_10) : "r"(2));
                asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_10) : "r"(4));
                asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_10) : "r"(8));
                asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_10) : "r"(16));
                unsigned int running_count_5 = count_above_1 + _warp_scan_sum_u32_10 - lane_count_5;
                int chosen_5 = -1;
                unsigned long long chosen_above_5 = 0;
                unsigned int chosen_count_above_5 = 0;
                unsigned int chosen_count_5 = 0;
                unsigned long long chosen_mass_5 = 0;
                unsigned int bin_count_5 = hist_count[255 - 8 * lane];
                unsigned int typed_56_3 = hist_low[255 - 8 * lane];
                unsigned int typed_57_4 = hist_high[255 - 8 * lane];
                unsigned long long value_58_2 = (unsigned long long)typed_56_3 | (unsigned long long)typed_57_4 << 32;
                unsigned long long bin_mass_5 = value_58_2;
                if (bin_count_5 > 0 && running_5 < thr) {
                    chosen_5 = 8 * lane;
                    chosen_above_5 = running_5;
                    chosen_count_above_5 = running_count_5;
                    chosen_count_5 = bin_count_5;
                    chosen_mass_5 = bin_mass_5;
                }
                running_5 = running_5 + bin_mass_5;
                running_count_5 = running_count_5 + bin_count_5;
                unsigned int bin_count_59_2 = hist_count[255 - 8 * lane - 1];
                unsigned int typed_60_2 = hist_low[255 - 8 * lane - 1];
                unsigned int typed_61_3 = hist_high[255 - 8 * lane - 1];
                unsigned long long value_62_2 = (unsigned long long)typed_60_2 | (unsigned long long)typed_61_3 << 32;
                unsigned long long bin_mass_63_2 = value_62_2;
                if (bin_count_59_2 > 0 && running_5 < thr) {
                    chosen_5 = 8 * lane + 1;
                    chosen_above_5 = running_5;
                    chosen_count_above_5 = running_count_5;
                    chosen_count_5 = bin_count_59_2;
                    chosen_mass_5 = bin_mass_63_2;
                }
                running_5 = running_5 + bin_mass_63_2;
                running_count_5 = running_count_5 + bin_count_59_2;
                unsigned int bin_count_64_2 = hist_count[255 - 8 * lane - 2];
                unsigned int typed_65_2 = hist_low[255 - 8 * lane - 2];
                unsigned int typed_66_4 = hist_high[255 - 8 * lane - 2];
                unsigned long long value_67_2 = (unsigned long long)typed_65_2 | (unsigned long long)typed_66_4 << 32;
                unsigned long long bin_mass_68_2 = value_67_2;
                if (bin_count_64_2 > 0 && running_5 < thr) {
                    chosen_5 = 8 * lane + 2;
                    chosen_above_5 = running_5;
                    chosen_count_above_5 = running_count_5;
                    chosen_count_5 = bin_count_64_2;
                    chosen_mass_5 = bin_mass_68_2;
                }
                running_5 = running_5 + bin_mass_68_2;
                running_count_5 = running_count_5 + bin_count_64_2;
                unsigned int bin_count_69_2 = hist_count[255 - 8 * lane - 3];
                unsigned int typed_70_3 = hist_low[255 - 8 * lane - 3];
                unsigned int typed_71_4 = hist_high[255 - 8 * lane - 3];
                unsigned long long value_72_2 = (unsigned long long)typed_70_3 | (unsigned long long)typed_71_4 << 32;
                unsigned long long bin_mass_73_2 = value_72_2;
                if (bin_count_69_2 > 0 && running_5 < thr) {
                    chosen_5 = 8 * lane + 3;
                    chosen_above_5 = running_5;
                    chosen_count_above_5 = running_count_5;
                    chosen_count_5 = bin_count_69_2;
                    chosen_mass_5 = bin_mass_73_2;
                }
                running_5 = running_5 + bin_mass_73_2;
                running_count_5 = running_count_5 + bin_count_69_2;
                unsigned int bin_count_74_2 = hist_count[255 - 8 * lane - 4];
                unsigned int typed_75_2 = hist_low[255 - 8 * lane - 4];
                unsigned int typed_76_3 = hist_high[255 - 8 * lane - 4];
                unsigned long long value_77_2 = (unsigned long long)typed_75_2 | (unsigned long long)typed_76_3 << 32;
                unsigned long long bin_mass_78_2 = value_77_2;
                if (bin_count_74_2 > 0 && running_5 < thr) {
                    chosen_5 = 8 * lane + 4;
                    chosen_above_5 = running_5;
                    chosen_count_above_5 = running_count_5;
                    chosen_count_5 = bin_count_74_2;
                    chosen_mass_5 = bin_mass_78_2;
                }
                running_5 = running_5 + bin_mass_78_2;
                running_count_5 = running_count_5 + bin_count_74_2;
                unsigned int bin_count_79_2 = hist_count[255 - 8 * lane - 5];
                unsigned int typed_80_3 = hist_low[255 - 8 * lane - 5];
                unsigned int typed_81_3 = hist_high[255 - 8 * lane - 5];
                unsigned long long value_82_3 = (unsigned long long)typed_80_3 | (unsigned long long)typed_81_3 << 32;
                unsigned long long bin_mass_83_2 = value_82_3;
                if (bin_count_79_2 > 0 && running_5 < thr) {
                    chosen_5 = 8 * lane + 5;
                    chosen_above_5 = running_5;
                    chosen_count_above_5 = running_count_5;
                    chosen_count_5 = bin_count_79_2;
                    chosen_mass_5 = bin_mass_83_2;
                }
                running_5 = running_5 + bin_mass_83_2;
                running_count_5 = running_count_5 + bin_count_79_2;
                unsigned int bin_count_84_2 = hist_count[255 - 8 * lane - 6];
                unsigned int typed_85_3 = hist_low[255 - 8 * lane - 6];
                unsigned int typed_86_3 = hist_high[255 - 8 * lane - 6];
                unsigned long long value_87_2 = (unsigned long long)typed_85_3 | (unsigned long long)typed_86_3 << 32;
                unsigned long long bin_mass_88_2 = value_87_2;
                if (bin_count_84_2 > 0 && running_5 < thr) {
                    chosen_5 = 8 * lane + 6;
                    chosen_above_5 = running_5;
                    chosen_count_above_5 = running_count_5;
                    chosen_count_5 = bin_count_84_2;
                    chosen_mass_5 = bin_mass_88_2;
                }
                running_5 = running_5 + bin_mass_88_2;
                running_count_5 = running_count_5 + bin_count_84_2;
                unsigned int bin_count_89_2 = hist_count[255 - 8 * lane - 7];
                unsigned int typed_90_3 = hist_low[255 - 8 * lane - 7];
                unsigned int typed_91_5 = hist_high[255 - 8 * lane - 7];
                unsigned long long value_92_2 = (unsigned long long)typed_90_3 | (unsigned long long)typed_91_5 << 32;
                unsigned long long bin_mass_93_2 = value_92_2;
                if (bin_count_89_2 > 0 && running_5 < thr) {
                    chosen_5 = 8 * lane + 7;
                    chosen_above_5 = running_5;
                    chosen_count_above_5 = running_count_5;
                    chosen_count_5 = bin_count_89_2;
                    chosen_mass_5 = bin_mass_93_2;
                }
                running_5 = running_5 + bin_mass_93_2;
                running_count_5 = running_count_5 + bin_count_89_2;
                int best_94_2 = chosen_5;
                int _shfl_xor_295 = __shfl_xor_sync(0xFFFFFFFF, best_94_2, 16);
                int other_95_2 = _shfl_xor_295;
                best_94_2 = ((other_95_2 > best_94_2) ? other_95_2 : best_94_2);
                int _shfl_xor_296 = __shfl_xor_sync(0xFFFFFFFF, best_94_2, 8);
                int other_96_3 = _shfl_xor_296;
                best_94_2 = ((other_96_3 > best_94_2) ? other_96_3 : best_94_2);
                int _shfl_xor_297 = __shfl_xor_sync(0xFFFFFFFF, best_94_2, 4);
                int other_97_5 = _shfl_xor_297;
                best_94_2 = ((other_97_5 > best_94_2) ? other_97_5 : best_94_2);
                int _shfl_xor_298 = __shfl_xor_sync(0xFFFFFFFF, best_94_2, 2);
                int other_98_5 = _shfl_xor_298;
                best_94_2 = ((other_98_5 > best_94_2) ? other_98_5 : best_94_2);
                int _shfl_xor_299 = __shfl_xor_sync(0xFFFFFFFF, best_94_2, 1);
                int other_99_5 = _shfl_xor_299;
                best_94_2 = ((other_99_5 > best_94_2) ? other_99_5 : best_94_2);
                int lowest_5 = best_94_2;
                if (chosen_5 == lowest_5 && chosen_5 >= 0) {
                    s32[0] = (unsigned int)(255 - chosen_5);
                    s32[3] = chosen_count_above_5;
                    s32[4] = chosen_count_5;
                    s64[0] = chosen_above_5;
                    s64[9] = chosen_mass_5;
                }
            }
            __syncthreads();
            unsigned int typed_27_14 = s32[0];
            prefix_c_1 = prefix_c_1 | typed_27_14 << 16;
            above_c_1 = s64[0];
            count_above_1 = s32[3];
            __syncthreads();
            if (tid < 256) {
                hist_count[tid] = 0;
                hist_low[tid] = 0;
                hist_high[tid] = 0;
            }
            __syncthreads();
            #pragma unroll 1
            for (int j_9 = 0; j_9 < 13; j_9++) {
                int column_9 = j_9 * 1024 + tid;
                int c_v_2 = column_9;
                unsigned int key_v_2 = 0;
                unsigned long long mass_v_2 = 0;
                int live_v_2 = 0;
                if (c_v_2 < 12504) {
                    float z_v_2 = smem_v5[c_v_2];
                    unsigned int raw_25 = __as_u32(z_v_2);
                    unsigned int key_26 = ((raw_25 >> 31 != 0) ? ~raw_25 : raw_25 | 2147483648u);
                    key_v_2 = key_26;
                    live_v_2 = (int)((key_v_2 & 4294901760u) == prefix_c_1);
                    if (live_v_2 != 0) {
                        float _exp_29 = expf(z_v_2 - big_m_all);
                        float weight_0_2 = _exp_29;
                        float scaled_1_3 = weight_0_2 * 1099511627776.0f;
                        unsigned long long mass_2_2 = 0;
                        if (weight_0_2 > 0.0f) {
                            mass_2_2 = (unsigned long long)scaled_1_3;
                        }
                        mass_v_2 = mass_2_2;
                    }
                }
                unsigned int _vote_73 = __ballot_sync(0xFFFFFFFF, live_v_2 != 0);
                unsigned int remaining_8 = _vote_73;
                if (remaining_8 != 0) {
                    int _ffs_46 = __ffs(remaining_8);
                    int leader_46 = _ffs_46 - 1;
                    int _shfl_50 = __shfl_sync(0xFFFFFFFF, (int)(key_v_2 >> 8 & 255), leader_46);
                    int leader_digit_46 = _shfl_50;
                    unsigned int mine_47 = remaining_8 >> (unsigned int)lane & 1;
                    unsigned int _vote_74 = __ballot_sync(0xFFFFFFFF, mine_47 != 0 && (int)(key_v_2 >> 8 & 255) == leader_digit_46);
                    unsigned int same_46 = _vote_74;
                    unsigned long long part_36 = 0;
                    if ((same_46 >> (unsigned int)lane & 1) != 0) {
                        part_36 = mass_v_2;
                    }
                    unsigned long long total_2_36 = part_36;
                    unsigned long long _shfl_xor_300 = __shfl_xor_sync(0xFFFFFFFF, total_2_36, 16);
                    total_2_36 = total_2_36 + _shfl_xor_300;
                    unsigned long long _shfl_xor_301 = __shfl_xor_sync(0xFFFFFFFF, total_2_36, 8);
                    total_2_36 = total_2_36 + _shfl_xor_301;
                    unsigned long long _shfl_xor_302 = __shfl_xor_sync(0xFFFFFFFF, total_2_36, 4);
                    total_2_36 = total_2_36 + _shfl_xor_302;
                    unsigned long long _shfl_xor_303 = __shfl_xor_sync(0xFFFFFFFF, total_2_36, 2);
                    total_2_36 = total_2_36 + _shfl_xor_303;
                    unsigned long long _shfl_xor_304 = __shfl_xor_sync(0xFFFFFFFF, total_2_36, 1);
                    total_2_36 = total_2_36 + _shfl_xor_304;
                    unsigned long long group_mass_37 = total_2_36;
                    if (lane == leader_46) {
                        int _popc_54 = __popc(same_46);
                        atomicAdd(&hist_count[leader_digit_46], (unsigned int)_popc_54);
                        unsigned int low_55 = (unsigned int)group_mass_37;
                        uint32_t _shared_atomic_old_58;
                        asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_58) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * (leader_digit_46)))), "r"(static_cast<uint32_t>(low_55)) : "memory");
                        unsigned int old_54 = _shared_atomic_old_58;
                        unsigned int carry_54 = (unsigned int)(old_54 > old_54 + low_55);
                        atomicAdd(&hist_high[leader_digit_46], (unsigned int)(group_mass_37 >> 32) + carry_54);
                    }
                    remaining_8 = remaining_8 & ~same_46;
                }
                if (remaining_8 != 0) {
                    int _ffs_47 = __ffs(remaining_8);
                    int leader_47 = _ffs_47 - 1;
                    int _shfl_51 = __shfl_sync(0xFFFFFFFF, (int)(key_v_2 >> 8 & 255), leader_47);
                    int leader_digit_47 = _shfl_51;
                    unsigned int mine_48 = remaining_8 >> (unsigned int)lane & 1;
                    unsigned int _vote_75 = __ballot_sync(0xFFFFFFFF, mine_48 != 0 && (int)(key_v_2 >> 8 & 255) == leader_digit_47);
                    unsigned int same_47 = _vote_75;
                    unsigned long long part_37 = 0;
                    if ((same_47 >> (unsigned int)lane & 1) != 0) {
                        part_37 = mass_v_2;
                    }
                    unsigned long long total_2_37 = part_37;
                    unsigned long long _shfl_xor_305 = __shfl_xor_sync(0xFFFFFFFF, total_2_37, 16);
                    total_2_37 = total_2_37 + _shfl_xor_305;
                    unsigned long long _shfl_xor_306 = __shfl_xor_sync(0xFFFFFFFF, total_2_37, 8);
                    total_2_37 = total_2_37 + _shfl_xor_306;
                    unsigned long long _shfl_xor_307 = __shfl_xor_sync(0xFFFFFFFF, total_2_37, 4);
                    total_2_37 = total_2_37 + _shfl_xor_307;
                    unsigned long long _shfl_xor_308 = __shfl_xor_sync(0xFFFFFFFF, total_2_37, 2);
                    total_2_37 = total_2_37 + _shfl_xor_308;
                    unsigned long long _shfl_xor_309 = __shfl_xor_sync(0xFFFFFFFF, total_2_37, 1);
                    total_2_37 = total_2_37 + _shfl_xor_309;
                    unsigned long long group_mass_38 = total_2_37;
                    if (lane == leader_47) {
                        int _popc_55 = __popc(same_47);
                        atomicAdd(&hist_count[leader_digit_47], (unsigned int)_popc_55);
                        unsigned int low_56 = (unsigned int)group_mass_38;
                        uint32_t _shared_atomic_old_59;
                        asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_59) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * (leader_digit_47)))), "r"(static_cast<uint32_t>(low_56)) : "memory");
                        unsigned int old_55 = _shared_atomic_old_59;
                        unsigned int carry_55 = (unsigned int)(old_55 > old_55 + low_56);
                        atomicAdd(&hist_high[leader_digit_47], (unsigned int)(group_mass_38 >> 32) + carry_55);
                    }
                    remaining_8 = remaining_8 & ~same_47;
                }
                if ((remaining_8 >> (unsigned int)lane & 1) != 0) {
                    atomicAdd(&hist_count[(int)(key_v_2 >> 8 & 255)], 1);
                    unsigned int low_57 = (unsigned int)mass_v_2;
                    uint32_t _shared_atomic_old_60;
                    asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_60) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * ((int)(key_v_2 >> 8 & 255))))), "r"(static_cast<uint32_t>(low_57)) : "memory");
                    unsigned int old_56 = _shared_atomic_old_60;
                    unsigned int carry_56 = (unsigned int)(old_56 > old_56 + low_57);
                    atomicAdd(&hist_high[(int)(key_v_2 >> 8 & 255)], (unsigned int)(mass_v_2 >> 32) + carry_56);
                }
            }
            __syncthreads();
            #pragma unroll 1
            for (int r_5 = 0; r_5 < 12; r_5++) {
                int flat_r_2 = tid + r_5 * 1024;
                if (flat_r_2 < 12288) {
                    int target_r_2 = flat_r_2 / 768;
                    int within_2 = flat_r_2 % 768;
                    int bin_r_2 = within_2 / 3;
                    int field_2 = within_2 % 3;
                    unsigned int value_r_2 = hist_count[bin_r_2];
                    if (field_2 == 0) {
                        value_r_2 = hist_low[bin_r_2];
                    }
                    if (field_2 == 1) {
                        value_r_2 = hist_high[bin_r_2];
                    }
                    unsigned int typed_0_54 = s32[15];
                    int value_1_18 = (int)typed_0_54;
                    unsigned long long base_6 = peer_smem[target_r_2];
                    unsigned int value_2_22 = s32[14];
                    unsigned long long word_33 = (unsigned long long)value_2_22 << 32 | (unsigned long long)value_r_2;
                    reinterpret_cast<volatile unsigned long long*>(base_6 + (unsigned long long)(66560 + ((((value_1_18 * 4 + row) * 4 + 2) * 16 + peer_rank) * 256 + bin_r_2) * 3 + field_2) * 8)[0] = word_33;
                }
            }
            int bin_t_28 = tid % 256;
            int quarter_29 = tid / 256;
            unsigned int part_count_30 = 0;
            unsigned long long part_mass_31 = 0;
            int source_t_32 = quarter_29;
            if (source_t_32 < 16) {
                unsigned int typed_0_55 = s32[15];
                int value_1_19 = (int)typed_0_55;
                unsigned long long address_13 = own + (unsigned long long)(66560 + ((((value_1_19 * 4 + row) * 4 + 2) * 16 + source_t_32) * 256 + bin_t_28) * 3) * 8;
                unsigned int value_2_23 = s32[14];
                unsigned int expected_13 = value_2_23;
                unsigned long long polled_13 = 0;
                for (int _poll_28 = 0; _poll_28 < 1; _poll_28 += 0) {
                    unsigned long long word_34 = reinterpret_cast<volatile unsigned long long*>(address_13)[0];
                    polled_13 = word_34;
                    if ((unsigned int)(polled_13 >> 32) == expected_13) {
                        break;
                    }
                }
                unsigned int payload_14 = (unsigned int)polled_13;
                unsigned int mass_lo_8 = payload_14;
                unsigned int typed_4_19 = s32[15];
                int value_5_9 = (int)typed_4_19;
                unsigned long long address_6_8 = own + (unsigned long long)(66560 + ((((value_5_9 * 4 + row) * 4 + 2) * 16 + source_t_32) * 256 + bin_t_28) * 3 + 1) * 8;
                unsigned int value_7_9 = s32[14];
                unsigned int expected_8_8 = value_7_9;
                unsigned long long polled_9_8 = 0;
                for (int _poll_29 = 0; _poll_29 < 1; _poll_29 += 0) {
                    unsigned long long word_35 = reinterpret_cast<volatile unsigned long long*>(address_6_8)[0];
                    polled_9_8 = word_35;
                    if ((unsigned int)(polled_9_8 >> 32) == expected_8_8) {
                        break;
                    }
                }
                unsigned int payload_10_8 = (unsigned int)polled_9_8;
                unsigned int mass_hi_8 = payload_10_8;
                unsigned int typed_28_9 = s32[15];
                int value_29 = (int)typed_28_9;
                unsigned long long address_30 = own + (unsigned long long)(66560 + ((((value_29 * 4 + row) * 4 + 2) * 16 + source_t_32) * 256 + bin_t_28) * 3 + 2) * 8;
                unsigned int value_31_3 = s32[14];
                unsigned int expected_32 = value_31_3;
                unsigned long long polled_33 = 0;
                for (int _poll_30 = 0; _poll_30 < 1; _poll_30 += 0) {
                    unsigned long long word_36 = reinterpret_cast<volatile unsigned long long*>(address_30)[0];
                    polled_33 = word_36;
                    if ((unsigned int)(polled_33 >> 32) == expected_32) {
                        break;
                    }
                }
                unsigned int payload_34 = (unsigned int)polled_33;
                unsigned int count_t_8 = payload_34;
                part_mass_31 = part_mass_31 + ((unsigned long long)mass_lo_8 | (unsigned long long)mass_hi_8 << 32);
                part_count_30 = part_count_30 + count_t_8;
                scount[source_t_32 * 256 + bin_t_28] = count_t_8;
            }
            int source_t_33 = quarter_29 + 4;
            if (source_t_33 < 16) {
                unsigned int typed_0_56 = s32[15];
                int value_1_20 = (int)typed_0_56;
                unsigned long long address_14 = own + (unsigned long long)(66560 + ((((value_1_20 * 4 + row) * 4 + 2) * 16 + source_t_33) * 256 + bin_t_28) * 3) * 8;
                unsigned int value_2_24 = s32[14];
                unsigned int expected_14 = value_2_24;
                unsigned long long polled_14 = 0;
                for (int _poll_31 = 0; _poll_31 < 1; _poll_31 += 0) {
                    unsigned long long word_37 = reinterpret_cast<volatile unsigned long long*>(address_14)[0];
                    polled_14 = word_37;
                    if ((unsigned int)(polled_14 >> 32) == expected_14) {
                        break;
                    }
                }
                unsigned int payload_15 = (unsigned int)polled_14;
                unsigned int mass_lo_9 = payload_15;
                unsigned int typed_4_20 = s32[15];
                int value_5_10 = (int)typed_4_20;
                unsigned long long address_6_9 = own + (unsigned long long)(66560 + ((((value_5_10 * 4 + row) * 4 + 2) * 16 + source_t_33) * 256 + bin_t_28) * 3 + 1) * 8;
                unsigned int value_7_10 = s32[14];
                unsigned int expected_8_9 = value_7_10;
                unsigned long long polled_9_9 = 0;
                for (int _poll_32 = 0; _poll_32 < 1; _poll_32 += 0) {
                    unsigned long long word_38 = reinterpret_cast<volatile unsigned long long*>(address_6_9)[0];
                    polled_9_9 = word_38;
                    if ((unsigned int)(polled_9_9 >> 32) == expected_8_9) {
                        break;
                    }
                }
                unsigned int payload_10_9 = (unsigned int)polled_9_9;
                unsigned int mass_hi_9 = payload_10_9;
                unsigned int typed_28_10 = s32[15];
                int value_29_1 = (int)typed_28_10;
                unsigned long long address_30_1 = own + (unsigned long long)(66560 + ((((value_29_1 * 4 + row) * 4 + 2) * 16 + source_t_33) * 256 + bin_t_28) * 3 + 2) * 8;
                unsigned int value_31_4 = s32[14];
                unsigned int expected_32_1 = value_31_4;
                unsigned long long polled_33_1 = 0;
                for (int _poll_33 = 0; _poll_33 < 1; _poll_33 += 0) {
                    unsigned long long word_39 = reinterpret_cast<volatile unsigned long long*>(address_30_1)[0];
                    polled_33_1 = word_39;
                    if ((unsigned int)(polled_33_1 >> 32) == expected_32_1) {
                        break;
                    }
                }
                unsigned int payload_34_1 = (unsigned int)polled_33_1;
                unsigned int count_t_9 = payload_34_1;
                part_mass_31 = part_mass_31 + ((unsigned long long)mass_lo_9 | (unsigned long long)mass_hi_9 << 32);
                part_count_30 = part_count_30 + count_t_9;
                scount[source_t_33 * 256 + bin_t_28] = count_t_9;
            }
            int source_t_34 = quarter_29 + 8;
            if (source_t_34 < 16) {
                unsigned int typed_0_57 = s32[15];
                int value_1_21 = (int)typed_0_57;
                unsigned long long address_15 = own + (unsigned long long)(66560 + ((((value_1_21 * 4 + row) * 4 + 2) * 16 + source_t_34) * 256 + bin_t_28) * 3) * 8;
                unsigned int value_2_25 = s32[14];
                unsigned int expected_15 = value_2_25;
                unsigned long long polled_15 = 0;
                for (int _poll_34 = 0; _poll_34 < 1; _poll_34 += 0) {
                    unsigned long long word_40 = reinterpret_cast<volatile unsigned long long*>(address_15)[0];
                    polled_15 = word_40;
                    if ((unsigned int)(polled_15 >> 32) == expected_15) {
                        break;
                    }
                }
                unsigned int payload_16 = (unsigned int)polled_15;
                unsigned int mass_lo_10 = payload_16;
                unsigned int typed_4_21 = s32[15];
                int value_5_11 = (int)typed_4_21;
                unsigned long long address_6_10 = own + (unsigned long long)(66560 + ((((value_5_11 * 4 + row) * 4 + 2) * 16 + source_t_34) * 256 + bin_t_28) * 3 + 1) * 8;
                unsigned int value_7_11 = s32[14];
                unsigned int expected_8_10 = value_7_11;
                unsigned long long polled_9_10 = 0;
                for (int _poll_35 = 0; _poll_35 < 1; _poll_35 += 0) {
                    unsigned long long word_41 = reinterpret_cast<volatile unsigned long long*>(address_6_10)[0];
                    polled_9_10 = word_41;
                    if ((unsigned int)(polled_9_10 >> 32) == expected_8_10) {
                        break;
                    }
                }
                unsigned int payload_10_10 = (unsigned int)polled_9_10;
                unsigned int mass_hi_10 = payload_10_10;
                unsigned int typed_28_11 = s32[15];
                int value_29_2 = (int)typed_28_11;
                unsigned long long address_30_2 = own + (unsigned long long)(66560 + ((((value_29_2 * 4 + row) * 4 + 2) * 16 + source_t_34) * 256 + bin_t_28) * 3 + 2) * 8;
                unsigned int value_31_5 = s32[14];
                unsigned int expected_32_2 = value_31_5;
                unsigned long long polled_33_2 = 0;
                for (int _poll_36 = 0; _poll_36 < 1; _poll_36 += 0) {
                    unsigned long long word_42 = reinterpret_cast<volatile unsigned long long*>(address_30_2)[0];
                    polled_33_2 = word_42;
                    if ((unsigned int)(polled_33_2 >> 32) == expected_32_2) {
                        break;
                    }
                }
                unsigned int payload_34_2 = (unsigned int)polled_33_2;
                unsigned int count_t_10 = payload_34_2;
                part_mass_31 = part_mass_31 + ((unsigned long long)mass_lo_10 | (unsigned long long)mass_hi_10 << 32);
                part_count_30 = part_count_30 + count_t_10;
                scount[source_t_34 * 256 + bin_t_28] = count_t_10;
            }
            int source_t_35 = quarter_29 + 12;
            if (source_t_35 < 16) {
                unsigned int typed_0_58 = s32[15];
                int value_1_22 = (int)typed_0_58;
                unsigned long long address_16 = own + (unsigned long long)(66560 + ((((value_1_22 * 4 + row) * 4 + 2) * 16 + source_t_35) * 256 + bin_t_28) * 3) * 8;
                unsigned int value_2_26 = s32[14];
                unsigned int expected_16 = value_2_26;
                unsigned long long polled_16 = 0;
                for (int _poll_37 = 0; _poll_37 < 1; _poll_37 += 0) {
                    unsigned long long word_43 = reinterpret_cast<volatile unsigned long long*>(address_16)[0];
                    polled_16 = word_43;
                    if ((unsigned int)(polled_16 >> 32) == expected_16) {
                        break;
                    }
                }
                unsigned int payload_17 = (unsigned int)polled_16;
                unsigned int mass_lo_11 = payload_17;
                unsigned int typed_4_22 = s32[15];
                int value_5_12 = (int)typed_4_22;
                unsigned long long address_6_11 = own + (unsigned long long)(66560 + ((((value_5_12 * 4 + row) * 4 + 2) * 16 + source_t_35) * 256 + bin_t_28) * 3 + 1) * 8;
                unsigned int value_7_12 = s32[14];
                unsigned int expected_8_11 = value_7_12;
                unsigned long long polled_9_11 = 0;
                for (int _poll_38 = 0; _poll_38 < 1; _poll_38 += 0) {
                    unsigned long long word_44 = reinterpret_cast<volatile unsigned long long*>(address_6_11)[0];
                    polled_9_11 = word_44;
                    if ((unsigned int)(polled_9_11 >> 32) == expected_8_11) {
                        break;
                    }
                }
                unsigned int payload_10_11 = (unsigned int)polled_9_11;
                unsigned int mass_hi_11 = payload_10_11;
                unsigned int typed_28_12 = s32[15];
                int value_29_3 = (int)typed_28_12;
                unsigned long long address_30_3 = own + (unsigned long long)(66560 + ((((value_29_3 * 4 + row) * 4 + 2) * 16 + source_t_35) * 256 + bin_t_28) * 3 + 2) * 8;
                unsigned int value_31_6 = s32[14];
                unsigned int expected_32_3 = value_31_6;
                unsigned long long polled_33_3 = 0;
                for (int _poll_39 = 0; _poll_39 < 1; _poll_39 += 0) {
                    unsigned long long word_45 = reinterpret_cast<volatile unsigned long long*>(address_30_3)[0];
                    polled_33_3 = word_45;
                    if ((unsigned int)(polled_33_3 >> 32) == expected_32_3) {
                        break;
                    }
                }
                unsigned int payload_34_3 = (unsigned int)polled_33_3;
                unsigned int count_t_11 = payload_34_3;
                part_mass_31 = part_mass_31 + ((unsigned long long)mass_lo_11 | (unsigned long long)mass_hi_11 << 32);
                part_count_30 = part_count_30 + count_t_11;
                scount[source_t_35 * 256 + bin_t_28] = count_t_11;
            }
            pcount[tid] = part_count_30;
            pmass[tid] = part_mass_31;
            __syncthreads();
            if (tid < 256) {
                unsigned int sum_count_2 = 0;
                unsigned long long sum_mass_2 = 0;
                unsigned int typed_0_59 = pcount[tid];
                sum_count_2 = sum_count_2 + typed_0_59;
                unsigned long long typed_1_21 = pmass[tid];
                sum_mass_2 = sum_mass_2 + typed_1_21;
                unsigned int typed_4_23 = pcount[256 + tid];
                sum_count_2 = sum_count_2 + typed_4_23;
                unsigned long long typed_8_12 = pmass[256 + tid];
                sum_mass_2 = sum_mass_2 + typed_8_12;
                unsigned int typed_9_5 = pcount[512 + tid];
                sum_count_2 = sum_count_2 + typed_9_5;
                unsigned long long typed_28_13 = pmass[512 + tid];
                sum_mass_2 = sum_mass_2 + typed_28_13;
                unsigned int typed_29_8 = pcount[768 + tid];
                sum_count_2 = sum_count_2 + typed_29_8;
                unsigned long long typed_30_3 = pmass[768 + tid];
                sum_mass_2 = sum_mass_2 + typed_30_3;
                hist_count[tid] = sum_count_2;
                hist_low[tid] = (unsigned int)sum_mass_2;
                hist_high[tid] = (unsigned int)(sum_mass_2 >> 32);
            }
            __syncthreads();
            if (warp == 0) {
                unsigned long long lane_mass_6 = 0;
                unsigned int lane_count_6 = 0;
                unsigned int typed_0_60 = hist_low[255 - 8 * lane];
                unsigned int typed_1_22 = hist_high[255 - 8 * lane];
                unsigned long long value_2_27 = (unsigned long long)typed_0_60 | (unsigned long long)typed_1_22 << 32;
                lane_mass_6 = lane_mass_6 + value_2_27;
                unsigned int typed_4_24 = hist_count[255 - 8 * lane];
                lane_count_6 = lane_count_6 + typed_4_24;
                unsigned int typed_8_13 = hist_low[255 - 8 * lane - 1];
                unsigned int typed_9_6 = hist_high[255 - 8 * lane - 1];
                unsigned long long value_10_7 = (unsigned long long)typed_8_13 | (unsigned long long)typed_9_6 << 32;
                lane_mass_6 = lane_mass_6 + value_10_7;
                unsigned int typed_28_14 = hist_count[255 - 8 * lane - 1];
                lane_count_6 = lane_count_6 + typed_28_14;
                unsigned int typed_29_9 = hist_low[255 - 8 * lane - 2];
                unsigned int typed_30_4 = hist_high[255 - 8 * lane - 2];
                unsigned long long value_31_7 = (unsigned long long)typed_29_9 | (unsigned long long)typed_30_4 << 32;
                lane_mass_6 = lane_mass_6 + value_31_7;
                unsigned int typed_32_6 = hist_count[255 - 8 * lane - 2];
                lane_count_6 = lane_count_6 + typed_32_6;
                unsigned int typed_33_6 = hist_low[255 - 8 * lane - 3];
                unsigned int typed_34_3 = hist_high[255 - 8 * lane - 3];
                unsigned long long value_35_3 = (unsigned long long)typed_33_6 | (unsigned long long)typed_34_3 << 32;
                lane_mass_6 = lane_mass_6 + value_35_3;
                unsigned int typed_36_7 = hist_count[255 - 8 * lane - 3];
                lane_count_6 = lane_count_6 + typed_36_7;
                unsigned int typed_37_6 = hist_low[255 - 8 * lane - 4];
                unsigned int typed_38_4 = hist_high[255 - 8 * lane - 4];
                unsigned long long value_39_3 = (unsigned long long)typed_37_6 | (unsigned long long)typed_38_4 << 32;
                lane_mass_6 = lane_mass_6 + value_39_3;
                unsigned int typed_40_6 = hist_count[255 - 8 * lane - 4];
                lane_count_6 = lane_count_6 + typed_40_6;
                unsigned int typed_41_6 = hist_low[255 - 8 * lane - 5];
                unsigned int typed_42_4 = hist_high[255 - 8 * lane - 5];
                unsigned long long value_43_3 = (unsigned long long)typed_41_6 | (unsigned long long)typed_42_4 << 32;
                lane_mass_6 = lane_mass_6 + value_43_3;
                unsigned int typed_44_6 = hist_count[255 - 8 * lane - 5];
                lane_count_6 = lane_count_6 + typed_44_6;
                unsigned int typed_45_7 = hist_low[255 - 8 * lane - 6];
                unsigned int typed_46_3 = hist_high[255 - 8 * lane - 6];
                unsigned long long value_47_4 = (unsigned long long)typed_45_7 | (unsigned long long)typed_46_3 << 32;
                lane_mass_6 = lane_mass_6 + value_47_4;
                unsigned int typed_48_5 = hist_count[255 - 8 * lane - 6];
                lane_count_6 = lane_count_6 + typed_48_5;
                unsigned int typed_49_7 = hist_low[255 - 8 * lane - 7];
                unsigned int typed_50_4 = hist_high[255 - 8 * lane - 7];
                unsigned long long value_51_1 = (unsigned long long)typed_49_7 | (unsigned long long)typed_50_4 << 32;
                lane_mass_6 = lane_mass_6 + value_51_1;
                unsigned int typed_52_2 = hist_count[255 - 8 * lane - 7];
                lane_count_6 = lane_count_6 + typed_52_2;
                unsigned long long inclusive_6 = lane_mass_6;
                unsigned long long _shfl_up_30 = __shfl_up_sync(0xFFFFFFFF, inclusive_6, 1, 32);
                unsigned long long carried_6 = _shfl_up_30;
                if (lane >= 1) {
                    inclusive_6 = inclusive_6 + carried_6;
                }
                unsigned long long _shfl_up_31 = __shfl_up_sync(0xFFFFFFFF, inclusive_6, 2, 32);
                unsigned long long carried_53_4 = _shfl_up_31;
                if (lane >= 2) {
                    inclusive_6 = inclusive_6 + carried_53_4;
                }
                unsigned long long _shfl_up_32 = __shfl_up_sync(0xFFFFFFFF, inclusive_6, 4, 32);
                unsigned long long carried_54_6 = _shfl_up_32;
                if (lane >= 4) {
                    inclusive_6 = inclusive_6 + carried_54_6;
                }
                unsigned long long _shfl_up_33 = __shfl_up_sync(0xFFFFFFFF, inclusive_6, 8, 32);
                unsigned long long carried_55_6 = _shfl_up_33;
                if (lane >= 8) {
                    inclusive_6 = inclusive_6 + carried_55_6;
                }
                unsigned long long _shfl_up_34 = __shfl_up_sync(0xFFFFFFFF, inclusive_6, 16, 32);
                unsigned long long carried_56_3 = _shfl_up_34;
                if (lane >= 16) {
                    inclusive_6 = inclusive_6 + carried_56_3;
                }
                unsigned long long exclusive_6 = inclusive_6 - lane_mass_6;
                unsigned long long running_6 = above_c_1 + exclusive_6;
                uint32_t _warp_scan_sum_u32_11 = lane_count_6;
                asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_11) : "r"(1));
                asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_11) : "r"(2));
                asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_11) : "r"(4));
                asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_11) : "r"(8));
                asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_11) : "r"(16));
                unsigned int running_count_6 = count_above_1 + _warp_scan_sum_u32_11 - lane_count_6;
                int chosen_6 = -1;
                unsigned long long chosen_above_6 = 0;
                unsigned int chosen_count_above_6 = 0;
                unsigned int chosen_count_6 = 0;
                unsigned long long chosen_mass_6 = 0;
                unsigned int bin_count_6 = hist_count[255 - 8 * lane];
                unsigned int typed_57_5 = hist_low[255 - 8 * lane];
                unsigned int typed_58_3 = hist_high[255 - 8 * lane];
                unsigned long long value_59_1 = (unsigned long long)typed_57_5 | (unsigned long long)typed_58_3 << 32;
                unsigned long long bin_mass_6 = value_59_1;
                if (bin_count_6 > 0 && running_6 < thr) {
                    chosen_6 = 8 * lane;
                    chosen_above_6 = running_6;
                    chosen_count_above_6 = running_count_6;
                    chosen_count_6 = bin_count_6;
                    chosen_mass_6 = bin_mass_6;
                }
                running_6 = running_6 + bin_mass_6;
                running_count_6 = running_count_6 + bin_count_6;
                unsigned int bin_count_60_1 = hist_count[255 - 8 * lane - 1];
                unsigned int typed_61_4 = hist_low[255 - 8 * lane - 1];
                unsigned int typed_62_3 = hist_high[255 - 8 * lane - 1];
                unsigned long long value_63_1 = (unsigned long long)typed_61_4 | (unsigned long long)typed_62_3 << 32;
                unsigned long long bin_mass_64_1 = value_63_1;
                if (bin_count_60_1 > 0 && running_6 < thr) {
                    chosen_6 = 8 * lane + 1;
                    chosen_above_6 = running_6;
                    chosen_count_above_6 = running_count_6;
                    chosen_count_6 = bin_count_60_1;
                    chosen_mass_6 = bin_mass_64_1;
                }
                running_6 = running_6 + bin_mass_64_1;
                running_count_6 = running_count_6 + bin_count_60_1;
                unsigned int bin_count_65_1 = hist_count[255 - 8 * lane - 2];
                unsigned int typed_66_5 = hist_low[255 - 8 * lane - 2];
                unsigned int typed_67_3 = hist_high[255 - 8 * lane - 2];
                unsigned long long value_68_2 = (unsigned long long)typed_66_5 | (unsigned long long)typed_67_3 << 32;
                unsigned long long bin_mass_69_1 = value_68_2;
                if (bin_count_65_1 > 0 && running_6 < thr) {
                    chosen_6 = 8 * lane + 2;
                    chosen_above_6 = running_6;
                    chosen_count_above_6 = running_count_6;
                    chosen_count_6 = bin_count_65_1;
                    chosen_mass_6 = bin_mass_69_1;
                }
                running_6 = running_6 + bin_mass_69_1;
                running_count_6 = running_count_6 + bin_count_65_1;
                unsigned int bin_count_70_1 = hist_count[255 - 8 * lane - 3];
                unsigned int typed_71_5 = hist_low[255 - 8 * lane - 3];
                unsigned int typed_72_3 = hist_high[255 - 8 * lane - 3];
                unsigned long long value_73_1 = (unsigned long long)typed_71_5 | (unsigned long long)typed_72_3 << 32;
                unsigned long long bin_mass_74_1 = value_73_1;
                if (bin_count_70_1 > 0 && running_6 < thr) {
                    chosen_6 = 8 * lane + 3;
                    chosen_above_6 = running_6;
                    chosen_count_above_6 = running_count_6;
                    chosen_count_6 = bin_count_70_1;
                    chosen_mass_6 = bin_mass_74_1;
                }
                running_6 = running_6 + bin_mass_74_1;
                running_count_6 = running_count_6 + bin_count_70_1;
                unsigned int bin_count_75_1 = hist_count[255 - 8 * lane - 4];
                unsigned int typed_76_4 = hist_low[255 - 8 * lane - 4];
                unsigned int typed_77_4 = hist_high[255 - 8 * lane - 4];
                unsigned long long value_78_1 = (unsigned long long)typed_76_4 | (unsigned long long)typed_77_4 << 32;
                unsigned long long bin_mass_79_1 = value_78_1;
                if (bin_count_75_1 > 0 && running_6 < thr) {
                    chosen_6 = 8 * lane + 4;
                    chosen_above_6 = running_6;
                    chosen_count_above_6 = running_count_6;
                    chosen_count_6 = bin_count_75_1;
                    chosen_mass_6 = bin_mass_79_1;
                }
                running_6 = running_6 + bin_mass_79_1;
                running_count_6 = running_count_6 + bin_count_75_1;
                unsigned int bin_count_80_1 = hist_count[255 - 8 * lane - 5];
                unsigned int typed_81_4 = hist_low[255 - 8 * lane - 5];
                unsigned int typed_82_3 = hist_high[255 - 8 * lane - 5];
                unsigned long long value_83_1 = (unsigned long long)typed_81_4 | (unsigned long long)typed_82_3 << 32;
                unsigned long long bin_mass_84_1 = value_83_1;
                if (bin_count_80_1 > 0 && running_6 < thr) {
                    chosen_6 = 8 * lane + 5;
                    chosen_above_6 = running_6;
                    chosen_count_above_6 = running_count_6;
                    chosen_count_6 = bin_count_80_1;
                    chosen_mass_6 = bin_mass_84_1;
                }
                running_6 = running_6 + bin_mass_84_1;
                running_count_6 = running_count_6 + bin_count_80_1;
                unsigned int bin_count_85_1 = hist_count[255 - 8 * lane - 6];
                unsigned int typed_86_4 = hist_low[255 - 8 * lane - 6];
                unsigned int typed_87_4 = hist_high[255 - 8 * lane - 6];
                unsigned long long value_88_1 = (unsigned long long)typed_86_4 | (unsigned long long)typed_87_4 << 32;
                unsigned long long bin_mass_89_1 = value_88_1;
                if (bin_count_85_1 > 0 && running_6 < thr) {
                    chosen_6 = 8 * lane + 6;
                    chosen_above_6 = running_6;
                    chosen_count_above_6 = running_count_6;
                    chosen_count_6 = bin_count_85_1;
                    chosen_mass_6 = bin_mass_89_1;
                }
                running_6 = running_6 + bin_mass_89_1;
                running_count_6 = running_count_6 + bin_count_85_1;
                unsigned int bin_count_90_1 = hist_count[255 - 8 * lane - 7];
                unsigned int typed_91_6 = hist_low[255 - 8 * lane - 7];
                unsigned int typed_92_4 = hist_high[255 - 8 * lane - 7];
                unsigned long long value_93_1 = (unsigned long long)typed_91_6 | (unsigned long long)typed_92_4 << 32;
                unsigned long long bin_mass_94_1 = value_93_1;
                if (bin_count_90_1 > 0 && running_6 < thr) {
                    chosen_6 = 8 * lane + 7;
                    chosen_above_6 = running_6;
                    chosen_count_above_6 = running_count_6;
                    chosen_count_6 = bin_count_90_1;
                    chosen_mass_6 = bin_mass_94_1;
                }
                running_6 = running_6 + bin_mass_94_1;
                running_count_6 = running_count_6 + bin_count_90_1;
                int best_95_1 = chosen_6;
                int _shfl_xor_310 = __shfl_xor_sync(0xFFFFFFFF, best_95_1, 16);
                int other_96_4 = _shfl_xor_310;
                best_95_1 = ((other_96_4 > best_95_1) ? other_96_4 : best_95_1);
                int _shfl_xor_311 = __shfl_xor_sync(0xFFFFFFFF, best_95_1, 8);
                int other_97_6 = _shfl_xor_311;
                best_95_1 = ((other_97_6 > best_95_1) ? other_97_6 : best_95_1);
                int _shfl_xor_312 = __shfl_xor_sync(0xFFFFFFFF, best_95_1, 4);
                int other_98_6 = _shfl_xor_312;
                best_95_1 = ((other_98_6 > best_95_1) ? other_98_6 : best_95_1);
                int _shfl_xor_313 = __shfl_xor_sync(0xFFFFFFFF, best_95_1, 2);
                int other_99_6 = _shfl_xor_313;
                best_95_1 = ((other_99_6 > best_95_1) ? other_99_6 : best_95_1);
                int _shfl_xor_314 = __shfl_xor_sync(0xFFFFFFFF, best_95_1, 1);
                int other_100_3 = _shfl_xor_314;
                best_95_1 = ((other_100_3 > best_95_1) ? other_100_3 : best_95_1);
                int lowest_6 = best_95_1;
                if (chosen_6 == lowest_6 && chosen_6 >= 0) {
                    s32[0] = (unsigned int)(255 - chosen_6);
                    s32[3] = chosen_count_above_6;
                    s32[4] = chosen_count_6;
                    s64[0] = chosen_above_6;
                    s64[9] = chosen_mass_6;
                }
            }
            __syncthreads();
            unsigned int typed_36_8 = s32[0];
            prefix_c_1 = prefix_c_1 | typed_36_8 << 8;
            above_c_1 = s64[0];
            count_above_1 = s32[3];
            __syncthreads();
            if (tid < 256) {
                hist_count[tid] = 0;
                hist_low[tid] = 0;
                hist_high[tid] = 0;
            }
            __syncthreads();
            #pragma unroll 1
            for (int j_10 = 0; j_10 < 13; j_10++) {
                int column_10 = j_10 * 1024 + tid;
                int c_v_3 = column_10;
                unsigned int key_v_3 = 0;
                unsigned long long mass_v_3 = 0;
                int live_v_3 = 0;
                if (c_v_3 < 12504) {
                    float z_v_3 = smem_v5[c_v_3];
                    unsigned int raw_26 = __as_u32(z_v_3);
                    unsigned int key_27 = ((raw_26 >> 31 != 0) ? ~raw_26 : raw_26 | 2147483648u);
                    key_v_3 = key_27;
                    live_v_3 = (int)((key_v_3 & 4294967040u) == prefix_c_1);
                    if (live_v_3 != 0) {
                        float _exp_30 = expf(z_v_3 - big_m_all);
                        float weight_0_3 = _exp_30;
                        float scaled_1_4 = weight_0_3 * 1099511627776.0f;
                        unsigned long long mass_2_3 = 0;
                        if (weight_0_3 > 0.0f) {
                            mass_2_3 = (unsigned long long)scaled_1_4;
                        }
                        mass_v_3 = mass_2_3;
                    }
                }
                unsigned int _vote_76 = __ballot_sync(0xFFFFFFFF, live_v_3 != 0);
                unsigned int remaining_9 = _vote_76;
                if (remaining_9 != 0) {
                    int _ffs_48 = __ffs(remaining_9);
                    int leader_48 = _ffs_48 - 1;
                    int _shfl_52 = __shfl_sync(0xFFFFFFFF, (int)(key_v_3 & 255), leader_48);
                    int leader_digit_48 = _shfl_52;
                    unsigned int mine_49 = remaining_9 >> (unsigned int)lane & 1;
                    unsigned int _vote_77 = __ballot_sync(0xFFFFFFFF, mine_49 != 0 && (int)(key_v_3 & 255) == leader_digit_48);
                    unsigned int same_48 = _vote_77;
                    unsigned long long part_38 = 0;
                    if ((same_48 >> (unsigned int)lane & 1) != 0) {
                        part_38 = mass_v_3;
                    }
                    unsigned long long total_2_38 = part_38;
                    unsigned long long _shfl_xor_315 = __shfl_xor_sync(0xFFFFFFFF, total_2_38, 16);
                    total_2_38 = total_2_38 + _shfl_xor_315;
                    unsigned long long _shfl_xor_316 = __shfl_xor_sync(0xFFFFFFFF, total_2_38, 8);
                    total_2_38 = total_2_38 + _shfl_xor_316;
                    unsigned long long _shfl_xor_317 = __shfl_xor_sync(0xFFFFFFFF, total_2_38, 4);
                    total_2_38 = total_2_38 + _shfl_xor_317;
                    unsigned long long _shfl_xor_318 = __shfl_xor_sync(0xFFFFFFFF, total_2_38, 2);
                    total_2_38 = total_2_38 + _shfl_xor_318;
                    unsigned long long _shfl_xor_319 = __shfl_xor_sync(0xFFFFFFFF, total_2_38, 1);
                    total_2_38 = total_2_38 + _shfl_xor_319;
                    unsigned long long group_mass_39 = total_2_38;
                    if (lane == leader_48) {
                        int _popc_56 = __popc(same_48);
                        atomicAdd(&hist_count[leader_digit_48], (unsigned int)_popc_56);
                        unsigned int low_58 = (unsigned int)group_mass_39;
                        uint32_t _shared_atomic_old_61;
                        asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_61) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * (leader_digit_48)))), "r"(static_cast<uint32_t>(low_58)) : "memory");
                        unsigned int old_57 = _shared_atomic_old_61;
                        unsigned int carry_57 = (unsigned int)(old_57 > old_57 + low_58);
                        atomicAdd(&hist_high[leader_digit_48], (unsigned int)(group_mass_39 >> 32) + carry_57);
                    }
                    remaining_9 = remaining_9 & ~same_48;
                }
                if (remaining_9 != 0) {
                    int _ffs_49 = __ffs(remaining_9);
                    int leader_49 = _ffs_49 - 1;
                    int _shfl_53 = __shfl_sync(0xFFFFFFFF, (int)(key_v_3 & 255), leader_49);
                    int leader_digit_49 = _shfl_53;
                    unsigned int mine_50 = remaining_9 >> (unsigned int)lane & 1;
                    unsigned int _vote_78 = __ballot_sync(0xFFFFFFFF, mine_50 != 0 && (int)(key_v_3 & 255) == leader_digit_49);
                    unsigned int same_49 = _vote_78;
                    unsigned long long part_39 = 0;
                    if ((same_49 >> (unsigned int)lane & 1) != 0) {
                        part_39 = mass_v_3;
                    }
                    unsigned long long total_2_39 = part_39;
                    unsigned long long _shfl_xor_320 = __shfl_xor_sync(0xFFFFFFFF, total_2_39, 16);
                    total_2_39 = total_2_39 + _shfl_xor_320;
                    unsigned long long _shfl_xor_321 = __shfl_xor_sync(0xFFFFFFFF, total_2_39, 8);
                    total_2_39 = total_2_39 + _shfl_xor_321;
                    unsigned long long _shfl_xor_322 = __shfl_xor_sync(0xFFFFFFFF, total_2_39, 4);
                    total_2_39 = total_2_39 + _shfl_xor_322;
                    unsigned long long _shfl_xor_323 = __shfl_xor_sync(0xFFFFFFFF, total_2_39, 2);
                    total_2_39 = total_2_39 + _shfl_xor_323;
                    unsigned long long _shfl_xor_324 = __shfl_xor_sync(0xFFFFFFFF, total_2_39, 1);
                    total_2_39 = total_2_39 + _shfl_xor_324;
                    unsigned long long group_mass_40 = total_2_39;
                    if (lane == leader_49) {
                        int _popc_57 = __popc(same_49);
                        atomicAdd(&hist_count[leader_digit_49], (unsigned int)_popc_57);
                        unsigned int low_59 = (unsigned int)group_mass_40;
                        uint32_t _shared_atomic_old_62;
                        asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_62) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * (leader_digit_49)))), "r"(static_cast<uint32_t>(low_59)) : "memory");
                        unsigned int old_58 = _shared_atomic_old_62;
                        unsigned int carry_58 = (unsigned int)(old_58 > old_58 + low_59);
                        atomicAdd(&hist_high[leader_digit_49], (unsigned int)(group_mass_40 >> 32) + carry_58);
                    }
                    remaining_9 = remaining_9 & ~same_49;
                }
                if ((remaining_9 >> (unsigned int)lane & 1) != 0) {
                    atomicAdd(&hist_count[(int)(key_v_3 & 255)], 1);
                    unsigned int low_60 = (unsigned int)mass_v_3;
                    uint32_t _shared_atomic_old_63;
                    asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_63) : "r"(static_cast<uint32_t>((hist_low_addr + 4 * ((int)(key_v_3 & 255))))), "r"(static_cast<uint32_t>(low_60)) : "memory");
                    unsigned int old_59 = _shared_atomic_old_63;
                    unsigned int carry_59 = (unsigned int)(old_59 > old_59 + low_60);
                    atomicAdd(&hist_high[(int)(key_v_3 & 255)], (unsigned int)(mass_v_3 >> 32) + carry_59);
                }
            }
            __syncthreads();
            #pragma unroll 1
            for (int r_6 = 0; r_6 < 12; r_6++) {
                int flat_r_3 = tid + r_6 * 1024;
                if (flat_r_3 < 12288) {
                    int target_r_3 = flat_r_3 / 768;
                    int within_3 = flat_r_3 % 768;
                    int bin_r_3 = within_3 / 3;
                    int field_3 = within_3 % 3;
                    unsigned int value_r_3 = hist_count[bin_r_3];
                    if (field_3 == 0) {
                        value_r_3 = hist_low[bin_r_3];
                    }
                    if (field_3 == 1) {
                        value_r_3 = hist_high[bin_r_3];
                    }
                    unsigned int typed_0_61 = s32[15];
                    int value_1_23 = (int)typed_0_61;
                    unsigned long long base_7 = peer_smem[target_r_3];
                    unsigned int value_2_28 = s32[14];
                    unsigned long long word_46 = (unsigned long long)value_2_28 << 32 | (unsigned long long)value_r_3;
                    reinterpret_cast<volatile unsigned long long*>(base_7 + (unsigned long long)(66560 + ((((value_1_23 * 4 + row) * 4 + 3) * 16 + peer_rank) * 256 + bin_r_3) * 3 + field_3) * 8)[0] = word_46;
                }
            }
            int bin_t_37 = tid % 256;
            int quarter_38 = tid / 256;
            unsigned int part_count_39 = 0;
            unsigned long long part_mass_40 = 0;
            int source_t_41 = quarter_38;
            if (source_t_41 < 16) {
                unsigned int typed_0_62 = s32[15];
                int value_1_24 = (int)typed_0_62;
                unsigned long long address_17 = own + (unsigned long long)(66560 + ((((value_1_24 * 4 + row) * 4 + 3) * 16 + source_t_41) * 256 + bin_t_37) * 3) * 8;
                unsigned int value_2_29 = s32[14];
                unsigned int expected_17 = value_2_29;
                unsigned long long polled_17 = 0;
                for (int _poll_40 = 0; _poll_40 < 1; _poll_40 += 0) {
                    unsigned long long word_47 = reinterpret_cast<volatile unsigned long long*>(address_17)[0];
                    polled_17 = word_47;
                    if ((unsigned int)(polled_17 >> 32) == expected_17) {
                        break;
                    }
                }
                unsigned int payload_18 = (unsigned int)polled_17;
                unsigned int mass_lo_12 = payload_18;
                unsigned int typed_4_25 = s32[15];
                int value_5_13 = (int)typed_4_25;
                unsigned long long address_6_12 = own + (unsigned long long)(66560 + ((((value_5_13 * 4 + row) * 4 + 3) * 16 + source_t_41) * 256 + bin_t_37) * 3 + 1) * 8;
                unsigned int value_7_13 = s32[14];
                unsigned int expected_8_12 = value_7_13;
                unsigned long long polled_9_12 = 0;
                for (int _poll_41 = 0; _poll_41 < 1; _poll_41 += 0) {
                    unsigned long long word_48 = reinterpret_cast<volatile unsigned long long*>(address_6_12)[0];
                    polled_9_12 = word_48;
                    if ((unsigned int)(polled_9_12 >> 32) == expected_8_12) {
                        break;
                    }
                }
                unsigned int payload_10_12 = (unsigned int)polled_9_12;
                unsigned int mass_hi_12 = payload_10_12;
                unsigned int typed_28_15 = s32[15];
                int value_29_4 = (int)typed_28_15;
                unsigned long long address_30_4 = own + (unsigned long long)(66560 + ((((value_29_4 * 4 + row) * 4 + 3) * 16 + source_t_41) * 256 + bin_t_37) * 3 + 2) * 8;
                unsigned int value_31_8 = s32[14];
                unsigned int expected_32_4 = value_31_8;
                unsigned long long polled_33_4 = 0;
                for (int _poll_42 = 0; _poll_42 < 1; _poll_42 += 0) {
                    unsigned long long word_49 = reinterpret_cast<volatile unsigned long long*>(address_30_4)[0];
                    polled_33_4 = word_49;
                    if ((unsigned int)(polled_33_4 >> 32) == expected_32_4) {
                        break;
                    }
                }
                unsigned int payload_34_4 = (unsigned int)polled_33_4;
                unsigned int count_t_12 = payload_34_4;
                part_mass_40 = part_mass_40 + ((unsigned long long)mass_lo_12 | (unsigned long long)mass_hi_12 << 32);
                part_count_39 = part_count_39 + count_t_12;
                scount[source_t_41 * 256 + bin_t_37] = count_t_12;
            }
            int source_t_42 = quarter_38 + 4;
            if (source_t_42 < 16) {
                unsigned int typed_0_63 = s32[15];
                int value_1_25 = (int)typed_0_63;
                unsigned long long address_18 = own + (unsigned long long)(66560 + ((((value_1_25 * 4 + row) * 4 + 3) * 16 + source_t_42) * 256 + bin_t_37) * 3) * 8;
                unsigned int value_2_30 = s32[14];
                unsigned int expected_18 = value_2_30;
                unsigned long long polled_18 = 0;
                for (int _poll_43 = 0; _poll_43 < 1; _poll_43 += 0) {
                    unsigned long long word_50 = reinterpret_cast<volatile unsigned long long*>(address_18)[0];
                    polled_18 = word_50;
                    if ((unsigned int)(polled_18 >> 32) == expected_18) {
                        break;
                    }
                }
                unsigned int payload_19 = (unsigned int)polled_18;
                unsigned int mass_lo_13 = payload_19;
                unsigned int typed_4_26 = s32[15];
                int value_5_14 = (int)typed_4_26;
                unsigned long long address_6_13 = own + (unsigned long long)(66560 + ((((value_5_14 * 4 + row) * 4 + 3) * 16 + source_t_42) * 256 + bin_t_37) * 3 + 1) * 8;
                unsigned int value_7_14 = s32[14];
                unsigned int expected_8_13 = value_7_14;
                unsigned long long polled_9_13 = 0;
                for (int _poll_44 = 0; _poll_44 < 1; _poll_44 += 0) {
                    unsigned long long word_51 = reinterpret_cast<volatile unsigned long long*>(address_6_13)[0];
                    polled_9_13 = word_51;
                    if ((unsigned int)(polled_9_13 >> 32) == expected_8_13) {
                        break;
                    }
                }
                unsigned int payload_10_13 = (unsigned int)polled_9_13;
                unsigned int mass_hi_13 = payload_10_13;
                unsigned int typed_28_16 = s32[15];
                int value_29_5 = (int)typed_28_16;
                unsigned long long address_30_5 = own + (unsigned long long)(66560 + ((((value_29_5 * 4 + row) * 4 + 3) * 16 + source_t_42) * 256 + bin_t_37) * 3 + 2) * 8;
                unsigned int value_31_9 = s32[14];
                unsigned int expected_32_5 = value_31_9;
                unsigned long long polled_33_5 = 0;
                for (int _poll_45 = 0; _poll_45 < 1; _poll_45 += 0) {
                    unsigned long long word_52 = reinterpret_cast<volatile unsigned long long*>(address_30_5)[0];
                    polled_33_5 = word_52;
                    if ((unsigned int)(polled_33_5 >> 32) == expected_32_5) {
                        break;
                    }
                }
                unsigned int payload_34_5 = (unsigned int)polled_33_5;
                unsigned int count_t_13 = payload_34_5;
                part_mass_40 = part_mass_40 + ((unsigned long long)mass_lo_13 | (unsigned long long)mass_hi_13 << 32);
                part_count_39 = part_count_39 + count_t_13;
                scount[source_t_42 * 256 + bin_t_37] = count_t_13;
            }
            int source_t_43 = quarter_38 + 8;
            if (source_t_43 < 16) {
                unsigned int typed_0_64 = s32[15];
                int value_1_26 = (int)typed_0_64;
                unsigned long long address_19 = own + (unsigned long long)(66560 + ((((value_1_26 * 4 + row) * 4 + 3) * 16 + source_t_43) * 256 + bin_t_37) * 3) * 8;
                unsigned int value_2_31 = s32[14];
                unsigned int expected_19 = value_2_31;
                unsigned long long polled_19 = 0;
                for (int _poll_46 = 0; _poll_46 < 1; _poll_46 += 0) {
                    unsigned long long word_53 = reinterpret_cast<volatile unsigned long long*>(address_19)[0];
                    polled_19 = word_53;
                    if ((unsigned int)(polled_19 >> 32) == expected_19) {
                        break;
                    }
                }
                unsigned int payload_20 = (unsigned int)polled_19;
                unsigned int mass_lo_14 = payload_20;
                unsigned int typed_4_27 = s32[15];
                int value_5_15 = (int)typed_4_27;
                unsigned long long address_6_14 = own + (unsigned long long)(66560 + ((((value_5_15 * 4 + row) * 4 + 3) * 16 + source_t_43) * 256 + bin_t_37) * 3 + 1) * 8;
                unsigned int value_7_15 = s32[14];
                unsigned int expected_8_14 = value_7_15;
                unsigned long long polled_9_14 = 0;
                for (int _poll_47 = 0; _poll_47 < 1; _poll_47 += 0) {
                    unsigned long long word_54 = reinterpret_cast<volatile unsigned long long*>(address_6_14)[0];
                    polled_9_14 = word_54;
                    if ((unsigned int)(polled_9_14 >> 32) == expected_8_14) {
                        break;
                    }
                }
                unsigned int payload_10_14 = (unsigned int)polled_9_14;
                unsigned int mass_hi_14 = payload_10_14;
                unsigned int typed_28_17 = s32[15];
                int value_29_6 = (int)typed_28_17;
                unsigned long long address_30_6 = own + (unsigned long long)(66560 + ((((value_29_6 * 4 + row) * 4 + 3) * 16 + source_t_43) * 256 + bin_t_37) * 3 + 2) * 8;
                unsigned int value_31_10 = s32[14];
                unsigned int expected_32_6 = value_31_10;
                unsigned long long polled_33_6 = 0;
                for (int _poll_48 = 0; _poll_48 < 1; _poll_48 += 0) {
                    unsigned long long word_55 = reinterpret_cast<volatile unsigned long long*>(address_30_6)[0];
                    polled_33_6 = word_55;
                    if ((unsigned int)(polled_33_6 >> 32) == expected_32_6) {
                        break;
                    }
                }
                unsigned int payload_34_6 = (unsigned int)polled_33_6;
                unsigned int count_t_14 = payload_34_6;
                part_mass_40 = part_mass_40 + ((unsigned long long)mass_lo_14 | (unsigned long long)mass_hi_14 << 32);
                part_count_39 = part_count_39 + count_t_14;
                scount[source_t_43 * 256 + bin_t_37] = count_t_14;
            }
            int source_t_44 = quarter_38 + 12;
            if (source_t_44 < 16) {
                unsigned int typed_0_65 = s32[15];
                int value_1_27 = (int)typed_0_65;
                unsigned long long address_20 = own + (unsigned long long)(66560 + ((((value_1_27 * 4 + row) * 4 + 3) * 16 + source_t_44) * 256 + bin_t_37) * 3) * 8;
                unsigned int value_2_32 = s32[14];
                unsigned int expected_20 = value_2_32;
                unsigned long long polled_20 = 0;
                for (int _poll_49 = 0; _poll_49 < 1; _poll_49 += 0) {
                    unsigned long long word_56 = reinterpret_cast<volatile unsigned long long*>(address_20)[0];
                    polled_20 = word_56;
                    if ((unsigned int)(polled_20 >> 32) == expected_20) {
                        break;
                    }
                }
                unsigned int payload_21 = (unsigned int)polled_20;
                unsigned int mass_lo_15 = payload_21;
                unsigned int typed_4_28 = s32[15];
                int value_5_16 = (int)typed_4_28;
                unsigned long long address_6_15 = own + (unsigned long long)(66560 + ((((value_5_16 * 4 + row) * 4 + 3) * 16 + source_t_44) * 256 + bin_t_37) * 3 + 1) * 8;
                unsigned int value_7_16 = s32[14];
                unsigned int expected_8_15 = value_7_16;
                unsigned long long polled_9_15 = 0;
                for (int _poll_50 = 0; _poll_50 < 1; _poll_50 += 0) {
                    unsigned long long word_57 = reinterpret_cast<volatile unsigned long long*>(address_6_15)[0];
                    polled_9_15 = word_57;
                    if ((unsigned int)(polled_9_15 >> 32) == expected_8_15) {
                        break;
                    }
                }
                unsigned int payload_10_15 = (unsigned int)polled_9_15;
                unsigned int mass_hi_15 = payload_10_15;
                unsigned int typed_28_18 = s32[15];
                int value_29_7 = (int)typed_28_18;
                unsigned long long address_30_7 = own + (unsigned long long)(66560 + ((((value_29_7 * 4 + row) * 4 + 3) * 16 + source_t_44) * 256 + bin_t_37) * 3 + 2) * 8;
                unsigned int value_31_11 = s32[14];
                unsigned int expected_32_7 = value_31_11;
                unsigned long long polled_33_7 = 0;
                for (int _poll_51 = 0; _poll_51 < 1; _poll_51 += 0) {
                    unsigned long long word_58 = reinterpret_cast<volatile unsigned long long*>(address_30_7)[0];
                    polled_33_7 = word_58;
                    if ((unsigned int)(polled_33_7 >> 32) == expected_32_7) {
                        break;
                    }
                }
                unsigned int payload_34_7 = (unsigned int)polled_33_7;
                unsigned int count_t_15 = payload_34_7;
                part_mass_40 = part_mass_40 + ((unsigned long long)mass_lo_15 | (unsigned long long)mass_hi_15 << 32);
                part_count_39 = part_count_39 + count_t_15;
                scount[source_t_44 * 256 + bin_t_37] = count_t_15;
            }
            pcount[tid] = part_count_39;
            pmass[tid] = part_mass_40;
            __syncthreads();
            if (tid < 256) {
                unsigned int sum_count_3 = 0;
                unsigned long long sum_mass_3 = 0;
                unsigned int typed_0_66 = pcount[tid];
                sum_count_3 = sum_count_3 + typed_0_66;
                unsigned long long typed_1_23 = pmass[tid];
                sum_mass_3 = sum_mass_3 + typed_1_23;
                unsigned int typed_4_29 = pcount[256 + tid];
                sum_count_3 = sum_count_3 + typed_4_29;
                unsigned long long typed_8_14 = pmass[256 + tid];
                sum_mass_3 = sum_mass_3 + typed_8_14;
                unsigned int typed_9_7 = pcount[512 + tid];
                sum_count_3 = sum_count_3 + typed_9_7;
                unsigned long long typed_28_19 = pmass[512 + tid];
                sum_mass_3 = sum_mass_3 + typed_28_19;
                unsigned int typed_29_10 = pcount[768 + tid];
                sum_count_3 = sum_count_3 + typed_29_10;
                unsigned long long typed_30_5 = pmass[768 + tid];
                sum_mass_3 = sum_mass_3 + typed_30_5;
                hist_count[tid] = sum_count_3;
                hist_low[tid] = (unsigned int)sum_mass_3;
                hist_high[tid] = (unsigned int)(sum_mass_3 >> 32);
            }
            __syncthreads();
            if (warp == 0) {
                unsigned long long lane_mass_7 = 0;
                unsigned int lane_count_7 = 0;
                unsigned int typed_0_67 = hist_low[255 - 8 * lane];
                unsigned int typed_1_24 = hist_high[255 - 8 * lane];
                unsigned long long value_2_33 = (unsigned long long)typed_0_67 | (unsigned long long)typed_1_24 << 32;
                lane_mass_7 = lane_mass_7 + value_2_33;
                unsigned int typed_4_30 = hist_count[255 - 8 * lane];
                lane_count_7 = lane_count_7 + typed_4_30;
                unsigned int typed_8_15 = hist_low[255 - 8 * lane - 1];
                unsigned int typed_9_8 = hist_high[255 - 8 * lane - 1];
                unsigned long long value_10_8 = (unsigned long long)typed_8_15 | (unsigned long long)typed_9_8 << 32;
                lane_mass_7 = lane_mass_7 + value_10_8;
                unsigned int typed_28_20 = hist_count[255 - 8 * lane - 1];
                lane_count_7 = lane_count_7 + typed_28_20;
                unsigned int typed_29_11 = hist_low[255 - 8 * lane - 2];
                unsigned int typed_30_6 = hist_high[255 - 8 * lane - 2];
                unsigned long long value_31_12 = (unsigned long long)typed_29_11 | (unsigned long long)typed_30_6 << 32;
                lane_mass_7 = lane_mass_7 + value_31_12;
                unsigned int typed_32_7 = hist_count[255 - 8 * lane - 2];
                lane_count_7 = lane_count_7 + typed_32_7;
                unsigned int typed_33_7 = hist_low[255 - 8 * lane - 3];
                unsigned int typed_34_4 = hist_high[255 - 8 * lane - 3];
                unsigned long long value_35_4 = (unsigned long long)typed_33_7 | (unsigned long long)typed_34_4 << 32;
                lane_mass_7 = lane_mass_7 + value_35_4;
                unsigned int typed_37_7 = hist_count[255 - 8 * lane - 3];
                lane_count_7 = lane_count_7 + typed_37_7;
                unsigned int typed_38_5 = hist_low[255 - 8 * lane - 4];
                unsigned int typed_39_3 = hist_high[255 - 8 * lane - 4];
                unsigned long long value_40_1 = (unsigned long long)typed_38_5 | (unsigned long long)typed_39_3 << 32;
                lane_mass_7 = lane_mass_7 + value_40_1;
                unsigned int typed_41_7 = hist_count[255 - 8 * lane - 4];
                lane_count_7 = lane_count_7 + typed_41_7;
                unsigned int typed_42_5 = hist_low[255 - 8 * lane - 5];
                unsigned int typed_43_4 = hist_high[255 - 8 * lane - 5];
                unsigned long long value_44 = (unsigned long long)typed_42_5 | (unsigned long long)typed_43_4 << 32;
                lane_mass_7 = lane_mass_7 + value_44;
                unsigned int typed_45_8 = hist_count[255 - 8 * lane - 5];
                lane_count_7 = lane_count_7 + typed_45_8;
                unsigned int typed_46_4 = hist_low[255 - 8 * lane - 6];
                unsigned int typed_47_3 = hist_high[255 - 8 * lane - 6];
                unsigned long long value_48 = (unsigned long long)typed_46_4 | (unsigned long long)typed_47_3 << 32;
                lane_mass_7 = lane_mass_7 + value_48;
                unsigned int typed_49_8 = hist_count[255 - 8 * lane - 6];
                lane_count_7 = lane_count_7 + typed_49_8;
                unsigned int typed_50_5 = hist_low[255 - 8 * lane - 7];
                unsigned int typed_51_5 = hist_high[255 - 8 * lane - 7];
                unsigned long long value_52_2 = (unsigned long long)typed_50_5 | (unsigned long long)typed_51_5 << 32;
                lane_mass_7 = lane_mass_7 + value_52_2;
                unsigned int typed_53_2 = hist_count[255 - 8 * lane - 7];
                lane_count_7 = lane_count_7 + typed_53_2;
                unsigned long long inclusive_7 = lane_mass_7;
                unsigned long long _shfl_up_35 = __shfl_up_sync(0xFFFFFFFF, inclusive_7, 1, 32);
                unsigned long long carried_7 = _shfl_up_35;
                if (lane >= 1) {
                    inclusive_7 = inclusive_7 + carried_7;
                }
                unsigned long long _shfl_up_36 = __shfl_up_sync(0xFFFFFFFF, inclusive_7, 2, 32);
                unsigned long long carried_54_7 = _shfl_up_36;
                if (lane >= 2) {
                    inclusive_7 = inclusive_7 + carried_54_7;
                }
                unsigned long long _shfl_up_37 = __shfl_up_sync(0xFFFFFFFF, inclusive_7, 4, 32);
                unsigned long long carried_55_7 = _shfl_up_37;
                if (lane >= 4) {
                    inclusive_7 = inclusive_7 + carried_55_7;
                }
                unsigned long long _shfl_up_38 = __shfl_up_sync(0xFFFFFFFF, inclusive_7, 8, 32);
                unsigned long long carried_56_4 = _shfl_up_38;
                if (lane >= 8) {
                    inclusive_7 = inclusive_7 + carried_56_4;
                }
                unsigned long long _shfl_up_39 = __shfl_up_sync(0xFFFFFFFF, inclusive_7, 16, 32);
                unsigned long long carried_57_2 = _shfl_up_39;
                if (lane >= 16) {
                    inclusive_7 = inclusive_7 + carried_57_2;
                }
                unsigned long long exclusive_7 = inclusive_7 - lane_mass_7;
                unsigned long long running_7 = above_c_1 + exclusive_7;
                uint32_t _warp_scan_sum_u32_12 = lane_count_7;
                asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_12) : "r"(1));
                asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_12) : "r"(2));
                asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_12) : "r"(4));
                asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_12) : "r"(8));
                asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_12) : "r"(16));
                unsigned int running_count_7 = count_above_1 + _warp_scan_sum_u32_12 - lane_count_7;
                int chosen_7 = -1;
                unsigned long long chosen_above_7 = 0;
                unsigned int chosen_count_above_7 = 0;
                unsigned int chosen_count_7 = 0;
                unsigned long long chosen_mass_7 = 0;
                unsigned int bin_count_7 = hist_count[255 - 8 * lane];
                unsigned int typed_58_4 = hist_low[255 - 8 * lane];
                unsigned int typed_59_3 = hist_high[255 - 8 * lane];
                unsigned long long value_60_2 = (unsigned long long)typed_58_4 | (unsigned long long)typed_59_3 << 32;
                unsigned long long bin_mass_7 = value_60_2;
                if (bin_count_7 > 0 && running_7 < thr) {
                    chosen_7 = 8 * lane;
                    chosen_above_7 = running_7;
                    chosen_count_above_7 = running_count_7;
                    chosen_count_7 = bin_count_7;
                    chosen_mass_7 = bin_mass_7;
                }
                running_7 = running_7 + bin_mass_7;
                running_count_7 = running_count_7 + bin_count_7;
                unsigned int bin_count_61_2 = hist_count[255 - 8 * lane - 1];
                unsigned int typed_62_4 = hist_low[255 - 8 * lane - 1];
                unsigned int typed_63_3 = hist_high[255 - 8 * lane - 1];
                unsigned long long value_64_2 = (unsigned long long)typed_62_4 | (unsigned long long)typed_63_3 << 32;
                unsigned long long bin_mass_65_2 = value_64_2;
                if (bin_count_61_2 > 0 && running_7 < thr) {
                    chosen_7 = 8 * lane + 1;
                    chosen_above_7 = running_7;
                    chosen_count_above_7 = running_count_7;
                    chosen_count_7 = bin_count_61_2;
                    chosen_mass_7 = bin_mass_65_2;
                }
                running_7 = running_7 + bin_mass_65_2;
                running_count_7 = running_count_7 + bin_count_61_2;
                unsigned int bin_count_66_2 = hist_count[255 - 8 * lane - 2];
                unsigned int typed_67_4 = hist_low[255 - 8 * lane - 2];
                unsigned int typed_68_2 = hist_high[255 - 8 * lane - 2];
                unsigned long long value_69_2 = (unsigned long long)typed_67_4 | (unsigned long long)typed_68_2 << 32;
                unsigned long long bin_mass_70_2 = value_69_2;
                if (bin_count_66_2 > 0 && running_7 < thr) {
                    chosen_7 = 8 * lane + 2;
                    chosen_above_7 = running_7;
                    chosen_count_above_7 = running_count_7;
                    chosen_count_7 = bin_count_66_2;
                    chosen_mass_7 = bin_mass_70_2;
                }
                running_7 = running_7 + bin_mass_70_2;
                running_count_7 = running_count_7 + bin_count_66_2;
                unsigned int bin_count_71_2 = hist_count[255 - 8 * lane - 3];
                unsigned int typed_72_4 = hist_low[255 - 8 * lane - 3];
                unsigned int typed_73_3 = hist_high[255 - 8 * lane - 3];
                unsigned long long value_74_2 = (unsigned long long)typed_72_4 | (unsigned long long)typed_73_3 << 32;
                unsigned long long bin_mass_75_2 = value_74_2;
                if (bin_count_71_2 > 0 && running_7 < thr) {
                    chosen_7 = 8 * lane + 3;
                    chosen_above_7 = running_7;
                    chosen_count_above_7 = running_count_7;
                    chosen_count_7 = bin_count_71_2;
                    chosen_mass_7 = bin_mass_75_2;
                }
                running_7 = running_7 + bin_mass_75_2;
                running_count_7 = running_count_7 + bin_count_71_2;
                unsigned int bin_count_76_2 = hist_count[255 - 8 * lane - 4];
                unsigned int typed_77_5 = hist_low[255 - 8 * lane - 4];
                unsigned int typed_78_3 = hist_high[255 - 8 * lane - 4];
                unsigned long long value_79_2 = (unsigned long long)typed_77_5 | (unsigned long long)typed_78_3 << 32;
                unsigned long long bin_mass_80_2 = value_79_2;
                if (bin_count_76_2 > 0 && running_7 < thr) {
                    chosen_7 = 8 * lane + 4;
                    chosen_above_7 = running_7;
                    chosen_count_above_7 = running_count_7;
                    chosen_count_7 = bin_count_76_2;
                    chosen_mass_7 = bin_mass_80_2;
                }
                running_7 = running_7 + bin_mass_80_2;
                running_count_7 = running_count_7 + bin_count_76_2;
                unsigned int bin_count_81_2 = hist_count[255 - 8 * lane - 5];
                unsigned int typed_82_4 = hist_low[255 - 8 * lane - 5];
                unsigned int typed_83_2 = hist_high[255 - 8 * lane - 5];
                unsigned long long value_84_2 = (unsigned long long)typed_82_4 | (unsigned long long)typed_83_2 << 32;
                unsigned long long bin_mass_85_2 = value_84_2;
                if (bin_count_81_2 > 0 && running_7 < thr) {
                    chosen_7 = 8 * lane + 5;
                    chosen_above_7 = running_7;
                    chosen_count_above_7 = running_count_7;
                    chosen_count_7 = bin_count_81_2;
                    chosen_mass_7 = bin_mass_85_2;
                }
                running_7 = running_7 + bin_mass_85_2;
                running_count_7 = running_count_7 + bin_count_81_2;
                unsigned int bin_count_86_2 = hist_count[255 - 8 * lane - 6];
                unsigned int typed_87_5 = hist_low[255 - 8 * lane - 6];
                unsigned int typed_88_2 = hist_high[255 - 8 * lane - 6];
                unsigned long long value_89_3 = (unsigned long long)typed_87_5 | (unsigned long long)typed_88_2 << 32;
                unsigned long long bin_mass_90_2 = value_89_3;
                if (bin_count_86_2 > 0 && running_7 < thr) {
                    chosen_7 = 8 * lane + 6;
                    chosen_above_7 = running_7;
                    chosen_count_above_7 = running_count_7;
                    chosen_count_7 = bin_count_86_2;
                    chosen_mass_7 = bin_mass_90_2;
                }
                running_7 = running_7 + bin_mass_90_2;
                running_count_7 = running_count_7 + bin_count_86_2;
                unsigned int bin_count_91_2 = hist_count[255 - 8 * lane - 7];
                unsigned int typed_92_5 = hist_low[255 - 8 * lane - 7];
                unsigned int typed_93_2 = hist_high[255 - 8 * lane - 7];
                unsigned long long value_94_2 = (unsigned long long)typed_92_5 | (unsigned long long)typed_93_2 << 32;
                unsigned long long bin_mass_95_2 = value_94_2;
                if (bin_count_91_2 > 0 && running_7 < thr) {
                    chosen_7 = 8 * lane + 7;
                    chosen_above_7 = running_7;
                    chosen_count_above_7 = running_count_7;
                    chosen_count_7 = bin_count_91_2;
                    chosen_mass_7 = bin_mass_95_2;
                }
                running_7 = running_7 + bin_mass_95_2;
                running_count_7 = running_count_7 + bin_count_91_2;
                int best_96_2 = chosen_7;
                int _shfl_xor_325 = __shfl_xor_sync(0xFFFFFFFF, best_96_2, 16);
                int other_97_7 = _shfl_xor_325;
                best_96_2 = ((other_97_7 > best_96_2) ? other_97_7 : best_96_2);
                int _shfl_xor_326 = __shfl_xor_sync(0xFFFFFFFF, best_96_2, 8);
                int other_98_7 = _shfl_xor_326;
                best_96_2 = ((other_98_7 > best_96_2) ? other_98_7 : best_96_2);
                int _shfl_xor_327 = __shfl_xor_sync(0xFFFFFFFF, best_96_2, 4);
                int other_99_7 = _shfl_xor_327;
                best_96_2 = ((other_99_7 > best_96_2) ? other_99_7 : best_96_2);
                int _shfl_xor_328 = __shfl_xor_sync(0xFFFFFFFF, best_96_2, 2);
                int other_100_4 = _shfl_xor_328;
                best_96_2 = ((other_100_4 > best_96_2) ? other_100_4 : best_96_2);
                int _shfl_xor_329 = __shfl_xor_sync(0xFFFFFFFF, best_96_2, 1);
                int other_101_2 = _shfl_xor_329;
                best_96_2 = ((other_101_2 > best_96_2) ? other_101_2 : best_96_2);
                int lowest_7 = best_96_2;
                if (chosen_7 == lowest_7 && chosen_7 >= 0) {
                    s32[0] = (unsigned int)(255 - chosen_7);
                    s32[3] = chosen_count_above_7;
                    s32[4] = chosen_count_7;
                    s64[0] = chosen_above_7;
                    s64[9] = chosen_mass_7;
                }
            }
            __syncthreads();
            unsigned int typed_45_9 = s32[0];
            prefix_c_1 = prefix_c_1 | typed_45_9;
            above_c_1 = s64[0];
            count_above_1 = s32[3];
            __syncthreads();
            unsigned int numdup_1 = s32[4];
            unsigned long long typed_46_5 = s64[9];
            unsigned long long weight_47 = typed_46_5 / (unsigned long long)numdup_1;
            unsigned int numkeep_1 = numdup_1;
            if (weight_47 != 0) {
                unsigned long long needed_1 = (thr - above_c_1 + weight_47 - 1) / weight_47;
                if (needed_1 < (unsigned long long)numdup_1) {
                    numkeep_1 = (unsigned int)needed_1;
                }
            }
            cut_key = prefix_c_1;
            cut_above = above_c_1;
            cut_count_above = count_above_1;
            cut_dup = numdup_1;
            cut_keep = numkeep_1;
            cut_weight = weight_47;
            if (tid == 0) {
                int last_bin = (int)(cut_key & 255);
                unsigned int ties_below = 0;
                if (peer_rank > 0) {
                    unsigned int typed_0_68 = scount[last_bin];
                    ties_below = ties_below + typed_0_68;
                }
                if (peer_rank > 1) {
                    unsigned int typed_0_69 = scount[256 + last_bin];
                    ties_below = ties_below + typed_0_69;
                }
                if (peer_rank > 2) {
                    unsigned int typed_0_70 = scount[512 + last_bin];
                    ties_below = ties_below + typed_0_70;
                }
                if (peer_rank > 3) {
                    unsigned int typed_0_71 = scount[768 + last_bin];
                    ties_below = ties_below + typed_0_71;
                }
                if (peer_rank > 4) {
                    unsigned int typed_0_72 = scount[1024 + last_bin];
                    ties_below = ties_below + typed_0_72;
                }
                if (peer_rank > 5) {
                    unsigned int typed_0_73 = scount[1280 + last_bin];
                    ties_below = ties_below + typed_0_73;
                }
                if (peer_rank > 6) {
                    unsigned int typed_0_74 = scount[1536 + last_bin];
                    ties_below = ties_below + typed_0_74;
                }
                if (peer_rank > 7) {
                    unsigned int typed_0_75 = scount[1792 + last_bin];
                    ties_below = ties_below + typed_0_75;
                }
                if (peer_rank > 8) {
                    unsigned int typed_0_76 = scount[2048 + last_bin];
                    ties_below = ties_below + typed_0_76;
                }
                if (peer_rank > 9) {
                    unsigned int typed_0_77 = scount[2304 + last_bin];
                    ties_below = ties_below + typed_0_77;
                }
                if (peer_rank > 10) {
                    unsigned int typed_0_78 = scount[2560 + last_bin];
                    ties_below = ties_below + typed_0_78;
                }
                if (peer_rank > 11) {
                    unsigned int typed_0_79 = scount[2816 + last_bin];
                    ties_below = ties_below + typed_0_79;
                }
                if (peer_rank > 12) {
                    unsigned int typed_0_80 = scount[3072 + last_bin];
                    ties_below = ties_below + typed_0_80;
                }
                if (peer_rank > 13) {
                    unsigned int typed_0_81 = scount[3328 + last_bin];
                    ties_below = ties_below + typed_0_81;
                }
                if (peer_rank > 14) {
                    unsigned int typed_0_82 = scount[3584 + last_bin];
                    ties_below = ties_below + typed_0_82;
                }
                if (peer_rank > 15) {
                    unsigned int typed_0_83 = scount[3840 + last_bin];
                    ties_below = ties_below + typed_0_83;
                }
                s32[13] = ties_below;
            }
            __syncthreads();
        }
        int32_t _relaxed_ld_7;
        asm volatile("ld.relaxed.gpu.s32 %0, [%1];" : "=r"(_relaxed_ld_7) : "l"(Sampling + 2) : "memory");
        unsigned int seed_lo = (unsigned int)_relaxed_ld_7;
        int32_t _relaxed_ld_8;
        asm volatile("ld.relaxed.gpu.s32 %0, [%1];" : "=r"(_relaxed_ld_8) : "l"(Sampling + 3) : "memory");
        unsigned int seed_hi = (unsigned int)_relaxed_ld_8;
        int32_t _relaxed_ld_9;
        asm volatile("ld.relaxed.gpu.s32 %0, [%1];" : "=r"(_relaxed_ld_9) : "l"(Control + 0) : "memory");
        unsigned int noise_position = (unsigned int)(_relaxed_ld_9 + row);
        unsigned long long full_best = 0;
        unsigned long long excl_best = 0;
        unsigned int draft_kept = 0;
        if (path == 0) {
            if (tid == 0) {
                s32[5] = 0;
            }
            __syncthreads();
            if (cut_keep < cut_dup) {
                int slot_t = tid;
                if (slot_t < 4096) {
                    unsigned int typed_0_84 = hdr[slot_t / 256 * 8 + 4];
                    if (slot_t % 256 < (int)typed_0_84) {
                        unsigned int typed_1_25 = mkey[slot_t];
                        if (typed_1_25 == cut_key) {
                            uint32_t _shared_atomic_old_64;
                            asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_64) : "r"(static_cast<uint32_t>((s32_addr + 4 * (5)))), "r"(static_cast<uint32_t>(1)) : "memory");
                            unsigned int tie_slot = _shared_atomic_old_64;
                            ties[tie_slot] = mid[slot_t];
                        }
                    }
                }
                int slot_t_0 = tid + 1024;
                if (slot_t_0 < 4096) {
                    unsigned int typed_0_85 = hdr[slot_t_0 / 256 * 8 + 4];
                    if (slot_t_0 % 256 < (int)typed_0_85) {
                        unsigned int typed_1_26 = mkey[slot_t_0];
                        if (typed_1_26 == cut_key) {
                            uint32_t _shared_atomic_old_65;
                            asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_65) : "r"(static_cast<uint32_t>((s32_addr + 4 * (5)))), "r"(static_cast<uint32_t>(1)) : "memory");
                            unsigned int tie_slot_1 = _shared_atomic_old_65;
                            ties[tie_slot_1] = mid[slot_t_0];
                        }
                    }
                }
                int slot_t_1 = tid + 2048;
                if (slot_t_1 < 4096) {
                    unsigned int typed_0_86 = hdr[slot_t_1 / 256 * 8 + 4];
                    if (slot_t_1 % 256 < (int)typed_0_86) {
                        unsigned int typed_1_27 = mkey[slot_t_1];
                        if (typed_1_27 == cut_key) {
                            uint32_t _shared_atomic_old_66;
                            asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_66) : "r"(static_cast<uint32_t>((s32_addr + 4 * (5)))), "r"(static_cast<uint32_t>(1)) : "memory");
                            unsigned int tie_slot_2 = _shared_atomic_old_66;
                            ties[tie_slot_2] = mid[slot_t_1];
                        }
                    }
                }
                int slot_t_2 = tid + 3072;
                if (slot_t_2 < 4096) {
                    unsigned int typed_0_87 = hdr[slot_t_2 / 256 * 8 + 4];
                    if (slot_t_2 % 256 < (int)typed_0_87) {
                        unsigned int typed_1_28 = mkey[slot_t_2];
                        if (typed_1_28 == cut_key) {
                            uint32_t _shared_atomic_old_67;
                            asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(_shared_atomic_old_67) : "r"(static_cast<uint32_t>((s32_addr + 4 * (5)))), "r"(static_cast<uint32_t>(1)) : "memory");
                            unsigned int tie_slot_3 = _shared_atomic_old_67;
                            ties[tie_slot_3] = mid[slot_t_2];
                        }
                    }
                }
                __syncthreads();
            }
            unsigned int tie_count = s32[5];
            int slot_d = tid;
            if (slot_d < 4096) {
                unsigned int typed_0_88 = hdr[slot_d / 256 * 8 + 4];
                if (slot_d % 256 < (int)typed_0_88) {
                    unsigned int key_d = mkey[slot_d];
                    unsigned int token_d = mid[slot_d];
                    int keep = (int)(key_d > cut_key);
                    if (key_d == cut_key) {
                        if (cut_keep == cut_dup) {
                            keep = 1;
                        } else {
                            unsigned int lower = 0;
                            for (int t_1 = 0; t_1 < tie_count; t_1++) {
                                unsigned int typed_1_29 = ties[t_1];
                                lower = lower + (unsigned int)(typed_1_29 < token_d);
                            }
                            keep = (int)(lower < cut_keep);
                        }
                    }
                    if (keep != 0) {
                        unsigned int bits_0_5 = ((key_d >> 31 != 0) ? key_d ^ 2147483648u : ~key_d);
                        float value_1_28 = __uint_as_float(bits_0_5);
                        unsigned int k = seed_lo * 3432918353u;
                        k = k << 15 | k >> 17;
                        k = k * 461845907;
                        unsigned int mixed = 0 ^ k;
                        mixed = mixed << 13 | mixed >> 19;
                        mixed = mixed * 5 + 3864292196u;
                        unsigned int h = mixed;
                        unsigned int k_2 = seed_hi * 3432918353u;
                        k_2 = k_2 << 15 | k_2 >> 17;
                        k_2 = k_2 * 461845907;
                        unsigned int mixed_3 = h ^ k_2;
                        mixed_3 = mixed_3 << 13 | mixed_3 >> 19;
                        mixed_3 = mixed_3 * 5 + 3864292196u;
                        h = mixed_3;
                        unsigned int k_4 = noise_position * 3432918353u;
                        k_4 = k_4 << 15 | k_4 >> 17;
                        k_4 = k_4 * 461845907;
                        unsigned int mixed_5 = h ^ k_4;
                        mixed_5 = mixed_5 << 13 | mixed_5 >> 19;
                        mixed_5 = mixed_5 * 5 + 3864292196u;
                        h = mixed_5;
                        unsigned int k_6 = token_d * 3432918353u;
                        k_6 = k_6 << 15 | k_6 >> 17;
                        k_6 = k_6 * 461845907;
                        unsigned int mixed_7 = h ^ k_6;
                        mixed_7 = mixed_7 << 13 | mixed_7 >> 19;
                        mixed_7 = mixed_7 * 5 + 3864292196u;
                        h = mixed_7;
                        h = h ^ 16;
                        h = h ^ h >> 16;
                        h = h * 2246822507u;
                        h = h ^ h >> 13;
                        h = h * 3266489909u;
                        h = h ^ h >> 16;
                        float high_1 = (float)(h >> 16);
                        float low_61 = (float)(h & 65535) + 0.5f;
                        float value_8_1 = __uint_as_float(931135488);
                        float value_10_9 = __uint_as_float(796917760);
                        float _fma_16 = __fmaf_rn(high_1, value_8_1, low_61 * value_10_9);
                        float u = _fma_16;
                        float value_11_1 = __uint_as_float(1040187392);
                        float value_12_2 = __uint_as_float(1041385765);
                        float _fma_17 = __fmaf_rn(u, value_11_1, value_12_2);
                        float polynomial = _fma_17;
                        float value_13_1 = __uint_as_float(1042983595);
                        float _fma_18 = __fmaf_rn(u, polynomial, value_13_1);
                        polynomial = _fma_18;
                        float value_14_1 = __uint_as_float(1045220557);
                        float _fma_19 = __fmaf_rn(u, polynomial, value_14_1);
                        polynomial = _fma_19;
                        float value_15_1 = __uint_as_float(1048576000);
                        float _fma_20 = __fmaf_rn(u, polynomial, value_15_1);
                        polynomial = _fma_20;
                        float value_16_1 = __uint_as_float(1051372203);
                        float _fma_21 = __fmaf_rn(u, polynomial, value_16_1);
                        polynomial = _fma_21;
                        float value_17_1 = __uint_as_float(1056964608);
                        float _fma_22 = __fmaf_rn(u, polynomial, value_17_1);
                        polynomial = _fma_22;
                        float value_18_1 = __uint_as_float(1065353216);
                        float _fma_23 = __fmaf_rn(u, polynomial, value_18_1);
                        polynomial = _fma_23;
                        float series = (-u) * polynomial;
                        float value_19_1 = __uint_as_float(864026624);
                        float _fmax_0 = fmaxf(1.0f - u, value_19_1);
                        float _log_0 = logf(_fmax_0);
                        float direct = _log_0;
                        float tail = ((u < 0.25f) ? series : direct);
                        float _log_1 = logf(-tail);
                        float noise = -_log_1;
                        float score = value_1_28 + noise;
                        unsigned int raw_27 = __as_u32(score);
                        unsigned int key_28 = ((raw_27 >> 31 != 0) ? ~raw_27 : raw_27 | 2147483648u);
                        unsigned long long score_key = (unsigned long long)key_28 << 18 | (unsigned long long)(262143 - token_d);
                        full_best = ((score_key > full_best) ? score_key : full_best);
                        if (has_draft != 0 && (int)token_d == draft) {
                            draft_kept = 1;
                        } else {
                            excl_best = ((score_key > excl_best) ? score_key : excl_best);
                        }
                    }
                }
            }
            int slot_d_0 = tid + 1024;
            if (slot_d_0 < 4096) {
                unsigned int typed_0_89 = hdr[slot_d_0 / 256 * 8 + 4];
                if (slot_d_0 % 256 < (int)typed_0_89) {
                    unsigned int key_d_1 = mkey[slot_d_0];
                    unsigned int token_d_1 = mid[slot_d_0];
                    int keep_1 = (int)(key_d_1 > cut_key);
                    if (key_d_1 == cut_key) {
                        if (cut_keep == cut_dup) {
                            keep_1 = 1;
                        } else {
                            unsigned int lower_1 = 0;
                            for (int t_2 = 0; t_2 < tie_count; t_2++) {
                                unsigned int typed_1_30 = ties[t_2];
                                lower_1 = lower_1 + (unsigned int)(typed_1_30 < token_d_1);
                            }
                            keep_1 = (int)(lower_1 < cut_keep);
                        }
                    }
                    if (keep_1 != 0) {
                        unsigned int bits_0_6 = ((key_d_1 >> 31 != 0) ? key_d_1 ^ 2147483648u : ~key_d_1);
                        float value_1_29 = __uint_as_float(bits_0_6);
                        unsigned int k_1 = seed_lo * 3432918353u;
                        k_1 = k_1 << 15 | k_1 >> 17;
                        k_1 = k_1 * 461845907;
                        unsigned int mixed_1 = 0 ^ k_1;
                        mixed_1 = mixed_1 << 13 | mixed_1 >> 19;
                        mixed_1 = mixed_1 * 5 + 3864292196u;
                        unsigned int h_1 = mixed_1;
                        unsigned int k_2_1 = seed_hi * 3432918353u;
                        k_2_1 = k_2_1 << 15 | k_2_1 >> 17;
                        k_2_1 = k_2_1 * 461845907;
                        unsigned int mixed_3_1 = h_1 ^ k_2_1;
                        mixed_3_1 = mixed_3_1 << 13 | mixed_3_1 >> 19;
                        mixed_3_1 = mixed_3_1 * 5 + 3864292196u;
                        h_1 = mixed_3_1;
                        unsigned int k_4_1 = noise_position * 3432918353u;
                        k_4_1 = k_4_1 << 15 | k_4_1 >> 17;
                        k_4_1 = k_4_1 * 461845907;
                        unsigned int mixed_5_1 = h_1 ^ k_4_1;
                        mixed_5_1 = mixed_5_1 << 13 | mixed_5_1 >> 19;
                        mixed_5_1 = mixed_5_1 * 5 + 3864292196u;
                        h_1 = mixed_5_1;
                        unsigned int k_6_1 = token_d_1 * 3432918353u;
                        k_6_1 = k_6_1 << 15 | k_6_1 >> 17;
                        k_6_1 = k_6_1 * 461845907;
                        unsigned int mixed_7_1 = h_1 ^ k_6_1;
                        mixed_7_1 = mixed_7_1 << 13 | mixed_7_1 >> 19;
                        mixed_7_1 = mixed_7_1 * 5 + 3864292196u;
                        h_1 = mixed_7_1;
                        h_1 = h_1 ^ 16;
                        h_1 = h_1 ^ h_1 >> 16;
                        h_1 = h_1 * 2246822507u;
                        h_1 = h_1 ^ h_1 >> 13;
                        h_1 = h_1 * 3266489909u;
                        h_1 = h_1 ^ h_1 >> 16;
                        float high_2 = (float)(h_1 >> 16);
                        float low_62 = (float)(h_1 & 65535) + 0.5f;
                        float value_8_2 = __uint_as_float(931135488);
                        float value_10_10 = __uint_as_float(796917760);
                        float _fma_24 = __fmaf_rn(high_2, value_8_2, low_62 * value_10_10);
                        float u_1 = _fma_24;
                        float value_11_2 = __uint_as_float(1040187392);
                        float value_12_3 = __uint_as_float(1041385765);
                        float _fma_25 = __fmaf_rn(u_1, value_11_2, value_12_3);
                        float polynomial_1 = _fma_25;
                        float value_13_2 = __uint_as_float(1042983595);
                        float _fma_26 = __fmaf_rn(u_1, polynomial_1, value_13_2);
                        polynomial_1 = _fma_26;
                        float value_14_2 = __uint_as_float(1045220557);
                        float _fma_27 = __fmaf_rn(u_1, polynomial_1, value_14_2);
                        polynomial_1 = _fma_27;
                        float value_15_2 = __uint_as_float(1048576000);
                        float _fma_28 = __fmaf_rn(u_1, polynomial_1, value_15_2);
                        polynomial_1 = _fma_28;
                        float value_16_2 = __uint_as_float(1051372203);
                        float _fma_29 = __fmaf_rn(u_1, polynomial_1, value_16_2);
                        polynomial_1 = _fma_29;
                        float value_17_2 = __uint_as_float(1056964608);
                        float _fma_30 = __fmaf_rn(u_1, polynomial_1, value_17_2);
                        polynomial_1 = _fma_30;
                        float value_18_2 = __uint_as_float(1065353216);
                        float _fma_31 = __fmaf_rn(u_1, polynomial_1, value_18_2);
                        polynomial_1 = _fma_31;
                        float series_1 = (-u_1) * polynomial_1;
                        float value_19_2 = __uint_as_float(864026624);
                        float _fmax_1 = fmaxf(1.0f - u_1, value_19_2);
                        float _log_2 = logf(_fmax_1);
                        float direct_1 = _log_2;
                        float tail_1 = ((u_1 < 0.25f) ? series_1 : direct_1);
                        float _log_3 = logf(-tail_1);
                        float noise_1 = -_log_3;
                        float score_1 = value_1_29 + noise_1;
                        unsigned int raw_28 = __as_u32(score_1);
                        unsigned int key_29 = ((raw_28 >> 31 != 0) ? ~raw_28 : raw_28 | 2147483648u);
                        unsigned long long score_key_1 = (unsigned long long)key_29 << 18 | (unsigned long long)(262143 - token_d_1);
                        full_best = ((score_key_1 > full_best) ? score_key_1 : full_best);
                        if (has_draft != 0 && (int)token_d_1 == draft) {
                            draft_kept = 1;
                        } else {
                            excl_best = ((score_key_1 > excl_best) ? score_key_1 : excl_best);
                        }
                    }
                }
            }
            int slot_d_1 = tid + 2048;
            if (slot_d_1 < 4096) {
                unsigned int typed_0_90 = hdr[slot_d_1 / 256 * 8 + 4];
                if (slot_d_1 % 256 < (int)typed_0_90) {
                    unsigned int key_d_2 = mkey[slot_d_1];
                    unsigned int token_d_2 = mid[slot_d_1];
                    int keep_2 = (int)(key_d_2 > cut_key);
                    if (key_d_2 == cut_key) {
                        if (cut_keep == cut_dup) {
                            keep_2 = 1;
                        } else {
                            unsigned int lower_2 = 0;
                            for (int t_3 = 0; t_3 < tie_count; t_3++) {
                                unsigned int typed_1_31 = ties[t_3];
                                lower_2 = lower_2 + (unsigned int)(typed_1_31 < token_d_2);
                            }
                            keep_2 = (int)(lower_2 < cut_keep);
                        }
                    }
                    if (keep_2 != 0) {
                        unsigned int bits_0_7 = ((key_d_2 >> 31 != 0) ? key_d_2 ^ 2147483648u : ~key_d_2);
                        float value_1_30 = __uint_as_float(bits_0_7);
                        unsigned int k_3 = seed_lo * 3432918353u;
                        k_3 = k_3 << 15 | k_3 >> 17;
                        k_3 = k_3 * 461845907;
                        unsigned int mixed_2 = 0 ^ k_3;
                        mixed_2 = mixed_2 << 13 | mixed_2 >> 19;
                        mixed_2 = mixed_2 * 5 + 3864292196u;
                        unsigned int h_2 = mixed_2;
                        unsigned int k_2_2 = seed_hi * 3432918353u;
                        k_2_2 = k_2_2 << 15 | k_2_2 >> 17;
                        k_2_2 = k_2_2 * 461845907;
                        unsigned int mixed_3_2 = h_2 ^ k_2_2;
                        mixed_3_2 = mixed_3_2 << 13 | mixed_3_2 >> 19;
                        mixed_3_2 = mixed_3_2 * 5 + 3864292196u;
                        h_2 = mixed_3_2;
                        unsigned int k_4_2 = noise_position * 3432918353u;
                        k_4_2 = k_4_2 << 15 | k_4_2 >> 17;
                        k_4_2 = k_4_2 * 461845907;
                        unsigned int mixed_5_2 = h_2 ^ k_4_2;
                        mixed_5_2 = mixed_5_2 << 13 | mixed_5_2 >> 19;
                        mixed_5_2 = mixed_5_2 * 5 + 3864292196u;
                        h_2 = mixed_5_2;
                        unsigned int k_6_2 = token_d_2 * 3432918353u;
                        k_6_2 = k_6_2 << 15 | k_6_2 >> 17;
                        k_6_2 = k_6_2 * 461845907;
                        unsigned int mixed_7_2 = h_2 ^ k_6_2;
                        mixed_7_2 = mixed_7_2 << 13 | mixed_7_2 >> 19;
                        mixed_7_2 = mixed_7_2 * 5 + 3864292196u;
                        h_2 = mixed_7_2;
                        h_2 = h_2 ^ 16;
                        h_2 = h_2 ^ h_2 >> 16;
                        h_2 = h_2 * 2246822507u;
                        h_2 = h_2 ^ h_2 >> 13;
                        h_2 = h_2 * 3266489909u;
                        h_2 = h_2 ^ h_2 >> 16;
                        float high_3 = (float)(h_2 >> 16);
                        float low_63 = (float)(h_2 & 65535) + 0.5f;
                        float value_8_3 = __uint_as_float(931135488);
                        float value_10_11 = __uint_as_float(796917760);
                        float _fma_32 = __fmaf_rn(high_3, value_8_3, low_63 * value_10_11);
                        float u_2 = _fma_32;
                        float value_11_3 = __uint_as_float(1040187392);
                        float value_12_4 = __uint_as_float(1041385765);
                        float _fma_33 = __fmaf_rn(u_2, value_11_3, value_12_4);
                        float polynomial_2 = _fma_33;
                        float value_13_3 = __uint_as_float(1042983595);
                        float _fma_34 = __fmaf_rn(u_2, polynomial_2, value_13_3);
                        polynomial_2 = _fma_34;
                        float value_14_3 = __uint_as_float(1045220557);
                        float _fma_35 = __fmaf_rn(u_2, polynomial_2, value_14_3);
                        polynomial_2 = _fma_35;
                        float value_15_3 = __uint_as_float(1048576000);
                        float _fma_36 = __fmaf_rn(u_2, polynomial_2, value_15_3);
                        polynomial_2 = _fma_36;
                        float value_16_3 = __uint_as_float(1051372203);
                        float _fma_37 = __fmaf_rn(u_2, polynomial_2, value_16_3);
                        polynomial_2 = _fma_37;
                        float value_17_3 = __uint_as_float(1056964608);
                        float _fma_38 = __fmaf_rn(u_2, polynomial_2, value_17_3);
                        polynomial_2 = _fma_38;
                        float value_18_3 = __uint_as_float(1065353216);
                        float _fma_39 = __fmaf_rn(u_2, polynomial_2, value_18_3);
                        polynomial_2 = _fma_39;
                        float series_2 = (-u_2) * polynomial_2;
                        float value_19_3 = __uint_as_float(864026624);
                        float _fmax_2 = fmaxf(1.0f - u_2, value_19_3);
                        float _log_4 = logf(_fmax_2);
                        float direct_2 = _log_4;
                        float tail_2 = ((u_2 < 0.25f) ? series_2 : direct_2);
                        float _log_5 = logf(-tail_2);
                        float noise_2 = -_log_5;
                        float score_2 = value_1_30 + noise_2;
                        unsigned int raw_29 = __as_u32(score_2);
                        unsigned int key_30 = ((raw_29 >> 31 != 0) ? ~raw_29 : raw_29 | 2147483648u);
                        unsigned long long score_key_2 = (unsigned long long)key_30 << 18 | (unsigned long long)(262143 - token_d_2);
                        full_best = ((score_key_2 > full_best) ? score_key_2 : full_best);
                        if (has_draft != 0 && (int)token_d_2 == draft) {
                            draft_kept = 1;
                        } else {
                            excl_best = ((score_key_2 > excl_best) ? score_key_2 : excl_best);
                        }
                    }
                }
            }
            int slot_d_2 = tid + 3072;
            if (slot_d_2 < 4096) {
                unsigned int typed_0_91 = hdr[slot_d_2 / 256 * 8 + 4];
                if (slot_d_2 % 256 < (int)typed_0_91) {
                    unsigned int key_d_3 = mkey[slot_d_2];
                    unsigned int token_d_3 = mid[slot_d_2];
                    int keep_3 = (int)(key_d_3 > cut_key);
                    if (key_d_3 == cut_key) {
                        if (cut_keep == cut_dup) {
                            keep_3 = 1;
                        } else {
                            unsigned int lower_3 = 0;
                            for (int t_4 = 0; t_4 < tie_count; t_4++) {
                                unsigned int typed_1_32 = ties[t_4];
                                lower_3 = lower_3 + (unsigned int)(typed_1_32 < token_d_3);
                            }
                            keep_3 = (int)(lower_3 < cut_keep);
                        }
                    }
                    if (keep_3 != 0) {
                        unsigned int bits_0_8 = ((key_d_3 >> 31 != 0) ? key_d_3 ^ 2147483648u : ~key_d_3);
                        float value_1_31 = __uint_as_float(bits_0_8);
                        unsigned int k_5 = seed_lo * 3432918353u;
                        k_5 = k_5 << 15 | k_5 >> 17;
                        k_5 = k_5 * 461845907;
                        unsigned int mixed_4 = 0 ^ k_5;
                        mixed_4 = mixed_4 << 13 | mixed_4 >> 19;
                        mixed_4 = mixed_4 * 5 + 3864292196u;
                        unsigned int h_3 = mixed_4;
                        unsigned int k_2_3 = seed_hi * 3432918353u;
                        k_2_3 = k_2_3 << 15 | k_2_3 >> 17;
                        k_2_3 = k_2_3 * 461845907;
                        unsigned int mixed_3_3 = h_3 ^ k_2_3;
                        mixed_3_3 = mixed_3_3 << 13 | mixed_3_3 >> 19;
                        mixed_3_3 = mixed_3_3 * 5 + 3864292196u;
                        h_3 = mixed_3_3;
                        unsigned int k_4_3 = noise_position * 3432918353u;
                        k_4_3 = k_4_3 << 15 | k_4_3 >> 17;
                        k_4_3 = k_4_3 * 461845907;
                        unsigned int mixed_5_3 = h_3 ^ k_4_3;
                        mixed_5_3 = mixed_5_3 << 13 | mixed_5_3 >> 19;
                        mixed_5_3 = mixed_5_3 * 5 + 3864292196u;
                        h_3 = mixed_5_3;
                        unsigned int k_6_3 = token_d_3 * 3432918353u;
                        k_6_3 = k_6_3 << 15 | k_6_3 >> 17;
                        k_6_3 = k_6_3 * 461845907;
                        unsigned int mixed_7_3 = h_3 ^ k_6_3;
                        mixed_7_3 = mixed_7_3 << 13 | mixed_7_3 >> 19;
                        mixed_7_3 = mixed_7_3 * 5 + 3864292196u;
                        h_3 = mixed_7_3;
                        h_3 = h_3 ^ 16;
                        h_3 = h_3 ^ h_3 >> 16;
                        h_3 = h_3 * 2246822507u;
                        h_3 = h_3 ^ h_3 >> 13;
                        h_3 = h_3 * 3266489909u;
                        h_3 = h_3 ^ h_3 >> 16;
                        float high_4 = (float)(h_3 >> 16);
                        float low_64 = (float)(h_3 & 65535) + 0.5f;
                        float value_8_4 = __uint_as_float(931135488);
                        float value_10_12 = __uint_as_float(796917760);
                        float _fma_40 = __fmaf_rn(high_4, value_8_4, low_64 * value_10_12);
                        float u_3 = _fma_40;
                        float value_11_4 = __uint_as_float(1040187392);
                        float value_12_5 = __uint_as_float(1041385765);
                        float _fma_41 = __fmaf_rn(u_3, value_11_4, value_12_5);
                        float polynomial_3 = _fma_41;
                        float value_13_4 = __uint_as_float(1042983595);
                        float _fma_42 = __fmaf_rn(u_3, polynomial_3, value_13_4);
                        polynomial_3 = _fma_42;
                        float value_14_4 = __uint_as_float(1045220557);
                        float _fma_43 = __fmaf_rn(u_3, polynomial_3, value_14_4);
                        polynomial_3 = _fma_43;
                        float value_15_4 = __uint_as_float(1048576000);
                        float _fma_44 = __fmaf_rn(u_3, polynomial_3, value_15_4);
                        polynomial_3 = _fma_44;
                        float value_16_4 = __uint_as_float(1051372203);
                        float _fma_45 = __fmaf_rn(u_3, polynomial_3, value_16_4);
                        polynomial_3 = _fma_45;
                        float value_17_4 = __uint_as_float(1056964608);
                        float _fma_46 = __fmaf_rn(u_3, polynomial_3, value_17_4);
                        polynomial_3 = _fma_46;
                        float value_18_4 = __uint_as_float(1065353216);
                        float _fma_47 = __fmaf_rn(u_3, polynomial_3, value_18_4);
                        polynomial_3 = _fma_47;
                        float series_3 = (-u_3) * polynomial_3;
                        float value_19_4 = __uint_as_float(864026624);
                        float _fmax_3 = fmaxf(1.0f - u_3, value_19_4);
                        float _log_6 = logf(_fmax_3);
                        float direct_3 = _log_6;
                        float tail_3 = ((u_3 < 0.25f) ? series_3 : direct_3);
                        float _log_7 = logf(-tail_3);
                        float noise_3 = -_log_7;
                        float score_3 = value_1_31 + noise_3;
                        unsigned int raw_30 = __as_u32(score_3);
                        unsigned int key_31 = ((raw_30 >> 31 != 0) ? ~raw_30 : raw_30 | 2147483648u);
                        unsigned long long score_key_3 = (unsigned long long)key_31 << 18 | (unsigned long long)(262143 - token_d_3);
                        full_best = ((score_key_3 > full_best) ? score_key_3 : full_best);
                        if (has_draft != 0 && (int)token_d_3 == draft) {
                            draft_kept = 1;
                        } else {
                            excl_best = ((score_key_3 > excl_best) ? score_key_3 : excl_best);
                        }
                    }
                }
            }
            unsigned long long best_4 = full_best;
            unsigned long long _shfl_xor_330 = __shfl_xor_sync(0xFFFFFFFF, best_4, 16);
            unsigned long long other_8_2 = _shfl_xor_330;
            best_4 = ((other_8_2 > best_4) ? other_8_2 : best_4);
            unsigned long long _shfl_xor_331 = __shfl_xor_sync(0xFFFFFFFF, best_4, 8);
            unsigned long long other_14_2 = _shfl_xor_331;
            best_4 = ((other_14_2 > best_4) ? other_14_2 : best_4);
            unsigned long long _shfl_xor_332 = __shfl_xor_sync(0xFFFFFFFF, best_4, 4);
            unsigned long long other_20_1 = _shfl_xor_332;
            best_4 = ((other_20_1 > best_4) ? other_20_1 : best_4);
            unsigned long long _shfl_xor_333 = __shfl_xor_sync(0xFFFFFFFF, best_4, 2);
            unsigned long long other_26_1 = _shfl_xor_333;
            best_4 = ((other_26_1 > best_4) ? other_26_1 : best_4);
            unsigned long long _shfl_xor_334 = __shfl_xor_sync(0xFFFFFFFF, best_4, 1);
            unsigned long long other_27_1 = _shfl_xor_334;
            best_4 = ((other_27_1 > best_4) ? other_27_1 : best_4);
            unsigned long long best_28 = best_4;
            if (lane == 0) {
                warp64[warp] = best_28;
            }
            __syncthreads();
            unsigned long long best_29 = warp64[lane];
            unsigned long long _shfl_xor_335 = __shfl_xor_sync(0xFFFFFFFF, best_29, 16);
            unsigned long long other_30 = _shfl_xor_335;
            best_29 = ((other_30 > best_29) ? other_30 : best_29);
            unsigned long long _shfl_xor_336 = __shfl_xor_sync(0xFFFFFFFF, best_29, 8);
            unsigned long long other_31_1 = _shfl_xor_336;
            best_29 = ((other_31_1 > best_29) ? other_31_1 : best_29);
            unsigned long long _shfl_xor_337 = __shfl_xor_sync(0xFFFFFFFF, best_29, 4);
            unsigned long long other_32_1 = _shfl_xor_337;
            best_29 = ((other_32_1 > best_29) ? other_32_1 : best_29);
            unsigned long long _shfl_xor_338 = __shfl_xor_sync(0xFFFFFFFF, best_29, 2);
            unsigned long long other_33_1 = _shfl_xor_338;
            best_29 = ((other_33_1 > best_29) ? other_33_1 : best_29);
            unsigned long long _shfl_xor_339 = __shfl_xor_sync(0xFFFFFFFF, best_29, 1);
            unsigned long long other_34_1 = _shfl_xor_339;
            best_29 = ((other_34_1 > best_29) ? other_34_1 : best_29);
            best_28 = best_29;
            __syncthreads();
            full_best = best_28;
            unsigned long long best_35 = excl_best;
            unsigned long long _shfl_xor_340 = __shfl_xor_sync(0xFFFFFFFF, best_35, 16);
            unsigned long long other_36 = _shfl_xor_340;
            best_35 = ((other_36 > best_35) ? other_36 : best_35);
            unsigned long long _shfl_xor_341 = __shfl_xor_sync(0xFFFFFFFF, best_35, 8);
            unsigned long long other_37 = _shfl_xor_341;
            best_35 = ((other_37 > best_35) ? other_37 : best_35);
            unsigned long long _shfl_xor_342 = __shfl_xor_sync(0xFFFFFFFF, best_35, 4);
            unsigned long long other_38 = _shfl_xor_342;
            best_35 = ((other_38 > best_35) ? other_38 : best_35);
            unsigned long long _shfl_xor_343 = __shfl_xor_sync(0xFFFFFFFF, best_35, 2);
            unsigned long long other_39 = _shfl_xor_343;
            best_35 = ((other_39 > best_35) ? other_39 : best_35);
            unsigned long long _shfl_xor_344 = __shfl_xor_sync(0xFFFFFFFF, best_35, 1);
            unsigned long long other_40 = _shfl_xor_344;
            best_35 = ((other_40 > best_35) ? other_40 : best_35);
            unsigned long long best_41 = best_35;
            if (lane == 0) {
                warp64[warp] = best_41;
            }
            __syncthreads();
            unsigned long long best_42 = warp64[lane];
            unsigned long long _shfl_xor_345 = __shfl_xor_sync(0xFFFFFFFF, best_42, 16);
            unsigned long long other_43 = _shfl_xor_345;
            best_42 = ((other_43 > best_42) ? other_43 : best_42);
            unsigned long long _shfl_xor_346 = __shfl_xor_sync(0xFFFFFFFF, best_42, 8);
            unsigned long long other_44 = _shfl_xor_346;
            best_42 = ((other_44 > best_42) ? other_44 : best_42);
            unsigned long long _shfl_xor_347 = __shfl_xor_sync(0xFFFFFFFF, best_42, 4);
            unsigned long long other_45 = _shfl_xor_347;
            best_42 = ((other_45 > best_42) ? other_45 : best_42);
            unsigned long long _shfl_xor_348 = __shfl_xor_sync(0xFFFFFFFF, best_42, 2);
            unsigned long long other_46 = _shfl_xor_348;
            best_42 = ((other_46 > best_42) ? other_46 : best_42);
            unsigned long long _shfl_xor_349 = __shfl_xor_sync(0xFFFFFFFF, best_42, 1);
            unsigned long long other_47 = _shfl_xor_349;
            best_42 = ((other_47 > best_42) ? other_47 : best_42);
            best_41 = best_42;
            __syncthreads();
            excl_best = best_41;
            uint32_t _cta_or_0 = __syncthreads_or(draft_kept != 0);
            draft_kept = (unsigned int)_cta_or_0;
        } else {
            unsigned int tie_base = 0;
            if (path == 1) {
                tie_base = s32[13];
            }
            int partial_ties = (int)(path == 1 && cut_keep < cut_dup);
            unsigned int column_base = 0;
            #pragma unroll 1
            for (int j_11 = 0; j_11 < 13; j_11++) {
                int column_11 = j_11 * 1024 + tid;
                int c_f = column_11;
                float z_e = 0.0f;
                unsigned int key_f = 0;
                if (c_f < 12504) {
                    z_e = smem_v5[c_f];
                    unsigned int raw_31 = __as_u32(z_e);
                    unsigned int key_32 = ((raw_31 >> 31 != 0) ? ~raw_31 : raw_31 | 2147483648u);
                    key_f = key_32;
                }
                unsigned int is_tie = (unsigned int)(c_f < 12504 && key_f == cut_key);
                unsigned int tie_rank = 0;
                unsigned int column_total = 0;
                if (partial_ties != 0) {
                    uint32_t _warp_scan_sum_u32_13 = is_tie;
                    asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_13) : "r"(1));
                    asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_13) : "r"(2));
                    asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_13) : "r"(4));
                    asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_13) : "r"(8));
                    asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_13) : "r"(16));
                    unsigned int inclusive_8 = _warp_scan_sum_u32_13;
                    if (lane == 31) {
                        warp32[warp] = inclusive_8;
                    }
                    __syncthreads();
                    unsigned int warp_total = warp32[lane];
                    uint32_t _warp_scan_sum_u32_14 = warp_total;
                    asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_14) : "r"(1));
                    asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_14) : "r"(2));
                    asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_14) : "r"(4));
                    asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_14) : "r"(8));
                    asm volatile("{ .reg .pred p; .reg .b32 t; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, t; }" : "+r"(_warp_scan_sum_u32_14) : "r"(16));
                    unsigned int warp_inclusive = _warp_scan_sum_u32_14;
                    unsigned int _shfl_54 = __shfl_sync(0xFFFFFFFF, warp_inclusive - warp_total, warp);
                    unsigned int offset = _shfl_54;
                    unsigned int _shfl_55 = __shfl_sync(0xFFFFFFFF, warp_inclusive, 31);
                    unsigned int total_2_40 = _shfl_55;
                    __syncthreads();
                    unsigned int before = offset + inclusive_8 - is_tie;
                    tie_rank = before;
                    column_total = total_2_40;
                }
                tie_rank = tie_rank + column_base;
                if (c_f < 12504) {
                    int keep_f = 1;
                    if (path == 1) {
                        keep_f = (int)(key_f > cut_key);
                        if (key_f == cut_key) {
                            keep_f = (int)(cut_keep > tie_base + tie_rank);
                        }
                    }
                    if (keep_f != 0) {
                        unsigned int token_0_1 = (unsigned int)(vocab_offset + c_f);
                        unsigned int token_f = token_0_1;
                        unsigned int k_7 = seed_lo * 3432918353u;
                        k_7 = k_7 << 15 | k_7 >> 17;
                        k_7 = k_7 * 461845907;
                        unsigned int mixed_6 = 0 ^ k_7;
                        mixed_6 = mixed_6 << 13 | mixed_6 >> 19;
                        mixed_6 = mixed_6 * 5 + 3864292196u;
                        unsigned int h_4 = mixed_6;
                        unsigned int k_1_1 = seed_hi * 3432918353u;
                        k_1_1 = k_1_1 << 15 | k_1_1 >> 17;
                        k_1_1 = k_1_1 * 461845907;
                        unsigned int mixed_2_1 = h_4 ^ k_1_1;
                        mixed_2_1 = mixed_2_1 << 13 | mixed_2_1 >> 19;
                        mixed_2_1 = mixed_2_1 * 5 + 3864292196u;
                        h_4 = mixed_2_1;
                        unsigned int k_3_1 = noise_position * 3432918353u;
                        k_3_1 = k_3_1 << 15 | k_3_1 >> 17;
                        k_3_1 = k_3_1 * 461845907;
                        unsigned int mixed_4_1 = h_4 ^ k_3_1;
                        mixed_4_1 = mixed_4_1 << 13 | mixed_4_1 >> 19;
                        mixed_4_1 = mixed_4_1 * 5 + 3864292196u;
                        h_4 = mixed_4_1;
                        unsigned int k_5_1 = token_f * 3432918353u;
                        k_5_1 = k_5_1 << 15 | k_5_1 >> 17;
                        k_5_1 = k_5_1 * 461845907;
                        unsigned int mixed_6_1 = h_4 ^ k_5_1;
                        mixed_6_1 = mixed_6_1 << 13 | mixed_6_1 >> 19;
                        mixed_6_1 = mixed_6_1 * 5 + 3864292196u;
                        h_4 = mixed_6_1;
                        h_4 = h_4 ^ 16;
                        h_4 = h_4 ^ h_4 >> 16;
                        h_4 = h_4 * 2246822507u;
                        h_4 = h_4 ^ h_4 >> 13;
                        h_4 = h_4 * 3266489909u;
                        h_4 = h_4 ^ h_4 >> 16;
                        float high_5 = (float)(h_4 >> 16);
                        float low_65 = (float)(h_4 & 65535) + 0.5f;
                        float value_7_17 = __uint_as_float(931135488);
                        float value_8_5 = __uint_as_float(796917760);
                        float _fma_48 = __fmaf_rn(high_5, value_7_17, low_65 * value_8_5);
                        float u_4 = _fma_48;
                        float value_10_13 = __uint_as_float(1040187392);
                        float value_11_5 = __uint_as_float(1041385765);
                        float _fma_49 = __fmaf_rn(u_4, value_10_13, value_11_5);
                        float polynomial_4 = _fma_49;
                        float value_12_6 = __uint_as_float(1042983595);
                        float _fma_50 = __fmaf_rn(u_4, polynomial_4, value_12_6);
                        polynomial_4 = _fma_50;
                        float value_13_5 = __uint_as_float(1045220557);
                        float _fma_51 = __fmaf_rn(u_4, polynomial_4, value_13_5);
                        polynomial_4 = _fma_51;
                        float value_14_5 = __uint_as_float(1048576000);
                        float _fma_52 = __fmaf_rn(u_4, polynomial_4, value_14_5);
                        polynomial_4 = _fma_52;
                        float value_15_5 = __uint_as_float(1051372203);
                        float _fma_53 = __fmaf_rn(u_4, polynomial_4, value_15_5);
                        polynomial_4 = _fma_53;
                        float value_16_5 = __uint_as_float(1056964608);
                        float _fma_54 = __fmaf_rn(u_4, polynomial_4, value_16_5);
                        polynomial_4 = _fma_54;
                        float value_17_5 = __uint_as_float(1065353216);
                        float _fma_55 = __fmaf_rn(u_4, polynomial_4, value_17_5);
                        polynomial_4 = _fma_55;
                        float series_4 = (-u_4) * polynomial_4;
                        float value_18_5 = __uint_as_float(864026624);
                        float _fmax_4 = fmaxf(1.0f - u_4, value_18_5);
                        float _log_8 = logf(_fmax_4);
                        float direct_4 = _log_8;
                        float tail_4 = ((u_4 < 0.25f) ? series_4 : direct_4);
                        float _log_9 = logf(-tail_4);
                        float noise_4 = -_log_9;
                        float score_f = z_e + noise_4;
                        unsigned int raw_32 = __as_u32(score_f);
                        unsigned int key_33 = ((raw_32 >> 31 != 0) ? ~raw_32 : raw_32 | 2147483648u);
                        unsigned long long score_key_f = (unsigned long long)key_33 << 18 | (unsigned long long)(262143 - token_f);
                        full_best = ((score_key_f > full_best) ? score_key_f : full_best);
                        if (has_draft != 0 && (int)token_f == draft) {
                            draft_kept = 1;
                        } else {
                            excl_best = ((score_key_f > excl_best) ? score_key_f : excl_best);
                        }
                    }
                }
                column_base = column_base + column_total;
            }
            unsigned long long best_0_2 = full_best;
            unsigned long long _shfl_xor_350 = __shfl_xor_sync(0xFFFFFFFF, best_0_2, 16);
            unsigned long long other_1_2 = _shfl_xor_350;
            best_0_2 = ((other_1_2 > best_0_2) ? other_1_2 : best_0_2);
            unsigned long long _shfl_xor_351 = __shfl_xor_sync(0xFFFFFFFF, best_0_2, 8);
            unsigned long long other_2_2 = _shfl_xor_351;
            best_0_2 = ((other_2_2 > best_0_2) ? other_2_2 : best_0_2);
            unsigned long long _shfl_xor_352 = __shfl_xor_sync(0xFFFFFFFF, best_0_2, 4);
            unsigned long long other_3_2 = _shfl_xor_352;
            best_0_2 = ((other_3_2 > best_0_2) ? other_3_2 : best_0_2);
            unsigned long long _shfl_xor_353 = __shfl_xor_sync(0xFFFFFFFF, best_0_2, 2);
            unsigned long long other_8_3 = _shfl_xor_353;
            best_0_2 = ((other_8_3 > best_0_2) ? other_8_3 : best_0_2);
            unsigned long long _shfl_xor_354 = __shfl_xor_sync(0xFFFFFFFF, best_0_2, 1);
            unsigned long long other_14_3 = _shfl_xor_354;
            best_0_2 = ((other_14_3 > best_0_2) ? other_14_3 : best_0_2);
            unsigned long long best_15_1 = best_0_2;
            if (lane == 0) {
                warp64[warp] = best_15_1;
            }
            __syncthreads();
            unsigned long long best_16 = warp64[lane];
            unsigned long long _shfl_xor_355 = __shfl_xor_sync(0xFFFFFFFF, best_16, 16);
            unsigned long long other_20_2 = _shfl_xor_355;
            best_16 = ((other_20_2 > best_16) ? other_20_2 : best_16);
            unsigned long long _shfl_xor_356 = __shfl_xor_sync(0xFFFFFFFF, best_16, 8);
            unsigned long long other_26_2 = _shfl_xor_356;
            best_16 = ((other_26_2 > best_16) ? other_26_2 : best_16);
            unsigned long long _shfl_xor_357 = __shfl_xor_sync(0xFFFFFFFF, best_16, 4);
            unsigned long long other_27_2 = _shfl_xor_357;
            best_16 = ((other_27_2 > best_16) ? other_27_2 : best_16);
            unsigned long long _shfl_xor_358 = __shfl_xor_sync(0xFFFFFFFF, best_16, 2);
            unsigned long long other_28_1 = _shfl_xor_358;
            best_16 = ((other_28_1 > best_16) ? other_28_1 : best_16);
            unsigned long long _shfl_xor_359 = __shfl_xor_sync(0xFFFFFFFF, best_16, 1);
            unsigned long long other_29_1 = _shfl_xor_359;
            best_16 = ((other_29_1 > best_16) ? other_29_1 : best_16);
            best_15_1 = best_16;
            __syncthreads();
            full_best = best_15_1;
            unsigned long long best_30_1 = excl_best;
            unsigned long long _shfl_xor_360 = __shfl_xor_sync(0xFFFFFFFF, best_30_1, 16);
            unsigned long long other_31_2 = _shfl_xor_360;
            best_30_1 = ((other_31_2 > best_30_1) ? other_31_2 : best_30_1);
            unsigned long long _shfl_xor_361 = __shfl_xor_sync(0xFFFFFFFF, best_30_1, 8);
            unsigned long long other_32_2 = _shfl_xor_361;
            best_30_1 = ((other_32_2 > best_30_1) ? other_32_2 : best_30_1);
            unsigned long long _shfl_xor_362 = __shfl_xor_sync(0xFFFFFFFF, best_30_1, 4);
            unsigned long long other_33_2 = _shfl_xor_362;
            best_30_1 = ((other_33_2 > best_30_1) ? other_33_2 : best_30_1);
            unsigned long long _shfl_xor_363 = __shfl_xor_sync(0xFFFFFFFF, best_30_1, 2);
            unsigned long long other_34_2 = _shfl_xor_363;
            best_30_1 = ((other_34_2 > best_30_1) ? other_34_2 : best_30_1);
            unsigned long long _shfl_xor_364 = __shfl_xor_sync(0xFFFFFFFF, best_30_1, 1);
            unsigned long long other_35_1 = _shfl_xor_364;
            best_30_1 = ((other_35_1 > best_30_1) ? other_35_1 : best_30_1);
            unsigned long long best_36 = best_30_1;
            if (lane == 0) {
                warp64[warp] = best_36;
            }
            __syncthreads();
            unsigned long long best_37 = warp64[lane];
            unsigned long long _shfl_xor_365 = __shfl_xor_sync(0xFFFFFFFF, best_37, 16);
            unsigned long long other_38_1 = _shfl_xor_365;
            best_37 = ((other_38_1 > best_37) ? other_38_1 : best_37);
            unsigned long long _shfl_xor_366 = __shfl_xor_sync(0xFFFFFFFF, best_37, 8);
            unsigned long long other_39_1 = _shfl_xor_366;
            best_37 = ((other_39_1 > best_37) ? other_39_1 : best_37);
            unsigned long long _shfl_xor_367 = __shfl_xor_sync(0xFFFFFFFF, best_37, 4);
            unsigned long long other_40_1 = _shfl_xor_367;
            best_37 = ((other_40_1 > best_37) ? other_40_1 : best_37);
            unsigned long long _shfl_xor_368 = __shfl_xor_sync(0xFFFFFFFF, best_37, 2);
            unsigned long long other_41 = _shfl_xor_368;
            best_37 = ((other_41 > best_37) ? other_41 : best_37);
            unsigned long long _shfl_xor_369 = __shfl_xor_sync(0xFFFFFFFF, best_37, 1);
            unsigned long long other_42 = _shfl_xor_369;
            best_37 = ((other_42 > best_37) ? other_42 : best_37);
            best_36 = best_37;
            __syncthreads();
            excl_best = best_36;
            uint32_t _cta_or_1 = __syncthreads_or(draft_kept != 0);
            draft_kept = (unsigned int)_cta_or_1;
            if (warp == 0) {
                if (lane < 16) {
                    unsigned int typed_0_92 = s32[15];
                    int value_1_32 = (int)typed_0_92;
                    unsigned long long base_8 = peer_smem[lane];
                    unsigned int value_2_34 = s32[14];
                    unsigned long long word_59 = (unsigned long long)value_2_34 << 32 | (unsigned long long)(unsigned int)full_best;
                    reinterpret_cast<volatile unsigned long long*>(base_8 + (unsigned long long)(459776 + ((value_1_32 * 4 + row) * 16 + peer_rank) * 8) * 8)[0] = word_59;
                    unsigned int typed_3_20 = s32[15];
                    int value_5_17 = (int)typed_3_20;
                    unsigned long long base_6_1 = peer_smem[lane];
                    unsigned int value_7_18 = s32[14];
                    unsigned long long word_8_1 = (unsigned long long)value_7_18 << 32 | (unsigned long long)(unsigned int)(full_best >> 32);
                    reinterpret_cast<volatile unsigned long long*>(base_6_1 + (unsigned long long)(459776 + ((value_5_17 * 4 + row) * 16 + peer_rank) * 8 + 1) * 8)[0] = word_8_1;
                    unsigned int typed_9_9 = s32[15];
                    int value_10_14 = (int)typed_9_9;
                    unsigned long long base_11 = peer_smem[lane];
                    unsigned int value_12_7 = s32[14];
                    unsigned long long word_13_1 = (unsigned long long)value_12_7 << 32 | (unsigned long long)(unsigned int)excl_best;
                    reinterpret_cast<volatile unsigned long long*>(base_11 + (unsigned long long)(459776 + ((value_10_14 * 4 + row) * 16 + peer_rank) * 8 + 2) * 8)[0] = word_13_1;
                    unsigned int typed_27_15 = s32[15];
                    int value_28_8 = (int)typed_27_15;
                    unsigned long long base_29 = peer_smem[lane];
                    unsigned int value_30_11 = s32[14];
                    unsigned long long word_31_1 = (unsigned long long)value_30_11 << 32 | (unsigned long long)(unsigned int)(excl_best >> 32);
                    reinterpret_cast<volatile unsigned long long*>(base_29 + (unsigned long long)(459776 + ((value_28_8 * 4 + row) * 16 + peer_rank) * 8 + 3) * 8)[0] = word_31_1;
                    unsigned int typed_32_8 = s32[15];
                    int value_33_2 = (int)typed_32_8;
                    unsigned long long base_34 = peer_smem[lane];
                    unsigned int value_35_5 = s32[14];
                    unsigned long long word_36_1 = (unsigned long long)value_35_5 << 32 | (unsigned long long)draft_kept;
                    reinterpret_cast<volatile unsigned long long*>(base_34 + (unsigned long long)(459776 + ((value_33_2 * 4 + row) * 16 + peer_rank) * 8 + 4) * 8)[0] = word_36_1;
                }
                unsigned long long lane_full = 0;
                unsigned long long lane_excl = 0;
                unsigned int lane_kept = 0;
                if (lane < 16) {
                    unsigned int typed_0_93 = s32[15];
                    int value_1_33 = (int)typed_0_93;
                    unsigned long long address_21 = own + (unsigned long long)(459776 + ((value_1_33 * 4 + row) * 16 + lane) * 8) * 8;
                    unsigned int value_2_35 = s32[14];
                    unsigned int expected_21 = value_2_35;
                    unsigned long long polled_21 = 0;
                    for (int _poll_52 = 0; _poll_52 < 1; _poll_52 += 0) {
                        unsigned long long word_60 = reinterpret_cast<volatile unsigned long long*>(address_21)[0];
                        polled_21 = word_60;
                        if ((unsigned int)(polled_21 >> 32) == expected_21) {
                            break;
                        }
                    }
                    unsigned int payload_22 = (unsigned int)polled_21;
                    unsigned int typed_3_21 = s32[15];
                    int value_5_18 = (int)typed_3_21;
                    unsigned long long address_6_16 = own + (unsigned long long)(459776 + ((value_5_18 * 4 + row) * 16 + lane) * 8 + 1) * 8;
                    unsigned int value_7_19 = s32[14];
                    unsigned int expected_8_16 = value_7_19;
                    unsigned long long polled_9_16 = 0;
                    for (int _poll_53 = 0; _poll_53 < 1; _poll_53 += 0) {
                        unsigned long long word_61 = reinterpret_cast<volatile unsigned long long*>(address_6_16)[0];
                        polled_9_16 = word_61;
                        if ((unsigned int)(polled_9_16 >> 32) == expected_8_16) {
                            break;
                        }
                    }
                    unsigned int payload_10_16 = (unsigned int)polled_9_16;
                    lane_full = (unsigned long long)payload_22 | (unsigned long long)payload_10_16 << 32;
                    unsigned int typed_27_16 = s32[15];
                    int value_28_9 = (int)typed_27_16;
                    unsigned long long address_29_8 = own + (unsigned long long)(459776 + ((value_28_9 * 4 + row) * 16 + lane) * 8 + 2) * 8;
                    unsigned int value_30_12 = s32[14];
                    unsigned int expected_31_8 = value_30_12;
                    unsigned long long polled_32_8 = 0;
                    for (int _poll_54 = 0; _poll_54 < 1; _poll_54 += 0) {
                        unsigned long long word_62 = reinterpret_cast<volatile unsigned long long*>(address_29_8)[0];
                        polled_32_8 = word_62;
                        if ((unsigned int)(polled_32_8 >> 32) == expected_31_8) {
                            break;
                        }
                    }
                    unsigned int payload_33_8 = (unsigned int)polled_32_8;
                    unsigned int typed_34_5 = s32[15];
                    int value_35_6 = (int)typed_34_5;
                    unsigned long long address_36 = own + (unsigned long long)(459776 + ((value_35_6 * 4 + row) * 16 + lane) * 8 + 3) * 8;
                    unsigned int value_37 = s32[14];
                    unsigned int expected_38 = value_37;
                    unsigned long long polled_39 = 0;
                    for (int _poll_55 = 0; _poll_55 < 1; _poll_55 += 0) {
                        unsigned long long word_63 = reinterpret_cast<volatile unsigned long long*>(address_36)[0];
                        polled_39 = word_63;
                        if ((unsigned int)(polled_39 >> 32) == expected_38) {
                            break;
                        }
                    }
                    unsigned int payload_40 = (unsigned int)polled_39;
                    lane_excl = (unsigned long long)payload_33_8 | (unsigned long long)payload_40 << 32;
                    unsigned int typed_41_8 = s32[15];
                    int value_42_3 = (int)typed_41_8;
                    unsigned long long address_43 = own + (unsigned long long)(459776 + ((value_42_3 * 4 + row) * 16 + lane) * 8 + 4) * 8;
                    unsigned int value_44_1 = s32[14];
                    unsigned int expected_45 = value_44_1;
                    unsigned long long polled_46 = 0;
                    for (int _poll_56 = 0; _poll_56 < 1; _poll_56 += 0) {
                        unsigned long long word_64 = reinterpret_cast<volatile unsigned long long*>(address_43)[0];
                        polled_46 = word_64;
                        if ((unsigned int)(polled_46 >> 32) == expected_45) {
                            break;
                        }
                    }
                    unsigned int payload_47 = (unsigned int)polled_46;
                    lane_kept = payload_47;
                }
                unsigned long long best_1 = lane_full;
                unsigned long long _shfl_xor_370 = __shfl_xor_sync(0xFFFFFFFF, best_1, 16);
                unsigned long long other_30_1 = _shfl_xor_370;
                best_1 = ((other_30_1 > best_1) ? other_30_1 : best_1);
                unsigned long long _shfl_xor_371 = __shfl_xor_sync(0xFFFFFFFF, best_1, 8);
                unsigned long long other_36_1 = _shfl_xor_371;
                best_1 = ((other_36_1 > best_1) ? other_36_1 : best_1);
                unsigned long long _shfl_xor_372 = __shfl_xor_sync(0xFFFFFFFF, best_1, 4);
                unsigned long long other_37_1 = _shfl_xor_372;
                best_1 = ((other_37_1 > best_1) ? other_37_1 : best_1);
                unsigned long long _shfl_xor_373 = __shfl_xor_sync(0xFFFFFFFF, best_1, 2);
                unsigned long long other_43_1 = _shfl_xor_373;
                best_1 = ((other_43_1 > best_1) ? other_43_1 : best_1);
                unsigned long long _shfl_xor_374 = __shfl_xor_sync(0xFFFFFFFF, best_1, 1);
                unsigned long long other_44_1 = _shfl_xor_374;
                best_1 = ((other_44_1 > best_1) ? other_44_1 : best_1);
                full_best = best_1;
                unsigned long long best_45 = lane_excl;
                unsigned long long _shfl_xor_375 = __shfl_xor_sync(0xFFFFFFFF, best_45, 16);
                unsigned long long other_46_1 = _shfl_xor_375;
                best_45 = ((other_46_1 > best_45) ? other_46_1 : best_45);
                unsigned long long _shfl_xor_376 = __shfl_xor_sync(0xFFFFFFFF, best_45, 8);
                unsigned long long other_47_1 = _shfl_xor_376;
                best_45 = ((other_47_1 > best_45) ? other_47_1 : best_45);
                unsigned long long _shfl_xor_377 = __shfl_xor_sync(0xFFFFFFFF, best_45, 4);
                unsigned long long other_48 = _shfl_xor_377;
                best_45 = ((other_48 > best_45) ? other_48 : best_45);
                unsigned long long _shfl_xor_378 = __shfl_xor_sync(0xFFFFFFFF, best_45, 2);
                unsigned long long other_49 = _shfl_xor_378;
                best_45 = ((other_49 > best_45) ? other_49 : best_45);
                unsigned long long _shfl_xor_379 = __shfl_xor_sync(0xFFFFFFFF, best_45, 1);
                unsigned long long other_50 = _shfl_xor_379;
                best_45 = ((other_50 > best_45) ? other_50 : best_45);
                excl_best = best_45;
                unsigned int best_51 = lane_kept;
                unsigned int _shfl_xor_380 = __shfl_xor_sync(0xFFFFFFFF, best_51, 16);
                unsigned int other_52 = _shfl_xor_380;
                best_51 = ((other_52 > best_51) ? other_52 : best_51);
                unsigned int _shfl_xor_381 = __shfl_xor_sync(0xFFFFFFFF, best_51, 8);
                unsigned int other_53 = _shfl_xor_381;
                best_51 = ((other_53 > best_51) ? other_53 : best_51);
                unsigned int _shfl_xor_382 = __shfl_xor_sync(0xFFFFFFFF, best_51, 4);
                unsigned int other_54 = _shfl_xor_382;
                best_51 = ((other_54 > best_51) ? other_54 : best_51);
                unsigned int _shfl_xor_383 = __shfl_xor_sync(0xFFFFFFFF, best_51, 2);
                unsigned int other_55 = _shfl_xor_383;
                best_51 = ((other_55 > best_51) ? other_55 : best_51);
                unsigned int _shfl_xor_384 = __shfl_xor_sync(0xFFFFFFFF, best_51, 1);
                unsigned int other_56 = _shfl_xor_384;
                best_51 = ((other_56 > best_51) ? other_56 : best_51);
                draft_kept = best_51;
            }
        }
        if (tid == 0) {
            int token_0_2 = (int)(262143 - ((unsigned int)full_best & 262143));
            int winner_full = token_0_2;
            int winner_excl = winner_full;
            if (has_draft != 0) {
                if (excl_best == 0) {
                    winner_excl = 0;
                    flags = flags | 2;
                } else {
                    int token_1_1 = (int)(262143 - ((unsigned int)excl_best & 262143));
                    winner_excl = token_1_1;
                }
            }
            int kept_count = 200064;
            float kept_mass = z_sum;
            if (path != 2) {
                kept_count = (int)(cut_count_above + cut_keep);
                kept_mass = (float)(cut_above + (unsigned long long)cut_keep * cut_weight);
            }
            int p_bits = 0;
            if (has_draft != 0 && draft_kept != 0) {
                float _fdiv_rn_0 = __fdiv_rn((float)draft_mass, kept_mass);
                p_bits = (int)__as_u32(_fdiv_rn_0);
            }
            if (tid == 0) {
                int base_index_1 = row * ((0) ? 48 : 8);
                RowStats[base_index_1] = argmax_1;
                RowStats[base_index_1 + 1] = winner_full;
                RowStats[base_index_1 + 2] = winner_excl;
                RowStats[base_index_1 + 3] = p_bits;
                RowStats[base_index_1 + 4] = kept_count;
                RowStats[base_index_1 + 5] = flags;
                RowStats[base_index_1 + 6] = 0;
                RowStats[base_index_1 + 7] = 0;
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        unsigned int _atomic_old_0;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
            : "=r"(_atomic_old_0) : "l"(State + 1), "r"(static_cast<uint32_t>(1)) : "memory");
        unsigned int arrived = _atomic_old_0;
        if (arrived == 3) {
            uint32_t _relaxed_ld_10;
            asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_relaxed_ld_10) : "l"(State + 0) : "memory");
            unsigned int next_launch = _relaxed_ld_10 + 1;
            if (next_launch == 4294967294u) {
                next_launch = 0;
            }
            State[1] = 0;
            State[0] = next_launch;
        }
    }
}

} // extern "C"

