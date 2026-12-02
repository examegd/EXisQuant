#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <stdint.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

using namespace nvcuda;

static double g_prof_ms[2] = {0.0, 0.0};
static long g_prof_calls[2] = {0, 0};

static void exiq_prof_report() {
    fprintf(stderr,
            "[exiq profile] prefill GEMM: %.0f ms (%ld calls), prefill attention: %.0f ms (%ld calls)\n",
            g_prof_ms[0], g_prof_calls[0], g_prof_ms[1], g_prof_calls[1]);
}

static bool exiq_prof_enabled() {
    static int on = -1;
    if (on < 0) {
        const char* e = getenv("EXIQ_PROFILE");
        on = (e != nullptr && e[0] != '\0' && e[0] != '0') ? 1 : 0;
        if (on) atexit(exiq_prof_report);
    }
    return on == 1;
}

struct ExiqProfScope {
    cudaEvent_t a, b;
    cudaStream_t st;
    int id;
    bool on;
    ExiqProfScope(int id_, cudaStream_t st_) : st(st_), id(id_), on(exiq_prof_enabled()) {
        if (on) {
            cudaEventCreate(&a);
            cudaEventCreate(&b);
            cudaEventRecord(a, st);
        }
    }
    ~ExiqProfScope() {
        if (on) {
            cudaEventRecord(b, st);
            cudaEventSynchronize(b);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, a, b);
            g_prof_ms[id] += ms;
            g_prof_calls[id] += 1;
            cudaEventDestroy(a);
            cudaEventDestroy(b);
        }
    }
};

#define BLOCK_SIZE 32
#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_sum(val);

    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : 0.0f;
    if (wid == 0) {
        val = warp_reduce_sum(val);
    }
    return val;
}
__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        float other = __shfl_down_sync(0xffffffff, val, offset);
        if (other > val) val = other;
    }
    return val;
}

__device__ __forceinline__ float block_reduce_max(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;
    val = warp_reduce_max(val);
    if (lane == 0) shared[wid] = val;
    __syncthreads();
    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : -1e20f;
    if (wid == 0) val = warp_reduce_max(val);
    return val;
}

__global__ void gemv_w4a16_fused_kernel(
    const half* __restrict__ scales_base,
    const uint8_t* __restrict__ weights_base,
    const float* __restrict__ x,
    float* __restrict__ y,
    const half* __restrict__ bias,
    float* __restrict__ residual_add,
    int rows,
    int cols
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
    int lane_id = threadIdx.x % WARP_SIZE;

    if (warp_id >= rows) return;

    int blocks_per_row = cols / BLOCK_SIZE;
    const half* row_scales = scales_base + warp_id * blocks_per_row;
    const uint4* row_weights_u4 = reinterpret_cast<const uint4*>(weights_base + (size_t)warp_id * blocks_per_row * 16);

    extern __shared__ float s_x[];
    if (cols == 2048) {
        int tid = threadIdx.x;
        float4* s_x_v = reinterpret_cast<float4*>(s_x);
        const float4* x_v = reinterpret_cast<const float4*>(x);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            s_x_v[tid + i * 128] = x_v[tid + i * 128];
        }
        __syncthreads();
    }

    float thread_sum = 0.0f;

    for (int b = lane_id; b < blocks_per_row; b += WARP_SIZE) {
        float scale = __half2float(row_scales[b]);
        uint4 w_vec = row_weights_u4[b];
        const float* x_ptr = (cols == 2048) ? (s_x + b * BLOCK_SIZE) : (x + b * BLOCK_SIZE);

        float block_acc = 0.0f;
        uint32_t w_regs[4] = { w_vec.x, w_vec.y, w_vec.z, w_vec.w };

        #pragma unroll
        for (int chunk = 0; chunk < 4; ++chunk) {
            uint32_t w = w_regs[chunk];
            const float* xp = x_ptr + chunk * 8;

            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint8_t byte = (w >> (i * 8)) & 0xFF;
                float q0 = (float)((int)(byte & 0x0F) - 8);
                float q1 = (float)((int)((byte >> 4) & 0x0F) - 8);

                block_acc += q0 * xp[i * 2];
                block_acc += q1 * xp[i * 2 + 1];
            }
        }

        thread_sum += block_acc * scale;
    }

    float row_total = warp_reduce_sum(thread_sum);

    if (lane_id == 0) {
        if (bias != nullptr) {
            row_total += __half2float(bias[warp_id]);
        }
        if (residual_add != nullptr) {
            residual_add[warp_id] += row_total;
        }
        if (y != nullptr) {
            y[warp_id] = row_total;
        }
    }
}

#define WMMA_M 16
#define WMMA_N 16
#define WMMA_K 16

__global__ void gemm_w4a16_wmma_kernel(
    const half* __restrict__ scales_base,
    const uint8_t* __restrict__ weights_base,
    const half* __restrict__ x_fp16,
    float* __restrict__ y_out,
    int M,
    int K,
    int N
) {
    int warp_id_global = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
    int warp_id_local = threadIdx.x / WARP_SIZE;
    int lane_id = threadIdx.x % WARP_SIZE;

    int total_n_tiles = (N + WMMA_N - 1) / WMMA_N;
    int tile_m_idx = warp_id_global / total_n_tiles;
    int tile_n_idx = warp_id_global % total_n_tiles;

    int m_start = tile_m_idx * WMMA_M;
    int n_start = tile_n_idx * WMMA_N;

    if (m_start >= M || n_start >= N) return;

    __shared__ half s_w[4][16][16];

    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    int blocks_per_row = K / BLOCK_SIZE;

    for (int k_step = 0; k_step < K; k_step += WMMA_K) {

        const half* a_ptr = x_fp16 + m_start * K + k_step;
        wmma::load_matrix_sync(a_frag, a_ptr, K);

        int row_in_tile = lane_id / 2;
        int col_half = (lane_id % 2) * 8;
        int global_row = n_start + row_in_tile;
        int global_k = k_step + col_half;

        if (global_row < N && global_k < K) {
            int b_idx = global_k / BLOCK_SIZE;
            int offset_in_block = global_k % BLOCK_SIZE;

            float scale = __half2float(scales_base[global_row * blocks_per_row + b_idx]);
            const uint8_t* w_ptr = weights_base + (size_t)global_row * blocks_per_row * 16 + b_idx * 16 + (offset_in_block / 2);

            uint32_t w4 = *reinterpret_cast<const uint32_t*>(w_ptr);

            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint8_t byte = (w4 >> (i * 8)) & 0xFF;
                float q0 = (float)((int)(byte & 0x0F) - 8) * scale;
                float q1 = (float)((int)((byte >> 4) & 0x0F) - 8) * scale;

                s_w[warp_id_local][row_in_tile][col_half + i * 2] = __float2half(q0);
                s_w[warp_id_local][row_in_tile][col_half + i * 2 + 1] = __float2half(q1);
            }
        }

        wmma::load_matrix_sync(b_frag, (half*)&s_w[warp_id_local][0][0], 16);

        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }

    if (m_start + 16 <= M && n_start + 16 <= N) {
        wmma::store_matrix_sync(y_out + m_start * N + n_start, c_frag, N, wmma::mem_row_major);
    } else {
        __shared__ float s_out[4][16][16];
        wmma::store_matrix_sync((float*)&s_out[warp_id_local][0][0], c_frag, 16, wmma::mem_row_major);
        for (int i = lane_id; i < 256; i += WARP_SIZE) {
            int r = i / 16;
            int c = i % 16;
            if (m_start + r < M && n_start + c < N) {
                y_out[(m_start + r) * N + (n_start + c)] = s_out[warp_id_local][r][c];
            }
        }
    }
}

template <int MT>
__global__ void gemm_w4a16_wmma_v2_kernel(
    const half* __restrict__ scales_base,
    const uint8_t* __restrict__ weights_base,
    const half* __restrict__ x_fp16,
    float* __restrict__ y_out,
    int M,
    int K,
    int N
) {
    const int warp_id_local = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int warp_id_global = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;

    const int total_n_tiles = (N + WMMA_N - 1) / WMMA_N;
    const int m_groups = (M + WMMA_M * MT - 1) / (WMMA_M * MT);
    if (warp_id_global >= total_n_tiles * m_groups) return;

    const int tile_n_idx = warp_id_global / m_groups;
    const int m_group = warp_id_global % m_groups;
    const int n_start = tile_n_idx * WMMA_N;
    const int m_base = m_group * MT * WMMA_M;

    __shared__ __align__(32) half s_w[4][2][16][16];
    __shared__ __align__(32) float s_out[4][16][16];

    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag[MT];
    #pragma unroll
    for (int i = 0; i < MT; ++i) wmma::fill_fragment(c_frag[i], 0.0f);

    const int blocks_per_row = K / BLOCK_SIZE;
    const int row_in_tile = lane_id / 2;
    const int h = lane_id % 2;
    const int global_row = n_start + row_in_tile;
    half* dst = &s_w[warp_id_local][h][row_in_tile][0];

    for (int b_idx = 0; b_idx < blocks_per_row; ++b_idx) {
        const int k0 = b_idx * BLOCK_SIZE;

        if (global_row < N) {
            const float scale = __half2float(scales_base[(size_t)global_row * blocks_per_row + b_idx]);
            const uint8_t* wp = weights_base + (size_t)global_row * blocks_per_row * 16 + (size_t)b_idx * 16 + h * 8;
            const uint32_t w0 = *reinterpret_cast<const uint32_t*>(wp);
            const uint32_t w1 = *reinterpret_cast<const uint32_t*>(wp + 4);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t b0 = (w0 >> (j * 8)) & 0xFF;
                const uint32_t b1 = (w1 >> (j * 8)) & 0xFF;
                dst[2 * j]         = __float2half((float)((int)(b0 & 0x0F) - 8) * scale);
                dst[2 * j + 1]     = __float2half((float)((int)(b0 >> 4) - 8) * scale);
                dst[8 + 2 * j]     = __float2half((float)((int)(b1 & 0x0F) - 8) * scale);
                dst[8 + 2 * j + 1] = __float2half((float)((int)(b1 >> 4) - 8) * scale);
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 16; ++j) dst[j] = __float2half(0.0f);
        }
        __syncwarp();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            wmma::load_matrix_sync(b_frag, &s_w[warp_id_local][ks][0][0], 16);
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int m_start = m_base + mt * WMMA_M;
                if (m_start < M) {
                    wmma::load_matrix_sync(a_frag, x_fp16 + (size_t)m_start * K + k0 + ks * 16, K);
                    wmma::mma_sync(c_frag[mt], a_frag, b_frag, c_frag[mt]);
                }
            }
        }
        __syncwarp();
    }

    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int m_start = m_base + mt * WMMA_M;
        if (m_start >= M) continue;
        if (m_start + 16 <= M && n_start + 16 <= N) {
            wmma::store_matrix_sync(y_out + (size_t)m_start * N + n_start, c_frag[mt], N, wmma::mem_row_major);
        } else {
            wmma::store_matrix_sync((float*)&s_out[warp_id_local][0][0], c_frag[mt], 16, wmma::mem_row_major);
            __syncwarp();
            for (int i = lane_id; i < 256; i += WARP_SIZE) {
                const int r = i / 16;
                const int c = i % 16;
                if (m_start + r < M && n_start + c < N) {
                    y_out[(size_t)(m_start + r) * N + (n_start + c)] = s_out[warp_id_local][r][c];
                }
            }
            __syncwarp();
        }
    }
}

__global__ void __launch_bounds__(256) gemm_w4a16_wmma_v3_kernel(
    const half* __restrict__ scales_base,
    const uint8_t* __restrict__ weights_base,
    const half* __restrict__ x_fp16,
    float* __restrict__ y_out,
    int M,
    int K,
    int N
) {
    constexpr int NW = 8;
    constexpr int MT = 8;
    constexpr int A_LD = 40;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int m_groups = (M + MT * WMMA_M - 1) / (MT * WMMA_M);
    const int n_group = blockIdx.x / m_groups;
    const int m_group = blockIdx.x % m_groups;
    const int m_base = m_group * MT * WMMA_M;
    const int n_start = (n_group * NW + warp) * WMMA_N;
    const bool warp_active = n_start < N;

    __shared__ __align__(32) half  s_a[MT * WMMA_M][A_LD];
    __shared__ __align__(32) half  s_w[NW][2][16][16];
    __shared__ __align__(32) float s_out[NW][16][16];

    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag[MT];
    #pragma unroll
    for (int i = 0; i < MT; ++i) wmma::fill_fragment(c_frag[i], 0.0f);

    const int blocks_per_row = K / BLOCK_SIZE;
    const int row_in_tile = lane / 2;
    const int h = lane % 2;
    const int global_row = n_start + row_in_tile;
    half* dst = &s_w[warp][h][row_in_tile][0];

    const int a_row = tid >> 1;
    const int a_half = tid & 1;

    for (int b_idx = 0; b_idx < blocks_per_row; ++b_idx) {
        const int k0 = b_idx * BLOCK_SIZE;

        {
            uint4 v0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 v1 = make_uint4(0u, 0u, 0u, 0u);
            const int m = m_base + a_row;
            if (m < M) {
                const uint4* src = reinterpret_cast<const uint4*>(x_fp16 + (size_t)m * K + k0 + a_half * 16);
                v0 = src[0];
                v1 = src[1];
            }
            uint4* d4 = reinterpret_cast<uint4*>(&s_a[a_row][a_half * 16]);
            d4[0] = v0;
            d4[1] = v1;
        }

        if (warp_active) {
            if (global_row < N) {
                const float scale = __half2float(scales_base[(size_t)global_row * blocks_per_row + b_idx]);
                const uint8_t* wp = weights_base + (size_t)global_row * blocks_per_row * 16 + (size_t)b_idx * 16 + h * 8;
                const uint32_t w0 = *reinterpret_cast<const uint32_t*>(wp);
                const uint32_t w1 = *reinterpret_cast<const uint32_t*>(wp + 4);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t b0 = (w0 >> (j * 8)) & 0xFF;
                    const uint32_t b1 = (w1 >> (j * 8)) & 0xFF;
                    dst[2 * j]         = __float2half((float)((int)(b0 & 0x0F) - 8) * scale);
                    dst[2 * j + 1]     = __float2half((float)((int)(b0 >> 4) - 8) * scale);
                    dst[8 + 2 * j]     = __float2half((float)((int)(b1 & 0x0F) - 8) * scale);
                    dst[8 + 2 * j + 1] = __float2half((float)((int)(b1 >> 4) - 8) * scale);
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 16; ++j) dst[j] = __float2half(0.0f);
            }
        }
        __syncthreads();

        if (warp_active) {
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                wmma::load_matrix_sync(b_frag, &s_w[warp][ks][0][0], 16);
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    wmma::load_matrix_sync(a_frag, &s_a[mt * 16][ks * 16], A_LD);
                    wmma::mma_sync(c_frag[mt], a_frag, b_frag, c_frag[mt]);
                }
            }
        }
        __syncthreads();
    }

    if (warp_active) {
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int m_start = m_base + mt * WMMA_M;
            if (m_start >= M) continue;
            if (m_start + 16 <= M && n_start + 16 <= N) {
                wmma::store_matrix_sync(y_out + (size_t)m_start * N + n_start, c_frag[mt], N, wmma::mem_row_major);
            } else {
                wmma::store_matrix_sync((float*)&s_out[warp][0][0], c_frag[mt], 16, wmma::mem_row_major);
                __syncwarp();
                for (int i = lane; i < 256; i += WARP_SIZE) {
                    const int r = i / 16;
                    const int c = i % 16;
                    if (m_start + r < M && n_start + c < N) {
                        y_out[(size_t)(m_start + r) * N + (n_start + c)] = s_out[warp][r][c];
                    }
                }
                __syncwarp();
            }
        }
    }
}

__global__ void gemv_fused_swiglu_split_kernel(
    const half* __restrict__ gate_scales,
    const uint8_t* __restrict__ gate_weights,
    const half* __restrict__ up_scales,
    const uint8_t* __restrict__ up_weights,
    const float* __restrict__ x,
    float* __restrict__ act_out,
    int hidden_dim,
    int dim
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
    int lane_id = threadIdx.x % WARP_SIZE;

    if (warp_id >= hidden_dim) return;

    int blocks_per_row = dim / BLOCK_SIZE;

    const half* g_scales = gate_scales + warp_id * blocks_per_row;
    const uint4* g_weights_u4 = reinterpret_cast<const uint4*>(gate_weights + (size_t)warp_id * blocks_per_row * 16);

    const half* u_scales = up_scales + warp_id * blocks_per_row;
    const uint4* u_weights_u4 = reinterpret_cast<const uint4*>(up_weights + (size_t)warp_id * blocks_per_row * 16);

    extern __shared__ float s_x_swiglu[];
    if (dim == 2048) {
        int tid = threadIdx.x;
        float4* s_x_v = reinterpret_cast<float4*>(s_x_swiglu);
        const float4* x_v = reinterpret_cast<const float4*>(x);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            s_x_v[tid + i * 128] = x_v[tid + i * 128];
        }
        __syncthreads();
    }

    float g_sum = 0.0f;
    float u_sum = 0.0f;

    for (int b = lane_id; b < blocks_per_row; b += WARP_SIZE) {
        const float* x_ptr = (dim == 2048) ? (s_x_swiglu + b * BLOCK_SIZE) : (x + b * BLOCK_SIZE);

        float g_scale = __half2float(g_scales[b]);
        uint4 g_vec = g_weights_u4[b];
        uint32_t gw[4] = { g_vec.x, g_vec.y, g_vec.z, g_vec.w };

        float u_scale = __half2float(u_scales[b]);
        uint4 u_vec = u_weights_u4[b];
        uint32_t uw[4] = { u_vec.x, u_vec.y, u_vec.z, u_vec.w };

        float g_acc = 0.0f;
        float u_acc = 0.0f;

        #pragma unroll
        for (int chunk = 0; chunk < 4; ++chunk) {
            uint32_t g_reg = gw[chunk];
            uint32_t u_reg = uw[chunk];
            const float* xp = x_ptr + chunk * 8;

            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float x0 = xp[i * 2];
                float x1 = xp[i * 2 + 1];

                uint8_t g_byte = (g_reg >> (i * 8)) & 0xFF;
                g_acc += (float)((int)(g_byte & 0x0F) - 8) * x0 + (float)((int)((g_byte >> 4) & 0x0F) - 8) * x1;

                uint8_t u_byte = (u_reg >> (i * 8)) & 0xFF;
                u_acc += (float)((int)(u_byte & 0x0F) - 8) * x0 + (float)((int)((u_byte >> 4) & 0x0F) - 8) * x1;
            }
        }

        g_sum += g_acc * g_scale;
        u_sum += u_acc * u_scale;
    }

    float g_total = warp_reduce_sum(g_sum);
    float u_total = warp_reduce_sum(u_sum);

    if (lane_id == 0) {
        float silu = g_total / (1.0f + expf(-g_total));
        act_out[warp_id] = silu * u_total;
    }
}

__global__ void rmsnorm_gpu_kernel(
    float* __restrict__ out,
    const float* __restrict__ x,
    const half* __restrict__ weight,
    int size,
    float eps
) {
    int tid = threadIdx.x;
    float sum_sq = 0.0f;

    for (int i = tid; i < size; i += blockDim.x) {
        float val = x[i];
        sum_sq += val * val;
    }

    sum_sq = block_reduce_sum(sum_sq);

    __shared__ float s_inv_std;
    if (tid == 0) {
        s_inv_std = rsqrtf(sum_sq / (float)size + eps);
    }
    __syncthreads();

    float inv_std = s_inv_std;
    for (int i = tid; i < size; i += blockDim.x) {
        out[i] = x[i] * inv_std * __half2float(weight[i]);
    }
}

__global__ void rope_gpu_kernel(
    float* __restrict__ q,
    float* __restrict__ k,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int pos,
    float rope_theta
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int half = head_dim / 2;
    int total_pairs = (n_heads + n_kv_heads) * half;

    if (tid >= total_pairs) return;

    bool is_q = tid < (n_heads * half);
    int pair_idx = is_q ? tid : (tid - n_heads * half);
    int h = pair_idx / half;
    int i = pair_idx % half;

    float freq = 1.0f / powf(rope_theta, (float)(2 * i) / (float)head_dim);
    float val = (float)pos * freq;
    float sin_val = sinf(val);
    float cos_val = cosf(val);

    float* target_head = is_q ? (q + h * head_dim) : (k + h * head_dim);
    float v0 = target_head[i];
    float v1 = target_head[i + half];

    target_head[i] = v0 * cos_val - v1 * sin_val;
    target_head[i + half] = v0 * sin_val + v1 * cos_val;
}

__global__ void kv_store_gpu_kernel(
    half* __restrict__ k_cache,
    half* __restrict__ v_cache,
    const float* __restrict__ k,
    const float* __restrict__ v,
    int n_kv_heads,
    int head_dim,
    int max_seq_len,
    int pos
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = n_kv_heads * head_dim;

    if (tid >= total_elements) return;

    int kv_h = tid / head_dim;
    int d = tid % head_dim;

    int offset = kv_h * (max_seq_len * head_dim) + pos * head_dim + d;
    k_cache[offset] = __float2half(k[tid]);
    v_cache[offset] = __float2half(v[tid]);
}

__global__ void attention_decode_gpu_kernel(
    float* __restrict__ out,
    const float* __restrict__ q,
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int max_seq_len,
    int pos,
    float sqrt_head_dim
) {
    int h = blockIdx.x;
    int tid = threadIdx.x;
    int warp_id = tid / WARP_SIZE;
    int lane_id = tid % WARP_SIZE;
    int num_warps = blockDim.x / WARP_SIZE;

    int kv_mul = n_heads / n_kv_heads;
    int kv_h = h / kv_mul;
    int kv_base = kv_h * (max_seq_len * head_dim);

    extern __shared__ float s_scores[];
    __shared__ float s_max_val;
    __shared__ float s_sum_exp;

    float inv_sqrt_head_dim = 1.0f / sqrt_head_dim;
    int floats_per_thread = head_dim / WARP_SIZE;

    float q_reg[4];
    const float* q_ptr = q + h * head_dim + lane_id * floats_per_thread;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        q_reg[i] = (i < floats_per_thread) ? q_ptr[i] : 0.0f;
    }

    for (int p = warp_id; p <= pos; p += num_warps) {
        const half* k_ptr = k_cache + kv_base + p * head_dim + lane_id * floats_per_thread;

        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (i < floats_per_thread) {
                dot += q_reg[i] * __half2float(k_ptr[i]);
            }
        }
        dot = warp_reduce_sum(dot);

        if (lane_id == 0) {
            s_scores[p] = dot * inv_sqrt_head_dim;
        }
    }
    __syncthreads();

    float local_max = -1e20f;
    for (int p = tid; p <= pos; p += blockDim.x) {
        if (s_scores[p] > local_max) local_max = s_scores[p];
    }
    local_max = block_reduce_max(local_max);
    if (tid == 0) s_max_val = local_max;
    __syncthreads();

    float local_sum = 0.0f;
    float max_val = s_max_val;
    for (int p = tid; p <= pos; p += blockDim.x) {
        float exp_val = expf(s_scores[p] - max_val);
        s_scores[p] = exp_val;
        local_sum += exp_val;
    }
    local_sum = block_reduce_sum(local_sum);
    if (tid == 0) s_sum_exp = local_sum;
    __syncthreads();

    float inv_sum = 1.0f / s_sum_exp;
    for (int p = tid; p <= pos; p += blockDim.x) {
        s_scores[p] *= inv_sum;
    }
    __syncthreads();

    if (tid < head_dim) {
        float out_val = 0.0f;
        #pragma unroll 4
        for (int p = 0; p <= pos; ++p) {
            out_val += s_scores[p] * __half2float(v_cache[kv_base + p * head_dim + tid]);
        }
        out[h * head_dim + tid] = out_val;
    }
}

#define ATTN_THREADS    128
#define ATTN_NW         (ATTN_THREADS / 32)
#define ATTN_MAX_SPLITS 64
#define ATTN_MIN_CHUNK  64

template<int FPT>
__device__ __forceinline__ void load_half_vec(const half* __restrict__ p, float* out) {
    if (FPT == 2) {
        float2 f = __half22float2(*reinterpret_cast<const half2*>(p));
        out[0] = f.x; out[1] = f.y;
    } else if (FPT == 4) {
        uint2 u = *reinterpret_cast<const uint2*>(p);
        float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
        float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
        out[0] = a.x; out[1] = a.y; out[2] = b.x; out[3] = b.y;
    } else {
        #pragma unroll
        for (int i = 0; i < FPT; ++i) out[i] = __half2float(p[i]);
    }
}

template<int FPT>
__global__ void attn_split_kernel(
    float* __restrict__ part_o,
    float* __restrict__ part_ml,
    const float* __restrict__ q,
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
    int n_heads, int n_kv_heads, int max_seq_len,
    int pos, int chunk, float inv_scale
) {
    constexpr int HD = FPT * 32;
    const int h     = blockIdx.x;
    const int split = blockIdx.y;
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;

    const int p0  = split * chunk;
    const int p1  = min(p0 + chunk, pos + 1);
    const int len = p1 - p0;
    if (len <= 0) return;

    const int kv_h = h / (n_heads / n_kv_heads);
    const size_t kv_base = (size_t)kv_h * max_seq_len * HD;
    const half* kb = k_cache + kv_base;
    const half* vb = v_cache + kv_base;

    extern __shared__ float s_scores[];
    __shared__ float s_red[ATTN_NW];
    __shared__ float s_acc[ATTN_NW][HD];

    float qf[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int j = 0; j < FPT; ++j) qf[j] = q[h * HD + lane * FPT + j] * inv_scale;

    #pragma unroll 4
    for (int i = warp; i < len; i += ATTN_NW) {
        float kv[4];
        load_half_vec<FPT>(kb + (size_t)(p0 + i) * HD + lane * FPT, kv);
        float dot = 0.f;
        #pragma unroll
        for (int j = 0; j < FPT; ++j) dot += qf[j] * kv[j];
        dot = warp_reduce_sum(dot);
        if (lane == 0) s_scores[i] = dot;
    }
    __syncthreads();

    float m = -1e30f;
    for (int i = tid; i < len; i += ATTN_THREADS) m = fmaxf(m, s_scores[i]);
    m = warp_reduce_max(m);
    if (lane == 0) s_red[warp] = m;
    __syncthreads();
    float bm = s_red[0];
    #pragma unroll
    for (int w = 1; w < ATTN_NW; ++w) bm = fmaxf(bm, s_red[w]);
    __syncthreads();

    float ls = 0.f;
    for (int i = tid; i < len; i += ATTN_THREADS) {
        float e = expf(s_scores[i] - bm);
        s_scores[i] = e;
        ls += e;
    }
    ls = warp_reduce_sum(ls);
    if (lane == 0) s_red[warp] = ls;
    __syncthreads();
    float bl = 0.f;
    #pragma unroll
    for (int w = 0; w < ATTN_NW; ++w) bl += s_red[w];

    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll 4
    for (int i = warp; i < len; i += ATTN_NW) {
        const float w = s_scores[i];
        float vv[4];
        load_half_vec<FPT>(vb + (size_t)(p0 + i) * HD + lane * FPT, vv);
        #pragma unroll
        for (int j = 0; j < FPT; ++j) acc[j] += w * vv[j];
    }
    #pragma unroll
    for (int j = 0; j < FPT; ++j) s_acc[warp][lane * FPT + j] = acc[j];
    __syncthreads();

    const size_t slot = (size_t)h * ATTN_MAX_SPLITS + split;
    for (int d = tid; d < HD; d += ATTN_THREADS) {
        float o = 0.f;
        #pragma unroll
        for (int w = 0; w < ATTN_NW; ++w) o += s_acc[w][d];
        part_o[slot * HD + d] = o;
    }
    if (tid == 0) {
        part_ml[slot * 2 + 0] = bm;
        part_ml[slot * 2 + 1] = bl;
    }
}

__global__ void attn_combine_kernel(
    float* __restrict__ out,
    const float* __restrict__ part_o,
    const float* __restrict__ part_ml,
    int head_dim, int n_splits
) {
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    const size_t base = (size_t)h * ATTN_MAX_SPLITS;

    float m = -1e30f;
    for (int s = 0; s < n_splits; ++s) m = fmaxf(m, part_ml[(base + s) * 2]);

    float l = 0.f, o = 0.f;
    for (int s = 0; s < n_splits; ++s) {
        const float w = expf(part_ml[(base + s) * 2] - m);
        l += part_ml[(base + s) * 2 + 1] * w;
        o += part_o[(base + s) * head_dim + d] * w;
    }
    out[h * head_dim + d] = o / l;
}

__global__ void f32_to_f16_kernel(half* __restrict__ dst, const float* __restrict__ src, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        dst[idx] = __float2half(src[idx]);
    }
}
__device__ __forceinline__ float warp_reduce_max_abs_xor(float v) {
    v = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, off));
    }
    return v;
}

__global__ void quantize_x_q8_kernel(
    const float* __restrict__ x,
    int8_t* __restrict__ xq,
    float2* __restrict__ xmeta,
    int n_blocks
) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= n_blocks) return;

    float v = x[warp * 32 + lane];
    float amax = warp_reduce_max_abs_xor(v);
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    int q = __float2int_rn(v * inv);
    q = max(-127, min(127, q));

    xq[warp * 32 + (lane & 1) * 16 + (lane >> 1)] = (int8_t)q;

    int s = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_xor_sync(0xffffffff, s, off);
    }
    if (lane == 0) {
        xmeta[warp] = make_float2(amax / 127.0f, (float)s);
    }
}

__global__ void gemv_q4_dp4a_kernel(
    const half* __restrict__ scales_base,
    const uint8_t* __restrict__ weights_base,
    const int8_t* __restrict__ xq,
    const float2* __restrict__ xmeta,
    float* __restrict__ y,
    const half* __restrict__ bias,
    float* __restrict__ residual_add,
    int rows,
    int cols
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= rows) return;

    int nb = cols >> 5;
    const half* row_scales = scales_base + (size_t)warp_id * nb;
    const uint4* row_w = reinterpret_cast<const uint4*>(weights_base + (size_t)warp_id * nb * 16);
    const int4* xq4 = reinterpret_cast<const int4*>(xq);

    float sum = 0.0f;
    #pragma unroll 2
    for (int b = lane; b < nb; b += 32) {
        uint4 w = row_w[b];
        int4 xe = xq4[b * 2];
        int4 xo = xq4[b * 2 + 1];
        float2 m = xmeta[b];

        int acc = 0;
        acc = __dp4a((int)(w.x & 0x0F0F0F0Fu), xe.x, acc);
        acc = __dp4a((int)((w.x >> 4) & 0x0F0F0F0Fu), xo.x, acc);
        acc = __dp4a((int)(w.y & 0x0F0F0F0Fu), xe.y, acc);
        acc = __dp4a((int)((w.y >> 4) & 0x0F0F0F0Fu), xo.y, acc);
        acc = __dp4a((int)(w.z & 0x0F0F0F0Fu), xe.z, acc);
        acc = __dp4a((int)((w.z >> 4) & 0x0F0F0F0Fu), xo.z, acc);
        acc = __dp4a((int)(w.w & 0x0F0F0F0Fu), xe.w, acc);
        acc = __dp4a((int)((w.w >> 4) & 0x0F0F0F0Fu), xo.w, acc);

        sum += __half2float(row_scales[b]) * m.x * ((float)acc - 8.0f * m.y);
    }

    float row_total = warp_reduce_sum(sum);

    if (lane == 0) {
        if (bias != nullptr) row_total += __half2float(bias[warp_id]);
        if (residual_add != nullptr) residual_add[warp_id] += row_total;
        if (y != nullptr) y[warp_id] = row_total;
    }
}

__global__ void swiglu_dp4a_kernel(
    const half* __restrict__ gate_scales,
    const uint8_t* __restrict__ gate_weights,
    const half* __restrict__ up_scales,
    const uint8_t* __restrict__ up_weights,
    const int8_t* __restrict__ xq,
    const float2* __restrict__ xmeta,
    float* __restrict__ act_out,
    int hidden_dim,
    int dim
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= hidden_dim) return;

    int nb = dim >> 5;
    const half* g_sc = gate_scales + (size_t)warp_id * nb;
    const half* u_sc = up_scales + (size_t)warp_id * nb;
    const uint4* g_w = reinterpret_cast<const uint4*>(gate_weights + (size_t)warp_id * nb * 16);
    const uint4* u_w = reinterpret_cast<const uint4*>(up_weights + (size_t)warp_id * nb * 16);
    const int4* xq4 = reinterpret_cast<const int4*>(xq);

    float g_sum = 0.0f;
    float u_sum = 0.0f;
    #pragma unroll 2
    for (int b = lane; b < nb; b += 32) {
        uint4 gw = g_w[b];
        uint4 uw = u_w[b];
        int4 xe = xq4[b * 2];
        int4 xo = xq4[b * 2 + 1];
        float2 m = xmeta[b];

        int ga = 0;
        int ua = 0;
        ga = __dp4a((int)(gw.x & 0x0F0F0F0Fu), xe.x, ga);  ua = __dp4a((int)(uw.x & 0x0F0F0F0Fu), xe.x, ua);
        ga = __dp4a((int)((gw.x >> 4) & 0x0F0F0F0Fu), xo.x, ga);  ua = __dp4a((int)((uw.x >> 4) & 0x0F0F0F0Fu), xo.x, ua);
        ga = __dp4a((int)(gw.y & 0x0F0F0F0Fu), xe.y, ga);  ua = __dp4a((int)(uw.y & 0x0F0F0F0Fu), xe.y, ua);
        ga = __dp4a((int)((gw.y >> 4) & 0x0F0F0F0Fu), xo.y, ga);  ua = __dp4a((int)((uw.y >> 4) & 0x0F0F0F0Fu), xo.y, ua);
        ga = __dp4a((int)(gw.z & 0x0F0F0F0Fu), xe.z, ga);  ua = __dp4a((int)(uw.z & 0x0F0F0F0Fu), xe.z, ua);
        ga = __dp4a((int)((gw.z >> 4) & 0x0F0F0F0Fu), xo.z, ga);  ua = __dp4a((int)((uw.z >> 4) & 0x0F0F0F0Fu), xo.z, ua);
        ga = __dp4a((int)(gw.w & 0x0F0F0F0Fu), xe.w, ga);  ua = __dp4a((int)(uw.w & 0x0F0F0F0Fu), xe.w, ua);
        ga = __dp4a((int)((gw.w >> 4) & 0x0F0F0F0Fu), xo.w, ga);  ua = __dp4a((int)((uw.w >> 4) & 0x0F0F0F0Fu), xo.w, ua);

        g_sum += __half2float(g_sc[b]) * m.x * ((float)ga - 8.0f * m.y);
        u_sum += __half2float(u_sc[b]) * m.x * ((float)ua - 8.0f * m.y);
    }

    float g_total = warp_reduce_sum(g_sum);
    float u_total = warp_reduce_sum(u_sum);

    if (lane == 0) {
        float silu = g_total / (1.0f + expf(-g_total));
        act_out[warp_id] = silu * u_total;
    }
}
extern "C" {

bool cuda_check_available() {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    return (err == cudaSuccess && count > 0);
}

void cuda_get_gpu_name(char* name_buf, int max_len) {
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
        strncpy(name_buf, prop.name, max_len - 1);
        name_buf[max_len - 1] = '\0';
    } else {
        name_buf[0] = '\0';
    }
}

void cuda_warmup() {
    cudaFree(0);
}

void cuda_matvec_q4_fused(
    const void* d_scales,
    const void* d_weights,
    const float* d_x,
    float* d_y,
    const void* d_bias_fp16,
    float* d_residual_add,
    int rows,
    int cols,
    cudaStream_t stream
) {
    int threads_per_block = 128;
    int warps_per_block = threads_per_block / WARP_SIZE;
    int total_blocks = (rows + warps_per_block - 1) / warps_per_block;

    size_t shmem = (cols == 2048) ? (2048 * sizeof(float)) : 0;
    gemv_w4a16_fused_kernel<<<total_blocks, threads_per_block, shmem, stream>>>(
        (const half*)d_scales,
        (const uint8_t*)d_weights,
        d_x,
        d_y,
        (const half*)d_bias_fp16,
        d_residual_add,
        rows,
        cols
    );
}

void cuda_swiglu_gemv(
    const void* d_gate_scales,
    const void* d_gate_weights,
    const void* d_up_scales,
    const void* d_up_weights,
    const float* d_x,
    float* d_act_out,
    int hidden_dim,
    int dim,
    cudaStream_t stream
) {
    int threads_per_block = 128;
    int warps_per_block = threads_per_block / WARP_SIZE;
    int total_blocks = (hidden_dim + warps_per_block - 1) / warps_per_block;

    size_t shmem_swiglu = (dim == 2048) ? (2048 * sizeof(float)) : 0;
    gemv_fused_swiglu_split_kernel<<<total_blocks, threads_per_block, shmem_swiglu, stream>>>(
        (const half*)d_gate_scales,
        (const uint8_t*)d_gate_weights,
        (const half*)d_up_scales,
        (const uint8_t*)d_up_weights,
        d_x,
        d_act_out,
        hidden_dim,
        dim
    );
}

void cuda_rmsnorm(
    float* d_out,
    const float* d_x,
    const void* d_weight_fp16,
    int size,
    float eps,
    cudaStream_t stream
) {
    rmsnorm_gpu_kernel<<<1, 256, 0, stream>>>(d_out, d_x, (const half*)d_weight_fp16, size, eps);
}

void cuda_rope(
    float* d_q,
    float* d_k,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int pos,
    float rope_theta,
    cudaStream_t stream
) {
    int half = head_dim / 2;
    int total_pairs = (n_heads + n_kv_heads) * half;
    int threads = 128;
    int blocks = (total_pairs + threads - 1) / threads;
    rope_gpu_kernel<<<blocks, threads, 0, stream>>>(d_q, d_k, n_heads, n_kv_heads, head_dim, pos, rope_theta);
}

void cuda_kv_store(
    void* d_k_cache,
    void* d_v_cache,
    const float* d_k,
    const float* d_v,
    int n_kv_heads,
    int head_dim,
    int max_seq_len,
    int pos,
    cudaStream_t stream
) {
    int total_elements = n_kv_heads * head_dim;
    int threads = 128;
    int blocks = (total_elements + threads - 1) / threads;
    kv_store_gpu_kernel<<<blocks, threads, 0, stream>>>(
        (half*)d_k_cache,
        (half*)d_v_cache,
        d_k,
        d_v,
        n_kv_heads,
        head_dim,
        max_seq_len,
        pos
    );
}

static void kcheck(const char* name) {
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        static int printed = 0;
        if (printed++ < 8) fprintf(stderr, "[CUDA] %s: %s\n", name, cudaGetErrorString(e));
    }
}

static float*  g_attn_scratch = nullptr;
static size_t  g_attn_scratch_floats = 0;

static bool attn_ensure_scratch(size_t floats) {
    if (floats <= g_attn_scratch_floats) return true;
    if (g_attn_scratch) cudaFree(g_attn_scratch);
    g_attn_scratch = nullptr;
    g_attn_scratch_floats = 0;
    if (cudaMalloc((void**)&g_attn_scratch, floats * sizeof(float)) != cudaSuccess) {
        cudaGetLastError();
        g_attn_scratch = nullptr;
        return false;
    }
    g_attn_scratch_floats = floats;
    return true;
}

void cuda_attention_decode(
    float* d_out,
    const float* d_q,
    const void* d_k_cache,
    const void* d_v_cache,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int max_seq_len,
    int pos,
    float sqrt_head_dim,
    cudaStream_t stream
) {

    if ((head_dim == 64 || head_dim == 128) && n_kv_heads > 0 && (n_heads % n_kv_heads) == 0) {
        const int len = pos + 1;
        int n_splits = (len + ATTN_MIN_CHUNK - 1) / ATTN_MIN_CHUNK;
        if (n_splits > ATTN_MAX_SPLITS) n_splits = ATTN_MAX_SPLITS;
        if (n_splits < 1) n_splits = 1;
        const int chunk = (len + n_splits - 1) / n_splits;
        n_splits = (len + chunk - 1) / chunk;

        const size_t need = (size_t)n_heads * ATTN_MAX_SPLITS * (size_t)(head_dim + 2);
        if (attn_ensure_scratch(need)) {
            float* part_o  = g_attn_scratch;
            float* part_ml = g_attn_scratch + (size_t)n_heads * ATTN_MAX_SPLITS * head_dim;
            const float inv_scale = 1.0f / sqrt_head_dim;
            const size_t smem = (size_t)chunk * sizeof(float);
            dim3 grid(n_heads, n_splits);

            if (head_dim == 64) {
                attn_split_kernel<2><<<grid, ATTN_THREADS, smem, stream>>>(
                    part_o, part_ml, d_q, (const half*)d_k_cache, (const half*)d_v_cache,
                    n_heads, n_kv_heads, max_seq_len, pos, chunk, inv_scale);
            } else {
                attn_split_kernel<4><<<grid, ATTN_THREADS, smem, stream>>>(
                    part_o, part_ml, d_q, (const half*)d_k_cache, (const half*)d_v_cache,
                    n_heads, n_kv_heads, max_seq_len, pos, chunk, inv_scale);
            }
            attn_combine_kernel<<<n_heads, head_dim, 0, stream>>>(
                d_out, part_o, part_ml, head_dim, n_splits);
            kcheck("attention split-kv");
            return;
        }
    }

    size_t shared_mem = (pos + 1) * sizeof(float);
    if (shared_mem > 48 * 1024) {
        static int warned = 0;
        if (warned++ == 0) fprintf(stderr, "[CUDA] attention fallback: pos=%d does not fit in 48 KB shared memory\n", pos);
    }
    attention_decode_gpu_kernel<<<n_heads, head_dim, shared_mem, stream>>>(
        d_out,
        d_q,
        (const half*)d_k_cache,
        (const half*)d_v_cache,
        n_heads,
        n_kv_heads,
        head_dim,
        max_seq_len,
        pos,
        sqrt_head_dim
    );
    kcheck("attention fallback");
}

void* cuda_malloc_device(size_t bytes) {
    void* ptr = nullptr;
    cudaMalloc(&ptr, bytes);
    return ptr;
}

void cuda_free_device(void* ptr) {
    if (ptr) cudaFree(ptr);
}

void cuda_memcpy_h2d(void* dst, const void* src, size_t bytes) {
    cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice);
}

void cuda_memcpy_d2h(void* dst, const void* src, size_t bytes) {
    cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost);
}

void cuda_device_sync() {
    cudaDeviceSynchronize();
}
void cuda_gemm_w4a16_wmma(
        const void* d_scales,
        const void* d_weights,
        const void* d_x_fp16,
        float* d_y_out,
        int M,
        int K,
        int N,
        cudaStream_t stream
    ) {
        ExiqProfScope _prof(0, stream);

        static int mode = -1;
        if (mode < 0) {
            const char* e = getenv("EXIQ_GEMM");
            mode = 0;
            if (e != nullptr && e[0] == 'o') mode = 2;
            else if (e != nullptr && e[0] == 'v' && e[1] == '2') mode = 1;
        }
        const bool use_old = (mode == 2);

        if (use_old || (K % BLOCK_SIZE) != 0) {
            int warps_m = (M + WMMA_M - 1) / WMMA_M;
            int warps_n = (N + WMMA_N - 1) / WMMA_N;
            int total_warps = warps_m * warps_n;
            int threads_per_block = 128;
            int warps_per_block = 4;
            int total_blocks = (total_warps + warps_per_block - 1) / warps_per_block;
            gemm_w4a16_wmma_kernel<<<total_blocks, threads_per_block, 0, stream>>>(
                (const half*)d_scales, (const uint8_t*)d_weights, (const half*)d_x_fp16, d_y_out, M, K, N);
            return;
        }

        if (mode == 0 && M > 4 * WMMA_M) {
            const int m_groups3 = (M + 127) / 128;
            const int n_groups3 = (N + 127) / 128;
            gemm_w4a16_wmma_v3_kernel<<<m_groups3 * n_groups3, 256, 0, stream>>>(
                (const half*)d_scales, (const uint8_t*)d_weights, (const half*)d_x_fp16, d_y_out, M, K, N);
            return;
        }

        const int tiles_m = (M + WMMA_M - 1) / WMMA_M;
        const int mt = tiles_m > 4 ? 8 : (tiles_m > 2 ? 4 : (tiles_m > 1 ? 2 : 1));
        const int n_tiles = (N + WMMA_N - 1) / WMMA_N;
        const int m_groups = (M + WMMA_M * mt - 1) / (WMMA_M * mt);
        const int total_warps = n_tiles * m_groups;
        const int threads_per_block = 128;
        const int total_blocks = (total_warps + 3) / 4;

        const half* sc = (const half*)d_scales;
        const uint8_t* wt = (const uint8_t*)d_weights;
        const half* xx = (const half*)d_x_fp16;
        switch (mt) {
            case 8: gemm_w4a16_wmma_v2_kernel<8><<<total_blocks, threads_per_block, 0, stream>>>(sc, wt, xx, d_y_out, M, K, N); break;
            case 4: gemm_w4a16_wmma_v2_kernel<4><<<total_blocks, threads_per_block, 0, stream>>>(sc, wt, xx, d_y_out, M, K, N); break;
            case 2: gemm_w4a16_wmma_v2_kernel<2><<<total_blocks, threads_per_block, 0, stream>>>(sc, wt, xx, d_y_out, M, K, N); break;
            default: gemm_w4a16_wmma_v2_kernel<1><<<total_blocks, threads_per_block, 0, stream>>>(sc, wt, xx, d_y_out, M, K, N); break;
        }
    }
void cuda_quantize_x_q8(
    const float* d_x,
    void* d_xq,
    void* d_xmeta,
    int n,
    cudaStream_t stream
) {
    int n_blocks = n / 32;
    int threads = 128;
    int blocks = (n_blocks + 3) / 4;
    quantize_x_q8_kernel<<<blocks, threads, 0, stream>>>(d_x, (int8_t*)d_xq, (float2*)d_xmeta, n_blocks);
}

void cuda_matvec_q4_dp4a(
    const void* d_scales,
    const void* d_weights,
    const void* d_xq,
    const void* d_xmeta,
    float* d_y,
    const void* d_bias_fp16,
    float* d_residual_add,
    int rows,
    int cols,
    cudaStream_t stream
) {
    int threads = 128;
    int blocks = (rows + 3) / 4;
    gemv_q4_dp4a_kernel<<<blocks, threads, 0, stream>>>(
        (const half*)d_scales, (const uint8_t*)d_weights,
        (const int8_t*)d_xq, (const float2*)d_xmeta,
        d_y, (const half*)d_bias_fp16, d_residual_add, rows, cols
    );
}

void cuda_swiglu_dp4a(
    const void* d_gate_scales,
    const void* d_gate_weights,
    const void* d_up_scales,
    const void* d_up_weights,
    const void* d_xq,
    const void* d_xmeta,
    float* d_act_out,
    int hidden_dim,
    int dim,
    cudaStream_t stream
) {
    int threads = 128;
    int blocks = (hidden_dim + 3) / 4;
    swiglu_dp4a_kernel<<<blocks, threads, 0, stream>>>(
        (const half*)d_gate_scales, (const uint8_t*)d_gate_weights,
        (const half*)d_up_scales, (const uint8_t*)d_up_weights,
        (const int8_t*)d_xq, (const float2*)d_xmeta,
        d_act_out, hidden_dim, dim
    );
}

void cuda_f32_to_f16(void* d_dst, const float* d_src, int size, cudaStream_t stream) {
        int threads = 256;
        int blocks = (size + threads - 1) / threads;
        f32_to_f16_kernel<<<blocks, threads, 0, stream>>>((half*)d_dst, d_src, size);
    }
}
#define KV_PAGE 128

__global__ void kv_store_paged_kernel(
    const unsigned long long* __restrict__ page_table,
    const float* __restrict__ k, const float* __restrict__ v,
    int layer, long long layer_elems, long long v_off_elems,
    int n_kv_heads, int head_dim, int pos
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_kv_heads * head_dim) return;
    int kv_h = tid / head_dim;
    int d    = tid % head_dim;
    half* page = reinterpret_cast<half*>(page_table[pos / KV_PAGE]);
    size_t off = (size_t)layer * layer_elems
               + ((size_t)kv_h * KV_PAGE + (pos % KV_PAGE)) * head_dim + d;
    page[off]               = __float2half(k[tid]);
    page[v_off_elems + off] = __float2half(v[tid]);
}

template<int FPT>
__global__ void attn_paged_split_kernel(
    float* __restrict__ part_o, float* __restrict__ part_ml,
    const float* __restrict__ q,
    const unsigned long long* __restrict__ page_table,
    int layer, long long layer_elems, long long v_off_elems,
    int n_heads, int n_kv_heads, int slot_stride,
    int pos, float inv_scale
) {
    constexpr int HD = FPT * 32;
    const int h = blockIdx.x, split = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

    const int p0  = split * KV_PAGE;
    const int len = min(KV_PAGE, pos + 1 - p0);
    if (len <= 0) return;

    const int kv_h = h / (n_heads / n_kv_heads);
    const half* page = reinterpret_cast<const half*>(page_table[split]);
    const size_t base = (size_t)layer * layer_elems + (size_t)kv_h * KV_PAGE * HD;
    const half* kb = page + base;
    const half* vb = page + v_off_elems + base;

    __shared__ float s_scores[KV_PAGE];
    __shared__ float s_red[ATTN_NW];
    __shared__ float s_acc[ATTN_NW][HD];

    float qf[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int j = 0; j < FPT; ++j) qf[j] = q[h * HD + lane * FPT + j] * inv_scale;

    #pragma unroll 4
    for (int i = warp; i < len; i += ATTN_NW) {
        float kv[4];
        load_half_vec<FPT>(kb + (size_t)i * HD + lane * FPT, kv);
        float dot = 0.f;
        #pragma unroll
        for (int j = 0; j < FPT; ++j) dot += qf[j] * kv[j];
        dot = warp_reduce_sum(dot);
        if (lane == 0) s_scores[i] = dot;
    }
    __syncthreads();

    float m = -1e30f;
    for (int i = tid; i < len; i += ATTN_THREADS) m = fmaxf(m, s_scores[i]);
    m = warp_reduce_max(m);
    if (lane == 0) s_red[warp] = m;
    __syncthreads();
    float bm = s_red[0];
    #pragma unroll
    for (int w = 1; w < ATTN_NW; ++w) bm = fmaxf(bm, s_red[w]);
    __syncthreads();

    float ls = 0.f;
    for (int i = tid; i < len; i += ATTN_THREADS) {
        float e = expf(s_scores[i] - bm);
        s_scores[i] = e;
        ls += e;
    }
    ls = warp_reduce_sum(ls);
    if (lane == 0) s_red[warp] = ls;
    __syncthreads();
    float bl = 0.f;
    #pragma unroll
    for (int w = 0; w < ATTN_NW; ++w) bl += s_red[w];

    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll 4
    for (int i = warp; i < len; i += ATTN_NW) {
        const float w = s_scores[i];
        float vv[4];
        load_half_vec<FPT>(vb + (size_t)i * HD + lane * FPT, vv);
        #pragma unroll
        for (int j = 0; j < FPT; ++j) acc[j] += w * vv[j];
    }
    #pragma unroll
    for (int j = 0; j < FPT; ++j) s_acc[warp][lane * FPT + j] = acc[j];
    __syncthreads();

    const size_t slot = (size_t)h * slot_stride + split;
    for (int d = tid; d < HD; d += ATTN_THREADS) {
        float o = 0.f;
        #pragma unroll
        for (int w = 0; w < ATTN_NW; ++w) o += s_acc[w][d];
        part_o[slot * HD + d] = o;
    }
    if (tid == 0) { part_ml[slot * 2] = bm; part_ml[slot * 2 + 1] = bl; }
}

__global__ void attn_paged_combine_kernel(
    float* __restrict__ out, const float* __restrict__ part_o,
    const float* __restrict__ part_ml, int head_dim, int n_splits, int slot_stride
) {
    const int h = blockIdx.x, d = threadIdx.x;
    const size_t base = (size_t)h * slot_stride;
    float m = -1e30f;
    for (int s = 0; s < n_splits; ++s) m = fmaxf(m, part_ml[(base + s) * 2]);
    float l = 0.f, o = 0.f;
    for (int s = 0; s < n_splits; ++s) {
        const float w = expf(part_ml[(base + s) * 2] - m);
        l += part_ml[(base + s) * 2 + 1] * w;
        o += part_o[(base + s) * head_dim + d] * w;
    }
    out[h * head_dim + d] = o / l;
}

extern "C" size_t cuda_mem_free_bytes() {
    size_t f = 0, t = 0;
    cudaMemGetInfo(&f, &t);
    return f;
}

extern "C" size_t cuda_mem_total_bytes() {
    size_t f = 0, t = 0;
    cudaMemGetInfo(&f, &t);
    return t;
}

extern "C" void cuda_kv_store_paged(
    const void* d_page_table, const float* d_k, const float* d_v,
    int layer, long long layer_elems, long long v_off_elems,
    int n_kv_heads, int head_dim, int pos, cudaStream_t stream
) {
    int total = n_kv_heads * head_dim, threads = 128;
    kv_store_paged_kernel<<<(total + threads - 1) / threads, threads, 0, stream>>>(
        (const unsigned long long*)d_page_table, d_k, d_v,
        layer, layer_elems, v_off_elems, n_kv_heads, head_dim, pos);
    kcheck("kv_store_paged");
}

extern "C" void cuda_attention_decode_paged(
    float* d_out, const float* d_q, const void* d_page_table,
    int layer, long long layer_elems, long long v_off_elems,
    int n_heads, int n_kv_heads, int head_dim, int pos,
    float sqrt_head_dim, cudaStream_t stream
) {
    const int n_splits = (pos + KV_PAGE) / KV_PAGE;
    const int slot_stride = ((n_splits + 63) / 64) * 64;
    const size_t need = (size_t)n_heads * slot_stride * (size_t)(head_dim + 2);
    if (!attn_ensure_scratch(need)) { fprintf(stderr, "[CUDA] attention scratch alloc failed\n"); return; }
    float* part_o  = g_attn_scratch;
    float* part_ml = g_attn_scratch + (size_t)n_heads * slot_stride * head_dim;
    const float inv_scale = 1.0f / sqrt_head_dim;
    const unsigned long long* table = (const unsigned long long*)d_page_table;
    dim3 grid(n_heads, n_splits);

    if (head_dim == 64) {
        attn_paged_split_kernel<2><<<grid, ATTN_THREADS, 0, stream>>>(part_o, part_ml, d_q, table,
            layer, layer_elems, v_off_elems, n_heads, n_kv_heads, slot_stride, pos, inv_scale);
    } else if (head_dim == 96) {
        attn_paged_split_kernel<3><<<grid, ATTN_THREADS, 0, stream>>>(part_o, part_ml, d_q, table,
            layer, layer_elems, v_off_elems, n_heads, n_kv_heads, slot_stride, pos, inv_scale);
    } else if (head_dim == 128) {
        attn_paged_split_kernel<4><<<grid, ATTN_THREADS, 0, stream>>>(part_o, part_ml, d_q, table,
            layer, layer_elems, v_off_elems, n_heads, n_kv_heads, slot_stride, pos, inv_scale);
    } else {
        fprintf(stderr, "[CUDA] head_dim=%d is not supported by attention kernel\n", head_dim);
        return;
    }
    attn_paged_combine_kernel<<<n_heads, head_dim, 0, stream>>>(
        d_out, part_o, part_ml, head_dim, n_splits, slot_stride);
    kcheck("attention paged");
}

__global__ void rmsnorm_batch_f32_to_f16_kernel(
    half* __restrict__ out_fp16,
    const float* __restrict__ x,
    const half* __restrict__ weight,
    int M,
    int dim,
    float eps
) {
    int row = blockIdx.x;
    if (row >= M) return;

    const float* row_x = x + (size_t)row * dim;
    half* row_out = out_fp16 + (size_t)row * dim;

    int tid = threadIdx.x;
    float sum_sq = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float val = row_x[i];
        sum_sq += val * val;
    }
    sum_sq = block_reduce_sum(sum_sq);

    __shared__ float s_inv_std;
    if (tid == 0) {
        s_inv_std = rsqrtf(sum_sq / (float)dim + eps);
    }
    __syncthreads();

    float inv_std = s_inv_std;
    for (int i = tid; i < dim; i += blockDim.x) {
        float normalized = row_x[i] * inv_std * __half2float(weight[i]);
        row_out[i] = __float2half(normalized);
    }
}

__global__ void rope_batch_gpu_kernel(
    float* __restrict__ q,
    float* __restrict__ k,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int pos_start,
    float rope_theta,
    int M
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int half_hd = head_dim / 2;
    int total_pairs_per_token = (n_heads + n_kv_heads) * half_hd;

    int token_idx = blockIdx.y;
    if (token_idx >= M || tid >= total_pairs_per_token) return;

    int cur_pos = pos_start + token_idx;
    bool is_q = tid < (n_heads * half_hd);
    int pair_idx = is_q ? tid : (tid - n_heads * half_hd);
    int h = pair_idx / half_hd;
    int i = pair_idx % half_hd;

    float freq = 1.0f / powf(rope_theta, (float)(2 * i) / (float)head_dim);
    float val = (float)cur_pos * freq;
    float sin_val = sinf(val);
    float cos_val = cosf(val);

    size_t q_token_stride = (size_t)n_heads * head_dim;
    size_t k_token_stride = (size_t)n_kv_heads * head_dim;

    float* target_head = is_q
        ? (q + (size_t)token_idx * q_token_stride + h * head_dim)
        : (k + (size_t)token_idx * k_token_stride + h * head_dim);

    float v0 = target_head[i];
    float v1 = target_head[i + half_hd];

    target_head[i]           = v0 * cos_val - v1 * sin_val;
    target_head[i + half_hd] = v0 * sin_val + v1 * cos_val;
}

__global__ void kv_store_batch_paged_kernel(
    const unsigned long long* __restrict__ page_table,
    const float* __restrict__ k,
    const float* __restrict__ v,
    int layer,
    long long layer_elems,
    long long v_off_elems,
    int n_kv_heads,
    int head_dim,
    int pos_start,
    int M
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements_per_token = n_kv_heads * head_dim;
    int token_idx = blockIdx.y;

    if (token_idx >= M || tid >= total_elements_per_token) return;

    int cur_pos = pos_start + token_idx;
    int kv_h = tid / head_dim;
    int d    = tid % head_dim;

    half* page = reinterpret_cast<half*>(page_table[cur_pos / KV_PAGE]);
    size_t off = (size_t)layer * layer_elems
               + ((size_t)kv_h * KV_PAGE + (cur_pos % KV_PAGE)) * head_dim + d;

    size_t in_off = (size_t)token_idx * total_elements_per_token + tid;

    page[off]               = __float2half(k[in_off]);
    page[v_off_elems + off] = __float2half(v[in_off]);
}

__global__ void swiglu_batch_kernel(
    float* __restrict__ act_out,
    const float* __restrict__ gate,
    const float* __restrict__ up,
    size_t total_elements
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_elements) {
        float g = gate[idx];
        float silu = g / (1.0f + expf(-g));
        act_out[idx] = silu * up[idx];
    }
}

template <int HD>
__global__ void attn_prefill_wmma_kernel(
    float* __restrict__ out,
    const float* __restrict__ q,
    const unsigned long long* __restrict__ page_table,
    int layer,
    long long layer_elems,
    long long v_off_elems,
    int n_heads,
    int n_kv_heads,
    int pos_start,
    int M,
    float inv_scale
) {
    constexpr int BK = 64;
    constexpr int KS = HD / 16;
    constexpr int DT = HD / 16;
    constexpr int DTW = DT / 4;

    const int h = blockIdx.x;
    const int m0 = (gridDim.y - 1 - blockIdx.y) * 16;
    if (m0 >= M) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kv_h = h / (n_heads / n_kv_heads);

    __shared__ __align__(32) half  s_q[16][HD];
    __shared__ __align__(32) float s_s[16][BK];
    __shared__ __align__(32) half  s_p[16][BK];
    __shared__ __align__(32) half  s_v[4][16][16];
    __shared__ __align__(32) float s_o[16][HD];
    __shared__ float s_m[16];
    __shared__ float s_l[16];

    for (int idx = tid; idx < 16 * HD; idx += 128) {
        const int r = idx / HD;
        const int d = idx % HD;
        const int m = m0 + r;
        const float v = (m < M) ? q[((size_t)m * n_heads + h) * HD + d] * inv_scale : 0.0f;
        s_q[r][d] = __float2half(v);
    }
    if (tid < 16) { s_m[tid] = -1e30f; s_l[tid] = 0.0f; }
    __syncthreads();

    const int last_valid = pos_start + M - 1;
    const int max_cur = pos_start + min(m0 + 15, M - 1);
    const int n_tiles = max_cur / BK + 1;

    const int row = tid >> 3;
    const int part = tid & 7;
    const bool row_valid = (m0 + row) < M;
    const int cur_row = pos_start + m0 + row;
    const int col0 = part * 8;

    const size_t head_base = (size_t)layer * layer_elems + (size_t)kv_h * KV_PAGE * HD;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bk_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> bv_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_frag[DTW];
    #pragma unroll
    for (int i = 0; i < DTW; ++i) wmma::fill_fragment(o_frag[i], 0.0f);

    for (int pass = 0; pass < 2; ++pass) {
        for (int t = 0; t < n_tiles; ++t) {
            const int key0 = t * BK;
            const int kb = key0 + 16 * warp;

            if (kb <= max_cur) {
                const half* page = reinterpret_cast<const half*>(page_table[kb / KV_PAGE]);
                const half* kp = page + head_base + (size_t)(kb % KV_PAGE) * HD;
                wmma::fill_fragment(c_frag, 0.0f);
                #pragma unroll
                for (int ks = 0; ks < KS; ++ks) {
                    wmma::load_matrix_sync(a_frag, &s_q[0][ks * 16], HD);
                    wmma::load_matrix_sync(bk_frag, kp + ks * 16, HD);
                    wmma::mma_sync(c_frag, a_frag, bk_frag, c_frag);
                }
                wmma::store_matrix_sync(&s_s[0][16 * warp], c_frag, BK, wmma::mem_row_major);
            } else {
                for (int i = lane; i < 256; i += 32) s_s[i >> 4][16 * warp + (i & 15)] = -1e30f;
            }
            __syncthreads();

            if (pass == 0) {
                float mx = -1e30f;
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const int key = key0 + col0 + c;
                    if (row_valid && key <= cur_row) mx = fmaxf(mx, s_s[row][col0 + c]);
                }
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
                if (part == 0 && row_valid) s_m[row] = fmaxf(s_m[row], mx);
                __syncthreads();
            } else {
                const float mrow = s_m[row];
                float lsum = 0.0f;
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const int key = key0 + col0 + c;
                    float p = 0.0f;
                    if (row_valid && key <= cur_row) p = expf(s_s[row][col0 + c] - mrow);
                    const half ph = __float2half(p);
                    s_p[row][col0 + c] = ph;
                    lsum += __half2float(ph);
                }
                lsum += __shfl_xor_sync(0xffffffffu, lsum, 1);
                lsum += __shfl_xor_sync(0xffffffffu, lsum, 2);
                lsum += __shfl_xor_sync(0xffffffffu, lsum, 4);
                if (part == 0 && row_valid) s_l[row] += lsum;
                __syncthreads();

                #pragma unroll
                for (int j = 0; j < BK / 16; ++j) {
                    const int kj = key0 + 16 * j;
                    if (kj > max_cur) break;
                    const half* page = reinterpret_cast<const half*>(page_table[kj / KV_PAGE]);
                    const half* vp = page + v_off_elems + head_base + (size_t)(kj % KV_PAGE) * HD;
                    wmma::load_matrix_sync(a_frag, &s_p[0][16 * j], BK);
                    #pragma unroll
                    for (int i = 0; i < DTW; ++i) {
                        const int dcol = (warp * DTW + i) * 16;
                        if (kj + 15 <= last_valid) {
                            wmma::load_matrix_sync(bv_frag, vp + dcol, HD);
                        } else {

                            for (int e = lane; e < 256; e += 32) {
                                const int rr = e >> 4;
                                const int cc = e & 15;
                                s_v[warp][rr][cc] = (kj + rr <= last_valid) ? vp[(size_t)rr * HD + dcol + cc] : __float2half(0.0f);
                            }
                            __syncwarp();
                            wmma::load_matrix_sync(bv_frag, &s_v[warp][0][0], 16);
                            __syncwarp();
                        }
                        wmma::mma_sync(o_frag[i], a_frag, bv_frag, o_frag[i]);
                    }
                }
                __syncthreads();
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < DTW; ++i) {
        wmma::store_matrix_sync(&s_o[0][(warp * DTW + i) * 16], o_frag[i], HD, wmma::mem_row_major);
    }
    __syncthreads();
    for (int idx = tid; idx < 16 * HD; idx += 128) {
        const int r = idx / HD;
        const int d = idx % HD;
        const int m = m0 + r;
        if (m < M) out[((size_t)m * n_heads + h) * HD + d] = s_o[r][d] / (s_l[r] + 1e-6f);
    }
}

template<int FPT>
__global__ void attn_prefill_causal_paged_kernel(
    float* __restrict__ out,
    const float* __restrict__ q,
    const unsigned long long* __restrict__ page_table,
    int layer,
    long long layer_elems,
    long long v_off_elems,
    int n_heads,
    int n_kv_heads,
    int pos_start,
    int M,
    float inv_scale
) {
    constexpr int HD = FPT * 32;
    int h = blockIdx.x;
    int m = blockIdx.y;
    if (m >= M) return;

    int cur_pos = pos_start + m;

    int tid  = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    int kv_h = h / (n_heads / n_kv_heads);
    const float* q_ptr = q + ((size_t)m * n_heads + h) * HD;

    float qf[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int j = 0; j < FPT; ++j) {
        qf[j] = q_ptr[lane * FPT + j] * inv_scale;
    }

    float m_prev = -1e30f;
    float l_prev = 0.0f;
    float o_acc[4] = {0.f, 0.f, 0.f, 0.f};

    int total_pages = (cur_pos + KV_PAGE) / KV_PAGE;

    for (int page_idx = 0; page_idx < total_pages; ++page_idx) {
        const half* page = reinterpret_cast<const half*>(page_table[page_idx]);
        const size_t base = (size_t)layer * layer_elems + (size_t)kv_h * KV_PAGE * HD;
        const half* kb = page + base;
        const half* vb = page + v_off_elems + base;

        int p0 = page_idx * KV_PAGE;
        int p_end = min(p0 + KV_PAGE, cur_pos + 1);
        int page_len = p_end - p0;
        if (page_len <= 0) break;

        for (int p_local = warp; p_local < page_len; p_local += ATTN_NW) {
            float kv[4];
            load_half_vec<FPT>(kb + (size_t)p_local * HD + lane * FPT, kv);
            float dot = 0.f;
            #pragma unroll
            for (int j = 0; j < FPT; ++j) dot += qf[j] * kv[j];
            dot = warp_reduce_sum(dot);

            float val_vv[4];
            load_half_vec<FPT>(vb + (size_t)p_local * HD + lane * FPT, val_vv);

            float s = __shfl_sync(0xffffffff, dot, 0);
            float m_new = fmaxf(m_prev, s);
            float alpha = expf(m_prev - m_new);
            float beta = expf(s - m_new);

            l_prev = l_prev * alpha + beta;
            #pragma unroll
            for (int j = 0; j < FPT; ++j) {
                o_acc[j] = o_acc[j] * alpha + beta * val_vv[j];
            }
            m_prev = m_new;
        }
    }

    __shared__ float s_m[ATTN_NW];
    __shared__ float s_l[ATTN_NW];
    __shared__ float s_o[ATTN_NW][HD];

    if (lane == 0) {
        s_m[warp] = m_prev;
        s_l[warp] = l_prev;
    }
    #pragma unroll
    for (int j = 0; j < FPT; ++j) {
        s_o[warp][lane * FPT + j] = o_acc[j];
    }
    __syncthreads();

    if (warp == 0) {
        float block_m = -1e30f;
        #pragma unroll
        for (int w = 0; w < ATTN_NW; ++w) block_m = fmaxf(block_m, s_m[w]);

        float block_l = 0.0f;
        #pragma unroll
        for (int w = 0; w < ATTN_NW; ++w) {
            block_l += s_l[w] * expf(s_m[w] - block_m);
        }

        float out_v[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int w = 0; w < ATTN_NW; ++w) {
            float weight = expf(s_m[w] - block_m);
            #pragma unroll
            for (int j = 0; j < FPT; ++j) {
                out_v[j] += s_o[w][lane * FPT + j] * weight;
            }
        }

        float inv_l = 1.0f / (block_l + 1e-6f);
        float* out_token_head = out + ((size_t)m * n_heads + h) * HD;
        #pragma unroll
        for (int j = 0; j < FPT; ++j) {
            out_token_head[lane * FPT + j] = out_v[j] * inv_l;
        }
    }
}

__global__ void add_residual_batch_kernel(float* __restrict__ x, const float* __restrict__ res, size_t total) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        x[idx] += res[idx];
    }
}

__global__ void add_bias_batch_kernel(float* __restrict__ y, const half* __restrict__ bias, int M, int N) {
    int row = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M && col < N) {
        y[(size_t)row * N + col] += __half2float(bias[col]);
    }
}
extern "C" {

void cuda_memcpy_d2d(void* dst, const void* src, size_t bytes) {
    cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice);
}

void cuda_rmsnorm_batch(void* d_out_fp16, const float* d_x, const void* d_weight_fp16, int M, int dim, float eps, cudaStream_t stream) {
    rmsnorm_batch_f32_to_f16_kernel<<<M, 256, 0, stream>>>((half*)d_out_fp16, d_x, (const half*)d_weight_fp16, M, dim, eps);
}

void cuda_rope_batch(float* d_q, float* d_k, int n_heads, int n_kv_heads, int head_dim, int pos_start, float rope_theta, int M, cudaStream_t stream) {
    int half_hd = head_dim / 2;
    int total_pairs = (n_heads + n_kv_heads) * half_hd;
    int threads = 128;
    int blocks = (total_pairs + threads - 1) / threads;
    dim3 grid(blocks, M);
    rope_batch_gpu_kernel<<<grid, threads, 0, stream>>>(d_q, d_k, n_heads, n_kv_heads, head_dim, pos_start, rope_theta, M);
}

void cuda_kv_store_batch_paged(
    const void* d_page_table, const float* d_k, const float* d_v,
    int layer, long long layer_elems, long long v_off_elems,
    int n_kv_heads, int head_dim, int pos_start, int M, cudaStream_t stream
) {
    int total = n_kv_heads * head_dim;
    int threads = 128;
    dim3 grid((total + threads - 1) / threads, M);
    kv_store_batch_paged_kernel<<<grid, threads, 0, stream>>>(
        (const unsigned long long*)d_page_table, d_k, d_v,
        layer, layer_elems, v_off_elems, n_kv_heads, head_dim, pos_start, M
    );
}

void cuda_attention_prefill_paged(
    float* d_out, const float* d_q, const void* d_page_table,
    int layer, long long layer_elems, long long v_off_elems,
    int n_heads, int n_kv_heads, int head_dim, int pos_start, int M,
    float sqrt_head_dim, cudaStream_t stream
) {
    float inv_scale = 1.0f / sqrt_head_dim;
    const unsigned long long* table = (const unsigned long long*)d_page_table;

    ExiqProfScope _prof(1, stream);

    static int use_old = -1;
    if (use_old < 0) {
        const char* e = getenv("EXIQ_ATTN");
        use_old = (e != nullptr && e[0] == 'o') ? 1 : 0;
    }
    if (!use_old && M >= 16 && (head_dim == 64 || head_dim == 128)) {
        dim3 wgrid(n_heads, (M + 15) / 16);
        if (head_dim == 128) {
            attn_prefill_wmma_kernel<128><<<wgrid, 128, 0, stream>>>(
                d_out, d_q, table, layer, layer_elems, v_off_elems, n_heads, n_kv_heads, pos_start, M, inv_scale);
        } else {
            attn_prefill_wmma_kernel<64><<<wgrid, 128, 0, stream>>>(
                d_out, d_q, table, layer, layer_elems, v_off_elems, n_heads, n_kv_heads, pos_start, M, inv_scale);
        }
        return;
    }

    dim3 grid(n_heads, M);

    if (head_dim == 64) {
        attn_prefill_causal_paged_kernel<2><<<grid, ATTN_THREADS, 0, stream>>>(
            d_out, d_q, table, layer, layer_elems, v_off_elems, n_heads, n_kv_heads, pos_start, M, inv_scale);
    } else if (head_dim == 128) {
        attn_prefill_causal_paged_kernel<4><<<grid, ATTN_THREADS, 0, stream>>>(
            d_out, d_q, table, layer, layer_elems, v_off_elems, n_heads, n_kv_heads, pos_start, M, inv_scale);
    }
}

void cuda_swiglu_batch(float* d_act_out, const float* d_gate, const float* d_up, size_t total, cudaStream_t stream) {
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    swiglu_batch_kernel<<<blocks, threads, 0, stream>>>(d_act_out, d_gate, d_up, total);
}

void cuda_add_residual_batch(float* d_x, const float* d_res, size_t total, cudaStream_t stream) {
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    add_residual_batch_kernel<<<blocks, threads, 0, stream>>>(d_x, d_res, total);
}

void cuda_add_bias_batch(float* d_y, const void* d_bias_fp16, int M, int N, cudaStream_t stream) {
    int threads = 256;
    dim3 grid((N + threads - 1) / threads, M);
    add_bias_batch_kernel<<<grid, threads, 0, stream>>>(d_y, (const half*)d_bias_fp16, M, N);
}

}
