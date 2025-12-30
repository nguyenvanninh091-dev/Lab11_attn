#include <torch/extension.h>
#include <hip/hip_runtime.h>
#include <ATen/hip/HIPContext.h>
#include <hip/hip_bfloat16.h>

using torch::Tensor;
using bf16 = at::BFloat16;

#define WARP_SIZE 64
#define MAX_SPLITS 128

//Macro CHECK
#define HIP_CHECK(call) do { \
    hipError_t err = call; \
    TORCH_CHECK(err == hipSuccess, "HIP error: ", hipGetErrorString(err), " at line ", __LINE__); \
} while (0)

#define CHECK_LAST_ERROR() do { \
    hipError_t err = hipGetLastError(); \
    TORCH_CHECK(err == hipSuccess, "HIP kernel error: ", hipGetErrorString(err), " at line ", __LINE__); \
} while (0)

__device__ inline float bf16_to_fp32(bf16 v) {
    uint16_t bits = *(const uint16_t*)&v;
    uint32_t full = ((uint32_t)bits) << 16;
    return __uint_as_float(full);
}

__device__ inline bf16 fp32_to_bf16(float v) {
    uint32_t x = __float_as_uint(v);
    uint16_t bits = x >> 16;
    return *(bf16*)&bits;
}

__device__ inline float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        val += __shfl_xor(val, offset);
    }
    return val;
}

__device__ inline float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        val = fmaxf(val, __shfl_xor(val, offset));
    }
    return val;
}

template<int N> struct VecType;

template<> struct VecType<4> {
    using Type = float2;
    static __device__ __forceinline__ Type load(const bf16* p) { return *reinterpret_cast<const Type*>(p); }
    static __device__ __forceinline__ void store(bf16* p, Type v) { *reinterpret_cast<Type*>(p) = v; }
    static __device__ __forceinline__ float dot(Type a, Type b) {
        float sum = 0.0f;
        uint16_t* ra = (uint16_t*)&a; uint16_t* rb = (uint16_t*)&b;
        sum = fmaf(bf16_to_fp32(*(bf16*)&ra[0]), bf16_to_fp32(*(bf16*)&rb[0]), sum);
        sum = fmaf(bf16_to_fp32(*(bf16*)&ra[1]), bf16_to_fp32(*(bf16*)&rb[1]), sum);
        sum = fmaf(bf16_to_fp32(*(bf16*)&ra[2]), bf16_to_fp32(*(bf16*)&rb[2]), sum);
        sum = fmaf(bf16_to_fp32(*(bf16*)&ra[3]), bf16_to_fp32(*(bf16*)&rb[3]), sum);
        return sum;
    }

    static __device__ __forceinline__ void accumulate(Type v, float alpha, float beta, float* acc) {
        uint16_t* rv = (uint16_t*)&v;
        #pragma unroll
        for(int i = 0; i < 4; ++i) {
            acc[i] = acc[i] * alpha + bf16_to_fp32(*(bf16*)&rv[i]) * beta;
        }
    }
};

template<> struct VecType<2> {
    using Type = float;
    static __device__ __forceinline__ Type load(const bf16* p) { return *reinterpret_cast<const Type*>(p); }
    static __device__ __forceinline__ void store(bf16* p, Type v) { *reinterpret_cast<Type*>(p) = v; }
    
    static __device__ __forceinline__ float dot(Type a, Type b) {
        float sum = 0.0f;
        uint16_t* ra = (uint16_t*)&a; uint16_t* rb = (uint16_t*)&b;
        sum = fmaf(bf16_to_fp32(*(bf16*)&ra[0]), bf16_to_fp32(*(bf16*)&rb[0]), sum);
        sum = fmaf(bf16_to_fp32(*(bf16*)&ra[1]), bf16_to_fp32(*(bf16*)&rb[1]), sum);
        return sum;
    }

    static __device__ __forceinline__ void accumulate(Type v, float alpha, float beta, float* acc) {
        uint16_t* rv = (uint16_t*)&v;
        acc[0] = acc[0] * alpha + bf16_to_fp32(*(bf16*)&rv[0]) * beta;
        acc[1] = acc[1] * alpha + bf16_to_fp32(*(bf16*)&rv[1]) * beta;
    }
};



template<int VEC_SIZE, int BLOCK_SIZE>
__global__ void universal_attn_kernel(
    const bf16* __restrict__ q, const bf16* __restrict__ k_cache, const bf16* __restrict__ v_cache,
    const int32_t* __restrict__ block_tables, const int32_t* __restrict__ kv_lens,
    bf16* __restrict__ out, 
    int block_stride, int k_blk_stride, int k_tok_stride, int k_head_stride,
    int num_heads_q, int num_heads_k, int head_dim, float scale, float soft_cap
) {
    using VecT = VecType<VEC_SIZE>;
    using Type = typename VecT::Type;
    
    extern __shared__ float s_mem[];
    float* s_meta = s_mem; 
    float* s_out = s_mem + 32; 

    int seq_idx = blockIdx.x;
    int head_idx = blockIdx.y;
    int tid = threadIdx.x;
    int warp_idx = tid / WARP_SIZE;
    int lane_idx = tid % WARP_SIZE;
    int num_warps = blockDim.x / WARP_SIZE;

    if (head_idx >= num_heads_q) return;

    int num_vecs = head_dim / VEC_SIZE;
    bool active_lane = (lane_idx < num_vecs);

    Type q_reg;
    if (VEC_SIZE == 4) *(float2*)&q_reg = {0,0}; else *(float*)&q_reg = 0.0f;
    
    const bf16* q_ptr = q + (size_t)seq_idx * (num_heads_q * head_dim) + head_idx * head_dim;
    if (active_lane) q_reg = VecT::load(&q_ptr[lane_idx * VEC_SIZE]);

    float m_i = -1e20f; 
    float l_i = 0.0f; 
    float acc[8] = {0.0f};

    int kv_len = kv_lens[seq_idx];
    const int32_t* table_ptr = block_tables + seq_idx * block_stride;
    int k_head = head_idx / (num_heads_q / num_heads_k);
    int num_blocks = (kv_len + BLOCK_SIZE - 1) / BLOCK_SIZE;

    for (int b = 0; b < num_blocks; ++b) {
        int phys_block = table_ptr[b];
        long long base_off = (long long)phys_block * k_blk_stride + (long long)k_head * k_head_stride;
        int valid_toks = (b == num_blocks - 1) ? (kv_len - b * BLOCK_SIZE) : BLOCK_SIZE;

        int t = warp_idx;
        for (; t < valid_toks - num_warps; t += num_warps * 2) {
            long long off1 = base_off + (long long)t * k_tok_stride;
            long long off2 = base_off + (long long)(t + num_warps) * k_tok_stride;

            float score1 = 0.0f, score2 = 0.0f;
            Type v1, v2;

            if (active_lane) {
                Type k1 = VecT::load(&k_cache[off1 + lane_idx * VEC_SIZE]);
                Type k2 = VecT::load(&k_cache[off2 + lane_idx * VEC_SIZE]);
                v1 = VecT::load(&v_cache[off1 + lane_idx * VEC_SIZE]);
                v2 = VecT::load(&v_cache[off2 + lane_idx * VEC_SIZE]);
                score1 = VecT::dot(q_reg, k1);
                score2 = VecT::dot(q_reg, k2);
            }

            score1 = warp_reduce_sum(score1) * scale;
            score2 = warp_reduce_sum(score2) * scale;

            if (soft_cap > 0.f) {
                score1 = soft_cap * tanhf(score1 / soft_cap);
                score2 = soft_cap * tanhf(score2 / soft_cap);
            }

            float m_curr = fmaxf(score1, score2);
            float m_prev = m_i;
            m_i = fmaxf(m_i, m_curr);
            
            float alpha = __expf(m_prev - m_i);
            float beta1 = __expf(score1 - m_i);
            float beta2 = __expf(score2 - m_i);

            l_i = l_i * alpha + beta1 + beta2;

            if (active_lane) {
                VecT::accumulate(v1, alpha, beta1, acc);
                VecT::accumulate(v2, 1.0f,  beta2, acc);
            }
        }

        for (; t < valid_toks; t += num_warps) {
            long long off = base_off + (long long)t * k_tok_stride;
            float score = 0.0f;
            Type v_vec;
            if (active_lane) {
                Type k_vec = VecT::load(&k_cache[off + lane_idx * VEC_SIZE]);
                v_vec = VecT::load(&v_cache[off + lane_idx * VEC_SIZE]);
                score = VecT::dot(q_reg, k_vec);
            }
            score = warp_reduce_sum(score) * scale;
            if (soft_cap > 0.f) score = soft_cap * tanhf(score / soft_cap);

            float m_prev = m_i;
            m_i = fmaxf(m_i, score);
            float alpha = __expf(m_prev - m_i);
            float beta = __expf(score - m_i);
            l_i = l_i * alpha + beta;

            if (active_lane) VecT::accumulate(v_vec, alpha, beta, acc);
        }
    }

    if (lane_idx == 0) {
        s_meta[warp_idx * 2 + 0] = m_i;
        s_meta[warp_idx * 2 + 1] = l_i;
    }
    
    if (active_lane) {
        int d_offset = lane_idx * VEC_SIZE;
        #pragma unroll
        for(int k = 0; k < VEC_SIZE; ++k) s_out[warp_idx * head_dim + d_offset + k] = acc[k];
    }
    __syncthreads(); 

    if (active_lane) {
        float m_global = -1e20f;
        for(int w = 0; w < num_warps; ++w) m_global = fmaxf(m_global, s_meta[w*2 + 0]);
        
        float l_global = 0.0f;
        for(int w = 0; w < num_warps; ++w) l_global += s_meta[w*2 + 1] * __expf(s_meta[w*2 + 0] - m_global);
        
        float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
        int d_offset = lane_idx * VEC_SIZE;
        float final_vals[8] = {0.0f};

        for(int w = 0; w < num_warps; ++w) {
            float scale_w = __expf(s_meta[w*2 + 0] - m_global);
            for(int k = 0; k < VEC_SIZE; ++k) final_vals[k] += s_out[w * head_dim + d_offset + k] * scale_w;
        }

        Type out_vec;
        if (VEC_SIZE == 4) *(float2*)&out_vec = {0,0}; else *(float*)&out_vec = 0.0f;
        uint16_t* raw_out = (uint16_t*)&out_vec;
        
        #pragma unroll
        for(int k = 0; k < VEC_SIZE; ++k) *(bf16*)&raw_out[k] = fp32_to_bf16(final_vals[k] * inv_l);
        
        bf16* out_ptr = out + (size_t)seq_idx * (num_heads_q * head_dim) + head_idx * head_dim;
        VecT::store(&out_ptr[d_offset], out_vec);
    }
}

template<int VEC_SIZE, int BLOCK_SIZE>
__global__ void split_attn_kernel(
    const bf16* __restrict__ q, const bf16* __restrict__ k_cache, const bf16* __restrict__ v_cache,
    const int32_t* __restrict__ block_tables, const int32_t* __restrict__ kv_lens,
    float* __restrict__ tmp_out, float* __restrict__ tmp_max, float* __restrict__ tmp_sum,
    int block_stride, int k_blk_stride, int k_tok_stride, int k_head_stride,
    int num_heads_q, int num_heads_k, int head_dim, int num_splits, float scale, float soft_cap
) {
    using VecT = VecType<VEC_SIZE>;
    using Type = typename VecT::Type;
    extern __shared__ float s_mem[]; 
    float* s_meta = s_mem; 
    float* s_out = s_mem + 32; 

    int split_idx = blockIdx.x; 
    int head_idx = blockIdx.y;
    int seq_idx = 0; 
    int tid = threadIdx.x;
    int warp_idx = tid / WARP_SIZE;
    int lane_idx = tid % WARP_SIZE;
    int num_warps = blockDim.x / WARP_SIZE;

    if (head_idx >= num_heads_q) return;
    int num_vecs = head_dim / VEC_SIZE;
    bool active_lane = (lane_idx < num_vecs);
    Type q_reg;
    if (VEC_SIZE == 4) *(float2*)&q_reg = {0,0}; else *(float*)&q_reg = 0.0f;

    const bf16* q_ptr = q + (size_t)seq_idx * (num_heads_q * head_dim) + head_idx * head_dim;
    if (active_lane) q_reg = VecT::load(&q_ptr[lane_idx * VEC_SIZE]);

    int kv_len = kv_lens[seq_idx];
    int tokens_per_split = (kv_len + num_splits - 1) / num_splits;
    int start_tok = split_idx * tokens_per_split;
    int end_tok = min(kv_len, start_tok + tokens_per_split);

    if (start_tok >= kv_len) {
        if (tid == 0) {
            long long idx = (long long)head_idx * num_splits + split_idx;
            tmp_max[idx] = -1e20f; tmp_sum[idx] = 0.0f;
        }
        return;
    }

    const int32_t* table_ptr = block_tables + seq_idx * block_stride;
    int k_head = head_idx / (num_heads_q / num_heads_k); 
    float m_i = -1e20f; 
    float l_i = 0.0f; 
    float acc[8] = {0.0f};

    int t = start_tok + warp_idx;
    for (; t < end_tok - num_warps; t += num_warps * 2) {
        int t1 = t;
        int t2 = t + num_warps;
        
        int lb1 = t1 / BLOCK_SIZE; int bo1 = t1 % BLOCK_SIZE;
        long long off1 = (long long)table_ptr[lb1] * k_blk_stride + (long long)k_head * k_head_stride + (long long)bo1 * k_tok_stride;

        int lb2 = t2 / BLOCK_SIZE; int bo2 = t2 % BLOCK_SIZE;
        long long off2 = (long long)table_ptr[lb2] * k_blk_stride + (long long)k_head * k_head_stride + (long long)bo2 * k_tok_stride;

        float score1 = 0.0f, score2 = 0.0f;
        Type v1, v2;

        if (active_lane) {
            Type k1 = VecT::load(&k_cache[off1 + lane_idx * VEC_SIZE]);
            Type k2 = VecT::load(&k_cache[off2 + lane_idx * VEC_SIZE]);
            v1 = VecT::load(&v_cache[off1 + lane_idx * VEC_SIZE]);
            v2 = VecT::load(&v_cache[off2 + lane_idx * VEC_SIZE]);
            score1 = VecT::dot(q_reg, k1);
            score2 = VecT::dot(q_reg, k2);
        }

        score1 = warp_reduce_sum(score1) * scale;
        score2 = warp_reduce_sum(score2) * scale;

        if (soft_cap > 0.f) {
            score1 = soft_cap * tanhf(score1 / soft_cap);
            score2 = soft_cap * tanhf(score2 / soft_cap);
        }

        float m_curr = fmaxf(score1, score2);
        float m_prev = m_i;
        m_i = fmaxf(m_i, m_curr);
        float alpha = __expf(m_prev - m_i);
        float beta1 = __expf(score1 - m_i);
        float beta2 = __expf(score2 - m_i);
        l_i = l_i * alpha + beta1 + beta2;

        if (active_lane) {
            VecT::accumulate(v1, alpha, beta1, acc);
            VecT::accumulate(v2, 1.0f, beta2, acc);
        }
    }

    for (; t < end_tok; t += num_warps) {
        int lb = t / BLOCK_SIZE; int bo = t % BLOCK_SIZE;
        long long off = (long long)table_ptr[lb] * k_blk_stride + (long long)k_head * k_head_stride + (long long)bo * k_tok_stride;
        
        float score = 0.0f;
        Type v_vec;
        if (active_lane) {
            Type k_vec = VecT::load(&k_cache[off + lane_idx * VEC_SIZE]);
            v_vec = VecT::load(&v_cache[off + lane_idx * VEC_SIZE]);
            score = VecT::dot(q_reg, k_vec);
        }
        score = warp_reduce_sum(score) * scale;
        
        if (soft_cap > 0.f) score = soft_cap * tanhf(score / soft_cap);
        float m_prev = m_i; m_i = fmaxf(m_i, score);
        float alpha = __expf(m_prev - m_i); float beta = __expf(score - m_i);
        l_i = l_i * alpha + beta;
        if (active_lane) VecT::accumulate(v_vec, alpha, beta, acc);
    }

    if (lane_idx == 0) { s_meta[warp_idx * 2 + 0] = m_i; s_meta[warp_idx * 2 + 1] = l_i; }
    if (active_lane) {
        int d_offset = lane_idx * VEC_SIZE;
        #pragma unroll
        for(int k = 0; k < VEC_SIZE; ++k) s_out[warp_idx * head_dim + d_offset + k] = acc[k];
    }
    __syncthreads(); 
    if (active_lane) {
        float m_global = -1e20f;
        for(int w = 0; w < num_warps; ++w) m_global = fmaxf(m_global, s_meta[w*2 + 0]);
        float l_global = 0.0f;
        for(int w = 0; w < num_warps; ++w) l_global += s_meta[w*2 + 1] * __expf(s_meta[w*2 + 0] - m_global);
        
        int d_offset = lane_idx * VEC_SIZE;
        float out_vals[8] = {0.0f};
        for(int w = 0; w < num_warps; ++w) {
            float scale_w = __expf(s_meta[w*2 + 0] - m_global);
            for(int k = 0; k < VEC_SIZE; ++k) out_vals[k] += s_out[w * head_dim + d_offset + k] * scale_w;
        }
        if (lane_idx == 0) {
            long long meta_idx = (long long)head_idx * num_splits + split_idx;
            tmp_max[meta_idx] = m_global; tmp_sum[meta_idx] = l_global;
        }
        long long out_base = (long long)head_idx * num_splits * head_dim + (long long)split_idx * head_dim;
        #pragma unroll
        for(int k = 0; k < VEC_SIZE; ++k) tmp_out[out_base + d_offset + k] = out_vals[k];
    }
}
__global__ void reduce_attn_kernel(
    const float* __restrict__ tmp_out, const float* __restrict__ tmp_max, 
    const float* __restrict__ tmp_sum, bf16* __restrict__ out, int num_splits, int head_dim
) {
    int head_idx = blockIdx.x;
    int tid = threadIdx.x;
    __shared__ float s_max; __shared__ float s_sum;

    if (tid < WARP_SIZE) {
        float local_max = -1e20f;
        for (int s = tid; s < num_splits; s += WARP_SIZE) {
            local_max = fmaxf(local_max, tmp_max[head_idx * num_splits + s]);
        }
        float head_max = warp_reduce_max(local_max);
        if (tid == 0) s_max = head_max;
    }
    __syncthreads();

    if (tid < WARP_SIZE) {
        float head_max = s_max;
        float local_sum = 0.0f;
        for (int s = tid; s < num_splits; s += WARP_SIZE) {
            float m_s = tmp_max[head_idx * num_splits + s];
            float l_s = tmp_sum[head_idx * num_splits + s];
            if (m_s > -1e20f) local_sum += l_s * __expf(m_s - head_max);
        }
        float head_sum = warp_reduce_sum(local_sum);
        if (tid == 0) s_sum = head_sum;
    }
    __syncthreads();

    if (tid >= head_dim) return;

    float global_max = s_max; float global_sum = s_sum; float acc = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        float m_s = tmp_max[head_idx * num_splits + s];
        if (m_s <= -1e20f) continue;
        long long out_idx = (long long)head_idx * num_splits * head_dim + (long long)s * head_dim + tid;
        acc += tmp_out[out_idx] * __expf(m_s - global_max);
    }
    float final_val = (global_sum > 0.0f) ? (acc / global_sum) : 0.0f;
    bf16* out_ptr = out + (size_t)0 * (gridDim.x * head_dim) + head_idx * head_dim;
    out_ptr[tid] = fp32_to_bf16(final_val);
}

Tensor custom_paged_attn(
    const Tensor& query, const Tensor& key_cache, const Tensor& value_cache,
    const std::vector<int64_t>& query_lens, const std::vector<int64_t>& kv_lens,
    Tensor block_tables, double scale, double soft_cap
) {
    TORCH_CHECK(query.is_cuda(), "query must be a HIP tensor");
    int head_dim = query.size(2);
    TORCH_CHECK(head_dim == 128 || head_dim == 256, "Unsupported head size");
    
    auto output = torch::empty(query.sizes(), query.options());

    int batch_size = query_lens.size();
    int block_size = key_cache.size(1);
    int num_heads_q = query.size(1);
    int num_heads_k = key_cache.size(2);
    int k_blk_stride = key_cache.stride(0);
    int k_tok_stride = key_cache.stride(1);
    int k_head_stride = key_cache.stride(2);
    int block_table_stride = block_tables.stride(0);
    float scale_f = (float)scale;
    float soft_cap_f = (float)soft_cap;

    hipStream_t stream = at::hip::getCurrentHIPStream().stream();
    std::vector<int32_t> kv_lens_32(kv_lens.begin(), kv_lens.end());
    
    auto kv_lens_dev = torch::empty(
        {(long)kv_lens_32.size()}, 
        torch::TensorOptions().dtype(torch::kInt32).device(query.device())
    );
    HIP_CHECK(hipMemcpyAsync(kv_lens_dev.data_ptr<int32_t>(), kv_lens_32.data(), 
                   kv_lens_32.size() * sizeof(int32_t), hipMemcpyHostToDevice, stream));
    
    // Pointers
    bf16* q_ptr = (bf16*)query.data_ptr<bf16>();
    bf16* k_ptr = (bf16*)key_cache.data_ptr<bf16>();
    bf16* v_ptr = (bf16*)value_cache.data_ptr<bf16>();
    int32_t* table_ptr = (int32_t*)block_tables.data_ptr<int32_t>();
    int32_t* lens_ptr = (int32_t*)kv_lens_dev.data_ptr<int32_t>();
    bf16* out_ptr = (bf16*)output.data_ptr<bf16>();

    if (batch_size == 1) {
        bool use_split = (kv_lens[0] > 512);
        int num_splits = use_split ? MAX_SPLITS : 1;
        if (kv_lens[0] < num_splits) num_splits = 1;

        if (num_splits > 1) {
            auto float_opts = torch::TensorOptions().dtype(torch::kFloat32).device(query.device());
            auto tmp_out = torch::empty({num_heads_q, num_splits, head_dim}, float_opts);
            auto tmp_max = torch::empty({num_heads_q, num_splits}, float_opts);
            auto tmp_sum = torch::empty({num_heads_q, num_splits}, float_opts);
            
            float* t_out = (float*)tmp_out.data_ptr<float>();
            float* t_max = (float*)tmp_max.data_ptr<float>();
            float* t_sum = (float*)tmp_sum.data_ptr<float>();

            dim3 grid(num_splits, num_heads_q);
            dim3 threads(256);
            size_t smem = sizeof(float) * (4 * 2 + 4 * head_dim + 128); 

            // Explicit native kernel calls
            if (head_dim == 256) {
                if (block_size == 16) {
                    split_attn_kernel<4, 16><<<grid, threads, smem, stream>>>(
                        q_ptr, k_ptr, v_ptr, table_ptr, lens_ptr, t_out, t_max, t_sum,
                        block_table_stride, k_blk_stride, k_tok_stride, k_head_stride,
                        num_heads_q, num_heads_k, head_dim, num_splits, scale_f, soft_cap_f);
                } else {
                    split_attn_kernel<4, 32><<<grid, threads, smem, stream>>>(
                        q_ptr, k_ptr, v_ptr, table_ptr, lens_ptr, t_out, t_max, t_sum,
                        block_table_stride, k_blk_stride, k_tok_stride, k_head_stride,
                        num_heads_q, num_heads_k, head_dim, num_splits, scale_f, soft_cap_f);
                }
            } else { // head_dim == 128
                if (block_size == 16) {
                    split_attn_kernel<2, 16><<<grid, threads, smem, stream>>>(
                        q_ptr, k_ptr, v_ptr, table_ptr, lens_ptr, t_out, t_max, t_sum,
                        block_table_stride, k_blk_stride, k_tok_stride, k_head_stride,
                        num_heads_q, num_heads_k, head_dim, num_splits, scale_f, soft_cap_f);
                } else {
                    split_attn_kernel<2, 32><<<grid, threads, smem, stream>>>(
                        q_ptr, k_ptr, v_ptr, table_ptr, lens_ptr, t_out, t_max, t_sum,
                        block_table_stride, k_blk_stride, k_tok_stride, k_head_stride,
                        num_heads_q, num_heads_k, head_dim, num_splits, scale_f, soft_cap_f);
                }
            }
            CHECK_LAST_ERROR();

            dim3 grid_red(num_heads_q, 1);
            reduce_attn_kernel<<<grid_red, head_dim, 0, stream>>>(
                t_out, t_max, t_sum, out_ptr, num_splits, head_dim);
            CHECK_LAST_ERROR();
            return output;
        }
    }

    // Universal kernel
    dim3 threads(256); 
    size_t smem = sizeof(float) * (4 * 2 + 4 * head_dim + 128); 
    dim3 grid(batch_size, num_heads_q);
    
    if (head_dim == 256) {
        if (block_size == 16) {
            universal_attn_kernel<4, 16><<<grid, threads, smem, stream>>>(
                q_ptr, k_ptr, v_ptr, table_ptr, lens_ptr, out_ptr,
                block_table_stride, k_blk_stride, k_tok_stride, k_head_stride,
                num_heads_q, num_heads_k, head_dim, scale_f, soft_cap_f);
        } else {
            universal_attn_kernel<4, 32><<<grid, threads, smem, stream>>>(
                q_ptr, k_ptr, v_ptr, table_ptr, lens_ptr, out_ptr,
                block_table_stride, k_blk_stride, k_tok_stride, k_head_stride,
                num_heads_q, num_heads_k, head_dim, scale_f, soft_cap_f);
        }
    } else { // head_dim == 128
        if (block_size == 16) {
            universal_attn_kernel<2, 16><<<grid, threads, smem, stream>>>(
                q_ptr, k_ptr, v_ptr, table_ptr, lens_ptr, out_ptr,
                block_table_stride, k_blk_stride, k_tok_stride, k_head_stride,
                num_heads_q, num_heads_k, head_dim, scale_f, soft_cap_f);
        } else {
            universal_attn_kernel<2, 32><<<grid, threads, smem, stream>>>(
                q_ptr, k_ptr, v_ptr, table_ptr, lens_ptr, out_ptr,
                block_table_stride, k_blk_stride, k_tok_stride, k_head_stride,
                num_heads_q, num_heads_k, head_dim, scale_f, soft_cap_f);
        }
    }
    CHECK_LAST_ERROR();

    return output;
}

PYBIND11_MODULE(custom_attn, m) {
    m.def("custom_paged_attn", &custom_paged_attn, "Paged Attention");
}