#pragma once

#include "ms_deform_attn_im2col_cuda.h"

// FP32 accumulation, 32 channels, four samples per level and at most eight levels.
// One warp per (batch, query, head), optionally split across feature levels.
// Each lane owns a sample during metadata loads and a channel during interpolation.
template <typename T, int Warps, int Queries, bool SplitLevels = false>
__global__ void ms_deformable_col2im_ordered_kernel(
    const T* __restrict__ grad_col,
    const T* __restrict__ data_value,
    const int64_t* __restrict__ data_spatial_shapes,
    const int64_t* __restrict__ data_level_start_index,
    const float* __restrict__ data_sampling_loc,
    const float* __restrict__ data_attn_weight,
    const int spatial_size,
    const int num_heads,
    const int num_levels,
    const int num_query,
    float* __restrict__ grad_value,
    float* __restrict__ grad_sampling_loc,
    float* __restrict__ grad_attn_weight
)
{
    constexpr unsigned mask = 0xffffffffu;
    constexpr int points = 4;
    // Three rows per point (x, y and weight). Padding avoids bank conflicts
    // when reading across rows after writing across channels.
    __shared__ float tile[Warps][points * 3][33];
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    static_assert(Queries % Warps == 0, "Query tiles require a whole number of blocks");
    const int batch = blockIdx.z;
    int head, index, first_level;
    if constexpr (SplitLevels)
    {
        // For small decoders expose a separate warp for every feature level.
        const int tid = blockIdx.x * Warps + warp;
        if (tid >= num_query * num_heads * num_levels)
        {
            return;
        }
        first_level = tid % num_levels;
        index = batch * num_query * num_heads + tid / num_levels;
        head = index % num_heads;
    }
    else
    {
        constexpr int blocks = Queries / Warps;
        head = blockIdx.x / blocks;
        const int query = blockIdx.y * Queries + (blockIdx.x % blocks) * Warps + warp;
        if (query >= num_query)
        {
            return;
        }
        index = (batch * num_query + query) * num_heads + head;
        first_level = 0;
    }
    const int levels = SplitLevels ? 1 : num_levels;
    const float top_grad = grad_col[index * 32 + lane];
    const int base = (index * num_levels + first_level) * points;
    float x = 0;
    float y = 0;
    float weight = 0;
    if (lane < levels * points)
    {
        x = data_sampling_loc[(base + lane) * 2];
        y = data_sampling_loc[(base + lane) * 2 + 1];
        weight = data_attn_weight[base + lane];
    }

    for (int local_level = 0; local_level < levels; ++local_level)
    {
        const int level = first_level + local_level;
        const int height = data_spatial_shapes[level * 2];
        const int width = data_spatial_shapes[level * 2 + 1];
        const int start = data_level_start_index[level];
        const int offset = (batch * spatial_size + start) * num_heads * 32;
        const T* value = data_value + offset;
        float* grad = grad_value + offset;
        #pragma unroll
        for (int p = 0; p < points; ++p)
        {
            const int src = local_level * points + p;
            const float h = __shfl_sync(mask, y, src) * height - 0.5;
            const float w = __shfl_sync(mask, x, src) * width - 0.5;
            const float attn = __shfl_sync(mask, weight, src);
            float dloc[2] = {0, 0};
            float dw = 0;
            if (h > -1 && w > -1 && h < height && w < width)
            {
                ms_deform_attn_col2im_bilinear<float>(value, height, width, num_heads, 32, h, w, head, lane, top_grad, attn, grad, dloc, &dw);
            }
            tile[warp][p * 2][lane] = dloc[0];
            tile[warp][p * 2 + 1][lane] = dloc[1];
            tile[warp][points * 2 + p][lane] = dw;
        }
        __syncwarp();
        // Reduce the twelve rows in parallel. Within each row retain the
        // original 0..31 addition order. grad_value still uses atomicAdd.
        if (lane < points * 3)
        {
            float sum = tile[warp][lane][0];
            #pragma unroll
            for (int c = 1; c < 32; ++c)
            {
                sum += tile[warp][lane][c];
            }
            const int first = base + local_level * points;
            if (lane < points * 2)
            {
                grad_sampling_loc[first * 2 + lane] = sum;
            }
            else
            {
                grad_attn_weight[first + lane - points * 2] = sum;
            }
        }
        __syncwarp();
    }
}

// Each chunk contains a multiple of 32 elements. Conversion must run after all
// atomic updates to the FP32 scratch buffer, on the same stream.
template <typename T>
__global__ void ms_deformable_cast_grad_kernel(const float4* source, T* dest, int count)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
    {
        struct alignas(4 * sizeof(T)) Packed
        {
            T x;
            T y;
            T z;
            T w;
        };
        const float4 v = source[i];
        reinterpret_cast<Packed*>(dest)[i] = {T(v.x), T(v.y), T(v.z), T(v.w)};
    }
}
