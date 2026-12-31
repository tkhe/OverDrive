#pragma once

#include "ms_deform_attn_im2col_cuda.h"

// One aligned load per corner supplies adjacent channels of a single head.
template <typename T, int Channels>
struct alignas(Channels * sizeof(T)) MSDAChannels
{
    T data[Channels];
};

// Independent groups of 8, 16 or 32 lanes process neighboring queries
// from the same head. Each group owns all 32 output channels of its query.
template <typename T, int Channels>
__global__ void ms_deformable_im2col_warp_kernel(
    const T* __restrict__ value,
    const int64_t* __restrict__ shapes,
    const int64_t* __restrict__ starts,
    const float* __restrict__ locations,
    const float* __restrict__ weights,
    const int spatial_size,
    const int num_heads,
    const int num_levels,
    const int num_query,
    T* __restrict__ output
)
{
    static_assert(Channels == 1 || Channels == 2 || Channels == 4);
    using Vector = MSDAChannels<T, Channels>;
    constexpr int width = 32 / Channels;
    constexpr int points = 4;
    const int query = (blockIdx.x * blockDim.x + threadIdx.x) / width;
    const unsigned mask = __ballot_sync(0xffffffffu, query < num_query);
    if (query >= num_query)
    {
        return;
    }

    const int batch = blockIdx.z;
    const int head = blockIdx.y;
    const int index = (batch * num_query + query) * num_heads + head;
    const int lane = threadIdx.x % width;
    const int stride = num_heads * width;
    const auto* vectors = reinterpret_cast<const Vector*>(value);
    // Keep the original FP32 interpolation and round just once at the output.
    float sum[Channels] = {};

    // One lane computes one sample's metadata. For four channels, process two
    // levels per group of eight samples. Keep the original sample order.
    for (int first = 0; first < num_levels * points; first += width)
    {
        int offset = 0;
        int row_stride = 0;
        int valid = 0;
        float weight = 0;
        float a = 0;
        float b = 0;
        float c = 0;
        float d = 0;
        if (first + lane < num_levels * points)
        {
            const int level = (first + lane) / points;
            const int sample = index * num_levels * points + first + lane;
            const int height = shapes[2 * level];
            const int spatial_w = shapes[2 * level + 1];
            const int start = starts[level];
            weight = weights[sample];
            // Match the original FP32 multiplication and half-pixel subtraction.
            const float y = locations[2 * sample + 1] * height - 0.5;
            const float x = locations[2 * sample] * spatial_w - 0.5;
            if (y > -1 && x > -1 && y < height && x < spatial_w)
            {
                const int iy = floorf(y);
                const int ix = floorf(x);
                const float ly = y - iy;
                const float lx = x - ix;
                row_stride = spatial_w * stride;
                offset = (batch * spatial_size + start + iy * spatial_w + ix) * stride;
                valid = (iy >= 0 && ix >= 0) | ((iy >= 0 && ix + 1 < spatial_w) << 1)
                      | ((iy + 1 < height && ix >= 0) << 2) | ((iy + 1 < height && ix + 1 < spatial_w) << 3);
                a = (1 - ly) * (1 - lx);
                b = (1 - ly) * lx;
                c = ly * (1 - lx);
                d = ly * lx;
            }
        }

        const int count = min(width, num_levels * points - first);
        #pragma unroll 4
        for (int src = 0; src < count; ++src)
        {
            const int pos = __shfl_sync(mask, offset, src, width) + head * width + lane;
            const int dy = __shfl_sync(mask, row_stride, src, width);
            const int corners = __shfl_sync(mask, valid, src, width);
            const Vector v1 = (corners & 1) ? vectors[pos] : Vector{};
            const Vector v2 = (corners & 2) ? vectors[pos + stride] : Vector{};
            const Vector v3 = (corners & 4) ? vectors[pos + dy] : Vector{};
            const Vector v4 = (corners & 8) ? vectors[pos + dy + stride] : Vector{};
            const float w1 = __shfl_sync(mask, a, src, width);
            const float w2 = __shfl_sync(mask, b, src, width);
            const float w3 = __shfl_sync(mask, c, src, width);
            const float w4 = __shfl_sync(mask, d, src, width);
            const float attn = __shfl_sync(mask, weight, src, width);
            #pragma unroll
            for (int ch = 0; ch < Channels; ++ch)
            {
                const float val = w1 * float(v1.data[ch]) + w2 * float(v2.data[ch]) + w3 * float(v3.data[ch]) + w4 * float(v4.data[ch]);
                if (corners)
                {
                    sum[ch] += val * attn;
                }
            }
        }
    }
    Vector result;
    #pragma unroll
    for (int ch = 0; ch < Channels; ++ch)
    {
        result.data[ch] = T(sum[ch]);
    }
    reinterpret_cast<Vector*>(output)[index * width + lane] = result;
}
