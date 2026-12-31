#include <algorithm>
#include <cstdint>
#include <limits>
#include <mutex>
#include <type_traits>
#include <vector>
#include "ms_deform_attn_backward_cuda.h"
#include "ms_deform_attn_forward_cuda.h"
#include <c10/cuda/CUDAGuard.h>

#include <ATen/ATen.h>
#include <ATen/OpMathType.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>

namespace overdrive
{

    constexpr int queries_per_tile = 32;
    constexpr int small_query_limit = 2048;

    static bool use_specialized_kernels(int levels)
    {
        return (levels == 3 || levels == 4) && at::cuda::getCurrentDeviceProperties()->major >= 8;
    }

    template <typename Kernel>
    struct Launch
    {
        Kernel kernel;
        int threads;
    };

    // Cache the maximum-residency candidates per device and kernel family.
    // Builder types distinguish storage dtype, vector width and gradient tiling.
    // Only the selection among ties depends on the shape of this batch chunk.
    template <typename Kernel, typename Builder>
    static Launch<Kernel> select_launch(int device, int64_t work, Builder build)
    {
        struct Plan
        {
            std::once_flag ready;
            int sms;
            std::vector<Launch<Kernel>> choices;
        };
        static std::vector<Plan> plans(c10::cuda::device_count());
        auto& plan = plans.at(device);
        std::call_once(
            plan.ready,
            [&] {
                plan.sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
                int peak = 0;
                build(
                    [&](Kernel kernel, int threads) {
                        // CUDA accounts for actual registers (including PTX JIT),
                        // static shared memory and hardware limits. No dynamic smem.
                        int blocks;
                        C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, threads, 0));
                        const int resident = blocks * threads;
                        if (resident > peak)
                        {
                            peak = resident;
                            plan.choices.clear();
                        }
                        if (resident && resident == peak)
                        {
                            plan.choices.push_back({kernel, threads});
                        }
                    }
                );
                TORCH_CHECK(peak > 0, "No resident block size for MSDA");
            }
        );

        // Candidates are added in ascending order. Keep enough parallelism
        // on small grids, and prefer larger blocks on large grids.
        for (auto it = plan.choices.rbegin(); it != plan.choices.rend(); ++it)
        {
            if (work >= int64_t(it->threads) * plan.sms)
            {
                return *it;
            }
        }
        return plan.choices.front();
    }

    template <typename T>
    using ForwardKernel = decltype(&ms_deformable_im2col_warp_kernel<T, 1>);
    template <typename T>
    using BackwardKernel = decltype(&ms_deformable_col2im_ordered_kernel<T, 4, queries_per_tile>);

    // The forward and cast kernels have no block-dependent shared memory.
    // Only full pairs of warps are candidates.
    template <typename Kernel, typename Add>
    static void add_warp_pairs(Kernel kernel, Add add)
    {
        cudaFuncAttributes attr;
        C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, kernel));
        for (int threads = 64; threads <= attr.maxThreadsPerBlock; threads += 64)
        {
            add(kernel, threads);
        }
    }

    template <typename T, int Pack>
    static Launch<ForwardKernel<T>> forward_launch(int device, int64_t rows)
    {
        // Aim for four blocks per SM.
        return select_launch<ForwardKernel<T>>(
            device,
            rows * (32 / Pack) / 4,
            [](auto add) {
                add_warp_pairs(ms_deformable_im2col_warp_kernel<T, Pack>, add);
            }
        );
    }

    template <typename T>
    static int grad_cast_threads(int device, int vectors)
    {
        using Kernel = decltype(&ms_deformable_cast_grad_kernel<T>);
        return select_launch<Kernel>(
            device,
            vectors,
            [](auto add) {
                add_warp_pairs(ms_deformable_cast_grad_kernel<T>, add);
            }
        ).threads;
    }

    template <typename T, bool Split>
    static Launch<BackwardKernel<T>> backward_launch(int device, int64_t rows)
    {
        // The shared tile size depends on the warp count. Query each compiled
        // kernel separately. Split decoders prefer the smallest maximizer.
        // Tiled kernels target 32 blocks per SM (one warp per query/head).
        return select_launch<BackwardKernel<T>>(
            device,
            Split ? 0 : rows,
            [](auto add) {
                if constexpr (Split)
                {
                    add(ms_deformable_col2im_ordered_kernel<T, 2, queries_per_tile, Split>, 2 * 32);
                }
                add(ms_deformable_col2im_ordered_kernel<T, 4, queries_per_tile, Split>, 4 * 32);
                if constexpr (!Split)
                {
                    add(ms_deformable_col2im_ordered_kernel<T, 8, queries_per_tile, Split>, 8 * 32);
                    add(ms_deformable_col2im_ordered_kernel<T, 16, queries_per_tile, Split>, 16 * 32);
                }
            }
        );
    }

    // Check metadata only. Reading shapes or starts on the host would synchronize CUDA.
    static int check_inputs(
        const at::Tensor& value,
        const at::Tensor& shapes,
        const at::Tensor& starts,
        const at::Tensor& loc,
        const at::Tensor& weight,
        int im2col_step
    )
    {
        TORCH_CHECK(value.is_cuda() && shapes.device() == value.device() && starts.device() == value.device() && loc.device() == value.device() && weight.device() == value.device(), "All inputs must be on the same CUDA device");
        TORCH_CHECK(value.is_contiguous() && shapes.is_contiguous() && starts.is_contiguous() && loc.is_contiguous() && weight.is_contiguous(), "All inputs must be contiguous");
        TORCH_CHECK(value.dim() == 4 && value.size(3) > 0 && shapes.dim() == 2 && shapes.size(1) == 2 && starts.dim() == 1 && starts.size(0) == shapes.size(0), "Invalid value or pyramid shape");
        TORCH_CHECK(loc.dim() == 6 && loc.size(0) == value.size(0) && loc.size(2) == value.size(2) && loc.size(3) == shapes.size(0) && loc.size(5) == 2 && weight.sizes() == loc.sizes().slice(0, 5), "Expected locations [B,Q,H,L,P,2] and weights [B,Q,H,L,P]");

        TORCH_CHECK(value.size(1) > 0 || !loc.numel(), "Sampling requires a nonempty value pyramid");
        const auto acc_type = value.scalar_type() == at::kDouble ? at::kDouble : at::kFloat;
        TORCH_CHECK(loc.scalar_type() == acc_type && weight.scalar_type() == acc_type, "MSDA sampling locations and weights must have dtype ", acc_type);
        const int64_t batch = value.size(0);
        const int step = std::min<int64_t>(batch, im2col_step);
        TORCH_CHECK(step > 0 && batch % step == 0, "im2col_step must be positive and divide the batch after clipping");
        // Pointer offsets between chunks are 64-bit, kernel indices within a chunk are 32-bit.
        const int64_t limit = std::numeric_limits<int>::max();
        TORCH_CHECK(value.numel() / (batch / step) <= limit && loc.numel() / (batch / step) <= limit && step * loc.size(1) * value.size(2) * value.size(3) <= limit, "MSDA chunk exceeds 32-bit indexing. Reduce im2col_step");
        return step;
    }

    static bool mixed_precision(at::ScalarType dtype)
    {
        return dtype == at::kHalf || dtype == at::kBFloat16;
    }

    // Each warp loads up to 32 samples. grid.y and grid.z are limited to 65535.
    static bool use_warp_kernel(at::ScalarType dtype, int channels, int levels, int points, int step)
    {
        return channels == 32 && points == 4 && levels > 0 && levels <= 8 && step <= 65535 && (dtype == at::kFloat || (mixed_precision(dtype) && at::cuda::getCurrentDeviceProperties()->major >= 8));
    }

    at::Tensor ms_deform_attn_forward_cuda(
        const at::Tensor &value,
        const at::Tensor &spatial_shapes,
        const at::Tensor &level_start_index,
        const at::Tensor &sampling_loc,
        const at::Tensor &attn_weight,
        const int im2col_step
    )
    {
        const int step = check_inputs(value, spatial_shapes, level_start_index, sampling_loc, attn_weight, im2col_step);
        const c10::cuda::CUDAGuard device_guard(value.device());
        const int64_t batch = value.size(0);
        const int spatial_size = value.size(1);
        const int num_heads = value.size(2);
        const int channels = value.size(3);
        const int num_levels = spatial_shapes.size(0);
        const int num_query = sampling_loc.size(1);
        const int num_point = sampling_loc.size(4);

        const bool use_warp = use_warp_kernel(value.scalar_type(), channels, num_levels, num_point, step) && num_heads <= 65535;
        const bool mixed = mixed_precision(value.scalar_type());
        // Generic shapes keep the existing FP32/FP64 kernels.
        const auto compute_type = mixed && !use_warp ? at::kFloat : value.scalar_type();
        auto output = at::empty({batch, num_query, int64_t(num_heads) * channels}, value.options().dtype(compute_type));
        if (output.numel() == 0)
        {
            return output.to(value.scalar_type());
        }

        const auto stream = at::cuda::getCurrentCUDAStream();
        const auto* shapes = spatial_shapes.data_ptr<int64_t>();
        const auto* starts = level_start_index.data_ptr<int64_t>();
        const int64_t rows = int64_t(num_query) * num_heads;
        const int64_t value_size = int64_t(spatial_size) * num_heads * channels;
        const auto& input = compute_type == value.scalar_type() ? value : value.to(compute_type);
        auto launch = [&](auto scalar) {
            using T = decltype(scalar);
            using Acc = at::opmath_type<T>;
            const auto* v = input.data_ptr<T>();
            const auto* loc = sampling_loc.data_ptr<Acc>();
            const auto* weight = attn_weight.data_ptr<Acc>();
            auto* out = output.data_ptr<T>();
            if constexpr (!std::is_same_v<T, double>)
            {
                if (use_warp)
                {
                    // A complete head keeps the same alignment across chunks.
                    const uintptr_t addresses = reinterpret_cast<uintptr_t>(v) | reinterpret_cast<uintptr_t>(out);
                    int pack = 1;
                    if (use_specialized_kernels(num_levels) && addresses % (2 * sizeof(T)) == 0)
                    {
                        // Four half/bfloat16 channels need only eight bytes, even for small queries.
                        const bool wide = mixed || num_query > small_query_limit;
                        pack = (wide && addresses % (4 * sizeof(T)) == 0) ? 4 : 2;
                    }
                    const int device = value.get_device();
                    Launch<ForwardKernel<T>> forward{ms_deformable_im2col_warp_kernel<T, 1>, 128};
                    if (pack == 4)
                    {
                        forward = forward_launch<T, 4>(device, step * rows);
                    }
                    else if (pack == 2)
                    {
                        forward = forward_launch<T, 2>(device, step * rows);
                    }
                    const dim3 grid(GET_BLOCKS(num_query, forward.threads * pack / 32), num_heads, step);
                    for (int64_t n = 0; n < batch; n += step)
                    {
                        const int64_t sample = n * rows * num_levels * num_point;
                        forward.kernel<<<grid, forward.threads, 0, stream>>>(v + n * value_size, shapes, starts, loc + 2 * sample, weight + sample, spatial_size, num_heads, num_levels, num_query, out + n * rows * channels);
                        C10_CUDA_KERNEL_LAUNCH_CHECK();
                    }
                    return;
                }
            }
            if constexpr (std::is_same_v<T, Acc>)
            {
                for (int64_t n = 0; n < batch; n += step)
                {
                    const int64_t sample = n * rows * num_levels * num_point;
                    ms_deformable_im2col_cuda(stream, v + n * value_size, shapes, starts, loc + 2 * sample, weight + sample, step, spatial_size, num_heads, channels, num_levels, num_query, num_point, out + n * rows * channels);
                }
            }
        };
        AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, compute_type, "ms_deform_attn_forward_cuda", [&] { launch(scalar_t{}); });
        return compute_type == value.scalar_type() ? output : output.to(value.scalar_type());
    }


    std::vector<at::Tensor> ms_deform_attn_backward_cuda(
        const at::Tensor &value,
        const at::Tensor &spatial_shapes,
        const at::Tensor &level_start_index,
        const at::Tensor &sampling_loc,
        const at::Tensor &attn_weight,
        const at::Tensor &grad_output,
        const int im2col_step
    )
    {
        const int step = check_inputs(value, spatial_shapes, level_start_index, sampling_loc, attn_weight, im2col_step);
        TORCH_CHECK(grad_output.device() == value.device() && grad_output.is_contiguous(), "grad_output must be contiguous and on the same device as value");
        const c10::cuda::CUDAGuard device_guard(value.device());
        const int64_t batch = value.size(0);
        const int spatial_size = value.size(1);
        const int num_heads = value.size(2);
        const int channels = value.size(3);
        const int num_levels = spatial_shapes.size(0);
        const int num_query = sampling_loc.size(1);
        const int num_point = sampling_loc.size(4);

        const bool use_warp = use_warp_kernel(value.scalar_type(), channels, num_levels, num_point, step) && num_query <= queries_per_tile * 65535;

        TORCH_CHECK(grad_output.scalar_type() == value.scalar_type(), "grad_output must match value dtype");
        const bool mixed = mixed_precision(value.scalar_type());
        // Generic shapes keep the existing FP32/FP64 kernels.
        const auto compute_type = mixed && !use_warp ? at::kFloat : value.scalar_type();
        const auto stream = at::cuda::getCurrentCUDAStream();
        auto grad_value = at::empty_like(value, value.options().dtype(compute_type));
        auto grad_sampling_loc = use_warp ? at::empty_like(sampling_loc) : at::zeros_like(sampling_loc);
        auto grad_attn_weight = use_warp ? at::empty_like(attn_weight) : at::zeros_like(attn_weight);
        const int64_t rows = int64_t(num_query) * num_heads;
        const int64_t value_size = int64_t(spatial_size) * num_heads * channels;
        TORCH_CHECK(grad_output.numel() == batch * rows * channels, "Invalid grad_output size");
        // The mixed warp path overwrites grad_value after accumulating in scratch.
        if (grad_value.numel() && !(mixed && use_warp && rows))
        {
            C10_CUDA_CHECK(cudaMemsetAsync(grad_value.data_ptr(), 0, grad_value.nbytes(), stream));
        }
        if (!rows)
        {
            return {grad_value.to(value.scalar_type()), grad_sampling_loc, grad_attn_weight};
        }

        const auto* shapes = spatial_shapes.data_ptr<int64_t>();
        const auto* starts = level_start_index.data_ptr<int64_t>();
        const auto& input = compute_type == value.scalar_type() ? value : value.to(compute_type);
        const auto& upstream = compute_type == value.scalar_type() ? grad_output : grad_output.to(compute_type);
        auto launch = [&](auto scalar) {
            using T = decltype(scalar);
            using Acc = at::opmath_type<T>;
            const auto* grad = upstream.data_ptr<T>();
            const auto* v = input.data_ptr<T>();
            const auto* loc = sampling_loc.data_ptr<Acc>();
            const auto* weight = attn_weight.data_ptr<Acc>();
            auto* dv = grad_value.data_ptr<T>();
            auto* dloc = grad_sampling_loc.data_ptr<Acc>();
            auto* dw = grad_attn_weight.data_ptr<Acc>();
            if constexpr (!std::is_same_v<T, double>)
            {
                if (use_warp)
                {
                    const int device = value.get_device();
                    const bool specialized = use_specialized_kernels(num_levels);
                    const bool split = specialized && num_query <= small_query_limit;
                    Launch<BackwardKernel<T>> backward{ms_deformable_col2im_ordered_kernel<T, 4, queries_per_tile>, 128};
                    if (specialized)
                    {
                        backward = split ? backward_launch<T, true>(device, step * rows) : backward_launch<T, false>(device, step * rows);
                    }
                    const int warps = backward.threads / 32;
                    const dim3 grid = split ? dim3(GET_BLOCKS(rows * num_levels, warps), 1, step) : dim3(num_heads * (queries_per_tile / warps), GET_BLOCKS(num_query, queries_per_tile), step);
                    at::Tensor scratch;
                    int threads = 0;
                    const int vectors = step * value_size / 4;
                    if constexpr (!std::is_same_v<T, float>)
                    {
                        // Reuse the FP32 atomic accumulator across batch chunks.
                        scratch = at::empty({step * value_size}, value.options().dtype(at::kFloat));
                        threads = grad_cast_threads<T>(device, vectors);
                    }
                    for (int64_t n = 0; n < batch; n += step)
                    {
                        const int64_t sample = n * rows * num_levels * num_point;
                        float* buffer;
                        if constexpr (std::is_same_v<T, float>)
                        {
                            buffer = dv + n * value_size;
                        }
                        else
                        {
                            buffer = scratch.data_ptr<float>();
                            C10_CUDA_CHECK(cudaMemsetAsync(buffer, 0, scratch.nbytes(), stream));
                        }
                        backward.kernel<<<grid, backward.threads, 0, stream>>>(grad + n * rows * channels, v + n * value_size, shapes, starts, loc + 2 * sample, weight + sample, spatial_size, num_heads, num_levels, num_query, buffer, dloc + 2 * sample, dw + sample);
                        C10_CUDA_KERNEL_LAUNCH_CHECK();
                        if constexpr (!std::is_same_v<T, float>)
                        {
                            ms_deformable_cast_grad_kernel<T><<<GET_BLOCKS(vectors, threads), threads, 0, stream>>>(reinterpret_cast<const float4*>(buffer), dv + n * value_size, vectors);
                            C10_CUDA_KERNEL_LAUNCH_CHECK();
                        }
                    }
                    return;
                }
            }
            if constexpr (std::is_same_v<T, Acc>)
            {
                for (int64_t n = 0; n < batch; n += step)
                {
                    const int64_t sample = n * rows * num_levels * num_point;
                    ms_deformable_col2im_cuda(stream, grad + n * rows * channels, v + n * value_size, shapes, starts, loc + 2 * sample, weight + sample, step, spatial_size, num_heads, channels, num_levels, num_query, num_point, dv + n * value_size, dloc + 2 * sample, dw + sample);
                }
            }
        };
        AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, compute_type, "ms_deform_attn_backward_cuda", [&] { launch(scalar_t{}); });
        if (compute_type != value.scalar_type())
        {
            grad_value = grad_value.to(value.scalar_type());
        }
        return {grad_value, grad_sampling_loc, grad_attn_weight};
    }

} // namespace overdrive
