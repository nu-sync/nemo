// Port of mlx_audio/lm/models/ssm.py at 93cfb9ff (mlx-lm 0.31.3).
// The pinned file credits Apple Inc. and the Cartesia SSD implementation.
#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#include "mlx/backend/metal/event.h"
#include "mlx/mlx.h"
#include "mlx/fast.h"
#include "mlx/primitives.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace ml = mlx::core;
#include "mamba_dt_registry.h"
using ml::array;
constexpr int heads = 64, hidden = 64, groups = 8, state_dim = 128;
constexpr int conv_width = 6144, proj_width = 10304, repeats = heads / groups;
constexpr int step_size = 256;

array bf16(const uint16_t* data, ml::Shape shape) {
    return ml::view(array(data, std::move(shape), ml::uint16), ml::bfloat16);
}

array conv_group(const array& conv, int rows, int start, int width, int n, int d) {
    return ml::astype(ml::reshape(
        ml::slice(conv, {0, 0, start}, {1, rows, start + width}),
        {1, rows, n, d}), ml::float32);
}

const auto compute_dt = ml::compile([](const std::vector<array>& inputs) {
    return std::vector<array>{ml::logaddexp(ml::astype(inputs[0], ml::float32) + inputs[1], array(0.0f))};
});

const auto compute_initial_dt = ml::compile([](const std::vector<array>& inputs) {
    auto dt = ml::logaddexp(ml::astype(inputs[0], ml::float32) + inputs[1], array(0.0f));
    return std::vector<array>{dt, ml::exp(-ml::exp(inputs[2]) * dt)};
});

const char* single_source = R"(
    const uint head = thread_position_in_grid.z;
    const uint group = head / 8;
    const uint d = thread_position_in_grid.y;
    const uint lane = thread_position_in_threadgroup.x;
    const uint offset = (head * 64 + d) * 128;
    const float delta = dt[head];
    const float a = -fast::exp(static_cast<float>(A_log[head]));
    const float decay = fast::exp(a * delta);
    const float x = X[head * 64 + d];
    float acc = 0.0f;
    for (uint i = 0; i < 4; ++i) {
        const uint s = lane * 4 + i;
        const uint group_s = group * 128 + s;
        const float dB_by_x = x * delta * B[group_s];
        const float value = decay * state_in[offset + s] + dB_by_x;
        state_out[offset + s] = value;
        acc += value * C[group_s];
    }
    acc = simd_sum(acc);
    if (thread_index_in_simdgroup == 0)
        out[head * 64 + d] = acc + x * D[head];
)";

const char* initial_source = R"(
    const int length = static_cast<int>(sequence_length[0]);
    const uint head = thread_position_in_grid.z;
    const uint group = head / 8;
    const uint d = thread_position_in_grid.y;
    const uint lane = thread_position_in_threadgroup.x;
    float local_state[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int t = 0; t < length; ++t) {
        const uint token_head = t * 64 + head;
        const uint token_group = t * 8 + group;
        const float x = X[token_head * 64 + d];
        const float input_scale = x * dt[token_head];
        const float dA = decay[token_head];
        const auto B_ = B + token_group * 128;
        const auto C_ = C + token_group * 128;
        float acc = 0.0f;
        for (uint i = 0; i < 4; ++i) {
            const uint s = lane * 4 + i;
            const float next = dA * local_state[i] + input_scale * B_[s];
            local_state[i] = next;
            acc += next * C_[s];
        }
        acc = simd_sum(acc);
        if (thread_index_in_simdgroup == 0)
            out[token_head * 64 + d] = acc + x * D[head];
    }
    for (uint i = 0; i < 4; ++i)
        state_out[(head * 64 + d) * 128 + lane * 4 + i] = local_state[i];
)";

array time_slice(const array& x, int first, int last) {
    auto start = ml::Shape(x.ndim(), 0);
    auto stop = x.shape();
    start[1] = first;
    stop[1] = last;
    return ml::slice(x, start, stop);
}

// Unmasked fixed batch of one. Preserve the pinned MLX primitive order and
// transpose/reshape layout for all four batched products.
std::pair<array, array> ssd_step(
    const array& dtx, const array& dtA, array B, array C,
    const array& state, bool emit
) {
    const int rows = dtx.shape(1);
    B = ml::transpose(B, {0, 2, 3, 1});
    auto expanded = ml::repeat(ml::expand_dims(ml::swapaxes(dtA, 1, 2), -1), rows, -1);
    auto decay = ml::exp(ml::cumsum(ml::tril(expanded, -1), -2, false, true));
    auto exp_dtA = ml::exp(ml::cumsum(dtA, -2, false, true));
    auto final_decay = ml::slice(decay, {0, 0, rows - 1, 0}, {1, heads, rows, rows});
    final_decay = ml::transpose(final_decay, {0, 3, 1, 2});
    auto B_state = ml::swapaxes(ml::repeat(B, repeats, 1), 2, 3);
    auto dtxdecay = ml::swapaxes(ml::swapaxes(dtx * final_decay, 1, 2), 2, 3);
    auto last_exp = ml::reshape(time_slice(exp_dtA, rows - 1, rows), {1, heads, 1, 1});
    auto next = ml::matmul(dtxdecay, B_state) + last_exp * state;
    if (!emit) return {dtx, next};
    auto CB = ml::repeat(ml::matmul(ml::swapaxes(C, 1, 2), B), repeats, 1);
    auto surrogate = ml::tril(CB * decay, 0);
    auto y = ml::swapaxes(ml::matmul(surrogate, ml::swapaxes(dtx, 1, 2)), 1, 2);
    auto previous = ml::matmul(
        ml::reshape(state, {1, 1, groups, repeats, hidden, state_dim}),
        ml::reshape(C, {1, rows, groups, 1, state_dim, 1}));
    auto y_prev = ml::flatten(ml::squeeze(previous, -1), 2, 3);
    return {y + ml::expand_dims(exp_dtA, -1) * y_prev, next};
}

std::pair<array, array> scan(
    int rows, const array& x, const array& B, const array& C, const array& A_log,
    const array& D, const array& dt, const array& bias, std::optional<array> input_state, bool emit,
    bool cpu
) {
    const ml::Shape state_shape{1, heads, hidden, state_dim};
    if (!input_state.has_value() && !cpu) {
        static const auto kernel = ml::fast::metal_kernel("ssm_initial_kernel",
            {"X", "decay", "B", "C", "D", "dt", "sequence_length"}, {"out", "state_out"},
            initial_source);
        const auto parameters = compute_initial_dt({dt, bias, A_log});
        const auto values = kernel(
            {x, parameters[1], B, C, D, parameters[0], array({static_cast<uint32_t>(rows)})},
            {x.shape(), state_shape}, {ml::float32, ml::float32},
            {32, hidden, heads}, {32, 8, 1}, {}, std::nullopt, false, {});
        return {values[0], values[1]};
    }
    auto state = input_state.has_value() ? *input_state : ml::zeros(state_shape, ml::float32);
    const auto delta = compute_dt({dt, bias})[0];
    if (rows == 1 && !cpu) {
        static const auto kernel = ml::fast::metal_kernel("ssm_kernel",
            {"X", "A_log", "B", "C", "D", "dt", "state_in"}, {"out", "state_out"}, single_source);
        const auto values = kernel(
            {x, A_log, B, C, D, delta, state},
            {x.shape(), state_shape}, {ml::float32, ml::float32},
            {32, hidden, heads}, {32, 8, 1}, {}, std::nullopt, false, {});
        return {values[0], values[1]};
    }
    const auto A = -ml::astype(ml::exp(A_log), delta.dtype());
    const auto dtA = delta * ml::reshape(A, {1, 1, heads});
    const auto dtx = ml::reshape(delta, {1, rows, heads, 1}) * x;
    std::vector<array> chunks;
    for (int i = 0; i < rows; i += step_size) {
        const int end = std::min(i + step_size, rows);
        auto [y, next] = ssd_step(time_slice(dtx, i, end), time_slice(dtA, i, end),
            time_slice(B, i, end), time_slice(C, i, end), state, emit);
        if (emit) chunks.push_back(y);
        state = next;
    }
    return {emit ? ml::concatenate(chunks, 1) + x * ml::reshape(D, {1, 1, heads, 1}) : x, state};
}

extern "C" int nemo_cached_ssd(
    int rows, const uint16_t* projection, const uint16_t* convolution,
    const uint16_t* a, const uint16_t* bias, const uint16_t* skip,
    const float* initial, uint16_t* output, float* end, bool cpu
) noexcept {
    try {
        ml::set_default_device(cpu ? ml::Device::cpu : ml::Device::gpu);
        const auto conv = bf16(convolution, {1, rows, conv_width});
        const auto x = conv_group(conv, rows, 0, heads * hidden, heads, hidden);
        const auto B = conv_group(conv, rows, heads * hidden, groups * state_dim, groups, state_dim);
        const auto C = conv_group(conv, rows, heads * hidden + groups * state_dim, groups * state_dim, groups, state_dim);
        const auto dt = ml::slice(bf16(projection, {1, rows, proj_width}),
            {0, 0, proj_width - heads}, {1, rows, proj_width});
        auto prior = initial ? std::optional<array>(array(initial, {1, heads, hidden, state_dim})) : std::nullopt;
        const auto [y, state] = scan(rows, x, B, C, bf16(a, {heads}), bf16(skip, {heads}),
            dt, bf16(bias, {heads}), prior, output != nullptr, cpu);
        auto state_view = ml::contiguous(state);
        if (output != nullptr) {
            auto y_view = ml::contiguous(ml::astype(y, ml::bfloat16));
            ml::eval(y_view, state_view);
            std::memcpy(output, y_view.data<uint16_t>(), y_view.nbytes());
        } else {
            ml::eval(state_view);
        }
        std::memcpy(end, state_view.data<float>(), state_view.nbytes());
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "[cached-ssd] %s\n", error.what());
        return 1;
    }
}

// The worker retains these MTLBuffers through synchronous evaluation. The MLX
// Metal backend borrows their original allocations. No weight arrays are copied.
ml::allocator::Data retain_metal(MTL::Buffer* buffer) {
    auto hold = NS::RetainPtr(buffer);
    return ml::allocator::Data(ml::allocator::Buffer(buffer), [hold](ml::allocator::Buffer) {});
}

array borrow_metal(void* buffer, ml::Shape shape, ml::Dtype dtype) {
    return array(retain_metal(static_cast<MTL::Buffer*>(buffer)), std::move(shape), dtype);
}

array borrow_bf16(void* buffer, ml::Shape shape) {
    return borrow_metal(buffer, std::move(shape), ml::bfloat16);
}

const auto silu = ml::compile([](const std::vector<array>& inputs) {
    return std::vector<array>{inputs[0] * ml::sigmoid(inputs[0])};
});

std::pair<array, array> project_mamba(
    int rows, void* input, void* norm, void* weight, const array& history,
    void* conv_weight, void* conv_bias
) {
    auto x = ml::fast::rms_norm(borrow_bf16(input, {1, rows, 2688}),
        borrow_bf16(norm, {2688}), 1.e-5f);
    auto projection = ml::matmul(x, ml::transpose(borrow_bf16(weight, {proj_width, 2688})));
    auto conv = ml::slice(projection, {0, 0, 4096}, {1, rows, 4096 + conv_width});
    auto padded = ml::concatenate({history, conv}, 1);
    auto preactivation = ml::conv1d(padded,
        borrow_bf16(conv_weight, {conv_width, 4, 1}), 1, 0, 1, conv_width);
    auto convolution = silu({preactivation + borrow_bf16(conv_bias, {conv_width})})[0];
    return {projection, convolution};
}

array merge_mamba(
    int rows, const array& scouted, const array& projection, void* residual, void* norm, void* weight
) {
    constexpr int width = heads * hidden;
    auto state = ml::astype(ml::reshape(scouted, {1, rows, width}), ml::float32);
    auto gate = ml::slice(projection, {0, 0, 0}, {1, rows, width});
    auto activated = state * silu({ml::astype(gate, ml::float32)})[0];
    auto normalized = ml::fast::rms_norm(ml::reshape(activated, {1, rows, 8, 512}),
        std::nullopt, 1.e-5f);
    auto scaled = ml::astype(ml::flatten(normalized, -2, -1) * borrow_bf16(norm, {width}),
        ml::bfloat16);
    auto y = ml::matmul(scaled, ml::transpose(borrow_bf16(weight, {2688, width})));
    return ml::contiguous(y + borrow_bf16(residual, {1, rows, 2688}));
}

extern "C" int nemo_mamba_project(
    int rows, void* input, void* norm, void* weight, void* history,
    void* conv_weight, void* conv_bias, uint16_t* projected, uint16_t* convolved
) noexcept {
    try {
        ml::set_default_device(ml::Device::gpu);
        auto padding = history ? borrow_bf16(history, {1, 3, conv_width})
                               : ml::zeros({1, 3, conv_width}, ml::bfloat16);
        auto [projection, convolution] = project_mamba(
            rows, input, norm, weight, padding, conv_weight, conv_bias);
        ml::eval(projection, convolution);
        std::memcpy(projected, projection.data<uint16_t>(), projection.nbytes());
        std::memcpy(convolved, convolution.data<uint16_t>(), convolution.nbytes());
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "[mamba-project] %s\n", error.what());
        return 1;
    }
}

extern "C" int nemo_mamba_merge(
    int rows, void* scan, void* projection, void* residual, void* norm,
    void* weight, uint16_t* output
) noexcept {
    try {
        constexpr int width = heads * hidden;
        auto merged = merge_mamba(rows, borrow_bf16(scan, {1, rows, width}),
            borrow_bf16(projection, {1, rows, proj_width}), residual, norm, weight);
        ml::eval(merged);
        std::memcpy(output, merged.data<uint16_t>(), merged.nbytes());
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "[mamba-merge] %s\n", error.what());
        return 1;
    }
}

struct AsyncScan {
    int rows, replay_rows, prior_rows;
    void *projection, *convolution, *a, *bias, *skip;
    void *prior_projection, *prior_convolution, *initial;
    void *rolled, *output, *end;
};

std::pair<array, array> gpu_scan(
    int rows, int extent, void* projection, void* convolution,
    const AsyncScan& ctx, const std::optional<array>& state, bool emit
) {
    auto conv = time_slice(borrow_bf16(convolution, {1, extent, conv_width}), 0, rows);
    auto x = conv_group(conv, rows, 0, heads * hidden, heads, hidden);
    auto B = conv_group(conv, rows, heads * hidden, groups * state_dim, groups, state_dim);
    auto C = conv_group(conv, rows, heads * hidden + groups * state_dim, groups * state_dim, groups, state_dim);
    auto dt = ml::slice(borrow_bf16(projection, {1, extent, proj_width}),
        {0, 0, proj_width - heads}, {1, rows, proj_width});
    return scan(rows, x, B, C, borrow_bf16(ctx.a, {heads}), borrow_bf16(ctx.skip, {heads}),
        dt, borrow_bf16(ctx.bias, {heads}), state, emit, false);
}

auto& stream_encoder() {
    return ml::metal::get_command_encoder(ml::default_stream(ml::Device::gpu));
}

extern "C" void* nemo_mamba_queue() noexcept {
    try {
        ml::set_default_device(ml::Device::gpu);
        mamba_dt::register_library();
        return stream_encoder().get_command_buffer()->commandQueue()->retain();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "[mamba-queue] %s\n", error.what());
        return nullptr;
    }
}

thread_local bool graphs_pending = false;

void check_test_fault() {
#ifdef NEMO_MAMBA_FAULT_INJECTION
    if (std::getenv("NEMO_MAMBA_TEST_AFTER_SUBMIT")) {
        throw std::runtime_error("test fault after Mamba producer submission");
    }
#endif
}

extern "C" int nemo_mamba_graph_barrier() noexcept {
    try {
        // Rust invokes this only after waiting for the downstream logits.
        // Synchronize once to surface the MLX stream's sticky GPU error.
        if (graphs_pending) stream_encoder().synchronize();
        graphs_pending = false;
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "[mamba-async-event] %s\n", error.what());
        return 1;
    }
}

class StoreTrackedBuffer final : public ml::UnaryPrimitive {
 public:
    StoreTrackedBuffer(ml::Stream stream, MTL::Buffer* destination)
        : ml::UnaryPrimitive(stream), destination_(NS::RetainPtr(destination)) {}

    const char* name() const override { return "NemoMambaStoreTrackedBuffer"; }

    void eval_cpu(const std::vector<array>&, array&) override {
        throw std::runtime_error("Mamba store requires Metal");
    }

    void eval_gpu(const std::vector<array>& inputs, array& output) override {
        const auto& source = inputs.at(0);
        if (source.nbytes() % 4 != 0 || source.nbytes() != destination_->length()) {
            throw std::runtime_error("Mamba store byte count differs from destination");
        }
        static const auto pipeline = make_pipeline(ml::metal::device(stream().device).mtl_device());
        output.set_data(retain_metal(destination_.get()));
        auto& encoder = ml::metal::get_command_encoder(stream());
        encoder.set_compute_pipeline_state(pipeline.get());
        encoder.set_input_array(source, 0);
        encoder.set_output_array(output, 1);
        encoder.dispatch_threads(MTL::Size(source.nbytes() / 4, 1, 1), MTL::Size(128, 1, 1));
        encoder.add_temporary(output);
    }

 private:
    static NS::SharedPtr<MTL::ComputePipelineState> make_pipeline(MTL::Device* device) {
        const auto* code = R"(
            #include <metal_stdlib>
            kernel void nemo_mamba_store(device const uint* source [[buffer(0)]],
                                         device uint* output [[buffer(1)]],
                                         uint index [[thread_position_in_grid]]) {
                output[index] = source[index];
            }
        )";
        NS::Error* error = nullptr;
        auto library = NS::TransferPtr(device->newLibrary(
            NS::String::string(code, NS::UTF8StringEncoding), nullptr, &error));
        if (!library) throw std::runtime_error("compile native Mamba store");
        auto function = NS::TransferPtr(library->newFunction(
            NS::String::string("nemo_mamba_store", NS::UTF8StringEncoding)));
        auto pipeline = NS::TransferPtr(device->newComputePipelineState(function.get(), &error));
        if (!pipeline) throw std::runtime_error("create native Mamba store pipeline");
        return pipeline;
    }

    NS::SharedPtr<MTL::Buffer> destination_;
};

extern "C" int nemo_mamba_enqueue(const AsyncScan* context, void** blit_command) noexcept {
    std::vector<array> sources;
    std::vector<array> writes;
    bool current_graph_pending = false;
    *blit_command = nullptr;
    try {
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        const auto& ctx = *context;
        const ml::Shape state_shape{1, heads, hidden, state_dim};
        std::optional<array> initial;
        if (ctx.initial) initial = borrow_metal(ctx.initial, state_shape, ml::float32);
        std::vector<MTL::Buffer*> destinations;
        sources.reserve(3);
        destinations.reserve(3);
        auto write = [&](const array& value, void* destination) {
            sources.push_back(ml::contiguous(value));
            destinations.push_back(static_cast<MTL::Buffer*>(destination));
        };
        if (ctx.replay_rows) {
            initial = ml::contiguous(gpu_scan(ctx.replay_rows, ctx.prior_rows,
                ctx.prior_projection, ctx.prior_convolution, ctx, initial, false).second);
            write(*initial, ctx.rolled);
        }
        auto [y, next] = gpu_scan(ctx.rows, ctx.rows, ctx.projection, ctx.convolution,
            ctx, initial, true);
        write(ml::astype(y, ml::bfloat16), ctx.output);
        write(next, ctx.end);
        if (const char* in_stream = std::getenv("NEMO_RUST_VERIFIER_MLX_SSM_INSTREAM");
            in_stream && std::strcmp(in_stream, "1") == 0) {
            const auto stream = ml::default_stream(ml::Device::gpu);
            writes.reserve(sources.size());
            for (size_t i = 0; i != sources.size(); ++i) {
                writes.emplace_back(sources[i].shape(), sources[i].dtype(),
                    std::make_shared<StoreTrackedBuffer>(stream, destinations[i]),
                    std::vector<array>{sources[i]});
            }
            // The copies into tracked buffers are graph ops. MLX fences their
            // untracked inputs and Rust consumes the results on the same queue.
            current_graph_pending = graphs_pending = true;
            ml::async_eval(writes);
            check_test_fault();
            return 0;
        }
        auto* queue = stream_encoder().get_command_buffer()->commandQueue();
        auto* command = queue->commandBuffer();
        if (!command) throw std::runtime_error("Mamba blit allocation failed");
        current_graph_pending = graphs_pending = true;
        ml::async_eval(sources);
        check_test_fault();
        auto event = sources.back().event();
        if (!event.valid()) throw std::runtime_error("Mamba graph has no completion event");
        // MLX owns untracked source allocations. Wait on the producer event
        // and retain those arrays until the blits into tracked Rust buffers end.
        command->encodeWait(event.cast<ml::metal::EventImpl>().mtl_event(), event.value());
        auto* blit = command->blitCommandEncoder();
        if (!blit) throw std::runtime_error("Mamba blit encoder unavailable");
        for (size_t n = 0; n < sources.size(); ++n) {
            const auto& source = sources[n];
            blit->copyFromBuffer(static_cast<const MTL::Buffer*>(source.buffer().ptr()),
                source.offset(), destinations[n], 0, source.nbytes());
        }
        blit->endEncoding();
        command->addCompletedHandler([sources, event](MTL::CommandBuffer*) {});
        command->commit();
        *blit_command = command->retain();
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "[mamba-async] %s\n", error.what());
        // Sources stay alive until the producer drains, even if submission
        // succeeded and no blit or native consumer was ever scheduled.
        if (current_graph_pending) nemo_mamba_graph_barrier();
        return 1;
    }
}
