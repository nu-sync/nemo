import Foundation
import Metal

private let mebibyte = 1 << 20
private let streamThreads = 256
private let vectorsPerThread = 4
private let vectorBytes = 16
private let simdTile = 32
private let groupTile = 2 * simdTile
private let tensorThreads = 128

private let streamShader = """
    #include <metal_stdlib>
    using namespace metal;

    kernel void stream_copy(const device uint4 *source [[buffer(0)]],
                            device uint4 *destination [[buffer(1)]],
                            uint group [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_threadgroup]]) {
        constexpr uint width = \(streamThreads);
        const uint first = group * (width * \(vectorsPerThread)) + lane;
        #pragma unroll
        for (uint offset = 0; offset < \(vectorsPerThread); ++offset) {
            const uint index = first + offset * width;
            destination[index] = source[index];
        }
    }
    """

private let tensorShader = """
    #include <metal_stdlib>
    #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
    using namespace metal;

    kernel void tensor_product(device bfloat *left [[buffer(0)]],
                               device bfloat *right [[buffer(1)]],
                               device float *output [[buffer(2)]],
                               constant int *shape [[buffer(3)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint simd [[simdgroup_index_in_threadgroup]]) {
        const int m = shape[0], n = shape[1], k = shape[2];
        const int row = int(group.y) * \(groupTile) + int(simd / 2) * \(simdTile);
        const int column = int(group.x) * \(groupTile) + int(simd % 2) * \(simdTile);
        const auto a = tensor(left, dextents<int, 2>{k, m}, array<int, 2>{1, k});
        const auto b = tensor(right, dextents<int, 2>{n, k}, array<int, 2>{1, n});
        const auto c = tensor(output, dextents<int, 2>{n, m}, array<int, 2>{1, n});

        constexpr auto layout = mpp::tensor_ops::matmul2d_descriptor(\(simdTile), \(simdTile));
        mpp::tensor_ops::matmul2d<layout, execution_simdgroup> op;
        auto leftTile = a.slice<dynamic_extent, \(simdTile)>(0, row);
        auto rightTile = b.slice<\(simdTile), dynamic_extent>(column, 0);
        auto outputTile = c.slice<\(simdTile), \(simdTile)>(column, row);
        auto accumulator = op.get_destination_cooperative_tensor<decltype(leftTile), decltype(rightTile), float>();
        op.run(leftTile, rightTile, accumulator);
        accumulator.store(outputTile);
    }
    """

private struct BenchError: LocalizedError {
    let errorDescription: String?

    init(_ text: String) {
        errorDescription = text
    }
}

private struct Settings {
    var benchmark = "all"
    var sizeMiB = 256
    var m = 2048
    var n = 2048
    var k = 2048
    var warmups = 3
    var repeats = 9
    var compileOnly = false

    init(_ arguments: [String]) throws {
        var remaining = arguments[...]
        if let mode = remaining.first, ["all", "stream", "tensor"].contains(mode) {
            benchmark = mode
            remaining.removeFirst()
        }
        while let option = remaining.popFirst() {
            if option == "--compile-only" {
                compileOnly = true
                continue
            }
            let property: WritableKeyPath<Settings, Int>
            switch option {
            case "--size-mib": property = \.sizeMiB
            case "--m": property = \.m
            case "--n": property = \.n
            case "--k": property = \.k
            case "--warmups": property = \.warmups
            case "--repeats": property = \.repeats
            default: throw BenchError("Unknown option \(option). Use --help.")
            }
            guard let raw = remaining.popFirst(), let value = Int(raw),
                  value >= (option == "--warmups" ? 0 : 1) else {
                throw BenchError("\(option) requires a valid integer count.")
            }
            self[keyPath: property] = value
        }
        if benchmark != "stream" {
            // The largest dot product of the generated dyadic inputs must fit in FP32 exactly.
            guard m.isMultiple(of: groupTile), n.isMultiple(of: groupTile),
                  k.isMultiple(of: simdTile), m <= Int(Int32.max), n <= Int(Int32.max),
                  k <= (1 << 24) / 64 else {
                throw BenchError("TensorOps needs M and N to be multiples of 64 and K to be a multiple of 32. The generated FP32 oracle requires K <= 262144.")
            }
        }
    }
}

private func checkedProduct(_ lhs: Int, _ rhs: Int) throws -> Int {
    let (size, overflow) = lhs.multipliedReportingOverflow(by: rhs)
    guard !overflow else { throw BenchError("The requested buffer size overflows.") }
    return size
}

private func buffer(_ device: MTLDevice, length: Int, label: String) throws -> MTLBuffer {
    guard length <= device.maxBufferLength,
          let buffer = device.makeBuffer(length: length, options: .storageModeShared) else {
        throw BenchError("Cannot allocate \(length) bytes for \(label).")
    }
    buffer.label = label
    return buffer
}

private func pipeline(
    _ device: MTLDevice, source: String, function: String, threads: Int
) throws -> MTLComputePipelineState {
    let options = MTLCompileOptions()
    options.languageVersion = .version4_0
    options.mathMode = .safe
    let library = try device.makeLibrary(source: source, options: options)
    guard let kernel = library.makeFunction(name: function) else {
        throw BenchError("The Metal library has no \(function) kernel.")
    }
    let descriptor = MTLComputePipelineDescriptor()
    descriptor.label = function
    descriptor.computeFunction = kernel
    let pipeline = try device.makeComputePipelineState(descriptor: descriptor, options: [], reflection: nil)
    guard pipeline.maxTotalThreadsPerThreadgroup >= threads else {
        throw BenchError("\(function) cannot launch \(threads) threads per group on this GPU.")
    }
    return pipeline
}

private func measure(
    _ queue: MTLCommandQueue, _ settings: Settings, label: String,
    encode: (MTLComputeCommandEncoder) -> Void
) throws -> (warmups: [Double], samples: [Double]) {
    var durations: [Double] = []
    for count in [settings.warmups, settings.repeats] {
        for _ in 0..<count {
            guard let command = queue.makeCommandBuffer(),
                  let encoder = command.makeComputeCommandEncoder() else {
                throw BenchError("Cannot make a Metal command and encoder for \(label).")
            }
            command.label = label
            encoder.label = label
            encode(encoder)
            encoder.endEncoding()
            command.commit()
            command.waitUntilCompleted()
            guard command.status == .completed else {
                throw BenchError("Metal command failed for \(label): \(command.error?.localizedDescription ?? "unknown error")")
            }
            let elapsed = command.gpuEndTime - command.gpuStartTime
            guard command.gpuStartTime > 0, elapsed > 0, elapsed.isFinite else {
                throw BenchError("No valid GPU command timestamps for \(label).")
            }
            durations.append(elapsed)
        }
    }
    return (Array(durations.prefix(settings.warmups)), Array(durations.dropFirst(settings.warmups)))
}

private func distribution(_ samples: [Double]) -> [String: Any] {
    let sorted = samples.sorted()
    let middle = sorted.count / 2
    let median = sorted.count.isMultiple(of: 2)
        ? (sorted[middle - 1] + sorted[middle]) / 2 : sorted[middle]
    func percentile(_ fraction: Double) -> Double {
        sorted[Int(ceil(fraction * Double(sorted.count))) - 1]
    }
    return [
        "samples": samples, "min": sorted[0], "p50": median, "p95": percentile(0.95),
        "p99": percentile(0.99), "max": sorted[sorted.count - 1],
    ]
}

private func stream(
    _ device: MTLDevice, _ queue: MTLCommandQueue, _ settings: Settings,
    _ pipeline: MTLComputePipelineState
) throws -> [String: Any] {
    let bytes = try checkedProduct(settings.sizeMiB, mebibyte)
    let traffic = try checkedProduct(bytes, 2)
    guard UInt64(bytes / vectorBytes) <= UInt64(UInt32.max) + 1 else {
        throw BenchError("The stream size exceeds the kernel's vector index range.")
    }
    let source = try buffer(device, length: bytes, label: "stream source")
    let destination = try buffer(device, length: bytes, label: "stream destination")
    let words = source.contents().bindMemory(to: UInt64.self, capacity: bytes / 8)
    for index in 0..<(bytes / 8) {
        words[index] = UInt64(index) &* 0x9e3779b97f4a7c15 &+ 0x6a09e667f3bcc909
    }
    memset(destination.contents(), 0, bytes)
    let groups = bytes / (streamThreads * vectorsPerThread * vectorBytes)
    let timing = try measure(queue, settings, label: "reference streaming copy") { encoder in
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(source, offset: 0, index: 0)
        encoder.setBuffer(destination, offset: 0, index: 1)
        encoder.dispatchThreadgroups(
            MTLSize(width: groups, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: streamThreads, height: 1, depth: 1)
        )
    }
    guard memcmp(source.contents(), destination.contents(), bytes) == 0 else {
        throw BenchError("The streaming copy failed byte-for-byte validation.")
    }
    return [
        "benchmark": "streaming_copy",
        "bytes_per_buffer": bytes,
        "working_set_bytes": traffic,
        "logical_read_bytes_per_dispatch": bytes,
        "logical_write_bytes_per_dispatch": bytes,
        "logical_gb_per_second": distribution(timing.samples.map { Double(traffic) / $0 / 1e9 }),
        "gpu_ms": distribution(timing.samples.map { $0 * 1000 }),
        "warmup_gpu_ms": timing.warmups.map { $0 * 1000 },
        "threadgroups": groups,
        "threads_per_group": streamThreads,
        "validation": ["method": "full destination byte comparison", "matched_bytes": bytes],
    ]
}

private func initializeBF16(_ buffer: MTLBuffer, elements: Int, seed: UInt32) -> UnsafeBufferPointer<UInt16> {
    let values = buffer.contents().bindMemory(to: UInt16.self, capacity: elements)
    var state = seed
    for index in 0..<elements {
        state ^= state << 13
        state ^= state >> 17
        state ^= state << 5
        let value = Float(Int(state % 17) - 8) * 0.0625
        values[index] = UInt16(value.bitPattern >> 16)
    }
    return UnsafeBufferPointer(start: values, count: elements)
}

private func validateProduct(
    _ output: MTLBuffer, _ left: UnsafeBufferPointer<UInt16>,
    _ right: UnsafeBufferPointer<UInt16>, _ settings: Settings
) throws -> Int {
    let count = settings.m * settings.n
    let actual = UnsafeBufferPointer(start: output.contents().bindMemory(to: Float.self, capacity: count),
                                     count: count)
    guard actual.allSatisfy(\.isFinite) else {
        throw BenchError("TensorOps output contains a non-finite value or an unwritten element.")
    }
    var samples = Set([0, settings.n - 1, count - settings.n, count - 1])
    for row in [simdTile - 1, simdTile, groupTile - 1, settings.m - 1] {
        for column in [simdTile - 1, simdTile, groupTile - 1, settings.n - 1] {
            samples.insert(row * settings.n + column)
        }
    }
    var state: UInt64 = 0xaace581c9d1dcb23
    while samples.count < 128 {
        state = state &* 2862933555777941757 &+ 3037000493
        samples.insert(Int((state >> 16) % UInt64(count)))
    }
    for index in samples.sorted() {
        let row = index / settings.n
        let column = index % settings.n
        var expected: Float = 0
        for inner in 0..<settings.k {
            let a = Float(bitPattern: UInt32(left[row * settings.k + inner]) << 16)
            let b = Float(bitPattern: UInt32(right[inner * settings.n + column]) << 16)
            expected += a * b
        }
        guard actual[index] == expected else {
            throw BenchError("TensorOps output mismatch at [\(row), \(column)]. Expected \(expected), got \(actual[index]).")
        }
    }
    return samples.count
}

private func tensor(
    _ device: MTLDevice, _ queue: MTLCommandQueue, _ settings: Settings,
    _ pipeline: MTLComputePipelineState
) throws -> [String: Any] {
    let mk = try checkedProduct(settings.m, settings.k)
    let kn = try checkedProduct(settings.k, settings.n)
    let mn = try checkedProduct(settings.m, settings.n)
    let a = try buffer(device, length: checkedProduct(mk, 2), label: "tensor A (BF16)")
    let b = try buffer(device, length: checkedProduct(kn, 2), label: "tensor B (BF16)")
    let c = try buffer(device, length: checkedProduct(mn, 4), label: "tensor C (FP32)")
    let left = initializeBF16(a, elements: mk, seed: 0x125d4c8a)
    let right = initializeBF16(b, elements: kn, seed: 0xf8aec731)
    memset(c.contents(), 0xff, c.length)
    let shape = [Int32(settings.m), Int32(settings.n), Int32(settings.k)]
    guard pipeline.threadExecutionWidth == 32 else {
        throw BenchError("The TensorOps layout requires 32 threads per SIMD group.")
    }
    let groups = MTLSize(width: settings.n / groupTile, height: settings.m / groupTile, depth: 1)
    let timing = try measure(queue, settings, label: "reference dense BF16 TensorOps") { encoder in
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(a, offset: 0, index: 0)
        encoder.setBuffer(b, offset: 0, index: 1)
        encoder.setBuffer(c, offset: 0, index: 2)
        shape.withUnsafeBytes { bytes in
            encoder.setBytes(bytes.baseAddress!, length: bytes.count, index: 3)
        }
        encoder.dispatchThreadgroups(groups, threadsPerThreadgroup: MTLSize(width: tensorThreads, height: 1, depth: 1))
    }
    let matched = try validateProduct(c, left, right, settings)
    let flops = 2 * Double(mn) * Double(settings.k)
    return [
        "benchmark": "dense_tensorops",
        "m": settings.m, "n": settings.n, "k": settings.k,
        "operand_type": "BF16", "accumulation_type": "FP32", "output_type": "FP32",
        "tensorops_relaxed_precision": false,
        "simdgroup_tile": [simdTile, simdTile], "threadgroup_tile": [groupTile, groupTile],
        "threads_per_group": tensorThreads,
        "flops_per_dispatch": flops,
        "tflops": distribution(timing.samples.map { flops / $0 / 1e12 }),
        "gpu_ms": distribution(timing.samples.map { $0 * 1000 }),
        "warmup_gpu_ms": timing.warmups.map { $0 * 1000 },
        "validation": ["method": "all outputs finite and exact CPU dot products at sampled elements",
                       "matched_elements": matched, "written_elements": mn] as [String: Any],
    ]
}

private let usage = """
    uv run --no-project scripts/benchmark-metal.py [all|stream|tensor] [options]

      --size-mib N    MiB per stream buffer (default 256, two buffers total)
      --m N           TensorOps output rows, multiple of 64 (default 2048)
      --n N           TensorOps output columns, multiple of 64 (default 2048)
      --k N           TensorOps reduction width, multiple of 32 (default 2048)
      --warmups N     Untimed dispatches per benchmark (default 3)
      --repeats N     Timed dispatches per benchmark (default 9)
      --compile-only  Build selected Metal pipelines without dispatching

    Streaming GB/s uses logical read plus write bytes, in decimal units.
    TensorOps reports 2*M*N*K FLOPs per dispatch. The results are same-device references.
    """

private func run(_ settings: Settings) throws {
    guard let device = MTLCreateSystemDefaultDevice() else {
        throw BenchError("No Metal device is available.")
    }
    let streamPipeline = settings.benchmark == "tensor" ? nil : try pipeline(
        device, source: streamShader, function: "stream_copy", threads: streamThreads
    )
    let tensorPipeline: MTLComputePipelineState?
    if settings.benchmark != "stream" {
        guard device.supportsFamily(.apple10) else {
            throw BenchError("The TensorOps reference requires an Apple10 GPU with a neural accelerator.")
        }
        tensorPipeline = try pipeline(device, source: tensorShader, function: "tensor_product", threads: tensorThreads)
    } else {
        tensorPipeline = nil
    }

    var results: [[String: Any]] = []
    if !settings.compileOnly {
        guard let queue = device.makeCommandQueue() else {
            throw BenchError("Cannot make a Metal command queue.")
        }
        if let streamPipeline { results.append(try stream(device, queue, settings, streamPipeline)) }
        if let tensorPipeline { results.append(try tensor(device, queue, settings, tensorPipeline)) }
    }
    let report: [String: Any] = [
        "device": device.name,
        "device_registry_id": device.registryID,
        "unified_memory": device.hasUnifiedMemory,
        "macos": ProcessInfo.processInfo.operatingSystemVersionString,
        "metal_language_version": "4.0",
        "metal_math_mode": "safe",
        "clock": "Metal command buffer GPU end minus start, one dispatch per command",
        "warmups": settings.warmups,
        "repeats": settings.repeats,
        "compile_only": settings.compileOnly,
        "pipelines": [streamPipeline?.label, tensorPipeline?.label].compactMap { $0 },
        "results": results,
    ]
    let json = try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
    FileHandle.standardOutput.write(json + Data([0x0a]))
}

do {
    let arguments = Array(CommandLine.arguments.dropFirst())
    if arguments.contains("--help") || arguments.contains("-h") {
        print(usage)
    } else {
        guard ProcessInfo.processInfo.environment["NEMO_FRONTIER_DEADLINE"] != nil else {
            throw BenchError("Run uv run --no-project scripts/benchmark-metal.py to apply the benchmark deadline.")
        }
        try run(Settings(arguments))
    }
} catch {
    FileHandle.standardError.write(Data("metal-reference-bench: \(error.localizedDescription)\n".utf8))
    exit(EXIT_FAILURE)
}
