#pragma once

#include <CommonCrypto/CommonDigest.h>
#include <chrono>
#include <fstream>
#include <iterator>
#include <limits>

namespace mamba_dt {
constexpr char key[] =
    "Df4IAsTypeAEf4IAsTypeBFf4IBroadcastEGf4IAddDFHf4IBroadcastCIf4OLogAddExpGH_VVC_V2V2_10408321403207385874";
constexpr char source_sha[] = "fd53ebccfa44061a153166731bc02394c48c428dca89b6735ed75515204a4837";

std::string verify_asset(const std::string& path, const char* expected) {
    std::ifstream file(path, std::ios::binary);
    if (!file || !expected || std::strlen(expected) != 64) {
        throw std::runtime_error("cannot read or verify configured Mamba dt library");
    }
    std::string bytes(std::istreambuf_iterator<char>(file), {});
    if (bytes.empty() || bytes.size() > std::numeric_limits<CC_LONG>::max()) {
        throw std::runtime_error("invalid Mamba dt library size");
    }
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(bytes.data(), static_cast<CC_LONG>(bytes.size()), digest);
    char hex[2 * CC_SHA256_DIGEST_LENGTH + 1]{};
    for (size_t i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i) {
        std::snprintf(hex + 2 * i, 3, "%02x", digest[i]);
    }
    if (std::strcmp(expected, hex) != 0) {
        throw std::runtime_error("Mamba dt library digest does not match the sealed asset");
    }
    return bytes;
}

void register_library() {
    const char* path = std::getenv("NEMO_RUST_VERIFIER_MAMBA_DT_LIBRARY");
    if (!path) return;
    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    const auto start = std::chrono::steady_clock::now();
    std::string asset(path);
    auto& device = ml::metal::device(ml::Device::gpu);
    MTL::Library* library = nullptr;
    if (asset.ends_with(".metallib")) {
        verify_asset(asset, std::getenv("NEMO_RUST_VERIFIER_MAMBA_DT_SHA256"));
        library = device.get_library(key, asset);
    } else if (asset.ends_with(".metal")) {
        const auto source = verify_asset(asset, source_sha);
        // This overload uses the same CompileOptions and per-device name
        // cache as Compiled::eval_gpu. Undo its NSString ASCII-byte widening
        // so Metal receives exactly the same UTF-8 representation we captured.
        const auto* exact = NS::String::string(source.c_str(), NS::UTF8StringEncoding);
        const auto* bytes = exact->cString(NS::ISOLatin1StringEncoding);
        if (!bytes || !NS::String::string(bytes, NS::ASCIIStringEncoding)->isEqualToString(exact)) {
            throw std::runtime_error("cannot reconstruct the exact MLX Mamba dt source");
        }
        library = device.get_library(key, [&] { return std::string(bytes); });
    } else {
        throw std::runtime_error("Mamba dt library must be .metal or .metallib");
    }
    for (const auto* suffix : {"_contiguous", "_strided_2"}) {
        std::string name = std::string(key) + suffix;
        auto function = NS::TransferPtr(library->newFunction(
            NS::String::string(name.c_str(), NS::UTF8StringEncoding)));
        if (!function) throw std::runtime_error("Mamba dt library has incompatible functions");
    }
    const auto elapsed = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count();
    std::fprintf(stderr, "[mamba-dt-library] mode=%s ready_ms=%.4f\n",
        asset.ends_with(".metallib") ? "binary" : "source", elapsed);
}
}  // namespace mamba_dt
