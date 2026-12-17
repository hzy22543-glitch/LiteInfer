#include "io/safetensors.hpp"
#include <cuda_runtime_api.h>
#include <vector>
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace {
constexpr char embedding[] = "model.embed_tokens.weight";

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct DeviceBuffer {
    void* ptr = nullptr;
    explicit DeviceBuffer(size_t bytes) { check(cudaMalloc(&ptr, bytes)); }
    ~DeviceBuffer() { cudaFree(ptr); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

void save(const std::string& path, const std::vector<char>& bytes) {
    std::ofstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.open(path, std::ios::binary);
    out.write(bytes.data(), bytes.size());
    out.close();
}

// 本机是小端。BF16 存的是 FP32 的高 16 位，用 memcpy 保留位模式。
float first_value(const char* data) {
    uint16_t bits;
    std::memcpy(&bits, data, sizeof bits);
    uint32_t raw = uint32_t(bits) << 16;
    float value;
    std::memcpy(&value, &raw, sizeof value);
    return value;
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 3 && argc != 4) {
        std::cerr << "Usage: embedding MODEL OUT_DIR | embedding MODEL NAME ROW\n";
        return 2;
    }
    llma::ModelWeights weights(argv[1]);
    // 单行探测只检查视图，负面测试无需启动 CUDA。
    if (argc == 4) {
        auto row = weights.row_view(argv[2], std::stoull(argv[3]));
        std::cout << "row bytes=" << row.size << '\n';
        return 0;
    }
    const auto& table = weights.meta(embedding);
    if (table.dtype != "BF16" || table.shape != std::vector<int64_t>{151936, 1536})
        throw std::runtime_error("unexpected Qwen embedding layout");
    const auto n = weights.header().json_bytes;
    const auto gate = weights.meta("model.layers.0.mlp.gate_proj.weight").abs_offset;
    std::cout << "N=" << n << " base=" << 8+n << " gate_offset=" << gate
              << " gate%16=" << gate%16 << '\n';

    // 文件中的行彼此不相邻，按 prompt 顺序拼成连续的 [5, 1536]。
    std::vector<char> host;
    host.reserve(5 * 1536 * 2);
    for (auto id : {785, 6722, 315, 9625, 374}) {
        auto row = weights.row_view(embedding, id);
        host.insert(host.end(), row.data, row.data + row.size);
    }
    const std::string dir = argv[2];
    save(dir + "/step0_embedding.bf16", host);
    std::cout << "bytes=" << host.size() << " first=" << std::setprecision(8)
              << first_value(host.data()) << '\n';

    // 回读到独立缓冲区，防止把原始 host 数据误当作 GPU 回传结果。
    DeviceBuffer gpu(host.size());
    std::vector<char> back(host.size());
    check(cudaMemcpy(gpu.ptr, host.data(), host.size(), cudaMemcpyHostToDevice));
    check(cudaMemcpy(back.data(), gpu.ptr, back.size(), cudaMemcpyDeviceToHost));
    std::cout << "host%16=" << reinterpret_cast<uintptr_t>(host.data()) % 16
              << " gpu%16=" << reinterpret_cast<uintptr_t>(gpu.ptr) % 16
              << " gpu%256=" << reinterpret_cast<uintptr_t>(gpu.ptr) % 256 << '\n';
    save(dir + "/roundtrip.bf16", back);
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
