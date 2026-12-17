
#include "io/safetensors.hpp"

#include <fstream>
#include <string>
#include <stdexcept>

#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <cstdint>
#include <cstring>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <iomanip>
#include <vector>

// CUDA 错误检查
#define CUDA_CHECK(call) do {                              \
    cudaError_t err = (call);                              \
    if (err != cudaSuccess) {                              \
        std::cerr << "CUDA Error: "                        \
                  << cudaGetErrorString(err) << std::endl; \
        std::exit(EXIT_FAILURE);                           \
    }                                                      \
} while (0)

// 将 FP32 转换为 BF16（CPU 端，round-to-nearest-even）
uint16_t float_to_bf16(float x) {
    uint32_t bits;
    std::memcpy(&bits, &x, sizeof(bits));

    uint32_t bias = 0x7FFF + ((bits >> 16) & 1);
    return static_cast<uint16_t>((bits + bias) >> 16);
}

// 将 BF16 转换为 FP32（CPU 端）
float bf16_to_float(uint16_t x) {
    uint32_t bits = static_cast<uint32_t>(x) << 16;

    float result;
    std::memcpy(&result, &bits, sizeof(result));

    return result;
}


// ==========================================
// RMSNorm CUDA Kernel
// 一个 Block 负责一行 Token
// 参数	   含义	形状
// x	    输入数据	[T,H]
// weight	RMSNorm 的 gamma	[H]
// y	    输出数据	[T,H]
// eps：防止分母为零的小常数。
// ==========================================
__global__ void rms_norm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ y,
    int H,
    float eps
) {
    // 1. 确定当前线程的位置
    int row = blockIdx.x;
    int tid = threadIdx.x;

    // tid%32 是 lane id 线程束内id，tid/32 是 warp id
    int lane = tid & 31;
    int warp_id = tid >> 5;

    int num_warps = blockDim.x >> 5;

    // 2. 找到当前 Token 对应的行
    // 计算每个线程处理的行数据的起始地址
    const __nv_bfloat16* x_row =
        x + static_cast<size_t>(row) * H;

    __nv_bfloat16* y_row =
        y + static_cast<size_t>(row) * H;

    // 3. 每个线程计算自己的部分平方和
    float sum_sq = 0.0f;

    for (int j = tid; j < H; j += blockDim.x) {
      // 它把 16 位的 bfloat16 位模式还原成标准的 32 位 float。
        float v = __bfloat162float(x_row[j]);
        sum_sq += v * v;
    }

    // 4. Warp 内部归约
    // offest >>=1 , 16, 8, 4, 2, 1
    // __shfl_down_sync 是 CUDA 中用于 warp 内线程间数据交换的核心指令之一。
    // 简而言之：就是把数据从编号高的 Lane “拉” 到了编号低的 Lane 上。
    // 它允许一个线程直接读取同一 warp 中编号更高的另一个线程寄存器里的值，而无需借助共享内存。
    //
    // 它的标准签名如下：
    // T __shfl_down_sync(unsigned mask, T var, unsigned int delta, int width = warpSize);
    // 各参数含义：
    // 参数	含义
    // mask	  参与掩码。一个32位整数，其第 i 位为1表示 Lane i 参与本次数据交换。所有被 mask 点名且未退出的线程，都必须用相同的 mask 执行同一条指令，否则行为未定义。
    //7. 一句话总结
    // mask 就是一张 32 位的点名表：第 i 位为 1 表示 Lane i 参加这次 shuffle。所有被点名且还活着的线程，
    // 必须都执行这条 shuffle，并且传进来的 mask 要一模一样；你只能和名单里的 Lane 交换数据，自己也得在名单里。
    // 所以 0xffffffff 就是“32 人全员到齐”，0x0000ffff 就是“只要 Lane 0~15 这 16 个人”。
    // var	  要交换的变量。支持 int、float、double 等标量，也可在包含相应头文件后支持 __half、__nv_bfloat16 等类型。
    // delta	向下偏移量。调用线程将尝试从 自己的 Lane ID + delta 的线程处获取数据。（0，16）....
    // width	子分区宽度（可选，默认32）。必须为2的幂。若小于32，warp 会被划分为多个独立的子分区，__shfl_down_sync 只在子分区内部进行。
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_sq += __shfl_down_sync(
            0xffffffffu,
            sum_sq,
            offset
        );
    }

    // 5. Warp 之间通过 Shared Memory 交换数据
    //这是 GPU 上的共享内存。
    //与寄存器不同，同一个 Block 的线程可以通过 Shared Memory 交换数据。
    __shared__ float smem[32];

    // 每个 Warp 的 lane 0 保存自己的部分和
    if (lane == 0) {
        smem[warp_id] = sum_sq;
    }

    // CUDA 里的块级同步屏障：它让同一个线程块（block）内的所有线程都执行到这一行，然后才一起继续往下走。
    __syncthreads();

    // 6. 第 0 个 Warp 负责最终归约
    // 让线程 0~7 读取 smem[0]~smem[num_warps-1]，其余线程读取 0
    float total_sq =
        (tid < num_warps) ? smem[tid] : 0.0f;
    // 让线程束0里的线程 0~7 归约出整行的平方和
    if (warp_id == 0) {

        for (int offset = 16; offset > 0; offset >>= 1) {
            total_sq += __shfl_down_sync(
                0xffffffffu,
                total_sq,
                offset
            );
        }

        // lane 0 计算整行的逆 RMS
        // rsqrtf(x) = 1/sqrtf(x)，平方根的倒数
        if (lane == 0) {
            smem[0] = rsqrtf(
                total_sq / static_cast<float>(H) + eps
            );
        }
    }

    __syncthreads();

    // 7. 全部线程读取归一化系数
    float inv_rms = smem[0];

    // 8. 计算最终输出
    for (int j = tid; j < H; j += blockDim.x) {

        float norm_f =
            __bfloat162float(x_row[j]) * inv_rms;

        // 对齐参考实现：先舍入回 BF16
        float norm_bf16 =
            __bfloat162float(__float2bfloat16_rn(norm_f));

        float g =
            __bfloat162float(weight[j]);

        y_row[j] =
            __float2bfloat16_rn(norm_bf16 * g);
    }
}

// 读取原始 BF16 二进制文件
// expected_elements：期望读取多少个元素
std::vector<uint16_t> load_bf16_file(
    const std::string& path,
    size_t expected_elements
) {
    // ate：打开时直接定位到文件末尾，方便检查大小
    std::ifstream in(path, std::ios::binary | std::ios::ate);

    if (!in) {
        throw std::runtime_error("Cannot open input: " + path);
    }

    // BF16 每个元素占 2 字节
    size_t expected_bytes = expected_elements * sizeof(uint16_t);

    auto actual_bytes = in.tellg();

    if (actual_bytes < 0 ||
        static_cast<uint64_t>(actual_bytes) != expected_bytes) {
        throw std::runtime_error(
            "Unexpected file size: " + path
        );
    }

    // 回到文件开头
    in.seekg(0);

    std::vector<uint16_t> data(expected_elements);

    // 直接读取原始 BF16 位模式
    in.read(
        reinterpret_cast<char*>(data.data()),
        expected_bytes
    );

    if (!in) {
        throw std::runtime_error("Failed to read: " + path);
    }

    return data;
}


// 保存 BF16 二进制文件
void save_bf16_file(
    const std::string& path,
    const std::vector<uint16_t>& data
) {
    std::ofstream out(path, std::ios::binary);

    if (!out) {
        throw std::runtime_error("Cannot open output: " + path);
    }

    out.write(
        reinterpret_cast<const char*>(data.data()),
        data.size() * sizeof(uint16_t)
    );

    if (!out) {
        throw std::runtime_error("Failed to write: " + path);
    }
}


// ==========================================
// Synthetic Width Test
// 使用人工构造的数据测试任意隐藏维度
// ==========================================
int run_synthetic_width_test(int H) {

    constexpr int T = 5;
    constexpr float eps = 1e-6f;

    const size_t N = static_cast<size_t>(T) * H;
    const size_t bytes = N * sizeof(uint16_t);

    // 1. 构造输入和 gamma
    std::vector<uint16_t> h_x(N);
    std::vector<uint16_t> h_weight(
        H, float_to_bf16(1.0f)
    );
    std::vector<uint16_t> h_y(N);

    for (int row = 0; row < T; ++row) {

        // 每个元素默认为 1
        for (int j = 0; j < H; ++j) {
            h_x[row * H + j] = float_to_bf16(1.0f);
        }

        // 特意把最后一个元素设置为 16
        // 用于检查尾部元素是否参与 Reduction
        h_x[row * H + H - 1] = float_to_bf16(16.0f);
    }

    // 2. 分配 GPU 显存
    __nv_bfloat16 *d_x = nullptr;
    __nv_bfloat16 *d_weight = nullptr;
    __nv_bfloat16 *d_y = nullptr;

    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&d_x), bytes
    ));

    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&d_weight),
        H * sizeof(uint16_t)
    ));

    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&d_y), bytes
    ));

    // 3. CPU -> GPU
    CUDA_CHECK(cudaMemcpy(
        d_x, h_x.data(), bytes,
        cudaMemcpyHostToDevice
    ));

    CUDA_CHECK(cudaMemcpy(
        d_weight, h_weight.data(),
        H * sizeof(uint16_t),
        cudaMemcpyHostToDevice
    ));

    // 4. 启动 Kernel
    rms_norm_bf16_kernel<<<T, 256>>>(
        d_x, d_weight, d_y, H, eps
    );

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // 5. GPU -> CPU
    CUDA_CHECK(cudaMemcpy(
        h_y.data(), d_y, bytes,
        cudaMemcpyDeviceToHost
    ));

    // 6. CPU FP32 参考计算
    bool pass = true;

    for (int row = 0; row < T; ++row) {

        float sum_sq = 0.0f;

        for (int j = 0; j < H; ++j) {
            float v = bf16_to_float(h_x[row * H + j]);
            sum_sq += v * v;
        }

        float inv_rms = 1.0f / sqrtf(
            sum_sq / static_cast<float>(H) + eps
        );

        // 对每个元素进行参考计算
        for (int j = 0; j < H; ++j) {

            float x = bf16_to_float(h_x[row * H + j]);

            float norm_f = x * inv_rms;

            // 模拟 BF16 中间舍入
            float norm_bf16 =
                bf16_to_float(float_to_bf16(norm_f));

            float expected =
                norm_bf16 * bf16_to_float(h_weight[j]);

            uint16_t expected_bits =
                float_to_bf16(expected);

            uint16_t actual_bits = h_y[row * H + j];

            if (actual_bits != expected_bits) {
                std::cerr
                    << "Mismatch: row=" << row
                    << " col=" << j
                    << " expected=" << bf16_to_float(expected_bits)
                    << " actual=" << bf16_to_float(actual_bits)
                    << '\n';

                pass = false;
                break;
            }
        }
    }

    // 7. 特别检查最后一个元素
    std::cout << "H = " << H << '\n';
    std::cout << "Last input = "
              << bf16_to_float(h_x[H - 1]) << '\n';

    std::cout << "Last output = "
              << bf16_to_float(h_y[H - 1]) << '\n';

    std::cout << (pass ? "PASS" : "FAIL") << '\n';

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_weight));
    CUDA_CHECK(cudaFree(d_y));

    return pass ? 0 : 1;
}


// FFN 练习只链接算子，独立运行本实验时仍保留原入口。
#ifndef LLMA_RMS_NO_MAIN
int main(int argc, char** argv) try {

    // ==========================================
    // 1. 实验参数
    // ==========================================

    // 5 个 Token，每个 Token 有 1536 个隐藏维度
    constexpr int T = 5;
    constexpr int H = 1536;

    // Qwen2.5 的 RMSNorm epsilon
    constexpr float eps = 1e-6f;

    constexpr size_t NUM_ELEMENTS = T * H;
    constexpr size_t BYTES = NUM_ELEMENTS * sizeof(uint16_t);



    // 独立的合成数据测试模式
    if (argc == 3 && std::string(argv[1]) == "--synthetic") {

        int H = std::stoi(argv[2]);

        return run_synthetic_width_test(H);
    }

    if (argc != 4) {
        std::cerr
            << "Usage: rms_norm_test MODEL INPUT OUTPUT\n";
        return 2;
    }

    std::string model_path = argv[1];
    std::string input_path = argv[2];
    std::string output_path = argv[3];

    std::cout << "===== RMSNorm Experiment =====\n";
    std::cout << "T = " << T << ", H = " << H << '\n';


    // ==========================================
    // 2. 从 Safetensors 加载 gamma
    // 调用 llma::ModelWeights 读取 Safetensors 权重文件
    // ==========================================

    llma::ModelWeights weights(model_path);

    const std::string weight_name =
        "model.layers.0.input_layernorm.weight";

    const auto& meta = weights.meta(weight_name);

    // 检查权重类型和形状
    if (meta.dtype != "BF16" ||
        meta.shape != std::vector<int64_t>{H}) {
        throw std::runtime_error(
            "Unexpected RMSNorm weight layout"
        );
    }

    // 获取权重的原始内存视图
    auto weight_view = weights.tensor_view(weight_name);

    if (weight_view.size != H * sizeof(uint16_t)) {
        throw std::runtime_error("Unexpected weight bytes");
    }

    // 将权重复制到独立的 CPU 缓冲区
    std::vector<uint16_t> h_weight(H);

    std::memcpy(
        h_weight.data(),
        weight_view.data,
        weight_view.size
    );

    std::cout << "Weight loaded: " << weight_name << '\n';
    std::cout << "Gamma[0] = "
              << bf16_to_float(h_weight[0]) << '\n';


    // ==========================================
    // 3. 读取真实 Embedding 输入
    // ==========================================

    std::vector<uint16_t> h_x =
        load_bf16_file(input_path, NUM_ELEMENTS);

    std::vector<uint16_t> h_y(NUM_ELEMENTS);

    std::cout << "Input loaded: [" << T << ", " << H << "]\n";
    std::cout << "X[0] = "
              << bf16_to_float(h_x[0]) << '\n';


    // ==========================================
    // 4. 分配 GPU 显存
    // ==========================================

    __nv_bfloat16* d_x = nullptr;
    __nv_bfloat16* d_weight = nullptr;
    __nv_bfloat16* d_y = nullptr;

    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&d_x),
        BYTES
    ));

    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&d_weight),
        H * sizeof(uint16_t)
    ));

    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&d_y),
        BYTES
    ));

    std::cout << "GPU memory allocated\n";


    // ==========================================
    // 5. CPU -> GPU
    // ==========================================

    CUDA_CHECK(cudaMemcpy(
        d_x,
        h_x.data(),
        BYTES,
        cudaMemcpyHostToDevice
    ));

    CUDA_CHECK(cudaMemcpy(
        d_weight,
        h_weight.data(),
        H * sizeof(uint16_t),
        cudaMemcpyHostToDevice
    ));

    std::cout << "Data copied to GPU\n";


    // ==========================================
    // 6. 启动 RMSNorm Kernel
    // ==========================================

    // Grid = 5：每个 Token 一个 Block
    // Block = 256：每个 Block 256 个线程
    rms_norm_bf16_kernel<<<T, 256>>>(
        d_x,
        d_weight,
        d_y,
        H,
        eps
    );

    CUDA_CHECK(cudaGetLastError());

    // 等待 GPU 完成
    CUDA_CHECK(cudaDeviceSynchronize());

    std::cout << "RMSNorm kernel completed\n";


    // ==========================================
    // 7. GPU -> CPU
    // ==========================================

    CUDA_CHECK(cudaMemcpy(
        h_y.data(),
        d_y,
        BYTES,
        cudaMemcpyDeviceToHost
    ));

    std::cout << "Y[0] = "
              << bf16_to_float(h_y[0]) << '\n';


    // ==========================================
    // 8. 保存输出
    // ==========================================

    save_bf16_file(output_path, h_y);

    std::cout << "Output saved: " << output_path << '\n';
    std::cout << "Output bytes: " << BYTES << '\n';


    // ==========================================
    // 9. 释放 GPU 显存
    // ==========================================

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_weight));
    CUDA_CHECK(cudaFree(d_y));

    std::cout << "PASS: RMSNorm execution completed\n";

    return 0;

} catch (const std::exception& e) {

    std::cerr << "ERROR: " << e.what() << '\n';

    return 1;
}
#endif
