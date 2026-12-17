// 实验一 1.2 B。先用 bash labs/check_linear.sh 看数据。
// 数据流：ref/step0_norm1 -> cuBLAS 矩阵乘 -> 按输出列加 bias -> BF16 文件。
// W 和 bias 由已有的 ModelWeights 读取。所有 device 指针都指向行主序数据。
#include "io/safetensors.hpp"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using BF = __nv_bfloat16;
void check(cudaError_t s) {
    if (s != cudaSuccess) throw std::runtime_error(cudaGetErrorString(s));
}
void check(cublasStatus_t s) {
    if (s != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cuBLAS status " + std::to_string(int(s)));
}


// 通用的线性投影层: 用于 Q/K/V 投影。
void project(cublasHandle_t handle, const BF* X, const BF* W, BF* Y,
             int T, int K, int M) {
    // cuBLAS 的列主序视图。
    // X[T,K]，W[M,K]，Y[T,M]。先只计算 Y = X W^T。
    // 写出列主序的 Y^T，再决定矩阵顺序、转置标志和三个 leading dimension。
    // alpha=1、beta=0 为 float，输入输出用 BF16，累加用 FP32。
    const float alpha = 1.0f;
    const float beta  = 0.0f;

    // lda / ldb / ldc（三个 Leading Dimension）：
    // 在列主序里，它表示“内存里跳到下一列要跨几个元素”。
    // 本实验使用紧密排列的矩阵。不管有没有转置，对于 C++ 里的行主序连续二维数组，ld 永远等于这个数组原来的列数（每行有几个元素）。
    // 所以 W[M, K] 填 K，X[T, K] 填 K，Y[T, M] 填 M
    check(cublasGemmEx(
        handle,               // cuBLAS 句柄（管理 GPU 上下文）
        CUBLAS_OP_T,          // 左矩阵 A 需要转置 (W^T -> W)
        CUBLAS_OP_N,          // 右矩阵 B 不转置 (保持 X^T)
        M, T, K,              // 输出形状 (M, T)，收缩维度 K
        &alpha,               // 缩放因子 α = 1.0f（必须传地址）
        W, CUDA_R_16BF, K,    // 左矩阵指针、数据类型 BF16、lda = K
        X, CUDA_R_16BF, K,    // 右矩阵指针、数据类型 BF16、ldb = K
        &beta,                // 累加旧值的系数 β = 0.0f（覆盖 Y，不累加旧数据）
        Y, CUDA_R_16BF, M,    // 输出矩阵指针、数据类型 BF16、ldc = M
        CUBLAS_COMPUTE_32F,   // 内部乘加用 FP32 累加，防止 BF16 精度丢失
        CUBLAS_GEMM_DEFAULT   // 让库自动选最优 GPU 算法（如调用 Tensor Core）
    ));

}

__global__ void add_bias(BF* Y, const BF* bias, int n, int M) {
    // 一个线程负责 Y 的一个元素。n 是元素总数，M 是每行列数。
    // 先判断越界，再从一维下标求列号。用 FP32 做加法，结果转回 BF16。
    // 算出当前线程在全局一维网格中的唯一编号
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // 越界检查
    if (idx >= n) return;

    int col = idx % M;  // 列号
    // __bfloat162float / __float2bfloat16：CUDA <cuda_bf16.h> 提供的显式类型转换指令
    // BF16 转 FP32 做加法，结果再转回 BF16
    // 直接把 Y 当成长度为 n = T * M 的一维数组来读写
    // bias 就是长度为 M 的一维向量（bias[M]）
    float sum = __bfloat162float(Y[idx]) + __bfloat162float(bias[col]);
    Y[idx] = __float2bfloat16(sum);
}

// 下面是测试代码。inspect 只读文件，gemm 只算矩阵乘，full 再加 bias。
struct Buffer {
    BF* data = nullptr;
    explicit Buffer(size_t count) { check(cudaMalloc(&data, count * sizeof(BF))); }
    ~Buffer() { cudaFree(data); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};
struct Handle {
    cublasHandle_t h{};
    Handle() { check(cublasCreate(&h)); }
    ~Handle() { cublasDestroy(h); }
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
};

// 残差实验链接这里的 project() 时，使用自己的 main。
#ifndef LLMA_LINEAR_NO_MAIN
int main(int argc, char** argv) try {
    if (argc != 6) throw std::runtime_error("usage: linear MODEL INPUT k|q|v inspect|gemm|full OUTPUT");
    const std::string p = argv[3], mode = argv[4];
    if (p != "k" && p != "q" && p != "v") throw std::runtime_error("unknown projection");
    if (mode != "inspect" && mode != "gemm" && mode != "full") throw std::runtime_error("unknown mode");
    constexpr int T = 5, K = 1536;
    const int M = p == "q" ? 1536 : 256, n = T*M;
    llma::ModelWeights model(argv[1]);
    const std::string prefix = "model.layers.0.self_attn." + p + "_proj.";
    auto get = [&](const std::string& suffix, std::vector<int64_t> shape) {
        const auto& meta = model.meta(prefix + suffix);
        if (meta.dtype != "BF16" || meta.shape != shape)
            throw std::runtime_error("unexpected tensor: " + meta.name);
        return model.tensor_view(meta.name);
    };
    auto w = get("weight", {M,K}), b = get("bias", {M});
    std::vector<BF> x(T*K), y(n);
    std::ifstream in(argv[2], std::ios::binary);
    if (!in.read(reinterpret_cast<char*>(x.data()), x.size()*sizeof(BF)) || in.peek() != EOF)
        throw std::runtime_error("expected step0_norm1.bf16 with 15360 bytes");
    BF b0;
    std::memcpy(&b0, b.data, sizeof(BF));
    std::cout << std::setprecision(9) << p << "_proj X=[" << T << "," << K
              << "] W=[" << M << "," << K << "] bias=[" << M << "] Y=[" << T << "," << M
              << "]\nX[0,0]=" << __bfloat162float(x[0]) << " bias[0]=" << __bfloat162float(b0) << std::endl;
    if (mode == "inspect") return 0;

    Handle handle;
    Buffer X(T*K), W(M*K), bias(M), Y(n);
    check(cudaMemcpy(X.data, x.data(), x.size()*sizeof(BF), cudaMemcpyHostToDevice));
    check(cudaMemcpy(W.data, w.data, w.size, cudaMemcpyHostToDevice));
    check(cudaMemcpy(bias.data, b.data, b.size, cudaMemcpyHostToDevice));
    check(cudaMemset(Y.data, 0xff, n*sizeof(BF)));  // NaN 便于发现漏写
    project(handle.h, X.data, W.data, Y.data, T, K, M);
    check(cudaMemcpy(y.data(), Y.data, n*sizeof(BF), cudaMemcpyDeviceToHost));
    std::cout << "before bias Y[0,0]=" << __bfloat162float(y[0]) << std::endl;
    if (mode == "full") {
        const auto before = y;
        add_bias<<<(n+255)/256,256>>>(Y.data, bias.data, n, M);
        check(cudaGetLastError());
        check(cudaMemcpy(y.data(), Y.data, n*sizeof(BF), cudaMemcpyDeviceToHost));
        std::cout << "after bias Y[0,0]=" << __bfloat162float(y[0]) << std::endl;
        // 用独立的二维 CPU 循环检查广播，把 bias 错误与 GEMM 误差分开。
        std::vector<BF> host_bias(M);
        std::memcpy(host_bias.data(), b.data, b.size);
        for (int r=0; r<T; ++r) for (int col=0; col<M; ++col) {
            int i = r*M+col;
            BF expected = __float2bfloat16_rn(__bfloat162float(before[i]) + __bfloat162float(host_bias[col]));
            if (__bfloat162float(y[i]) != __bfloat162float(expected))
                throw std::runtime_error("检查写入结果，bias 加法首次不符 row=" + std::to_string(r)
                    + " col=" + std::to_string(col));
        }
        std::cout << "bias CPU check passed (" << n << ")" << std::endl;
    }
    for (auto v : y) if (!std::isfinite(__bfloat162float(v))) throw std::runtime_error("NaN or Inf");
    std::ofstream out(argv[5], std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.write(reinterpret_cast<const char*>(y.data()), n*sizeof(BF));
    out.close();
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
#endif
