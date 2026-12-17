// 实验一第 0 层。输入 A 是拼好的 12 个注意力头，x 是进入本层时保留的原始输入。
// A -> project(A, Wo) -> z，随后 h = x + z。所有矩阵都在 GPU 上，按行连续。
// 入口支持 T=5 的 prefill 和 T=1 的 decode。
#include "io/safetensors.hpp"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using BF = __nv_bfloat16;
constexpr int H = 1536;
// 这两个函数由 linear_practice.cu 提供，编译脚本会链接它们。
void project(cublasHandle_t handle, const BF* X, const BF* W, BF* Y, int T, int K, int M);
void check(cudaError_t);
void check(cublasStatus_t);

void output_projection(cublasHandle_t handle, const BF* attention, const BF* Wo,
                       BF* z, int T) {
    // 1. 为什么不需要显式拼接（Concat）12 个头？
    //    上一节 Attention 写回的布局是 [T, 12, 128]（行主序连续存储），
    //    它在物理显存中天然等价于 [T, 1536]，直接零拷贝（Zero-Copy）视作 A[T, H] 即可。
    //
    // 2. 矩阵维度与计算公式：z[T, M] = attention[T, K] * Wo^T[K, M]
    //    - T：本次输入的 token 行数（Prefill 为 5，Decode 为 1，动态传入）
    //    - K = H (1536)：输入特征宽度（归约维 / 内积维，对应 Wo 的列数）
    //    - M = H (1536)：输出特征宽度（对应 Wo 的行数，每个输出通道融合全部 12 个头）
    //
    // 3. 布局与复用说明：
    //    - Wo 保持模型原始行主序形状 [M, K] = [1536, 1536]，无需提前转置。
    //    - project 内部已通过 cuBLAS 列主序等价变换（Y^T = W * X^T，transa=T, transb=N）
    //      完成 BF16 输入/输出、FP32 累加的矩阵乘法，且 o_proj 无 bias，一次调用即完成。
    project(handle, attention, Wo, z, T, H, H);
}

__global__ void add_residual(const BF* x, const BF* z, BF* h, int n) {
    // 1. 计算全局一维线程下标：每个线程独立负责展平后的一个元素
    //    相邻线程访问相邻地址（idx, idx+1, ...），满足 GPU 合并访存（Coalesced Access）
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // 2. 越界检查：当总元素数 n = T * H 不是 blockDim.x 的整数倍时，
    //    最后一个 block 中多余的线程必须直接返回，防止显存越界读写
    if (idx >= n) {
        return;
    }

    // 3. 逐元素（Element-wise）残差相加：h[r, d] = BF16(x[r, d] + z[r, d])
    //    - 与 add_bias 的核心区别：
    //      bias 是一维向量 [M]，所有 token 行共享同一份 bias，需要按列广播（bias[idx % M]）；
    //      残差 z 与输入 x 都是完整的二维张量 [T, H]（共 n = T * H 个元素），
    //      每个位置一一对应，必须用 z[idx]，绝不能写成 z[idx % H]（否则所有行都会误加第 0 行）。
    //    - 架构注意：传入的 x 必须是进入 norm1 之前的原始输入（第 0 层是 embedding），
    //      保持 Pre-Norm 的恒等直通支路。
    //    - 精度处理：先升精度到 FP32 做加法以减少低精度截断误差，最后舍入回 BF16 写回。
    float sum = __bfloat162float(x[idx]) + __bfloat162float(z[idx]);
    h[idx] = __float2bfloat16(sum);
}

// 以下为测试入口。proj 只测投影，add 只测加法，chain 串联两步。
struct Tensor {
    BF* data=nullptr;
    size_t bytes;
    explicit Tensor(int n): bytes(n*sizeof(BF)) {
        check(cudaMalloc(&data,bytes));
    }
    ~Tensor(){ cudaFree(data); }
    Tensor(const Tensor&)=delete;
    Tensor& operator=(const Tensor&)=delete;
    void read(const std::string& path) {
        std::vector<char> buf(bytes);
        std::ifstream f(path,std::ios::binary);
        if (!f.read(buf.data(),bytes) || f.peek()!=EOF)
            throw std::runtime_error("文件或尺寸错误 "+path);
        check(cudaMemcpy(data,buf.data(),bytes,cudaMemcpyHostToDevice));
    }
    void save(const std::string& path) const {
        std::vector<char> buf(bytes);
        check(cudaMemcpy(buf.data(),data,bytes,cudaMemcpyDeviceToHost));
        std::ofstream f(path,std::ios::binary);
        f.exceptions(std::ios::failbit|std::ios::badbit);
        f.write(buf.data(),bytes);
        f.close();
    }
};

// FFN 练习只链接算子，独立运行本实验时仍保留原入口。
#ifndef LLMA_RESIDUAL_NO_MAIN
int main(int argc, char** argv) try {
    if (argc!=7) throw std::runtime_error("usage: residual MODE MODEL REF INPUT_DIR OUTPUT_DIR STEP");
    const std::string mode=argv[1];
    if (mode!="proj" && mode!="add" && mode!="chain") throw std::runtime_error("unknown mode");
    const int step=std::stoi(argv[6]);
    if (step!=0 && step!=1) throw std::runtime_error("expected step 0 or 1");
    const std::string tag="/step"+std::to_string(step)+"_";
    const std::string ref=argv[3]+tag, input=argv[4]+tag, out=argv[5]+tag;
    int T=step==0 ? 5 : 1, n=T*H;
    Tensor z(n);
    if (mode=="add") {
        z.read(ref+"o_proj.bf16");
    } else {
        llma::ModelWeights model(argv[2]);
        const std::string key="model.layers.0.self_attn.o_proj.weight";
        const auto& m=model.meta(key);
        if (m.dtype!="BF16" || m.shape!=std::vector<int64_t>{H,H})
            throw std::runtime_error("unexpected Wo layout");
        Tensor a(n),wo(H*H);
        a.read(input+"attention.bf16");
        check(cudaMemcpy(wo.data,model.tensor_view(key).data,wo.bytes,cudaMemcpyHostToDevice));
        check(cudaMemset(z.data,0xff,z.bytes));
        cublasHandle_t handle;
        check(cublasCreate(&handle));
        output_projection(handle,a.data,wo.data,z.data,T);
        check(cublasDestroy(handle));
        z.save(out+"o_proj.bf16");
    }
    if (mode!="proj") {
        Tensor x(n),h(n);
        x.read(ref+"embedding.bf16");
        check(cudaMemset(h.data,0xff,h.bytes)); // 漏写会留下 NaN
        constexpr int threads=224; // 故意让最后一个 block 不满
        add_residual<<<(n+threads-1)/threads,threads>>>(x.data,z.data,h.data,n);
        check(cudaGetLastError());
        h.save(out+"residual.bf16");
    }
} catch(const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
#endif
