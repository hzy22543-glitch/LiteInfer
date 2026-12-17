// 实验一 1.4 A。先用 bash labs/check_ffn.sh trace 看真实数据。
// h ──> norm2 ──┬─> gate_proj ─> SiLU ─┐
//               └─> up_proj ────────────×──> down_proj ──> 加回 h ──> block
// h 在第二次残差前必须保留。每一行是一个 token，H 是隐藏宽度，F 是 FFN 中间宽度。
#include "io/safetensors.hpp"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using BF = __nv_bfloat16;
constexpr int H=1536, F=8960;

// 这些函数都由前面完成的练习提供。这里声明接口，链接时复用原来的实现。
void check(cudaError_t);
void check(cublasStatus_t);
void project(cublasHandle_t, const BF* X, const BF* W, BF* Y, int T, int K, int M);
__global__ void rms_norm_bf16_kernel(const BF* x, const BF* weight, BF* y, int width, float eps);
__global__ void add_residual(const BF* x, const BF* z, BF* h, int n);

void norm2(const BF* h, const BF* gamma, BF* u, int T) {
    /*
     * 整体思路：
     * 对每个 token 的隐藏向量单独进行 RMSNorm。
     *
     * 输入：
     * h     [T,H]  Attention 残差连接后的结果
     * gamma [H]    第二次 RMSNorm 的可学习权重
     *
     * 输出：
     * u     [T,H]  归一化后的结果
     *
     * 线程组织：
     * 一个 block 负责一个 token。
     * 每个 block 使用 256 个线程协作处理 H 个元素。
     */

    rms_norm_bf16_kernel<<<T, 256>>>(
        h,          // 输入数据
        gamma,      // RMSNorm 权重
        u,          // 输出数据
        H,          // 每行有 1536 个元素
        1e-6f       // 防止除零
    );

    // 检查 CUDA Kernel 是否启动成功
    check(cudaGetLastError());
}

void expand_ffn(cublasHandle_t handle,
                const BF* u,
                const BF* wg,
                const BF* wu,
                BF* gate,
                BF* up,
                int T) {
    /*
     * 整体思路：
     * 将归一化后的 u 分别送入两个 Linear 层。
     *
     * 两个分支使用相同的输入，但使用不同的权重。
     *
     * Gate 分支：
     * gate = u × wg^T
     * [T,H] × [H,F] = [T,F]
     *
     * Up 分支：
     * up = u × wu^T
     * [T,H] × [H,F] = [T,F]
     *
     * 两个分支都将特征维度从 1536 扩展到 8960。
     */

    // Gate 分支：计算后续用于门控的特征
    project(handle, u, wg, gate, T, H, F);

    // Up 分支：计算待调制的特征
    project(handle, u, wu, up, T, H, F);
}

__global__ void swiglu(const BF* gate,
                       const BF* up,
                       BF* y,
                       int n) {
    /*
     * 整体思路：
     * 对 gate 和 up 中相同位置的元素进行计算。
     *
     * y[i] = SiLU(gate[i]) * up[i]
     *
     * SiLU(g) = g / (1 + exp(-g))
     *
     * gate、up、y 的形状都是 [T,F]。
     * 将二维矩阵看成长度为 T*F 的一维数组。
     *
     * 每个线程独立处理一个元素，无需线程之间通信。
     *
     * 精度要求：
     * 1. BF16 输入转换为 FP32。
     * 2. 使用 FP32 计算 SiLU。
     * 3. 将 SiLU 结果舍入到 BF16。
     * 4. 转回 FP32 与 up 相乘。
     * 5. 最终结果转换为 BF16 写回。
     */

    // 1. 计算当前线程负责的全局元素编号
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // 2. 防止线程访问越界
    if (idx >= n) {
        return;
    }

    // 3. 将 BF16 输入转换为 float，提高计算精度
    float g = __bfloat162float(gate[idx]);
    float u = __bfloat162float(up[idx]);

    // 4. 使用 FP32 计算 SiLU 激活函数
    float silu = g / (1.0f + expf(-g));

    // 5. 模拟参考模型中 SiLU 输出保存为 BF16 的舍入过程
    BF silu_bf16 = __float2bfloat16(silu);

    // 6. 将舍入后的结果转回 FP32，与 up 对应元素相乘
    float result = __bfloat162float(silu_bf16) * u;

    // 7. 将最终结果转换为 BF16，写回显存
    y[idx] = __float2bfloat16(result);
}

void finish_ffn(cublasHandle_t handle,
                const BF* y,
                const BF* wd,
                const BF* h,
                BF* down,
                BF* block,
                int T) {
    /*
     * 整体思路：
     * 1. 使用 Down Linear 将 FFN 中间特征降回隐藏维度。
     * 2. 将降维结果与原始输入 h 进行残差相加。
     *
     * 第一步：
     * down = y × wd^T
     * [T,F] × [F,H] = [T,H]
     *
     * 第二步：
     * block = h + down
     * [T,H] + [T,H] = [T,H]
     */

    // 1. 将特征维度从 8960 降回 1536
    project(handle, y, wd, down, T, F, H);

    // 2. 计算残差连接需要处理的元素总数
    // 注意此时已经完成降维，因此是 T*H
    int n = T * H;

    // 3. 每个线程负责一个元素的加法
    int threads = 256;

    // 向上取整，确保所有元素都被处理
    int blocks = (n + threads - 1) / threads;

    // 4. 执行残差连接
    // block[idx] = h[idx] + down[idx]
    add_residual<<<blocks, threads>>>(h, down, block, n);

    // 5. 检查 Kernel 启动是否成功
    check(cudaGetLastError());
}

#ifndef LLMA_LAYER_OPS_ONLY
// 以下为练习入口。每个中间结果单独保存，便于定位最早的偏差。
namespace {
struct Buffer {
    BF* p=nullptr;
    size_t bytes;
    explicit Buffer(int n):bytes(n*sizeof(BF)) {
        check(cudaMalloc(&p,bytes));
        check(cudaMemset(p,0xff,bytes));
    }
    ~Buffer(){cudaFree(p);}
    Buffer(const Buffer&)=delete;
    Buffer& operator=(const Buffer&)=delete;
    void load(const std::string& path) {
        std::vector<char> host(bytes);
        std::ifstream in(path,std::ios::binary);
        if (!in.read(host.data(),bytes) || in.peek()!=EOF)
            throw std::runtime_error("文件大小错误或无法读取 "+path);
        check(cudaMemcpy(p,host.data(),bytes,cudaMemcpyHostToDevice));
    }
    void save(const std::string& path) const {
        std::vector<char> host(bytes);
        check(cudaMemcpy(host.data(),p,bytes,cudaMemcpyDeviceToHost));
        std::ofstream out(path,std::ios::binary);
        out.exceptions(std::ios::badbit|std::ios::failbit);
        out.write(host.data(),bytes);
        out.close();
    }
    void weight(llma::ModelWeights& model, std::string name, std::vector<int64_t> shape) {
        auto key="model.layers.0."+name+".weight";
        auto& meta=model.meta(key);
        auto view=model.tensor_view(key);
        if (meta.dtype!="BF16" || meta.shape!=shape || view.size!=bytes)
            throw std::runtime_error("权重不匹配 "+key);
        check(cudaMemcpy(p,view.data,bytes,cudaMemcpyHostToDevice));
    }
};
struct Blas {
    cublasHandle_t handle{};
    Blas(){check(cublasCreate(&handle));}
    ~Blas(){cublasDestroy(handle);}
    Blas(const Blas&)=delete;
    Blas& operator=(const Blas&)=delete;
};
void activate(const Buffer& gate,const Buffer& up,Buffer& y,int n) {
    swiglu<<<(n+255)/256,256>>>(gate.p,up.p,y.p,n);
    check(cudaGetLastError());
}
}

int main(int argc,char** argv) try {
    if (argc!=6) throw std::runtime_error("usage: ffn MODE MODEL INPUT_DIR OUTPUT_DIR STEP");
    std::string mode=argv[1];
    if (mode=="toy") {
        // 测试文件包含 257 项，故意超过一个 block 一项。
        std::string dir=argv[4];
        Buffer g(257),u(257),y(257);
        g.load(dir+"/toy_gate.bf16"); u.load(dir+"/toy_up.bf16");
        activate(g,u,y,257);
        y.save(dir+"/toy_swiglu.bf16");
        return 0;
    }
    int step=std::stoi(argv[5]);
    if (step<0 || step>1) throw std::runtime_error("只测 step0 与 step1");
    const int T=step==0 ? 5 : 1;
    const auto tag="/step"+std::to_string(step)+"_";
    const std::string src=argv[3]+tag,dst=argv[4]+tag;
    llma::ModelWeights model(argv[2]);
    Buffer h(T*H), gamma(H), u(T*H);
    h.load(src+"residual.bf16");
    gamma.weight(model,"post_attention_layernorm",{H});
    norm2(h.p,gamma.p,u.p,T);
    check(cudaGetLastError());
    u.save(dst+"norm2.bf16");
    if (mode=="norm") return 0;

    Blas blas;
    Buffer gate(T*F),up(T*F);
    {
        Buffer wg(F*H),wu(F*H);
        wg.weight(model,"mlp.gate_proj",{F,H});
        wu.weight(model,"mlp.up_proj",{F,H});
        expand_ffn(blas.handle,u.p,wg.p,wu.p,gate.p,up.p,T);
        gate.save(dst+"gate_proj.bf16"); up.save(dst+"up_proj.bf16");
    }
    if (mode=="up") return 0;
    Buffer y(T*F),wd(H*F),down(T*H),block(T*H);
    activate(gate,up,y,T*F);
    y.save(dst+"swiglu.bf16");
    wd.weight(model,"mlp.down_proj",{H,F});
    finish_ffn(blas.handle,y.p,wd.p,h.p,down.p,block.p,T);
    check(cudaGetLastError());
    down.save(dst+"down_proj.bf16"); block.save(dst+"block.bf16");
} catch(const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
#endif  // LLMA_LAYER_OPS_ONLY
