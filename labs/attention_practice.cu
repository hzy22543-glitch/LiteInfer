// 实验一 1.3 C。一个 block 只有一个 warp，负责 (row,qh) 的完整 128 维输出。
// Q [T,12,128] 和 K [2,CAP,128] 已旋转。V [2,CAP,128] 未旋转。每次只读传入的一层。
// 每个线程负责 d=lane, lane+32, lane+64, lane+96。scores 模式只输出缩放后的点积。
#include <cuda_bf16.h>
#include "kv_capacity.cuh"
#include <cuda_runtime.h>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using BF = __nv_bfloat16;
constexpr int QH=12, KH=2, D=128;

// 为了区分精度差异，real 用 FP32 中间结果，eager 模式额外模拟 BF16 舍入。
__device__ float rounded(float x, bool eager) {
    return eager ? __bfloat162float(__float2bfloat16_rn(x)) : x;
}
__device__ float scale_score(float dot, bool eager) {
    return rounded(rounded(dot,eager) / sqrtf(float(D)), eager);
}

//
__global__ void attention(const BF* q, const BF* k, const BF* v, BF* out,
                          int start_pos, bool eager, bool scores_only, float* debug) {
    int row=blockIdx.y, qh=blockIdx.x, lane=threadIdx.x;
    int pos=start_pos+row;                  // 本行最后一个可见的位置
    int q_base=(row*QH+qh)*D;              // Q 和 out 共用这个起点
    __shared__ float w[CAP];               // 先放缩放分数，再原地改成权重

    // GQA（Grouped-Query Attention）映射
    // 12 个 Q 头共享 2 个 KV 头，每 6 个连续的 Q 头对应同一个 KV 头（0~5 -> 0，6~11 -> 1）
    int kvh = qh / (QH / KH);
    int kv_base = kvh * CAP * D;                // K 和 V 的这个头从这里开始

    for (int j = 0; j <= pos; ++j) {
        float dot = 0.f;

        // 跨步读取 4 个元素（步长为 warp 大小 32），保证相邻线程访问连续显存（合并访存）
        int k_base = kv_base + j * D;
        for (int d = lane; d < D; d += 32) {
            // 先转 FP32 再乘加，避免 BF16 累加丢精度
            dot += __bfloat162float(q[q_base + d]) * __bfloat162float(k[k_base + d]);
        }

        // Warp 内树形归约：32 个线程全员参与，把部分和逐层汇总到 lane 0
        // 0xffffffffu 表示全部 32 条 lane 均活跃
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_down_sync(0xffffffffu, dot, offset);
        }

        if (lane == 0) {
            w[j] = scale_score(dot, eager);
            debug[(row * QH + qh) * CAP + j] = w[j];  // 供 scores 模式逐项检查
        }
    }
    if (scores_only) return;                    // 整个 warp 一起返回

    if (lane == 0) {
        // 仅在可见区间 w[0..pos] 上做数值稳定的 softmax
        // 1) 找最大值，防止后续 expf 溢出
        float max_val = w[0];
        for (int j = 1; j <= pos; ++j) {
            max_val = fmaxf(max_val, w[j]);
        }

        // 2) 减去最大值后求指数，并累加分母
        float sum = 0.f;
        for (int j = 0; j <= pos; ++j) {
            w[j] = expf(w[j] - max_val);
            sum += w[j];
        }

        // 3) 归一化为概率并写回 shared memory（eager 模式下模拟 BF16 舍入）
        for (int j = 0; j <= pos; ++j) {
            w[j] = rounded(w[j] / sum, eager);
        }
    }
    __syncwarp();                               // 等 lane 0 写完权重，再让整个 warp 读取

    // 每个 lane 独立负责 4 个输出维度 d，对所有可见位置的 V 加权求和
    for (int d = lane; d < D; d += 32) {
        float acc = 0.f;
        for (int j = 0; j <= pos; ++j) {
            // 同一轮 j 中，32 条 lane 读取同一个 w[j] 会触发 shared memory 广播，无 bank conflict
            // 读取 v[kv_base + j * D + d] 时相邻 lane 访问连续地址，满足合并访存
            acc += w[j] * __bfloat162float(v[kv_base + j * D + d]);
        }
        // 累加完成后再转回 BF16 写入输出
        out[q_base + d] = __float2bfloat16_rn(acc);
    }
}

#ifndef LLMA_LAYER_OPS_ONLY
// 以下是调用和文件检查代码，由 check_attention.sh 驱动。
void check(cudaError_t e) {
    if (e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
template<class T> struct Device {
    T* ptr=nullptr;
    size_t bytes;
    explicit Device(int n):bytes(n*sizeof(T)) { check(cudaMalloc(&ptr,bytes)); }
    Device(const Device&)=delete;
    Device& operator=(const Device&)=delete;
    ~Device(){ cudaFree(ptr); }
    void load(const std::string& path) {
        std::ifstream f(path,std::ios::binary);
        std::vector<char> buf(bytes);
        if (!f.read(buf.data(),bytes) || f.peek()!=EOF) throw std::runtime_error("大小或文件错误 "+path);
        check(cudaMemcpy(ptr,buf.data(),bytes,cudaMemcpyHostToDevice));
    }
    void save(const std::string& path) {
        std::vector<char> buf(bytes);
        check(cudaMemcpy(buf.data(),ptr,bytes,cudaMemcpyDeviceToHost));
        std::ofstream f(path,std::ios::binary);
        f.exceptions(std::ios::badbit|std::ios::failbit);
        f.write(buf.data(),bytes);
        f.close();
    }
};
int main(int argc,char** argv) try {
    if (argc!=9) throw std::runtime_error("usage: attention Q K V OUTPUT SCORES T START MODE");
    int T=std::stoi(argv[6]),start=std::stoi(argv[7]);
    if (T<1 || T>CAP || start<0 || start>CAP-T) throw std::runtime_error("超过缓存容量");
    std::string mode=argv[8];
    Device<BF> q(T*QH*D),k(KH*CAP*D),v(KH*CAP*D),out(T*QH*D);
    Device<float> scores(T*QH*CAP);
    q.load(argv[1]); k.load(argv[2]); v.load(argv[3]);
    check(cudaMemset(out.ptr,0xff,out.bytes));
    check(cudaMemset(scores.ptr,0xff,scores.bytes)); // 不可见位置保留 NaN
    attention<<<dim3(QH,T),32>>>(q.ptr,k.ptr,v.ptr,out.ptr,start,mode=="eager",mode=="scores",scores.ptr);
    check(cudaGetLastError());
    scores.save(argv[5]);
    if (mode!="scores") out.save(argv[4]);
} catch(const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
#endif  // LLMA_LAYER_OPS_ONLY
