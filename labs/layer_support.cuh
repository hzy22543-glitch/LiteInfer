#pragma once
// 单层调试和多层组装共用。分开保存每个检查点，便于定位误差。所有 kernel 复用前面的练习。
#include "io/safetensors.hpp"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include "kv_capacity.cuh"
#include <cublas_v2.h>
#include <fstream>
#include <iostream>
#include <string>
#include <stdexcept>
#include <vector>
using BF=__nv_bfloat16;
// H 是隐藏宽度，F 是 FFN 中间宽度，QH 和 KH 分别是 Q 和 KV 的头数。
// D 是单头宽度。H=QH*D，KVD=KH*D。CAP 是每头最多缓存的 token 数。
constexpr int H=1536, F=8960, QH=12, KH=2, D=128, KVD=KH*D;
void check(cudaError_t);
void check(cublasStatus_t);
void project(cublasHandle_t,const BF*,const BF*,BF*,int,int,int);
__global__ void add_bias(BF*,const BF*,int,int);
__global__ void rms_norm_bf16_kernel(const BF*,const BF*,BF*,int,float);
__global__ void rope(BF*,int,int,int,bool);
__global__ void append_kv(const BF*,const BF*,BF*,BF*,int,int,int,int);
__global__ void attention(const BF*,const BF*,const BF*,BF*,int,bool,bool,float*);
void output_projection(cublasHandle_t,const BF*,const BF*,BF*,int);
__global__ void add_residual(const BF*,const BF*,BF*,int);
void norm2(const BF*,const BF*,BF*,int);
void expand_ffn(cublasHandle_t,const BF*,const BF*,const BF*,BF*,BF*,int);
__global__ void swiglu(const BF*,const BF*,BF*,int);
void finish_ffn(cublasHandle_t,const BF*,const BF*,const BF*,BF*,BF*,int);

// 1. Memory<T> 管理一块 GPU 显存，离开作用域时自动释放。
// 这里 T 是元素类型，Memory<> 默认用 BF16，Memory<float> 用 FP32。
// 例：Memory<> q(1536) 申请 1536 个 BF16 元素，即 3072 字节。
template<class T=BF> struct Memory {
    // p 是设备首地址，传给 kernel 或 cuBLAS。count 是元素个数，字节数为 count*sizeof(T)。
    T* p=nullptr;
    int count;
    // n 是要分配的元素个数。用 0xff 填充可帮助发现未写入的浮点位置。
    explicit Memory(int n):count(n) {
        check(cudaMalloc(&p,n*sizeof(T)));
        check(cudaMemset(p,0xff,n*sizeof(T)));  // 未写位置为 NaN
    }
    ~Memory(){cudaFree(p);}
    // 禁止浅拷贝，避免两个对象释放同一块显存。
    Memory(const Memory&)=delete;
    Memory& operator=(const Memory&)=delete;
    // path 是输出路径。先复制到 CPU，再按原始二进制格式写出全部元素。
    void save(const std::string& path) const {
        std::vector<T> buf(count);
        check(cudaMemcpy(buf.data(),p,count*sizeof(T),cudaMemcpyDeviceToHost));
        std::ofstream f(path,std::ios::binary);
        f.exceptions(std::ios::badbit|std::ios::failbit);
        f.write(reinterpret_cast<const char*>(buf.data()),count*sizeof(T));
        f.close();
    }
};
// 2. LayerWeights 保存指定层参数，单层调试默认使用第 0 层。main 只加载一次，多个推理步骤共用。
// 权重按 [输出宽度,输入宽度] 存储，线性层计算 X * (W^T)，再按需加偏置。
struct LayerWeights {
    Memory<>
        gamma1{H},        // 第一次 RMSNorm 缩放 [H]
        gamma2{H},        // 第二次 RMSNorm 缩放 [H]
        wq{H*H},          // Q 权重 [H,H]
        wk{KVD*H},        // K 权重 [KVD,H]
        wv{KVD*H};        // V 权重 [KVD,H]
    Memory<>
        bq{H},            // Q 偏置 [H]
        bk{KVD},          // K 偏置 [KVD]
        bv{KVD},          // V 偏置 [KVD]
        wo{H*H},          // 注意力输出投影 [H,H]
        wg{F*H},          // Gate 权重 [F,H]
        wu{F*H},          // Up 权重 [F,H]
        wd{H*F};          // Down 权重 [H,F]
    // model 是模型权重读取器的引用。构造时校验形状和类型，再复制到 GPU。
    explicit LayerWeights(llma::ModelWeights& model, int layer=0) {
        // dst 是目标显存，key 是本层内的权重名，shape 是预期形状。
        auto load=[&](Memory<>& dst,std::string key,std::vector<int64_t> shape){
            key="model.layers."+std::to_string(layer)+"."+key;
            const auto& m=model.meta(key);
            auto view=model.tensor_view(key);
            if(m.shape!=shape || m.dtype!="BF16" || view.size!=dst.count*sizeof(BF))
                throw std::runtime_error("权重不匹配 "+key);
            check(cudaMemcpy(dst.p,view.data,view.size,cudaMemcpyHostToDevice));
        };
        load(gamma1,"input_layernorm.weight",{H});
        load(gamma2,"post_attention_layernorm.weight",{H});
        load(wq,"self_attn.q_proj.weight",{H,H}); load(bq,"self_attn.q_proj.bias",{H});
        load(wk,"self_attn.k_proj.weight",{KVD,H}); load(bk,"self_attn.k_proj.bias",{KVD});
        load(wv,"self_attn.v_proj.weight",{KVD,H}); load(bv,"self_attn.v_proj.bias",{KVD});
        load(wo,"self_attn.o_proj.weight",{H,H});
        load(wg,"mlp.gate_proj.weight",{F,H}); load(wu,"mlp.up_proj.weight",{F,H});
        load(wd,"mlp.down_proj.weight",{H,F});
    }
};
// 每次调用只新建当前 T 行的激活。Cache 在多次调用之间存活。
// 3. Activations 保存本轮输入和各算子的输出。每次 run 新建，返回时释放。
// 下面的 T 表示本轮行数。以 t.q.p 为例，t 是对象，q 是显存管理成员，p 是设备指针。
struct Activations {
    Memory<>
        x,                // 本层输入 [T,H]，保留到第一次残差
        n1,               // 第一次归一化 [T,H]
        q,                // 查询 [T,H]
        k,                // 键 [T,KVD]
        v,                // 值 [T,KVD]
        qr,               // 旋转后的 Q [T,H]
        kr,               // 旋转后的 K [T,KVD]
        a,                // 注意力加权和 [T,H]
        z,                // 输出投影 [T,H]
        h,                // 第一次残差 x+z [T,H]，保留到第二次残差
        u,                // 第二次归一化 [T,H]
        gate,             // 门控投影 [T,F]
        up,               // 特征投影 [T,F]
        y,                // SiLU(gate)*up [T,F]
        down,             // 降维结果 [T,H]
        block;            // 本层输出 h+down [T,H]
    // scores [T,QH,CAP] 保存缩放后的分数，仅查看每行因果范围内的有效位置。
    Memory<float> scores;
    // 小写 t 是构造参数，等于前向函数里的 T。初始化列表按行数乘宽度分配空间。
    explicit Activations(int t):x(t*H),n1(t*H),q(t*H),k(t*KVD),v(t*KVD),
        qr(t*H),kr(t*KVD),a(t*H),z(t*H),h(t*H),u(t*H),gate(t*F),up(t*F),y(t*F),
        down(t*H),block(t*H),scores(t*QH*CAP){}
    // prefix 是路径和文件名前缀。mode 控制导出范围，只保存已经计算的检查点。
    void dump(const std::string& prefix, const std::string& mode) const {
        auto put=[&](const Memory<>& data,std::string tag){data.save(prefix+tag+".bf16");};
        put(x,"embedding"); put(n1,"norm1"); put(q,"q_proj"); put(k,"k_proj"); put(v,"v_proj");
        if(mode=="qkv") return;
        put(qr,"q_rope"); put(kr,"k_rope"); put(a,"attention"); put(z,"o_proj"); put(h,"residual");
        if(mode=="attn") return;
        put(u,"norm2"); put(gate,"gate_proj"); put(up,"up_proj");
        put(y,"swiglu"); put(down,"down_proj"); put(block,"block");
    }
};
// 4. Cache 默认构造，无需传参。跨轮保留，直到序列结束。
// k 存旋转后的键，v 存未旋转的值。两者各有 KH*CAP*D 个 BF16 元素。
// 单层布局为 [KH,CAP,D]，偏移为 (head*CAP+pos)*D+d。
// 有效长度由调用者跟踪。例如已有 5 行时下一次写 pos=5，CAP 仍为 8。
struct Cache { Memory<> k{CAP*KVD},v{CAP*KVD}; };
// 5. LayerBlas 默认构造时创建 cuBLAS 句柄 h，析构时销毁。
// blas.h 传给 forward 的 handle，t.h 则是第一次残差的结果，两者用途不同。
struct LayerBlas {
    cublasHandle_t h{};
    LayerBlas(){check(cublasCreate(&h));}
    LayerBlas(const LayerBlas&)=delete;
    LayerBlas& operator=(const LayerBlas&)=delete;
    ~LayerBlas(){cublasDestroy(h);}
};

// 让来自各个练习的 kernel 共用默认流，辅助函数只负责启动参数。
// 只切换下面两个数值选项。单进程一次实验使用同一组选项。
// base 先转 BF16 再加偏置，bias 先加偏置再转 BF16，aligned 还开启 RoPE 的舍入选项。
inline bool bias_before_cast=true;
inline bool round_rope=true;
// x 是 FP32 投影结果，b 是长度 m 的偏置，y 是 BF16 输出，n 是总元素数，m 是每行宽度。
__global__ void add_fp32(const float* x,const BF* b,BF* y,int n,int m);
// handle 是 cuBLAS 句柄。in[T,H] 乘 weight[M,H] 的转置，加 bias[M] 后写 out[T,M]。
inline void project_bias(cublasHandle_t handle,const BF* in,const BF* weight,const BF* bias,
                         BF* out,int T,int M) {
    if(bias_before_cast){
        // 教学对照：cuBLAS 输出 FP32，bias 加完才转回 BF16。临时缓冲区未做性能优化。
        Memory<float> tmp(T*M);
        const float alpha=1, beta=0;
        check(cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,M,T,H,&alpha,weight,CUDA_R_16BF,H,
                     in,CUDA_R_16BF,H,&beta,tmp.p,CUDA_R_32F,M,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
        add_fp32<<<(T*M+255)/256,256>>>(tmp.p,bias,out,T*M,M);
        check(cudaGetLastError());
        return;
    }
    project(handle,in,weight,out,T,H,M);
    add_bias<<<(T*M+255)/256,256>>>(out,bias,T*M,M);
    check(cudaGetLastError());
}
// in 和 rotated 均为 [T,heads,D]，分别保存旋转前后的值。start_pos 是本轮首行位置。
inline void rotate_copy(const BF* in,BF* rotated,int T,int heads,int start_pos) {
    // 旧 rope 是原地旋转。调试时先做设备内复制，保留旋转前的 q_proj/k_proj。
    check(cudaMemcpyAsync(rotated,in,T*heads*D*sizeof(BF),cudaMemcpyDeviceToDevice));
    rope<<<(T*heads*64+255)/256,256>>>(rotated,T,heads,start_pos, round_rope);
    check(cudaGetLastError());
}

void decoder_layer_forward(cublasHandle_t, const LayerWeights&, Activations&,
                           Cache&, int, int, const std::string&);
