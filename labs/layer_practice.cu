// 单层连续前向。先读本文件，缓冲区和旧算子接口在 layer_support.cuh。
// 从 token ID 查表后，全程传 GPU 指针。函数内禁止读取任何 ref 中间文件。
#include "layer_support.cuh"

void decoder_layer_forward(
        cublasHandle_t handle,     // cuBLAS 上下文，供各次矩阵乘法复用
        const LayerWeights& w,     // 当前层的权重和偏置，引用传递，推理时只读
        Activations& t,            // 本轮输入、临时张量和结果，完整输出在 t.block
        Cache& cache,              // 跨轮保留的 K/V，本轮会追加写入
        int T,                     // 本轮新 token 数。示例中预填充为 5，解码为 1
        int start_pos,             // 首行的绝对位置。已有 5 个 token 时从 5 开始
        const std::string& mode    // qkv 和 attn 提前返回，replay 跑完整层并由 main 连续调用
    ) {
    // 一次处理 T 个新 token。旧 token 的 K/V 留在 cache 中。
    // 读法示例：t 是本轮激活对象，t.q 管理一块显存，t.q.p 指向首个 BF16 元素。
    // <<<网格, 每块线程数>>> 配置并行任务。逐元素核用 (n+255)/256 向上取整。
    // check(cudaGetLastError()) 检查启动错误，不会等待 GPU 跑完。
    constexpr int threads = 256;
    const int n_kv = T * KVD;  // 每个线程同时搬运一对 K、V 元素
    const int n_h  = T * H;    // 隐藏层元素数
    const int n_f  = T * F;    // FFN 升维后的元素数

    // 1. 每个 block 对一行做 RMSNorm。保留原始 x，供第一次残差使用。
    rms_norm_bf16_kernel<<<T, threads>>>(
        t.x.p,                     // 输入，每行一个 token [T,H]
        w.gamma1.p,                // 第一组缩放权重 [H]
        t.n1.p,                    // 输出，归一化后的向量 [T,H]
        H,                         // 每行参与归一化的元素数
        1e-6f                      // epsilon，加在均方值上再开根号，避免除零
    );
    check(cudaGetLastError());

    // 三路投影共用 n1。Q 有 12 个头，K 和 V 各有 2 个头。
    project_bias(
        handle,                    // cuBLAS 句柄
        t.n1.p,                    // 输入，三路共用 [T,H]
        w.wq.p,                    // Q 权重 [H,H]，计算时转置
        w.bq.p,                    // Q 偏置 [H]，各行共享
        t.q.p,                     // 输出 Q [T,H]
        T,                         // 输入行数
        H                          // 输出宽度 M，等于 H
    );
    project_bias(
        handle,                    // cuBLAS 句柄
        t.n1.p,                    // 输入，三路共用 [T,H]
        w.wk.p,                    // K 权重 [KVD,H]，计算时转置
        w.bk.p,                    // K 偏置 [KVD]，各行共享
        t.k.p,                     // 输出 K [T,KVD]
        T,                         // 输入行数
        KVD                        // 输出宽度 M，等于 KVD
    );
    project_bias(
        handle,                    // cuBLAS 句柄
        t.n1.p,                    // 输入，三路共用 [T,H]
        w.wv.p,                    // V 权重 [KVD,H]，计算时转置
        w.bv.p,                    // V 偏置 [KVD]，各行共享
        t.v.p,                     // 输出 V [T,KVD]
        T,                         // 输入行数
        KVD                        // 输出宽度 M，等于 KVD
    );
    if (mode == "qkv") return;

    // 2. 只旋转本次新算出的 Q、K。第 r 行使用绝对位置 start_pos + r。
    rotate_copy(
        t.q.p,                     // 输入，旋转前的 Q
        t.qr.p,                    // 输出，保留原始投影以便对照
        T,                         // 本轮行数
        QH,                        // Q 的头数，每头 128 维
        start_pos                  // 第 0 行的旋转位置，后续行依次加一
    );
    rotate_copy(
        t.k.p,                     // 输入，旋转前的 K
        t.kr.p,                    // 输出，保留原始投影以便对照
        T,                         // 本轮行数
        KH,                        // K 的头数，每头 128 维
        start_pos                  // 第 0 行的旋转位置，后续行依次加一
    );

    // 写入当前层的旋转后 K 和原始 V。网格按元素数计算，参数传行数 T。
    append_kv<<<(n_kv + threads - 1) / threads, threads>>>(
        t.kr.p,                    // 输入，已旋转的 K [T,KVD]
        t.v.p,                     // 输入，未旋转的 V [T,KVD]
        cache.k.p,                 // 写入 K 缓存，保留历史行
        cache.v.p,                 // 写入 V 缓存，偏移与 K 相同
        T,                         // 传行数，核内再乘 KH 和 D
        0,                         // 传入的 cache 只含当前层，局部层号始终为 0
        start_pos,                 // 首个写入位置，本次写到 start_pos+T-1
        CAP                        // 每个 KV 头预留的位置数，也是相邻头之间的行跨度
    );
    check(cudaGetLastError());

    // 每个 warp 负责一个 token 的一个 Q 头。因果限制由 kernel 内部处理。
    // eager=true 模拟 BF16 舍入，scores_only=false 继续算到 V 的加权和。
    attention<<<dim3(QH, T), 32>>>(
        t.qr.p,                    // 输入，本轮已旋转的 Q [T,QH,D]
        cache.k.p,                 // 读取含本轮的 K，6 个 Q 头共享一个 KV 头
        cache.v.p,                 // 读取同组 V，用注意力概率加权求和
        t.a.p,                     // 输出 [T,QH,D]，连续存储等价于 [T,H]
        start_pos,                 // 行 r 只看位置 0 到 start_pos+r
        true,                      // eager，模拟中间 BF16 舍入
        false,                     // scores_only，false 表示继续算完注意力输出
        t.scores.p                 // 调试输出，缩放后的分数 [T,QH,CAP]，FP32
    );
    check(cudaGetLastError());

    // 12 个头连续存储，直接按 [T,H] 做输出投影，再计算 h = x + z。
    output_projection(
        handle,                    // cuBLAS 句柄
        t.a.p,                     // 输入，拼在一起的 12 个头 [T,H]
        w.wo.p,                    // 输出投影权重 [H,H]，融合各头信息
        t.z.p,                     // 输出 z [T,H]
        T                          // 本轮行数
    );
    add_residual<<<(n_h + threads - 1) / threads, threads>>>(
        t.x.p,                     // 原始输入 x，绕过第一组归一化和注意力
        t.z.p,                     // 注意力分支输出 z
        t.h.p,                     // 输出 h = x + z，保留到第二次残差
        n_h                        // 逐元素相加的总数 T*H
    );
    check(cudaGetLastError());
    if (mode == "attn") return;

    // 3. 保留 h。两路升维 [T,H] -> [T,F]，逐元素计算 y = SiLU(gate) * up。
    norm2(
        t.h.p,                     // 输入 h，原值还要用于第二次残差
        w.gamma2.p,                // 第二组缩放权重 [H]
        t.u.p,                     // 输出 u [T,H]，单独存放以保留 h
        T                          // 本轮行数
    );
    expand_ffn(
        handle,                    // cuBLAS 句柄
        t.u.p,                     // 两路共同输入 u [T,H]
        w.wg.p,                    // 门控分支权重 [F,H]
        w.wu.p,                    // 特征分支权重 [F,H]
        t.gate.p,                  // 输出 gate [T,F]
        t.up.p,                    // 输出 up [T,F]
        T                          // 本轮行数
    );
    swiglu<<<(n_f + threads - 1) / threads, threads>>>(
        t.gate.p,                  // 门控输入，先计算 SiLU
        t.up.p,                    // 特征输入，与激活后的门控逐元素相乘
        t.y.p,                     // 输出 y [T,F]
        n_f                        // 升维后元素总数 T*F
    );
    check(cudaGetLastError());

    // finish_ffn 内部已完成降维和第二次残差 block = h + down。
    finish_ffn(
        handle,                    // cuBLAS 句柄
        t.y.p,                     // 输入 y [T,F]
        w.wd.p,                    // 降维权重 [H,F]
        t.h.p,                     // 第二次残差的原始输入 h，不能用 u 代替
        t.down.p,                  // 中间输出 down [T,H]
        t.block.p,                 // 本层最终输出 h + down [T,H]
        T                          // 本轮行数，函数内部计算残差元素数 T*H
    );
}

// x 是 FP32 投影结果，b 是长度 m 的偏置，y 是 BF16 输出，n 是总元素数，m 是每行宽度。
__global__ void add_fp32(const float* x,const BF* b,BF* y,int n,int m){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) y[i]=__float2bfloat16_rn(x[i]+__bfloat162float(b[i%m]));
}

#ifndef LLMA_MODEL_NO_MAIN
// 驱动程序只读模型和下面的 token ID。检查点仅在计算结束后导出。
int main(int argc,char** argv) try {
    if(argc!=5) throw std::runtime_error("usage: layer MODE MODEL OUT PRECISION");
    // argv[1..4] 依次为运行模式、模型路径、输出目录、精度模式。
    std::string mode=argv[1],out=argv[3];
    std::string precision=argv[4];
    if (precision!="base" && precision!="bias" && precision!="aligned")
        throw std::runtime_error("unknown precision");
    bias_before_cast=precision!="base";
    round_rope=precision=="aligned";
    llma::ModelWeights model(argv[2]);
    LayerWeights weights(model);
    LayerBlas blas;
    // kv 按引用传入，ids 是本次 token ID 列表，start 是首行位置，tag 区分输出文件。
    // 每次调用重新创建 t。多次传入同一个 kv 才能复用历史，clean 用于独立对照。
    auto run=[&](Cache& kv,const std::vector<int>& ids,int start,const std::string& tag) {
        int T=int(ids.size());
        if(T<1 || start<0 || start>CAP-T) throw std::runtime_error("超出单层缓存容量");
        Activations t(T);
        for(int r=0;r<T;++r) {
            auto row=model.row_view("model.embed_tokens.weight",ids[r]);
            if(row.size!=H*sizeof(BF)) throw std::runtime_error("embedding 尺寸错误");
            check(cudaMemcpy(t.x.p+r*H,row.data,row.size,cudaMemcpyHostToDevice));
        }
        decoder_layer_forward(blas.h,weights,t,kv,T,start,mode);
        t.dump(out+"/"+tag+"_",mode);
        if(mode!="qkv") {
            kv.k.save(out+"/"+tag+"_k_cache.bf16");
            kv.v.save(out+"/"+tag+"_v_cache.bf16");
        }
        std::cout<<tag<<" T="<<T<<" start_pos="<<start<<" input_id="<<ids.back()<<std::endl;
    };
    Cache kv;
    run(kv,{785,6722,315,9625,374},0,"step0");
    if(mode=="replay") {
        // 固定喂参考 ID，专门检查连续缓存。此时尚未运行后面 27 层和 lm_head。
        const int next[]={12095,13,576};
        int len=5;
        for(int step=1;step<=3;++step) {
            run(kv,{next[step-1]},len,"step"+std::to_string(step));
            ++len;
        }
        Cache clean;
        run(clean,{785,6722,315,9625,374,12095},0,"six");
    }
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
#endif
