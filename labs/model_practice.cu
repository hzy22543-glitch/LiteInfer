// 实验一 1.4 B/C。完整模型前向和生成，见 docs/report.md。
// 输入固定为单条请求，所有计算复用前面写的 GPU 算子。只在 replay 使用参考续写 ID。
#include "model_support.cuh"

/*
 * 函数功能：
 * 连续执行 depth 层 Transformer Decoder Layer。
 *
 * 整体思路：
 * 1. 获取本轮输入的起始位置 start_pos。
 * 2. 从第 0 层开始，依次执行所有 Decoder Layer。
 * 3. 每层使用自己的模型权重和 KV Cache。
 * 4. 每完成一层，交换输入与输出的显存指针，
 *    将当前层的输出作为下一层的输入，避免显存复制。
 * 5. 所有层完成后，统一更新本次请求的缓存长度。
 *
 * 最终结果：
 * t.x.p 指向最后一层的输出，形状为 [T,H]。
 */

void run_layers(
    cublasHandle_t handle,  // cuBLAS 句柄，供各层矩阵乘法复用
    const Model& model,     // 完整模型，保存所有层的权重
    Request& req,           // 当前推理请求，保存 KV Cache 和缓存长度
    Activations& t,         // 各层共用的中间计算缓冲区
    int T,                  // 本轮新输入的 token 数量
    int depth               // 本次需要执行的 Decoder Layer 数量
) {
    if (depth < 1 || depth > LAYERS) throw std::runtime_error("非法层数");
    // 这里保存旧长度的副本，本轮 28 层共享位置范围，各层分别计算并保存 K/V。
    // 获取历史已经缓存的 token 数量
    // 同时也是当前输入第一个 token 的绝对位置
    const int start_pos = req.cached_len;

    // 检查输入是否合法，避免 KV Cache 越界
    if (T < 1 || start_pos < 0 || start_pos > CAP - T)
        throw std::runtime_error("本次输入超过 KV 容量");

    // 依次执行第 0 层到第 depth-1 层
    for (int i = 0; i < depth; ++i) {

        decoder_layer_forward(
            handle,             // cuBLAS 句柄
            *model.layers[i],   // 当前第 i 层的模型权重
            t,                  // 当前层使用的激活值和临时缓冲区
            req.kv[i],          // 当前第 i 层独立的 KV Cache
            T,                  // 本轮输入的 token 数量
            start_pos,          // 所有层使用相同的起始位置
            "full"              // 执行完整的 Attention 和 FFN
        );

        // 当前层计算结束后：
        // t.x.p     指向当前层的输入
        // t.block.p 指向当前层的最终输出
        //
        // 交换两个 GPU 显存指针，让当前层的输出
        // 成为下一层的输入，避免 cudaMemcpy。
        //
        // 即使是最后一层也必须交换，
        // 保证最后的计算结果统一存放在 t.x.p。
        // 两个 Memory 分别拥有一块显存。只赋值会丢掉一个地址，析构时还会重复释放。
        std::swap(t.x.p, t.block.p);
    }

    // 所有层都处理完这批 token 后，
    // 才统一更新请求的缓存长度。
    //
    // 例如：
    // Prefill：0 + 5 = 5
    // Decode ：5 + 1 = 6
    req.cached_len += T;
}

/*
 * 函数功能：
 * 将最后一层 Decoder 输出的隐藏向量转换为 logits，
 * 为预测下一个 token 做准备。
 *
 * 整体思路：
 * 1. 从最后一层输出 [T,H] 中取出最后一行。
 * 2. 对最后一行执行最终的 RMSNorm。
 * 3. 使用模型的词嵌入权重作为 LM Head 权重。
 * 4. 通过矩阵乘法得到整个词表的预测分数。
 *
 * 数据形状变化：
 * [T,H] -> [1,H] -> [1,H] -> [1,VOCAB]
 */

void readout(
    cublasHandle_t handle,  // cuBLAS 句柄
    const Model& model,     // 完整模型，提供最终归一化权重和词表权重
    const Activations& t,   // 保存最后一层 Decoder 的输出
    int T,                  // 本轮处理的 token 数量
    Memory<>& logits        // 输出缓冲区，保存所有词表项的预测分数
) {
    // 申请 H 个 BF16 元素的 GPU 显存
    // 用来保存最终 RMSNorm 的输出
    // 这里只需要处理最后一个 token
    Memory<> norm(H);

    // t.x.p 指向最后一层输出的首地址，形状为 [T,H]
    //
    // 每一行包含 H 个元素
    // 最后一行的行号为 T-1
    // 因此最后一行的起始偏移量为 (T-1)*H
    //
    // 这里只计算指针地址，不会复制显存数据
    const BF* last = t.x.p + (T - 1) * H;

    // 最终 RMSNorm
    // 输入：[1,H]
    // 输出：[1,H]
    //
    // 只有一个 token，所以只需要一个 block
    rms_norm_bf16_kernel<<<1, 256>>>(
        last,                   // 最后一个 token 的隐藏向量
        model.final_gamma.p,    // 模型最终 RMSNorm 的缩放权重 [H]
        norm.p,                 // 归一化后的输出 [1,H]
        H,                      // 每行隐藏维度 1536
        1e-6f                   // epsilon，防止除零
    );

    // 检查 CUDA Kernel 启动是否发生错误
    check(cudaGetLastError());

    // LM Head：将隐藏向量投影到整个词表空间
    //
    // logits = norm × table^T
    //
    // [1,H] × [H,VOCAB] = [1,VOCAB]
    project(
        handle,          // cuBLAS 句柄
        norm.p,          // 输入矩阵 X，形状 [1,H]
        model.table.p,   // 权重矩阵 W，形状 [VOCAB,H]
        logits.p,        // 输出矩阵 Y，形状 [1,VOCAB]
        1,               // T：输入矩阵的行数，只处理最后一个 token
        H,               // K：输入维度，即矩阵乘法的公共维度
        VOCAB            // M：输出维度，即词表大小
    );

    // 函数结束后 norm 自动析构，释放临时显存。
    // logits 由调用者持有，计算结果仍然保留。
}

/*
 * 函数功能：
 * 决定下一轮 Decode 应该输入哪个 token ID。
 *
 * 整体思路：
 * 1. greedy 模式使用模型自己预测出来的 token ID。
 * 2. replay 模式使用提前给定的参考 token ID。
 *
 * replay 用于测试数值正确性。
 * greedy 用于测试模型自主生成能力。
 */

int next_input(
    bool greedy,   // true 表示使用模型预测，false 表示回放参考序列
    int pred_id,   // 当前步骤模型预测出的 token ID
    int step       // 当前推理步骤，从 0 开始
) {
    // 提前给定的参考 token ID
    // 分别作为后续三次 Decode 的输入
    const int teacher[] = {
        12095,
        13,
        576
    };

    // Greedy 模式：
    // 使用当前模型自己预测出来的 token ID
    if (greedy) {
        return pred_id;
    }

    // Replay 模式：
    // 无论模型预测结果是什么，都使用固定参考 ID
    // 根据调用约定，step 只可能是 0、1、2
    return teacher[step];
}

int main(int argc,char** argv) try {
    if(argc!=4) throw std::runtime_error("usage: model one|prefill|replay|greedy|smoke MODEL OUT");
    const std::string mode=argv[1], out=argv[3];
    if(mode!="one" && mode!="prefill" && mode!="replay" && mode!="greedy" && mode!="smoke")
        throw std::runtime_error("未知模式");
    // 本题的正确预测恰好都和参考相同。用不同的假预测检查分支，防止两种模式写成一样。
    if(mode=="replay" || mode=="greedy") {
        const int expected[]={12095,13,576};
        for(int s=0;s<3;++s)
            if(next_input(mode=="greedy",42+s,s)!=(mode=="greedy" ? 42+s : expected[s]))
                throw std::logic_error("next_input 分支错误，检查下一步的输入来自哪里");
    }
    LayerBlas blas;
    Model model(argv[2]);
    const std::vector<int> prompt={785,6722,315,9625,374};
    auto forward=[&](Request& req,const std::vector<int>& ids,const std::string& tag) {
        const int T=int(ids.size()), start=req.cached_len;
        Activations t(T);
        model.embed(ids,t.x.p);
        run_layers(blas.h,model,req,t,T,mode=="one" ? 1 : LAYERS);
        if(req.cached_len!=start+T) throw std::runtime_error("检查长度更新的次数和增量");
        std::cout<<tag<<" T="<<T<<" start_pos="<<start<<" cached_len="<<req.cached_len
                 <<" input_id="<<ids.back();
        if(mode=="one") {
            t.x.save(out+"/after_swap.bf16");
            std::cout<<std::endl;
            return -1;
        }
        Memory<> logits(VOCAB);
        readout(blas.h,model,t,T,logits);
        int pred=save_and_argmax(logits,out+"/"+tag+".f32");
        std::cout<<" pred_id="<<pred<<std::endl;
        return pred;
    };

    if(mode=="smoke") {
        // Python 只传原始 ID。每组先独立全量前向，再用新请求分成 T-1 和 1 两步。
        int n=0, count=0;
        while(std::cin>>n) {
            if(n<1 || n>CAP) throw std::runtime_error("非法样例长度");
            std::vector<int> seq(n);
            for(int& id:seq) if(!(std::cin>>id)) throw std::runtime_error("样例不完整");
            const std::string tag="case"+std::to_string(count++);
            Request full;
            forward(full,seq,tag+"_full");
            if(n>1) {
                Request split;
                forward(split,std::vector<int>(seq.begin(),seq.end()-1),tag+"_prefix");
                forward(split,{seq.back()},tag+"_inc");
            }
            if(n==CAP) {
                // 直接检查 run_layers 的入口保护，不应启动容量之外的计算。
                Activations extra(1);
                bool rejected=false;
                try { run_layers(blas.h,model,full,extra,1,LAYERS); }
                catch(const std::runtime_error& e) {
                    if(std::string(e.what())!="本次输入超过 KV 容量") throw;
                    rejected=true;
                }
                if(!rejected || full.cached_len!=CAP) throw std::runtime_error("容量检查失败");
                std::cout<<"已拒绝越界追加，cached_len="<<full.cached_len<<std::endl;
            }
        }
        if(!count || !std::cin.eof()) throw std::runtime_error("样例输入格式错误");
        return 0;
    }
    Request req;
    auto ids=prompt;
    const int steps=(mode=="one" || mode=="prefill") ? 1 : 4;
    for(int step=0;step<steps;++step) {
        int pred=forward(req,ids,"logits_"+std::to_string(step));
        if(step+1<steps) ids={next_input(mode=="greedy",pred,step)};
    }
    if(mode=="replay") {
        // 另一条请求从空缓存出发，独立重算包含 Paris 的 6 个 token。
        Request clean;
        auto six=prompt;
        six.push_back(12095);
        forward(clean,six,"six");
    }
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
