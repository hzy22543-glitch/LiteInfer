#pragma once
#include "layer_support.cuh"
#include <array>
#include <algorithm>
#include <memory>
#include <cmath>
#include <utility>

constexpr int LAYERS=28, VOCAB=151936;

// 只在加载模型时构造一次。表的每行既能做输入 embedding，也能做输出词表投影。
struct Model {
    Memory<> table{VOCAB*H}, final_gamma{H};
    std::array<std::unique_ptr<LayerWeights>,LAYERS> layers;
    explicit Model(const std::string& path) {
        llma::ModelWeights reader(path);
        auto copy=[&](Memory<>& dst, const std::string& key, std::vector<int64_t> shape) {
            const auto& meta=reader.meta(key);
            auto view=reader.tensor_view(key);
            if(meta.dtype!="BF16" || meta.shape!=shape || view.size!=dst.count*sizeof(BF))
                throw std::runtime_error("权重不匹配 "+key);
            check(cudaMemcpy(dst.p,view.data,view.size,cudaMemcpyHostToDevice));
        };
        copy(table,"model.embed_tokens.weight",{VOCAB,H});
        copy(final_gamma,"model.norm.weight",{H});
        for(int i=0;i<LAYERS;++i)
            layers[i]=std::make_unique<LayerWeights>(reader,i);
    }
    void embed(const std::vector<int>& ids, BF* dst) const {
        for(size_t r=0;r<ids.size();++r) {
            int id=ids[r];
            if(id<0 || id>=VOCAB) throw std::runtime_error("token ID 越界");
            check(cudaMemcpyAsync(dst+r*H,table.p+size_t(id)*H,H*sizeof(BF),cudaMemcpyDeviceToDevice));
        }
    }
};

// 每条序列独占一个 Request。每层各有一对 K/V，28 层共同记录已处理的 token 数。
struct Request {
    std::array<Cache,LAYERS> kv;
    int cached_len=0;
};

// 只把最后一个位置的词表分数传回 CPU。转换成 FP32 保存不会恢复已丢失的精度。
inline int save_and_argmax(const Memory<>& logits, const std::string& path) {
    std::vector<BF> bits(VOCAB);
    check(cudaMemcpy(bits.data(),logits.p,VOCAB*sizeof(BF),cudaMemcpyDeviceToHost));
    std::vector<float> scores(VOCAB);
    for(int i=0;i<VOCAB;++i) {
        scores[i]=__bfloat162float(bits[i]);
        if(!std::isfinite(scores[i])) throw std::runtime_error("logits 含 NaN/Inf，检查写入位置和缓存");
    }
    std::ofstream f(path,std::ios::binary);
    f.exceptions(std::ios::badbit|std::ios::failbit);
    f.write(reinterpret_cast<const char*>(scores.data()),VOCAB*sizeof(float));
    f.close();
    return int(std::max_element(scores.begin(),scores.end())-scores.begin());
}
