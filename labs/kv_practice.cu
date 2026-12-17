// 实验一 1.3 B。先运行 bash labs/check_kv.sh trace。
// 本轮 K 已做 RoPE，V 直接来自 v_proj。两个源张量都按 [T,2,128] 连续存放。
// 两份缓存分开分配，各自的布局是 [layers,2,capacity,128]。下标单位为 BF16 元素。
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using BF = __nv_bfloat16;
constexpr int H = 2, D = 128;

// idx 是本次输入的元素编号，即线程号。返回对应的缓存元素编号，K 和 V 共用相同的编号。
__host__ __device__ int cache_offset(int idx, int layer, int start_pos, int capacity) {
    // 从 idx 拆出 row、head、d。计算 pos 后按目标布局展平。
    // 注意当前行号 row 与缓存位置 pos 含义不同。每个头的预留长度是 capacity。
    int d    = idx % D;
    int head = (idx / D) % H;
    int row  = idx / (H * D);

    // 2. 计算当前 token 在缓存中的绝对位置 pos
    int pos = start_pos + row;

    // 3. 按 [layer, H, capacity, D] 布局展平为一维偏移
    // 返回cache的一维偏移量，计算公式为 ((layer * H + head) * capacity + pos) * D + d
    return ((layer * H + head) * capacity + pos) * D + d;
}

// 线程号 idx 对应输入张量 [T, H, D] 中的第 idx 个元素，搬运到缓存 [layers, H, capacity, D] 中。
__global__ void append_kv(const BF* k, const BF* v, BF* k_cache, BF* v_cache,
                          int T, int layer, int start_pos, int capacity) {
    // 一线程处理同一编号的 K 和 V。算出 idx，检查边界，调用 cache_offset。
    // 只搬运 BF16 数据，不做加法或旋转，不在这里更新 cached_len。
    // 1. 计算当前线程对应的全局一维索引（对应输入张量 [T, H, D] 中的第 idx 个元素）
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // 2. 计算本次输入的总元素个数，超出范围的线程直接退出，防止越界读写
    int total = T * H * D;
    if (idx >= total) {
        return;
    }

    // 3. 将输入索引 idx 映射到 KV Cache 布局 [layers, H, capacity, D] 中的目标偏移
    int dst = cache_offset(idx, layer, start_pos, capacity);

    // 4. 直接按 BF16 搬运同一位置的 K 和 V，不做额外计算，也不修改外部的 cached_len
    k_cache[dst] = k[idx];
    v_cache[dst] = v[idx];
}

#ifndef LLMA_LAYER_OPS_ONLY
// 以下为测试框架。trace 模式展示输入，index 只在 CPU 上检验下标。
using Vec = std::vector<BF>;
constexpr int cap = 8;
Vec load(const std::string& file, int T) {
    Vec x(T*H*D);
    std::ifstream in(file, std::ios::binary);
    if (!in.read(reinterpret_cast<char*>(x.data()), x.size()*sizeof(BF)) || in.peek()!=EOF)
        throw std::runtime_error("无法读取或大小不符 " + file);
    return x;
}
void save(const std::string& file, const Vec& x) {
    std::ofstream out(file, std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.write(reinterpret_cast<const char*>(x.data()), x.size()*sizeof(BF));
    out.close();
}
void trace(const std::string& ref, const std::string& out) {
    auto k0=load(out+"/step0_k_rope.bf16",5), k1=load(out+"/step1_k_rope.bf16",1);
    auto raw=load(ref+"/step1_k_proj.bf16",1);
    const char* tokens[]={"The","capital","of","France","is","Paris"};
    std::cout << "默认示例，展示第 0 层 K 的 head=0, d=0（目标下标为预期值）\n"
              << "step token      start_pos  row  pos  src_idx  cache_idx  K_after_RoPE\n";
    for (int p=0; p<6; ++p) {
        int row=p<5 ? p : 0;
        std::cout << (p==5) << "    " << std::left << std::setw(11) << tokens[p]
                  << std::setw(11) << (p==5 ? 5 : 0) << std::setw(5) << row << std::setw(5) << p
                  << std::setw(9) << row*H*D << std::setw(11) << p*D
                  << __bfloat162float(p==5 ? k1[0] : k0[row*H*D]) << '\n';
    }
    std::cout << "Paris 的第 0 对，若错用 pos=0 则不发生旋转：("
              << __bfloat162float(raw[0]) << ", " << __bfloat162float(raw[64])
              << ")，实际 pos=5 得到 (" << __bfloat162float(k1[0]) << ", "
              << __bfloat162float(k1[64]) << ")\n";
}
void test_indices() {
    // CPU 用嵌套循环枚举目标布局，给每个缓存元素依次编号。
    for (int capacity : {8,13}) for (int start : {0,3,5,capacity-1}) {
        int dst=0;
        for (int l=0; l<28; ++l) for (int h=0; h<H; ++h)
            for (int p=0; p<capacity; ++p) for (int d=0; d<D; ++d,++dst) {
                if (p<start) continue;
                int src=((p-start)*H+h)*D+d;
                int got=cache_offset(src,l,start,capacity);
                if (got!=dst) {
                    std::cerr << "idx=" << src << " layer=" << l << " head=" << h << " d=" << d
                              << " capacity=" << capacity << " start_pos=" << start << " pos=" << p
                              << " expected=" << dst << " got=" << got << '\n';
                    throw std::runtime_error("检查索引或投影");
                }
            }
    }
    std::cout << "index PASS layers=28 capacities=8,13\n";
}
void check(cudaError_t s) {
    if (s!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(s));
}
struct Buffer {
    BF* ptr=nullptr;
    explicit Buffer(int n) { check(cudaMalloc(&ptr,n*sizeof(BF))); }
    ~Buffer() { cudaFree(ptr); }
    Buffer(const Buffer&)=delete;
    Buffer& operator=(const Buffer&)=delete;
    void upload(const Vec& x) { check(cudaMemcpy(ptr,x.data(),x.size()*sizeof(BF),cudaMemcpyHostToDevice)); }
    Vec download(int n) {
        Vec x(n);
        check(cudaMemcpy(x.data(),ptr,n*sizeof(BF),cudaMemcpyDeviceToHost));
        return x;
    }
};
void compare(const char* name, const Vec& got, const Vec& expected) {
    for (size_t i=0;i<got.size();++i) if (std::memcmp(&got[i],&expected[i],sizeof(BF))) {
        std::cerr << name << " layer=" << i/(H*cap*D) << " head=" << i/(cap*D)%H
                  << " pos=" << i/D%cap << " d=" << i%D << " expected="
                  << __bfloat162float(expected[i]) << " got=" << __bfloat162float(got[i]) << '\n';
        throw std::runtime_error("检查写入结果");
    }
}
void replay(bool toy, const std::string& ref, const std::string& out) {
    // toy 用两层不同数据检验层间隔离。真实投影只导出了第 0 层。
    int layers=toy ? 2 : 1, n=layers*H*cap*D;
    Vec expected_k(n,__float2bfloat16(-100.f)), expected_v(n,__float2bfloat16(-200.f));
    Buffer kc(n),vc(n);
    kc.upload(expected_k);
    vc.upload(expected_v);
    int cached_len=0;
    for (int step=0; step<(toy?3:2); ++step) {
        const int T=step==0 ? 5 : (step==1 ? 1 : 2);
        const int start=cached_len;
        if (start>cap-T) throw std::runtime_error("KV cache 已满");
        const std::string prefix="/step"+std::to_string(step);
        for (int layer=0;layer<layers;++layer) {
            Vec k(T*H*D),v(T*H*D);
            if (toy) {
                for (int j=0;j<T*H*D;++j) {
                    float value=float(1+(j+71*layer+23*step)%251);
                    k[j]=__float2bfloat16(value);
                    v[j]=__float2bfloat16(-value);
                }
            } else {
                k=load(out+prefix+"_k_rope.bf16",T);
                v=load(ref+prefix+"_v_proj.bf16",T);
            }
            Buffer kg(T*H*D),vg(T*H*D);
            kg.upload(k);
            vg.upload(v);
            constexpr int threads=192;  // 故意让单行 256 个元素不能整除，检查尾部线程
            append_kv<<<(T*H*D+threads-1)/threads,threads>>>(kg.ptr,vg.ptr,kc.ptr,vc.ptr,T,layer,start,cap);
            check(cudaGetLastError());
            // CPU 每次拷贝完整的 128 维向量，检查整个缓存，包括历史、其他层和未用位置。
            for (int h=0; h<H; ++h) for (int r=0; r<T; ++r) {
                int src=(r*H+h)*D, dst=((layer*H+h)*cap+start+r)*D;
                std::memcpy(expected_k.data()+dst,k.data()+src,D*sizeof(BF));
                std::memcpy(expected_v.data()+dst,v.data()+src,D*sizeof(BF));
            }
            auto actual_k=kc.download(n), actual_v=vc.download(n);
            compare("K",actual_k,expected_k);
            compare("V",actual_v,expected_v);
            if (!toy) {
                save(out+prefix+"_k_cache.bf16",actual_k);
                save(out+prefix+"_v_cache.bf16",actual_v);
            }
        }
        cached_len+=T;
        std::cout << (toy?"toy":"real") << " PASS layers=" << layers << " T=" << T
                  << " start_pos=" << start << " cached_len=" << cached_len << '\n';
    }
}
int main(int argc, char** argv) try {
    if (argc!=4) throw std::runtime_error("usage: kv trace|index|toy|real REF OUT");
    std::string mode=argv[1];
    if (mode=="trace") { trace(argv[2],argv[3]); return 0; }
    test_indices();
    if (mode=="index") return 0;
    if (mode!="toy" && mode!="real") throw std::runtime_error("unknown mode");
    replay(true,argv[2],argv[3]);
    if (mode=="real") replay(false,argv[2],argv[3]);
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
#endif  // LLMA_LAYER_OPS_ONLY
