// 实验一 1.3 A。依次运行 bash labs/check_rope.sh index / toy / real。
// 输入按 [T, heads, 128] 连续存放。一个线程原地旋转一对元素，Q、K 分开调用。
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
using BF = __nv_bfloat16;

struct Pair {
    int a, b;  // 两个元素相对整个张量起点的下标，单位为 BF16 元素
    int i;     // 头内的配对编号，范围 0 到 63
    int pos;   // 句子中的绝对位置
};

// CPU 测试和 GPU kernel 共用这个函数，先在 CPU 上检查所有下标。
__host__ __device__ Pair locate(int idx, int heads, int start_pos) {
    // 把 idx 看作 [T, heads, 64] 的一维下标，拆出 row、head、i。
    // 再回到 [T, heads, 128]，找到这个头的起点、两维下标和绝对位置。
    // 第一步：把一维 线程号 idx 拆成三维任务坐标 [row, head, i]
    // 任务空间的形状是 [T, heads, 64]（每头 64 个线程）

    // 所有参数逐个拆解输入参数（外面传进来的）：
    // idx：当前线程的全局编号（从 0 开始）。因为每个头只需 64 个线程，所以总线程形状是 [T, heads, 64]。
    // heads：每个 token 有几个注意力头（比如 Q 是 12，K 是 2）。
    // tart_pos：这一批输入里，第 0 个 token 在整句话里的绝对位置（Prefill 时是 0；Decode 生成第 6 个字时就是 5）。
    // 中间坐标（从 idx 拆出来的）：row：当前是这批输入里的第几个 token（行号，范围 0 ~ T-1）。
    // head：当前是这个 token 里的第几个头（范围 0 ~ heads-1）。i：当前是这个头里的第几对（范围 0 ~ 63）。
    // 返回值 Pair（算出来给后面 RoPE 旋转用的）：
    // a, b：这对元素在原张量 [T, heads, 128] 展平后的真实数据下标，永远满足 b = a + 64。
    // pos：当前 token 在整句话里的绝对位置（start_pos + row），
    int i    = idx % 64;        // 头内第几对 (0 ~ 63)
    int tmp  = idx / 64;        // 跨所有 token 来看，当前属于全局第几个头
    int head = tmp % heads;     // 当前 token 内的第几个头 (0 ~ heads-1)
    int row  = tmp / heads;     // 当前是这批输入的第几个 token (0 ~ T-1)

    // 第二步：把 [row, head, i] 映射回真实数据空间 [T, heads, 128]
    // 每个头实际占 128 个 BF16 元素，先算出当前头的起始下标
    int base = (row * heads + head) * 128;
    int a    = base + i;        // 前半段元素的下标 (0 ~ 63 偏移)
    int b    = base + i + 64;   // 后半段配对元素的下标 (64 ~ 127 偏移)

    // 第三步：计算该 token 在整句话中的绝对位置（仅用于算 RoPE 旋转角度）
    int pos  = start_pos + row;

    return {a, b, i, pos};
}

__global__ void rope(BF* x, int T, int heads, int start_pos, bool eager=false) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * heads * 64) return;
    Pair pair = locate(idx, heads, start_pos);
    // 读出 x[pair.a] 和 x[pair.b] 的原始值，在 FP32 里完成旋转。
    // theta = 1000000，指数里的除法要用浮点数。最后再把两个结果转回 BF16。
    // 先读完两个值再原地写回，第二个结果仍然依赖原来的第一个值。

    // 1. 先把这一对数都读出来，转成 FP32 (float) 存进临时变量
    float a = __bfloat162float(x[pair.a]);
    float b = __bfloat162float(x[pair.b]);

    // 2. 计算当前这一对的旋转速度（频率）和最终旋转角度
    // 公式：angle = pos * (1000000 ^ (-2 * i / 128))
    // 注意：一定要写成 -2.0f 和 128.0f（浮点数），防止 C++ 整数除法直接算成 0
    float inv_freq = powf(1000000.0f, -2.0f * pair.i / 128.0f);
    float angle    = pair.pos * inv_freq;

    // 3. 求出旋转角度的 cos 和 sin（函数名带 f 表示 FP32 单精度版本）
    float c = cosf(angle);
    float s = sinf(angle);

    // 单层串联的可选对照：分别舍入 sin、cos 和两个乘积。独立 RoPE 练习仍用原路径。
    if (eager) {
        BF co=__float2bfloat16_rn(c), si=__float2bfloat16_rn(s);
        BF aa=x[pair.a], bb=x[pair.b];
        x[pair.a]=__hsub(__hmul_rn(aa,co),__hmul_rn(bb,si));
        x[pair.b]=__hadd(__hmul_rn(bb,co),__hmul_rn(aa,si));
        return;
    }

    // 4. 套用中学数学的二维坐标旋转公式，把 (a, b) 逆时针转 angle 弧度
    float new_a = a * c - b * s;
    float new_b = a * s + b * c;

    // 5. 把算好的结果转回 BF16，原地写回显存
    x[pair.a] = __float2bfloat16(new_a);
    x[pair.b] = __float2bfloat16(new_b);
}

#ifndef LLMA_LAYER_OPS_ONLY
// 以下是验收代码。请先尝试独立推导，再看这里的参考计算。
void check_indices(int T, int H, int start) {
    int idx = 0, offset = 0;
    for (int r = 0; r < T; ++r) {
        for (int h = 0; h < H; ++h) {
            for (int i = 0; i < 64; ++i, ++idx) {
                auto got = locate(idx, H, start);
                if (got.a != offset+i || got.b != offset+i+64 || got.i != i || got.pos != start+r) {
                    std::cerr << "idx=" << idx << " heads=" << H << " start_pos=" << start
                              << " row=" << r << " head=" << h << "\n期望 {a,b,i,pos} = {"
                              << offset+i << "," << offset+i+64 << "," << i << "," << start+r
                              << "}，得到 {" << got.a << "," << got.b << "," << got.i << "," << got.pos << "}\n";
                    throw std::runtime_error("检查索引或投影");
                }
            }
            offset += 128;
        }
    }
    std::cout << "index PASS T=" << T << " heads=" << H << " start_pos=" << start
              << " pairs=" << idx << '\n';
}

void check(cudaError_t s) {
    if (s != cudaSuccess) throw std::runtime_error(cudaGetErrorString(s));
}
void run(std::vector<BF> x, int heads, int start, const std::string& name,
         const std::string& output = "") {
    const int T = int(x.size()) / (heads*128);
    const size_t bytes = x.size()*sizeof(BF);
    std::vector<BF> y(x.size());
    BF* gpu = nullptr;
    check(cudaMalloc(&gpu, bytes));
    check(cudaMemcpy(gpu, x.data(), bytes, cudaMemcpyHostToDevice));
    rope<<<(T*heads*64+255)/256, 256>>>(gpu, T, heads, start);
    check(cudaGetLastError());
    check(cudaMemcpy(y.data(), gpu, bytes, cudaMemcpyDeviceToHost));
    check(cudaFree(gpu));

    // 用 CPU 双精度分别重算每一对，避免用同一个 locate 自证下标正确。
    // 容许 BF16 最后一次舍入的半个间隔，以及少量 FP32 三角函数和乘加误差。
    int differences = 0;
    for (int r=0; r<T; ++r) for (int h=0; h<heads; ++h) {
        int base = (r*heads+h)*128;
        for (int i=0; i<64; ++i) {
            double a=__bfloat162float(x[base+i]), b=__bfloat162float(x[base+i+64]);
            double angle = (start+r) * std::pow(1e6, -i/64.0);
            double c=std::cos(angle), s=std::sin(angle);
            double ref[2] = {a*c-b*s, b*c+a*s};
            if (!h && !i && r == (T>1 ? 1 : 0))
                std::cout << name << " pos=" << start+r << " head=0 i=0 (" << a << ", " << b
                          << ") -> (" << __bfloat162float(y[base]) << ", "
                          << __bfloat162float(y[base+64]) << ")\n";
            for (int j=0; j<2; ++j) {
                int d=i+j*64;
                double got=__bfloat162float(y[base+d]);
                double rounded=__bfloat162float(__float2bfloat16_rn(float(ref[j])));
                if (got == rounded) continue;
                ++differences;
                const double tol = std::abs(ref[j])/256.0 + 2e-6*(std::abs(a)+std::abs(b));
                if (!std::isfinite(got) || !std::isfinite(ref[j]) || start+r == 0 || std::abs(got-ref[j]) > tol) {
                    std::cerr << name << " row=" << r << " pos=" << start+r << " head=" << h
                              << " dim=" << d << " expected_bf16=" << rounded << " actual=" << got << '\n';
                    throw std::runtime_error("检查写入结果");
                }
            }
        }
    }
    if (!output.empty()) {
        std::ofstream file(output, std::ios::binary);
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file.write(reinterpret_cast<const char*>(y.data()), bytes);
        file.close();
    }
    std::cout << name << " PASS n=" << x.size() << " differing_from_rounded_cpu=" << differences << '\n';
}

int main(int argc, char** argv) try {
    if (argc != 4) throw std::runtime_error("usage: rope index|toy|real REF_DIR OUT_DIR");
    const std::string mode=argv[1];
    std::cout << std::setprecision(9);
    for (int heads : {2,12}) {
        check_indices(5, heads, 0);
        check_indices(1, heads, 5);
    }
    if (mode == "index") return 0;
    if (mode != "toy" && mode != "real") throw std::runtime_error("unknown mode");
    check_indices(1, 1, 1);
    std::vector<BF> toy(128, __float2bfloat16_rn(0.f));
    toy[0]=__float2bfloat16_rn(1.f);
    toy[32]=__float2bfloat16_rn(1.f);
    toy[65]=__float2bfloat16_rn(1.f);
    run(toy, 1, 1, "toy");
    if (mode == "toy") return 0;

    for (int step : {0,1}) for (std::string p : {"q","k"}) {
        int T=step==0 ? 5 : 1, heads=p=="q" ? 12 : 2;
        std::string name="step"+std::to_string(step)+"_"+p;
        std::string path=std::string(argv[2])+"/"+name+"_proj.bf16";
        std::ifstream in(path, std::ios::binary);
        std::vector<BF> x(T*heads*128);
        if (!in.read(reinterpret_cast<char*>(x.data()), x.size()*sizeof(BF)) || in.peek()!=EOF)
            throw std::runtime_error("检查输入文件及大小 " + path);
        run(x, heads, step==0 ? 0 : 5, name, std::string(argv[3])+"/"+name+"_rope.bf16");
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
#endif  // LLMA_LAYER_OPS_ONLY
