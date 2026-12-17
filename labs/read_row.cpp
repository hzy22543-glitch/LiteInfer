// read_row.cpp：从 model.safetensors 挖出 token 785 的 BF16 embedding 行
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Usage: " << argv[0] << " <model.safetensors> <out.bf16>\n";
        return 1;
    }
    constexpr std::uint64_t kRowOffset = 2450056ULL;
    constexpr std::size_t   kRowBytes  = 1536 * 2; // 1536 个 BF16 = 3072 字节

    std::ifstream in(argv[1], std::ios::binary);
    if (!in) { std::cerr << "无法打开输入文件\n"; return 2; }

    std::array<char, kRowBytes> row{};
    in.seekg(static_cast<std::streamoff>(kRowOffset), std::ios::beg);
    if (!in.read(row.data(), static_cast<std::streamsize>(row.size()))) {
        std::cerr << "读取失败或文件越界\n";
        return 3;
    }

    std::ofstream out(argv[2], std::ios::binary);
    out.write(row.data(), static_cast<std::streamsize>(row.size()));
    return out.good() ? 0 : 4;
}
