#include "safetensors.hpp"
#include <nlohmann/json.hpp>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cerrno>
#include <limits>
#include <stdexcept>
#include <system_error>

namespace llma {
namespace {
using Json = nlohmann::json;
using std::runtime_error;

struct File {
    int fd;
    explicit File(const std::string& path) : fd(open(path.c_str(), O_RDONLY | O_CLOEXEC)) {
        if (fd < 0) throw std::system_error(errno, std::generic_category(), path);
    }
    ~File() { close(fd); }
    File(const File&) = delete;
    File& operator=(const File&) = delete;
};

uint64_t checked_mul(uint64_t a, uint64_t b) {
    if (b && a > UINT64_MAX / b) throw runtime_error("size overflow");
    return a * b;
}

uint64_t integer(const Json& value) {
    // get<uint64_t>() 本身会转换负数或小数，先检查 JSON 类型。
    if (!value.is_number_unsigned()) throw runtime_error("expected unsigned integer");
    return value.get<uint64_t>();
}

uint64_t width(const std::string& dtype) {
    static const std::unordered_map<std::string, uint64_t> widths{
        {"BOOL",1}, {"I8",1}, {"U8",1}, {"F8_E4M3",1}, {"F8_E5M2",1},
        {"BF16",2}, {"F16",2}, {"I16",2}, {"U16",2}, {"F32",4},
        {"I32",4}, {"U32",4}, {"F64",8}, {"I64",8}, {"U64",8}};
    auto it = widths.find(dtype);
    if (it == widths.end()) throw runtime_error("unsupported dtype: " + dtype);
    return it->second;
}

Header parse_header(const char* data, uint64_t size) {
    // 调用者已检查文件至少有 8 字节。按小端组装，避免未对齐的类型转换。
    uint64_t n = 0;
    for (int i = 0; i < 8; ++i)
        n |= uint64_t(static_cast<unsigned char>(data[i])) << (8 * i);
    if (n > size - 8) throw runtime_error("header exceeds file");
    if (n > 100000000) throw runtime_error("header too large");
    const uint64_t base = 8 + n;
    const auto json = Json::parse(data + 8, data + base);
    if (!json.is_object()) throw runtime_error("expected header object");

    Header header{n, {}};
    for (const auto& [name, entry] : json.items()) {
        if (name == "__metadata__") continue;
        const auto& offsets = entry.at("data_offsets");
        if (!offsets.is_array() || offsets.size() != 2) throw runtime_error("invalid offsets");
        const auto begin = integer(offsets[0]), end = integer(offsets[1]);
        // 先减后比，避免 base + end 在校验之前回绕。
        if (begin > end || end > size - base) throw runtime_error("invalid range: " + name);
        TensorMeta t{name, entry.at("dtype").get<std::string>(), {}, base + begin, end - begin};
        const auto& shape = entry.at("shape");
        if (!shape.is_array()) throw runtime_error("invalid shape: " + name);
        uint64_t bytes = width(t.dtype); // 标量 shape=[] 也占一个元素
        for (const auto& d : shape) {
            auto dim = integer(d);
            if (dim > INT64_MAX) throw runtime_error("dimension too large");
            t.shape.push_back(static_cast<int64_t>(dim));
            bytes = checked_mul(bytes, dim);
        }
        if (bytes != t.nbytes) throw runtime_error("shape/bytes mismatch: " + name);
        header.tensors.emplace(name, std::move(t));
    }
    return header;
}
} // namespace

ModelWeights::ModelWeights(const std::string& path) {
    File file(path);
    struct stat st{};
    if (fstat(file.fd, &st)) throw std::system_error(errno, std::generic_category(), path);
    if (st.st_size < 8) throw runtime_error("file shorter than 8 bytes");
    size_ = st.st_size;
    // 映射只建立虚拟地址范围，读取某一行无需先复制整个模型。
    void* p = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, file.fd, 0);
    if (p == MAP_FAILED) throw std::system_error(errno, std::generic_category(), "mmap");
    data_ = static_cast<const char*>(p);
    try {
        header_ = parse_header(data_, size_);
    } catch (...) {
        munmap(p, size_); // 构造失败时本类析构函数不会执行
        throw;
    }
}

ModelWeights::~ModelWeights() { munmap(const_cast<char*>(data_), size_); }

Header read_header(const std::string& path) {
    return ModelWeights(path).header(); // 返回独立副本，不含映射指针
}

const TensorMeta& ModelWeights::meta(const std::string& name) const {
    auto it = header_.tensors.find(name);
    if (it == header_.tensors.end()) throw runtime_error("missing tensor: " + name);
    return it->second;
}

ByteView ModelWeights::tensor_view(const std::string& name) const {
    const auto& t = meta(name);
    return {data_ + t.abs_offset, t.nbytes};
}

ByteView ModelWeights::row_view(const std::string& name, uint64_t row_id) const {
    const auto& t = meta(name);
    if (t.shape.size() != 2) throw runtime_error("expected matrix: " + name);
    if (row_id >= uint64_t(t.shape[0])) throw runtime_error("row out of range");
    const auto stride = checked_mul(t.shape[1], width(t.dtype));
    const auto offset = checked_mul(row_id, stride);
    if (offset > t.nbytes || stride > t.nbytes - offset) throw runtime_error("row exceeds tensor");
    return {data_ + t.abs_offset + offset, stride};
}
} // namespace llma
