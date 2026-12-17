#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace llma {
struct TensorMeta {
    std::string name, dtype;
    std::vector<int64_t> shape;
    uint64_t abs_offset, nbytes;
};

struct Header {
    uint64_t json_bytes;
    std::unordered_map<std::string, TensorMeta> tensors;
};

struct ByteView {
    const char* data;
    uint64_t size;
};

// 只读映射由对象持有。所有视图都借用映射，不能比 ModelWeights 活得更久。
class ModelWeights {
public:
    explicit ModelWeights(const std::string& path);
    ~ModelWeights();
    ModelWeights(const ModelWeights&) = delete;
    ModelWeights& operator=(const ModelWeights&) = delete;

    const Header& header() const { return header_; }
    const TensorMeta& meta(const std::string& name) const;
    ByteView tensor_view(const std::string& name) const;
    ByteView row_view(const std::string& name, uint64_t row_id) const;

private:
    Header header_;
    const char* data_ = nullptr;
    uint64_t size_ = 0;
};

Header read_header(const std::string& path);
} // namespace llma
