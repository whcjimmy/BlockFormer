// Minimal reader for the tensor container written by python/export.py
// Format: "BFT1" | u32 count | { u32 name_len | name | u32 ndim | u32 dims[ndim] | f64 data[] }*
#pragma once
#include <cstdint>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

struct Tensor {
    std::vector<uint32_t> shape;
    std::vector<double> data;
    size_t size() const { return data.size(); }
    double operator[](size_t i) const { return data[i]; }
    // row-major 2-D / 3-D accessors
    double at(size_t i, size_t j) const { return data[i * shape[1] + j]; }
    double at(size_t i, size_t j, size_t k) const {
        return data[(i * shape[1] + j) * shape[2] + k];
    }
};

class TensorFile {
public:
    explicit TensorFile(const std::string &path) {
        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::runtime_error("cannot open " + path);
        char magic[4];
        in.read(magic, 4);
        if (std::string(magic, 4) != "BFT1") throw std::runtime_error("bad magic in " + path);
        uint32_t count = read_u32(in);
        for (uint32_t t = 0; t < count; ++t) {
            uint32_t len = read_u32(in);
            std::string name(len, '\0');
            in.read(&name[0], len);
            Tensor ten;
            uint32_t ndim = read_u32(in);
            size_t numel = 1;
            for (uint32_t d = 0; d < ndim; ++d) {
                ten.shape.push_back(read_u32(in));
                numel *= ten.shape.back();
            }
            ten.data.resize(numel);
            in.read(reinterpret_cast<char *>(ten.data.data()), numel * sizeof(double));
            if (!in) throw std::runtime_error("truncated tensor " + name);
            tensors_.emplace(name, std::move(ten));
        }
    }
    const Tensor &operator()(const std::string &name) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) throw std::runtime_error("missing tensor " + name);
        return it->second;
    }
    double scalar(const std::string &name) const { return (*this)(name)[0]; }
    bool has(const std::string &name) const { return tensors_.count(name) > 0; }

private:
    static uint32_t read_u32(std::ifstream &in) {
        uint32_t v;
        in.read(reinterpret_cast<char *>(&v), 4);
        return v;
    }
    std::map<std::string, Tensor> tensors_;
};
