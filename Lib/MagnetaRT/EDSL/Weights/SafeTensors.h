#pragma once

#include "../KernelTypes.h"

#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>

namespace MRT::EDSL
{
// A .safetensors file, memory-mapped and read where it lies.
//
// The format: an 8-byte little-endian header length N, N bytes of JSON naming
// every tensor ({"name": {"dtype", "shape", "data_offsets": [begin, end]}},
// plus an optional "__metadata__" object of strings), then the data, each
// tensor's bytes at [8 + N + begin, 8 + N + end).
//
// Nothing is copied on the CPU: data() is a span into the mapping. On the GPU
// the whole mapping is adopted once as one buffer (Device::makeBufferOverMemory,
// zero-copy where the backend can do that, a copy where it cannot), and each
// tensor is a BufferRange into it — what a kernel's InputBuffer is assigned.
//
// Opening never throws: ask isValid() and error(). Looking up a name that is
// not there through tensor() / data() / range() throws SafeTensorsError naming
// the name and the file; find() is the non-throwing lookup.
class SafeTensorsError : public std::runtime_error
{
    using std::runtime_error::runtime_error;
};

enum class TensorDType
{
    F64,
    F32,
    F16,
    BF16,
    I64,
    I32,
    I16,
    I8,
    U64,
    U32,
    U16,
    U8,
    Bool,
    Other
};

int elementBytes(TensorDType dtype);

struct TensorInfo
{
    std::string name;
    TensorDType dtype = TensorDType::Other;
    std::string dtypeName;
    Vector<std::int64_t> shape;

    // Relative to the start of the file.
    std::int64_t fileOffset = 0;
    std::int64_t byteCount = 0;

    std::int64_t elementCount() const;
};

class SafeTensorsFile
{
public:
    explicit SafeTensorsFile(const std::string& path);
    ~SafeTensorsFile();

    SafeTensorsFile(const SafeTensorsFile&) = delete;
    SafeTensorsFile& operator=(const SafeTensorsFile&) = delete;

    bool isValid() const;
    const std::string& error() const;
    const std::string& path() const;

    const TensorInfo* find(const std::string& name) const;
    const TensorInfo& tensor(const std::string& name) const;
    bool contains(const std::string& name) const { return find(name) != nullptr; }

    // Every tensor, by name.
    const std::map<std::string, TensorInfo>& tensors() const;
    const std::map<std::string, std::string>& metadata() const;

    std::span<const std::uint8_t> bytes(const TensorInfo& info) const;

    // The tensor's elements, checked against T's size and, for the float and
    // integer types that have one, against the stored dtype.
    template <typename T>
    std::span<const T> data(const std::string& name) const
    {
        const auto& info = tensor(name);
        checkElementType(info, sizeof(T), dtypeOf<T>());
        auto raw = bytes(info);
        return {reinterpret_cast<const T*>(raw.data()), raw.size() / sizeof(T)};
    }

    // Throws when the tensor's shape is not exactly `expected`.
    void requireShape(const std::string& name, std::initializer_list<std::int64_t> expected) const;

    // The whole file on the device, made on first use. Without a Device,
    // Device::shared(); with one, a Buffer of that Device's (a Buffer belongs to
    // the Device that made it, so a worker thread with its own Device asks with
    // it). Each Device's Buffer and copies are kept for the file's lifetime and
    // must be released on that Device's thread: destroy the file there.
    const eacp::GPU::Buffer& buffer() const;
    const eacp::GPU::Buffer& buffer(eacp::GPU::Device& device) const;

    // One tensor as a range of buffer(), when it starts on the device's
    // storage-buffer offset alignment; otherwise (safetensors does not promise
    // aligned tensors — a header length that is not a multiple of 4 misaligns
    // them all) the whole of a device buffer of its own, copied on first use
    // and kept for the file's lifetime.
    eacp::GPU::BufferRange range(const std::string& name) const;
    eacp::GPU::BufferRange range(const std::string& name, eacp::GPU::Device& device) const;

    // Whether range(name) binds the mapping in place (no copy). True for every
    // tensor of a file written by Tools/Reference/export_weights.py, which
    // aligns them all to 256 bytes.
    bool isZeroCopy(const std::string& name) const;
    bool isZeroCopy(const std::string& name, const eacp::GPU::Device& device) const;

    // How many tensors range() has had to copy so far, over every Device.
    int copiedTensorCount() const;

    // Names an aligning writer gives the filler tensors it puts in alignment
    // gaps; they are validated but not listed by tensors() or find().
    static constexpr const char* paddingPrefix = "__padding__.";

private:
    template <typename T>
    static constexpr TensorDType dtypeOf()
    {
        if constexpr (std::is_same_v<T, float>)
            return TensorDType::F32;
        else if constexpr (std::is_same_v<T, double>)
            return TensorDType::F64;
        else if constexpr (std::is_same_v<T, std::int32_t>)
            return TensorDType::I32;
        else if constexpr (std::is_same_v<T, std::uint32_t>)
            return TensorDType::U32;
        else if constexpr (std::is_same_v<T, std::int16_t>)
            return TensorDType::I16;
        else if constexpr (std::is_same_v<T, std::int64_t>)
            return TensorDType::I64;
        else if constexpr (std::is_same_v<T, std::uint8_t>)
            return TensorDType::U8;
        else
            return TensorDType::Other;
    }

    void checkElementType(const TensorInfo& info, std::size_t size, TensorDType expected) const;

    struct Impl;
    std::unique_ptr<Impl> impl;
};
} // namespace MRT::EDSL
