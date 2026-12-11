#include "SafeTensors.h"

#include <eacp/Core/Utils/MemoryMappedFile.h>

#include <Miro/Json.h>

#include <cstring>
#include <mutex>
#include <optional>

namespace MRT::EDSL
{
namespace
{
TensorDType parseDType(const std::string& name)
{
    static const std::map<std::string, TensorDType> names = {
        {"F64", TensorDType::F64},
        {"F32", TensorDType::F32},
        {"F16", TensorDType::F16},
        {"BF16", TensorDType::BF16},
        {"I64", TensorDType::I64},
        {"I32", TensorDType::I32},
        {"I16", TensorDType::I16},
        {"I8", TensorDType::I8},
        {"U64", TensorDType::U64},
        {"U32", TensorDType::U32},
        {"U16", TensorDType::U16},
        {"U8", TensorDType::U8},
        {"BOOL", TensorDType::Bool},
    };

    auto found = names.find(name);
    return found == names.end() ? TensorDType::Other : found->second;
}

std::string shapeText(const Vector<std::int64_t>& shape)
{
    auto text = std::string("[");

    for (auto i = 0; i < shape.size(); ++i)
        text += (i > 0 ? ", " : "") + std::to_string(shape[i]);

    return text + "]";
}
} // namespace

int elementBytes(TensorDType dtype)
{
    switch (dtype)
    {
        case TensorDType::F64:
        case TensorDType::I64:
        case TensorDType::U64:
            return 8;
        case TensorDType::F32:
        case TensorDType::I32:
        case TensorDType::U32:
            return 4;
        case TensorDType::F16:
        case TensorDType::BF16:
        case TensorDType::I16:
        case TensorDType::U16:
            return 2;
        case TensorDType::I8:
        case TensorDType::U8:
        case TensorDType::Bool:
            return 1;
        case TensorDType::Other:
            return 0;
    }

    return 0;
}

std::int64_t TensorInfo::elementCount() const
{
    auto count = std::int64_t {1};

    for (auto i = 0; i < shape.size(); ++i)
        count *= shape[i];

    return count;
}

struct SafeTensorsFile::Impl
{
    std::string path;
    std::string error;
    std::shared_ptr<eacp::MemoryMappedFile> mapping;
    std::map<std::string, TensorInfo> tensors;
    std::map<std::string, std::string> metadata;
    // What each Device that asked has of the file: a Buffer belongs to the
    // Device that made it, so a worker thread's Device gets its own. Guarded,
    // since two threads with their own Devices may ask at once.
    struct OnDevice
    {
        std::optional<eacp::GPU::Buffer> whole;
        std::map<std::string, std::unique_ptr<eacp::GPU::Buffer>> copies;
    };

    mutable std::mutex deviceLock;
    mutable std::map<const eacp::GPU::Device*, std::unique_ptr<OnDevice>> devices;

    OnDevice& on(const eacp::GPU::Device& device) const
    {
        auto& slot = devices[&device];

        if (!slot)
            slot = std::make_unique<OnDevice>();

        return *slot;
    }

    bool fail(const std::string& message)
    {
        error = "safetensors: " + path + ": " + message;
        tensors.clear();
        return false;
    }

    bool open()
    {
        mapping = std::make_shared<eacp::MemoryMappedFile>(eacp::FilePath {path});

        if (!mapping->isValid())
            return fail("cannot be opened");

        auto all = mapping->bytes();
        auto size = (std::uint64_t) all.getSize();

        if (size < 8)
            return fail("too short for a header");

        auto headerLength = std::uint64_t {0};

        for (auto i = 0; i < 8; ++i)
            headerLength |= (std::uint64_t) all.data()[i] << (8 * i);

        if (headerLength > size - 8)
            return fail("header length " + std::to_string(headerLength)
                        + " runs past the end of the file");

        auto dataStart = (std::int64_t) (8 + headerLength);
        auto dataSize = (std::int64_t) (size - 8 - headerLength);
        auto headerText = std::string_view {
            reinterpret_cast<const char*>(all.data()) + 8, (std::size_t) headerLength};

        try
        {
            auto header = Miro::Json::parse(headerText);

            if (!header.isObject())
                return fail("header is not a JSON object");

            for (const auto& [name, entry]: header.asObject())
            {
                if (name == "__metadata__")
                {
                    if (entry.isObject())
                        for (const auto& [key, value]: entry.asObject())
                            if (value.isString())
                                metadata[key] = value.asString();

                    continue;
                }

                auto info = TensorInfo {};
                info.name = name;
                info.dtypeName = entry["dtype"].asString();
                info.dtype = parseDType(info.dtypeName);

                for (const auto& extent: entry["shape"].asArray())
                    info.shape.push_back(extent.asInteger());

                const auto& offsets = entry["data_offsets"].asArray();

                if (offsets.size() != 2)
                    return fail("tensor '" + name + "' has malformed data_offsets");

                auto begin = offsets[0].asInteger();
                auto end = offsets[1].asInteger();

                if (begin < 0 || end < begin || end > dataSize)
                    return fail("tensor '" + name + "' lies outside the data section");

                info.fileOffset = dataStart + begin;
                info.byteCount = end - begin;

                auto width = elementBytes(info.dtype);

                if (width > 0 && info.elementCount() * width != info.byteCount)
                    return fail("tensor '" + name + "' has " + std::to_string(info.byteCount)
                                + " bytes for shape " + shapeText(info.shape) + " of "
                                + info.dtypeName);

                // Fillers an aligning writer puts where a gap would be (the
                // format forbids unindexed bytes): validated, never listed.
                if (name.rfind(paddingPrefix, 0) == 0)
                    continue;

                tensors.emplace(name, std::move(info));
            }
        }
        catch (const std::exception& e)
        {
            return fail(std::string("malformed header: ") + e.what());
        }

        return true;
    }
};

SafeTensorsFile::SafeTensorsFile(const std::string& path)
    : impl(std::make_unique<Impl>())
{
    impl->path = path;
    impl->open();
}

SafeTensorsFile::~SafeTensorsFile() = default;

bool SafeTensorsFile::isValid() const
{
    return impl->error.empty();
}

const std::string& SafeTensorsFile::error() const
{
    return impl->error;
}

const std::string& SafeTensorsFile::path() const
{
    return impl->path;
}

const TensorInfo* SafeTensorsFile::find(const std::string& name) const
{
    auto found = impl->tensors.find(name);
    return found == impl->tensors.end() ? nullptr : &found->second;
}

const TensorInfo& SafeTensorsFile::tensor(const std::string& name) const
{
    if (!isValid())
        throw SafeTensorsError(impl->error);

    if (const auto* info = find(name))
        return *info;

    throw SafeTensorsError("safetensors: " + impl->path + ": no tensor named '" + name
                           + "'");
}

const std::map<std::string, TensorInfo>& SafeTensorsFile::tensors() const
{
    return impl->tensors;
}

const std::map<std::string, std::string>& SafeTensorsFile::metadata() const
{
    return impl->metadata;
}

std::span<const std::uint8_t> SafeTensorsFile::bytes(const TensorInfo& info) const
{
    return {impl->mapping->bytes().data() + info.fileOffset, (std::size_t) info.byteCount};
}

void SafeTensorsFile::checkElementType(const TensorInfo& info,
                                       std::size_t size,
                                       TensorDType expected) const
{
    auto width = elementBytes(info.dtype);
    auto matches = expected == TensorDType::Other ? width == (int) size
                                                  : info.dtype == expected;

    if (!matches)
        throw SafeTensorsError("safetensors: " + impl->path + ": tensor '" + info.name
                               + "' is " + info.dtypeName + ", read as a "
                               + std::to_string(size) + "-byte element type");
}

void SafeTensorsFile::requireShape(const std::string& name,
                                   std::initializer_list<std::int64_t> expected) const
{
    const auto& info = tensor(name);
    auto wanted = Vector<std::int64_t>();

    for (auto extent: expected)
        wanted.push_back(extent);

    if (!(info.shape == wanted))
        throw SafeTensorsError("safetensors: " + impl->path + ": tensor '" + name
                               + "' has shape " + shapeText(info.shape) + ", expected "
                               + shapeText(wanted));
}

const eacp::GPU::Buffer& SafeTensorsFile::buffer() const
{
    return buffer(eacp::GPU::Device::shared());
}

const eacp::GPU::Buffer& SafeTensorsFile::buffer(eacp::GPU::Device& device) const
{
    auto lock = std::scoped_lock {impl->deviceLock};
    auto& mine = impl->on(device);

    if (!mine.whole)
    {
        auto all = impl->mapping->bytes();
        auto keepAlive = impl->mapping;
        auto memory = eacp::GPU::ExternalMemory {};
        memory.bytes = const_cast<std::uint8_t*>(all.data());
        memory.byteCount = (std::int64_t) all.getSize();
        memory.onReleased = [keepAlive] {};

        mine.whole.emplace(device.makeBufferOverMemory(memory));
    }

    return *mine.whole;
}

bool SafeTensorsFile::isZeroCopy(const std::string& name) const
{
    return isZeroCopy(name, eacp::GPU::Device::shared());
}

bool SafeTensorsFile::isZeroCopy(const std::string& name, const eacp::GPU::Device& device) const
{
    auto alignment = (std::int64_t) std::max(4, device.storageBufferOffsetAlignment());
    return tensor(name).fileOffset % alignment == 0;
}

int SafeTensorsFile::copiedTensorCount() const
{
    auto lock = std::scoped_lock {impl->deviceLock};
    auto count = 0;

    for (const auto& [device, mine]: impl->devices)
        count += (int) mine->copies.size();

    return count;
}

eacp::GPU::BufferRange SafeTensorsFile::range(const std::string& name) const
{
    return range(name, eacp::GPU::Device::shared());
}

eacp::GPU::BufferRange SafeTensorsFile::range(const std::string& name,
                                              eacp::GPU::Device& device) const
{
    const auto& info = tensor(name);

    if (isZeroCopy(name, device))
        return {&buffer(device), info.fileOffset, info.byteCount};

    // The format does not promise aligned tensors (a header whose length is
    // not a multiple of the alignment shifts every one of them), and a bind
    // cannot start off the device's offset alignment. Such a tensor gets a
    // device buffer of its own, copied once and kept.
    auto lock = std::scoped_lock {impl->deviceLock};
    auto& copies = impl->on(device).copies;
    auto found = copies.find(name);

    if (found == copies.end())
    {
        auto raw = bytes(info);
        found = copies
                    .emplace(name,
                             std::make_unique<eacp::GPU::Buffer>(device.makeBuffer(
                                 raw.data(),
                                 std::max<std::int64_t>(info.byteCount, 4),
                                 eacp::GPU::BufferUsage::Storage)))
                    .first;
    }

    return {found->second.get(), 0, info.byteCount};
}
} // namespace MRT::EDSL
