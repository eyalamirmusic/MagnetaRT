#include "CodecTestSupport.h"

#include <cstring>
#include <filesystem>
#include <fstream>

using namespace nano;
using namespace MRT;
using namespace MRT::EDSL;
using namespace MRT::EDSL::CodecTests;

namespace
{
std::vector<std::string>& writtenFiles()
{
    static auto files = std::vector<std::string> {};
    return files;
}

// Declared first in a test, so it outlives the files' mappings: removes every
// file the test wrote.
struct RemovesWrittenFiles
{
    ~RemovesWrittenFiles()
    {
        for (const auto& path: writtenFiles())
            std::filesystem::remove(path);

        writtenFiles().clear();
    }
};

// A safetensors file written by hand: the header JSON, padded with spaces to a
// multiple of 8 as the reference writer pads it, then the data.
std::string writeSafeTensors(const std::string& name,
                             const std::string& header,
                             const std::string& data)
{
    auto path = (std::filesystem::temp_directory_path() / name).string();
    auto padded = header;

    while ((padded.size() % 8) != 0)
        padded += ' ';

    auto file = std::ofstream(path, std::ios::binary);
    auto length = (std::uint64_t) padded.size();

    for (auto i = 0; i < 8; ++i)
        file.put((char) ((length >> (8 * i)) & 0xff));

    file << padded << data;
    writtenFiles().push_back(path);
    return path;
}

template <typename T>
std::string bytesOf(std::initializer_list<T> values)
{
    auto text = std::string();

    for (auto value: values)
        text.append(reinterpret_cast<const char*>(&value), sizeof(T));

    return text;
}

std::string sampleFile()
{
    auto data = bytesOf<float>({1.f, 2.f, 3.f, 4.f, 5.f, 6.f})
                + bytesOf<std::int32_t>({-7, 8})
                + bytesOf<std::uint16_t>({0x3f80, 0xc000}) + std::string(4, '\0');
    auto header =
        std::string(R"({"__metadata__": {"format": "pt", "note": "x"},)")
        + R"("weights": {"dtype": "F32", "shape": [2, 3], "data_offsets": [0, 24]},)"
        + R"("codes": {"dtype": "I32", "shape": [2], "data_offsets": [24, 32]},)"
        + R"("half": {"dtype": "BF16", "shape": [2], "data_offsets": [32, 36]},)"
        + R"("__padding__.0": {"dtype": "U8", "shape": [4], "data_offsets": [36, 40]}})";

    return writeSafeTensors("mrt_edsl_sample.safetensors", header, data);
}
} // namespace

auto tSafeTensorsReads = test("EDSL/Weights/SafeTensors/readsTensors") = []
{
    auto cleanup = RemovesWrittenFiles {};
    auto file = SafeTensorsFile {sampleFile()};
    check(file.isValid(), file.error());

    if (!file.isValid())
        return;

    check(file.tensors().size() == 3u, "padding tensors are not listed");
    check(file.find("__padding__.0") == nullptr);
    check(file.metadata().at("format") == "pt" && file.metadata().at("note") == "x");

    const auto& weights = file.tensor("weights");
    check(weights.dtype == TensorDType::F32);
    check(weights.shape.size() == 2 && weights.shape[0] == 2 && weights.shape[1] == 3);
    check(weights.elementCount() == 6);

    auto values = file.data<float>("weights");
    check(values.size() == 6u && values[0] == 1.f && values[5] == 6.f);

    auto codes = file.data<std::int32_t>("codes");
    check(codes.size() == 2u && codes[0] == -7 && codes[1] == 8);

    check(file.tensor("half").dtype == TensorDType::BF16);
    check(file.data<std::uint16_t>("half")[1] == 0xc000);

    file.requireShape("weights", {2, 3});

    // The device copy, read back through the range of one tensor.
    if (hasDevice())
    {
        auto range = file.range("codes");
        check(range.bytes == 8);
        auto back = std::int32_t {0};
        range.buffer->read(&back, 4, range.offset + 4);
        check(back == 8);
    }
};

auto tSafeTensorsErrors = test("EDSL/Weights/SafeTensors/reportsErrors") = []
{
    auto cleanup = RemovesWrittenFiles {};
    auto file = SafeTensorsFile {sampleFile()};

    auto threw = [](auto&& body, const std::string& expectedText)
    {
        try
        {
            body();
        }
        catch (const SafeTensorsError& e)
        {
            return std::string(e.what()).find(expectedText) != std::string::npos;
        }

        return false;
    };

    check(file.find("missing") == nullptr);
    check(threw([&] { file.tensor("missing"); }, "no tensor named 'missing'"));
    check(threw([&] { file.data<float>("codes"); }, "'codes' is I32"));
    check(threw([&] { file.requireShape("weights", {3, 2}); }, "expected [3, 2]"));

    auto missing = SafeTensorsFile {"/nonexistent/none.safetensors"};
    check(!missing.isValid() && missing.error().find("cannot be opened") != std::string::npos);
    check(threw([&] { missing.tensor("weights"); }, "cannot be opened"));

    auto truncated = SafeTensorsFile {writeSafeTensors(
        "mrt_edsl_bad.safetensors",
        R"({"w": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}})",
        bytesOf<float>({1.f}))};
    check(!truncated.isValid()
          && truncated.error().find("outside the data section") != std::string::npos);

    auto wrongSize = SafeTensorsFile {writeSafeTensors(
        "mrt_edsl_size.safetensors",
        R"({"w": {"dtype": "F32", "shape": [3], "data_offsets": [0, 8]}})",
        bytesOf<float>({1.f, 2.f}))};
    check(!wrongSize.isValid() && wrongSize.error().find("8 bytes for shape [3]") != std::string::npos);

    auto garbage = SafeTensorsFile {writeSafeTensors("mrt_edsl_junk.safetensors", "{not json", "")};
    check(!garbage.isValid() && garbage.error().find("malformed header") != std::string::npos);
};
