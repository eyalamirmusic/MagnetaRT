#include <MagnetaRT/Engine/ContextFiles.h>
#include <MagnetaRT/Engine/ModelFiles.h>
#include <MagnetaRT/Engine/NullEngine.h>
#include <NanoTest/NanoTest.h>

#include <filesystem>
#include <fstream>

using namespace nano;
using namespace MRT;

namespace
{
namespace fs = std::filesystem;

struct ScratchFolder
{
    ScratchFolder() { fs::remove_all(root); }
    ~ScratchFolder() { fs::remove_all(root); }

    fs::path root = fs::temp_directory_path() / "MagnetaRT-ContextFilesTests";
};
} // namespace

auto tSlotPaths = test("ContextFiles/slotPaths") = []
{
    for (auto slot = 0; slot < contextSlotCount; ++slot)
    {
        const auto path = getContextSlotPath(slot);
        check(path.starts_with(getContextDirectory()));
        check(path.starts_with(getMagentaHome()));
    }

    check(getContextSlotPath(0) != getContextSlotPath(1));
    check(getContextSlotPath(-1).empty());
    check(getContextSlotPath(contextSlotCount).empty());
};

auto tRoundTrip = test("ContextFiles/roundTrip") = []
{
    auto scratch = ScratchFolder {};
    const auto path = (scratch.root / "nested" / "slot.context").string();

    check(!hasContextFile(path));
    check(!readContextFile(path).has_value());

    auto engine = NullEngine {};
    const auto snapshot = engine.saveContext();
    check(snapshot.has_value());

    check(writeContextFile(path, *snapshot), "creates the folder");
    check(hasContextFile(path));

    const auto back = readContextFile(path);
    check(back.has_value() && *back == *snapshot);
    check(engine.loadContext(*back).ok);

    check(!writeContextFile({}, *snapshot));
};

auto tFindsThePrefillEncoder = test("ModelFiles/findsPrefillEncoder") = []
{
    auto scratch = ScratchFolder {};
    const auto model = scratch.root / "models" / "tiny";
    const auto resources = scratch.root / "resources";

    fs::create_directories(model);
    fs::create_directories(resources / "spectrostream");
    std::ofstream {model / "tiny.mlxfn"};

    auto paths = ModelPaths {model.string(), resources.string()};
    check(findPrefillEncoder(paths).empty());

    std::ofstream {resources / "spectrostream" / prefillEncoderName};
    check(findPrefillEncoder(paths) == (resources / "spectrostream" / prefillEncoderName).string());

    std::ofstream {model / prefillEncoderName};
    check(findPrefillEncoder(paths) == (model / prefillEncoderName).string(),
          "beside the model first");

    paths.prefillEncoder = (scratch.root / "elsewhere.mlxfn").string();
    check(findPrefillEncoder(paths).empty(), "an explicit path that is not there");
};
