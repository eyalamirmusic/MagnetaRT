#include <MagnetaRT/Engine/ModelFiles.h>
#include <NanoTest/NanoTest.h>

#include <filesystem>
#include <fstream>

using namespace nano;
using namespace MRT;

namespace
{
namespace fs = std::filesystem;

// A scratch folder laid out like Magenta RealTime's: models/<name>/<name>.mlxfn
// and resources/musiccoca/. Empty files, since only their names are checked.
struct FakeMagentaHome
{
    FakeMagentaHome()
    {
        fs::remove_all(root);
        fs::create_directories(root / "models" / "tiny");
        fs::create_directories(root / "resources" / "musiccoca");
        std::ofstream {root / "models" / "tiny" / "tiny.mlxfn"};
    }

    ~FakeMagentaHome() { fs::remove_all(root); }

    fs::path root = fs::temp_directory_path() / "MagnetaRT-ModelFilesTests";
};
} // namespace

auto tFindsTheModelInsideAFolder = test("ModelFiles/findsModelInFolder") = []
{
    auto home = FakeMagentaHome {};
    const auto folder = (home.root / "models" / "tiny").string();

    check(findModelFile(folder) == (home.root / "models" / "tiny" / "tiny.mlxfn").string());
};

auto tAcceptsTheFileItself = test("ModelFiles/acceptsFile") = []
{
    auto home = FakeMagentaHome {};
    const auto file = (home.root / "models" / "tiny" / "tiny.mlxfn").string();

    check(findModelFile(file) == file);
};

auto tReportsWhatIsMissing = test("ModelFiles/reportsMissing") = []
{
    auto home = FakeMagentaHome {};
    const auto model = (home.root / "models" / "tiny").string();

    check(describeMissingFiles({model, (home.root / "resources").string()}).empty());
    check(!describeMissingFiles({model, home.root.string()}).empty());
    check(!describeMissingFiles({home.root.string(), (home.root / "resources").string()})
               .empty());
};

auto tDefaultPathsAreUnderMagentaHome = test("ModelFiles/defaultPaths") = []
{
    const auto paths = getDefaultModelPaths();
    const auto home = getMagentaHome();

    check(paths.model.starts_with(home));
    check(paths.resources.starts_with(home));
};
