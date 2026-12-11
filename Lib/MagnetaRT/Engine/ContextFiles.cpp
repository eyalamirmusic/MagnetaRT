#include "ContextFiles.h"
#include "ModelFiles.h"

#include <filesystem>
#include <fstream>
#include <iterator>
#include <system_error>

namespace MRT
{
namespace fs = std::filesystem;

std::string getContextDirectory()
{
    return (fs::path {getMagentaHome()} / "MagnetaRT" / "contexts").string();
}

std::string getContextSlotPath(int slot)
{
    if (slot < 0 || slot >= contextSlotCount)
        return {};

    const auto name = "slot" + std::to_string(slot + 1) + ".context";
    return (fs::path {getContextDirectory()} / name).string();
}

bool writeContextFile(const std::string& path, const ContextSnapshot& snapshot)
{
    if (path.empty())
        return false;

    auto error = std::error_code {};
    const auto location = fs::path {path};

    if (location.has_parent_path())
        fs::create_directories(location.parent_path(), error);

    auto file = std::ofstream {location, std::ios::binary | std::ios::trunc};

    if (!file)
        return false;

    file.write(reinterpret_cast<const char*>(snapshot.data()),
               (std::streamsize) snapshot.size());

    return (bool) file;
}

std::optional<ContextSnapshot> readContextFile(const std::string& path)
{
    if (!hasContextFile(path))
        return std::nullopt;

    auto file = std::ifstream {fs::path {path}, std::ios::binary};

    if (!file)
        return std::nullopt;

    auto snapshot = ContextSnapshot {std::istreambuf_iterator<char> {file},
                                     std::istreambuf_iterator<char> {}};

    if (file.bad())
        return std::nullopt;

    return snapshot;
}

bool hasContextFile(const std::string& path)
{
    auto error = std::error_code {};
    return !path.empty() && fs::is_regular_file(fs::path {path}, error);
}
} // namespace MRT
