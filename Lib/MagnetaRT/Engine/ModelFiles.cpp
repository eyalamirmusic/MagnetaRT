#include "ModelFiles.h"

#include <cstdlib>
#include <filesystem>
#include <system_error>
#include <vector>

namespace MRT
{
namespace
{
namespace fs = std::filesystem;

std::string getHomeDirectory()
{
    if (const auto* home = std::getenv("HOME"); home != nullptr && *home != '\0')
        return home;

    if (const auto* profile = std::getenv("USERPROFILE"); profile != nullptr)
        return profile;

    return {};
}

bool isModelFile(const fs::path& path)
{
    return path.extension() == ".mlxfn";
}
} // namespace

std::string getMagentaHome()
{
    const auto* overridden = std::getenv("MAGENTA_HOME");

    const auto base = overridden != nullptr && *overridden != '\0'
                          ? fs::path {overridden}
                          : fs::path {getHomeDirectory()} / "Documents" / "Magenta";

    return (base / "magenta-rt-v3").string();
}

ModelPaths getDefaultModelPaths()
{
    const auto home = fs::path {getMagentaHome()};

    auto paths = ModelPaths {};
    paths.model = (home / "models" / defaultModelName).string();
    paths.resources = (home / "resources").string();

    return paths;
}

// An exported model is a file whose name ends in .mlxfn; MLX's exporter has
// also been known to write it as a directory of that name, so either counts.
std::string findModelFile(const std::string& path)
{
    if (path.empty())
        return {};

    auto error = std::error_code {};
    const auto location = fs::path {path};

    if (isModelFile(location) && fs::exists(location, error))
        return location.string();

    if (!fs::is_directory(location, error))
        return {};

    for (const auto& entry: fs::directory_iterator {location, error})
        if (isModelFile(entry.path()))
            return entry.path().string();

    return {};
}

std::string findPrefillEncoder(const ModelPaths& paths)
{
    auto error = std::error_code {};

    if (!paths.prefillEncoder.empty())
        return fs::exists(fs::path {paths.prefillEncoder}, error) ? paths.prefillEncoder
                                                                  : std::string {};

    auto candidates = std::vector<fs::path> {};

    if (const auto model = findModelFile(paths.model); !model.empty())
        candidates.push_back(fs::path {model}.parent_path() / prefillEncoderName);

    if (!paths.resources.empty())
        candidates.push_back(fs::path {paths.resources} / "spectrostream"
                             / prefillEncoderName);

    for (const auto& candidate: candidates)
        if (fs::exists(candidate, error))
            return candidate.string();

    return {};
}

std::string describeMissingFiles(const ModelPaths& paths)
{
    auto error = std::error_code {};

    if (findModelFile(paths.model).empty())
        return "no .mlxfn model at " + paths.model;

    const auto styleModel = fs::path {paths.resources} / "musiccoca";

    if (!fs::is_directory(styleModel, error))
        return "no musiccoca/ folder in " + paths.resources;

    return {};
}
} // namespace MRT
