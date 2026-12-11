#include "ReplayTokenSource.h"

#include <MagnetaRT/EDSL/Weights/SafeTensors.h>

#include <algorithm>
#include <filesystem>

namespace MRT::EDSL
{
ReplayTokenSource::ReplayTokenSource(std::string pathToUse, std::string tensorNameToUse)
    : path(std::move(pathToUse))
    , tensorName(std::move(tensorNameToUse))
{
}

std::string ReplayTokenSource::getName() const
{
    return "replaying " + std::filesystem::path(path).stem().string();
}

LoadResult ReplayTokenSource::prepare(eacp::GPU::Device&)
{
    auto file = SafeTensorsFile {path};

    if (!file.isValid())
        return {false, file.error()};

    try
    {
        const auto& info = file.tensor(tensorName);

        if (info.shape.size() != 2 || info.shape[1] != styleTokenCount || info.shape[0] < 1)
            return {false, path + ": '" + tensorName + "' is not [frames, 12]"};

        auto values = file.data<std::int32_t>(tensorName);
        codes.assign(values.begin(), values.end());
    }
    catch (const std::exception& failure)
    {
        return {false, failure.what()};
    }

    next = 0;
    return {true, {}};
}

void ReplayTokenSource::release()
{
    codes.clear();
}

void ReplayTokenSource::reset()
{
    next = 0;
}

bool ReplayTokenSource::usesStyle() const
{
    return false;
}

bool ReplayTokenSource::nextFrame(const FrameControls&, std::span<std::int32_t> out)
{
    if (codes.empty() || out.size() < (size_t) styleTokenCount)
        return false;

    auto first = codes.begin() + (long) next * styleTokenCount;
    std::copy(first, first + styleTokenCount, out.begin());
    next = (next + 1) % frameCount();
    return true;
}
} // namespace MRT::EDSL
