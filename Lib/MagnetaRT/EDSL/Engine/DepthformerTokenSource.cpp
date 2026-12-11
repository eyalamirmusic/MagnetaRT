#include "DepthformerTokenSource.h"
#include "EDSLEngine.h"

#include <MagnetaRT/EDSL/LM/Depthformer.h>
#include <MagnetaRT/EDSL/Weights/SafeTensors.h>

#include <cstdlib>
#include <filesystem>
#include <random>

namespace MRT::EDSL
{
std::string getDefaultDepthformerWeightsPath()
{
    if (const auto* override = std::getenv("MAGNETA_EDSL_LM"); override && *override)
        return override;

    return (std::filesystem::path {getEdslDirectory()} / "mrt2_small_weights_q8.safetensors")
        .string();
}

DepthformerTokenSource::DepthformerTokenSource(std::string pathToUse,
                                               std::optional<std::uint64_t> seedToUse)
    : path(std::move(pathToUse))
    , seed(seedToUse)
{
}

DepthformerTokenSource::~DepthformerTokenSource() = default;

std::string DepthformerTokenSource::getName() const
{
    return "Depthformer " + std::filesystem::path(path).stem().string();
}

LoadResult DepthformerTokenSource::prepare(eacp::GPU::Device& device)
{
    try
    {
        file = std::make_unique<SafeTensorsFile>(path);

        if (!file->isValid())
        {
            auto error = file->error();
            file.reset();
            return {false, error};
        }

        model = std::make_unique<Depthformer>(*file, device);
    }
    catch (const std::exception& failure)
    {
        release();
        return {false, path + ": " + failure.what()};
    }

    reset();
    return {true, {}};
}

// The model's buffers may alias the file's mapping, so it goes first.
void DepthformerTokenSource::release()
{
    model.reset();
    file.reset();
}

void DepthformerTokenSource::reset()
{
    if (model)
        model->reset(seed ? *seed : std::random_device {}());
}

bool DepthformerTokenSource::usesStyle() const
{
    return true;
}

bool DepthformerTokenSource::nextFrame(const FrameControls& controls,
                                       std::span<std::int32_t> codes)
{
    if (!model || codes.size() < (size_t) styleTokenCount)
        return false;

    const auto& style = controls.hasStyle ? controls.style : defaultStyle;

    auto conditioning = Depthformer::Conditioning {};
    conditioning.setMusicCoCa(style, maskedStyleLevels);
    conditioning.cfgMusicCoCa = controls.sampling.guidance;
    conditioning.cfgNotes = controls.sampling.noteGuidance;
    conditioning.cfgDrums = controls.sampling.drumGuidance;

    auto sampling = Depthformer::Sampling {};
    sampling.temperature = controls.sampling.temperature;
    sampling.topK = controls.sampling.topK;

    auto uniqueIds = std::array<std::int32_t, Depthformer::levelCount> {};
    model->step(conditioning, sampling, uniqueIds, codes.first(styleTokenCount));
    return true;
}
} // namespace MRT::EDSL
