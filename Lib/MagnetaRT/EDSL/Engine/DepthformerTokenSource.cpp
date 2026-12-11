#include "DepthformerTokenSource.h"
#include "EDSLEngine.h"

#include <MagnetaRT/EDSL/LM/Depthformer.h>
#include <MagnetaRT/EDSL/Weights/SafeTensors.h>

#include <algorithm>
#include <cstdlib>
#include <filesystem>

namespace MRT::EDSL
{
namespace
{
// As generate_frame builds it: the style's coarsest levels (or every level
// masked), the piano roll and drums slot, and the three CFG scales.
Depthformer::Conditioning makeConditioning(const FrameControls& controls)
{
    auto conditioning = Depthformer::Conditioning {};

    if (controls.maskStyle)
        conditioning.setMusicCoCa({}, 0);
    else
    {
        const auto& style =
            controls.hasStyle ? controls.style : DepthformerTokenSource::defaultStyle;
        conditioning.setMusicCoCa(style, DepthformerTokenSource::maskedStyleLevels);
    }

    std::copy(controls.notes.begin(),
              controls.notes.end(),
              conditioning.tokens.begin() + styleTokenCount);

    conditioning.cfgMusicCoCa = controls.sampling.guidance;
    conditioning.cfgNotes = controls.sampling.noteGuidance;
    conditioning.cfgDrums = controls.sampling.drumGuidance;
    return conditioning;
}
} // namespace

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
    , seed(seedToUse.value_or(defaultSeed))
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
        model->reset(seed);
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

    auto sampling = Depthformer::Sampling {};
    sampling.temperature = controls.sampling.temperature;
    sampling.topK = controls.sampling.topK;

    auto uniqueIds = std::array<std::int32_t, Depthformer::levelCount> {};
    model->step(makeConditioning(controls), sampling, uniqueIds, codes.first(styleTokenCount));
    return true;
}

bool DepthformerTokenSource::hasContext() const
{
    return true;
}

std::string DepthformerTokenSource::getStateKind() const
{
    return "mrt2_small depthformer/1";
}

std::vector<std::uint8_t> DepthformerTokenSource::saveState()
{
    return model ? model->saveState() : std::vector<std::uint8_t> {};
}

bool DepthformerTokenSource::loadState(std::span<const std::uint8_t> state, std::string& error)
{
    if (!model)
    {
        error = "no model loaded";
        return false;
    }

    return model->loadState(state, error);
}

bool DepthformerTokenSource::prefill(std::span<const std::int32_t> codes,
                                     const FrameControls& controls)
{
    const auto frames = (int) (codes.size() / codecLevelCount);

    if (!model || frames < 1)
        return false;

    const auto conditioning = makeConditioning(controls);

    for (auto frame = 0; frame + 1 < frames; ++frame)
        model->advance(conditioning,
                       codes.subspan((size_t) frame * codecLevelCount, codecLevelCount));

    model->setPreviousCodes(
        codes.subspan((size_t) (frames - 1) * codecLevelCount, codecLevelCount));
    return true;
}

void DepthformerTokenSource::rotateSeed(int rotation)
{
    if (model && rotation != 0)
        model->reseed(seed + (std::uint64_t) (std::int64_t) rotation);
}
} // namespace MRT::EDSL
