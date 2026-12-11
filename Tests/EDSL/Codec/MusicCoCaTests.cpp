#include "CodecTestSupport.h"

#include <MagnetaRT/EDSL/Engine/MusicCoCaEncoder.h>
#include <MagnetaRT/Engine/ModelFiles.h>

#include <chrono>
#include <filesystem>
#include <thread>

#if MAGNETA_TEST_HAS_MAGENTART
#include <magentart/mlx_engine.h>
#endif

using namespace nano;
using namespace MRT;
using namespace MRT::EDSL;

namespace
{
std::string resourcesDirectory()
{
    return getDefaultModelPaths().resources;
}

bool haveAssets()
{
    return MusicCoCaEncoder::isAvailable()
           && std::filesystem::exists(std::filesystem::path {resourcesDirectory()} / "musiccoca"
                                      / "text_encoder.tflite");
}

const char* const prompts[] = {
    "ambient pads with sub bass",
    "fast techno drums",
    "Funky Drums And Bass",
    "solo jazz piano, late night, brushed snare",
    "",
};

std::string describe(const StyleTokens& tokens)
{
    auto text = std::string {};

    for (auto t: tokens)
        text += std::to_string(t) + " ";

    return text;
}
} // namespace

// numpy: np.random.RandomState(0).randn(4) and the 768th value, which is the
// last of the mapper's noise.
auto tNumpyRandomState = test("EDSL/MusicCoCa/numpyRandomState") = []
{
    auto rng = NumpyRandomState {0};
    float values[768];
    rng.randn(values, 768);

    check(std::abs(values[0] - 1.76405235f) < 1e-7f);
    check(std::abs(values[1] - 0.40015721f) < 1e-7f);
    check(std::abs(values[2] - 0.97873798f) < 1e-7f);
    check(std::abs(values[3] - 2.2408932f) < 1e-7f);
};

auto tEncoderRuns = test("EDSL/MusicCoCa/encodes") = []
{
    if (!haveAssets())
    {
        std::printf("    skipped: no encoder in this build or no assets under %s\n",
                    resourcesDirectory().c_str());
        return;
    }

    auto encoder = MusicCoCaEncoder {resourcesDirectory()};
    check(encoder.isValid(), encoder.error());

    if (!encoder.isValid())
        return;

    check(encoder.hasMapper(), "the shipped bundle has a mapper");

    auto first = StyleTokens {};
    auto again = StyleTokens {};
    const auto start = std::chrono::steady_clock::now();
    check(encoder.encode("fast techno drums", first));
    const auto ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    check(encoder.encode("fast techno drums", again));
    check(first == again, "deterministic");
    std::printf("    \"fast techno drums\" -> %s(%.1f ms)\n", describe(first).c_str(), ms);

    for (auto t: first)
        check(t >= 0 && t < 1024);

    auto bad = MusicCoCaEncoder {"/nonexistent"};
    check(!bad.isValid() && bad.error().find("/nonexistent") != std::string::npos);
};

// The tokens must be magentart's, exactly: its MLXEngine encodes the same
// prompt (one slot, weight 1) through its own TFLite path.
auto tEncoderMatchesMagentart = test("EDSL/MusicCoCa/matchesMagentart") = []
{
#if MAGNETA_TEST_HAS_MAGENTART
    if (!haveAssets())
    {
        std::printf("    skipped: no assets under %s\n", resourcesDirectory().c_str());
        return;
    }

    auto encoder = MusicCoCaEncoder {resourcesDirectory()};
    auto reference = magentart::core::MLXEngine {};
    check(encoder.isValid(), encoder.error());
    check(reference.init_assets(resourcesDirectory().c_str()), "magentart's assets loaded");

    auto matched = 0;
    auto compared = 0;

    for (const auto* prompt: prompts)
    {
        if (*prompt == 0)
            continue; // magentart ignores an empty prompt list entry

        auto mine = StyleTokens {};
        check(encoder.encode(prompt, mine), encoder.error());

        reference.set_text_prompts({prompt}, {1.f});

        // Its encode runs on a thread of its own; both statuses at 2 is done.
        const auto giveUp = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));

        while (std::chrono::steady_clock::now() < giveUp
               && !(reference.get_text_encoder_status() == 2
                    && reference.get_quantizer_status() == 2))
            std::this_thread::sleep_for(std::chrono::milliseconds(5));

        // The runner's thread may still be finishing a previous request.
        std::this_thread::sleep_for(std::chrono::milliseconds(50));

        while (std::chrono::steady_clock::now() < giveUp
               && !(reference.get_text_encoder_status() == 2
                    && reference.get_quantizer_status() == 2))
            std::this_thread::sleep_for(std::chrono::milliseconds(5));

        auto theirs = reference.get_musiccoca_tokens();
        auto same = theirs.size() == (size_t) styleTokenCount;

        for (size_t i = 0; same && i < theirs.size(); ++i)
            same = theirs[i] == mine[i];

        auto theirText = std::string {};

        for (auto t: theirs)
            theirText += std::to_string(t) + " ";

        std::printf("    \"%s\"\n      edsl:      %s\n      magentart: %s %s\n",
                    prompt,
                    describe(mine).c_str(),
                    theirText.c_str(),
                    same ? "(same)" : "(DIFFERENT)");

        ++compared;
        matched += same ? 1 : 0;
        check(same, prompt);
    }

    std::printf("    %d of %d prompts give identical tokens\n", matched, compared);
#else
    std::printf("    skipped: magentart is not in this build\n");
#endif
};
