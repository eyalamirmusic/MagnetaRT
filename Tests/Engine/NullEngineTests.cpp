#include <MagnetaRT/Engine/NullEngine.h>
#include <MagnetaRT/Backends/Backends.h>
#include <NanoTest/NanoTest.h>

#include <array>

using namespace nano;
using namespace MRT;

auto tRendersSilence = test("NullEngine/rendersSilence") = []
{
    auto engine = NullEngine {};
    auto left = std::array<float, 64> {};
    auto right = std::array<float, 64> {};

    left.fill(1.f);
    right.fill(1.f);

    engine.start();
    check(engine.render(left.data(), right.data(), (int) left.size()));

    for (auto i = 0u; i < left.size(); ++i)
        check(left[i] == 0.f && right[i] == 0.f);
};

auto tRefusesToLoad = test("NullEngine/refusesToLoad") = []
{
    auto engine = NullEngine {};
    const auto result = engine.load({});

    check(!result.ok);
    check(!result.error.empty());
    check(!engine.isLoaded());
};

auto tKeepsClampedSampling = test("NullEngine/keepsClampedSampling") = []
{
    auto engine = NullEngine {};
    engine.setSampling({0.5f, 2000, 2.f});

    const auto sampling = engine.getSampling();
    check(sampling.temperature == 0.5f);
    check(sampling.topK == 1024);
    check(sampling.guidance == 2.f);
};

auto tStartStop = test("NullEngine/startStop") = []
{
    auto engine = NullEngine {};
    check(!engine.isRunning());

    engine.start();
    check(engine.isRunning());

    engine.stop();
    check(!engine.isRunning());
};

// The factory hands out something whatever was built; constructing a
// MagentaEngine loads no model and touches no device.
auto tDefaultEngineExists = test("Backends/defaultEngineExists") = []
{
    auto engine = createDefaultEngine();
    check(engine != nullptr);
    check(!engine->getName().empty());
    check(!engine->isLoaded());
};
