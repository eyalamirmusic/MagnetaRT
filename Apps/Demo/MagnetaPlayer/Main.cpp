#include "MainPanel.h"
#include "Session.h"

#include <eacp/Core/Core.h>
#include <eacp/Graphics/Graphics.h>

#include <cstdio>
#include <string>
#include <string_view>

// A text prompt in, music out of the default output device, generated live by
// Magenta RealTime.
//
// The model runs on the runner's own inference thread and the device callback
// copies out of its ring buffers, so the window's timer only collects a load,
// pushes what the controls say and redraws the status. Loading a model is the
// one slow thing, and it happens on a worker the timer collects.

namespace MagnetaPlayer
{
namespace
{
constexpr auto usage =
    "usage: MagnetaPlayer [--model <path>] [--resources <dir>] [--prompt <text>]\n"
    "                     [--autoplay]\n"
    "\n"
    "  --model      an exported .mlxfn, or the folder holding one. Default:\n"
    "               $MAGENTA_HOME/magenta-rt-v3/models/mrt2_small\n"
    "  --resources  the folder holding musiccoca/. Default:\n"
    "               $MAGENTA_HOME/magenta-rt-v3/resources\n"
    "  --prompt     the text prompt to start with.\n"
    "  --autoplay   start playing as soon as the model is loaded.\n"
    "\n"
    "  $MAGENTA_HOME defaults to ~/Documents/Magenta, where Magenta RealTime's\n"
    "  `mrt models init` and `mrt models download` put the weights. When both\n"
    "  paths exist the model loads at startup; otherwise set them in the window\n"
    "  and press Load. See README.md for fetching the weights.\n";

constexpr auto ticksPerSecond = 30;

struct Arguments
{
    MRT::ModelPaths paths = MRT::getDefaultModelPaths();
    std::string prompt = "ambient pads with sub bass";
    bool autoplay = false;
    bool understood = true;
};

Arguments parseArguments(int argc, char* argv[])
{
    auto arguments = Arguments {};

    for (auto i = 1; i < argc; ++i)
    {
        const auto argument = std::string_view {argv[i]};
        const auto hasValue = i + 1 < argc;

        if (argument == "--model" && hasValue)
            arguments.paths.model = argv[++i];
        else if (argument == "--resources" && hasValue)
            arguments.paths.resources = argv[++i];
        else if (argument == "--prompt" && hasValue)
            arguments.prompt = argv[++i];
        else if (argument == "--autoplay")
            arguments.autoplay = true;
        else
            arguments.understood = false;
    }

    return arguments;
}

// At file scope so the App's members can be initialized from it.
Arguments arguments;

eacp::Graphics::WindowOptions makeWindowOptions()
{
    auto options = eacp::Graphics::WindowOptions {};

    options.width = 760;
    options.height = 460;
    options.minWidth = 600;
    options.minHeight = 420;
    options.title = "MagnetaRT";

    return options;
}

struct App
{
    App()
    {
        window.setContentView(panel);
        panel.refresh();

        session.onModelSettled = [this] { modelSettled(); };

        // After the window is up, so it appears at once saying what it is
        // doing. A machine without the weights gets the window and a status
        // line saying which file is missing, not a load that fails.
        eacp::Threads::callAsync([this] { loadAtStartup(); });
    }

    void loadAtStartup()
    {
        if (!session.hasBackend())
            return;

        if (MRT::describeMissingFiles(arguments.paths).empty())
            session.load(arguments.paths);

        panel.refresh();
    }

    void modelSettled()
    {
        std::printf("%s\n", session.getStateMessage().c_str());

        if (!session.getLastError().empty())
            std::printf("%s\n", session.getLastError().c_str());

        std::fflush(stdout);

        if (arguments.autoplay && session.hasModel())
            session.play();

        panel.refresh();
    }

    void tick()
    {
        session.tick();
        panel.refresh();
    }

    Session session {arguments.paths, arguments.prompt};

    MainPanel panel {session};
    eacp::Graphics::Window window {makeWindowOptions()};
    eacp::Threads::Timer timer {[this] { tick(); }, ticksPerSecond};
};
} // namespace
} // namespace MagnetaPlayer

int main(int argc, char* argv[])
{
    eacp::Apps::setCommandLineArgs(argc, argv);

    MagnetaPlayer::arguments = MagnetaPlayer::parseArguments(argc, argv);

    if (!MagnetaPlayer::arguments.understood)
    {
        std::printf("%s", MagnetaPlayer::usage);
        return 2;
    }

    return eacp::Apps::run<MagnetaPlayer::App>();
}
