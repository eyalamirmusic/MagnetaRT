#include "MainPanel.h"
#include "Session.h"

#include <eacp/Core/Core.h>
#include <eacp/Graphics/Graphics.h>

#include <cstdio>
#include <string>
#include <string_view>

// Magenta RealTime's MRT2 app, natively: prompts (text, audio, the 2D
// surface), the sampling and note controls, memory banks, a piano and MIDI
// input, generated live and played out of the default output device.
//
// The model runs on its runner's own thread and the device callback copies out
// of its ring buffers, so the window's timer only collects finished work and
// redraws. Everything slow - loading, context snapshots, prefill, audio
// prompts - runs on the session's worker.

namespace MagnetaPlayer
{
namespace
{
constexpr auto usage =
    "usage: MagnetaPlayer [--model <path>] [--resources <dir>] [--autoplay]\n"
    "\n"
    "  --model      an exported .mlxfn, or the folder holding one. Default:\n"
    "               $MAGENTA_HOME/magenta-rt-v3/models/mrt2_small\n"
    "  --resources  the folder holding musiccoca/. Default:\n"
    "               $MAGENTA_HOME/magenta-rt-v3/resources\n"
    "  --autoplay   start playing as soon as the model is loaded.\n"
    "  --surface    open on the 2D prompt surface instead of the list.\n"
    "  --screenshot <png>\n"
    "               render the window to <png> once it has settled, then quit.\n"
    "\n"
    "  $MAGENTA_HOME defaults to ~/Documents/Magenta, where Magenta RealTime's\n"
    "  `mrt models init` and `mrt models download` put the weights. When both\n"
    "  paths exist the model loads at startup; otherwise pick one from the\n"
    "  MODEL menu. MAGNETA_ENGINE picks the backend (see README.md).\n";

// The MRT2 app's window is a fixed 1075 x 470.
constexpr auto windowWidth = 1075;
constexpr auto windowHeight = 470;
constexpr auto ticksPerSecond = 60;

struct Arguments
{
    MRT::ModelPaths paths = MRT::getDefaultModelPaths();
    bool autoplay = false;
    bool surface = false;
    std::string screenshot;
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
        else if (argument == "--autoplay")
            arguments.autoplay = true;
        else if (argument == "--surface")
            arguments.surface = true;
        else if (argument == "--screenshot" && hasValue)
            arguments.screenshot = argv[++i];
        else if (argument.starts_with("-psn_"))
            continue; // what Finder hands an app it launches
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

    options.width = windowWidth;
    options.height = windowHeight;
    options.minWidth = windowWidth;
    options.minHeight = windowHeight;
    options.title = "Magenta RealTime";
    options.backgroundColor = Style::background;
    options.flags = {eacp::Graphics::WindowFlags::Titled,
                     eacp::Graphics::WindowFlags::Closable,
                     eacp::Graphics::WindowFlags::Miniaturizable};

    return options;
}

struct App
{
    App()
    {
        window.setContentView(panel);

        session.onModelSettled = [this] { modelSettled(); };

        // After the window is up, so it appears at once saying what it is
        // doing. A machine without the weights gets the window and a status
        // line, not a load that fails.
        eacp::Threads::callAsync([this] { loadAtStartup(); });

        if (arguments.surface)
            panel.showSurface();
    }

    // For --screenshot: once nothing is loading and a few seconds have
    // passed (the meters and animations settle), render and quit.
    void takeScreenshotWhenSettled()
    {
        if (arguments.screenshot.empty())
            return;

        // With --autoplay, the clock starts once the music does.
        const auto waiting = session.getState() == ModelState::Loading
                             || (arguments.autoplay && session.hasModel()
                                 && !session.isPlaying());

        ticksWaited = waiting ? 0 : ticksWaited + 1;

        if (ticksWaited < 3 * ticksPerSecond)
            return;

        const auto image = panel.renderToImage(2.f);
        image.save(arguments.screenshot);
        std::printf("wrote %s\n", arguments.screenshot.c_str());
        std::fflush(stdout);
        arguments.screenshot.clear();
        eacp::Apps::quit(0);
    }

    void loadAtStartup()
    {
        if (session.hasBackend() && MRT::describeMissingFiles(arguments.paths).empty())
            session.load(arguments.paths);

        panel.refresh();
    }

    void modelSettled()
    {
        std::printf("%s\n", session.getStateMessage().c_str());
        std::fflush(stdout);

        panel.showEngineState();

        if (arguments.autoplay && session.hasModel() && !session.isPlaying())
            session.togglePlayback();

        panel.refresh();
    }

    void tick()
    {
        session.tick();
        panel.refresh();
        takeScreenshotWhenSettled();
    }

    int ticksWaited = 0;

    Session session {arguments.paths};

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
