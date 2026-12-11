#include "MainPanel.h"

#include <array>
#include <cstdio>
#include <utility>

namespace MagnetaPlayer
{
namespace
{
constexpr auto padding = 12.f;
constexpr auto rowHeight = 28.f;
constexpr auto rowGap = 8.f;
constexpr auto captionWidth = 84.f;
constexpr auto valueWidth = 56.f;
constexpr auto lineHeight = 16.f;
constexpr auto smallText = 11.f;

std::string formatted(const char* format, double value)
{
    auto buffer = std::array<char, 48> {};
    std::snprintf(buffer.data(), buffer.size(), format, value);

    return buffer.data();
}

// Label::setText repaints whatever it is handed, and the status line is rebuilt
// thirty times a second out of numbers that change far less often.
void setLabelText(UI::Label& label, std::string text)
{
    if (label.getText() != text)
        label.setText(std::move(text));
}

// A control that is waiting on something is drawn in the outline colour in
// place of the accent; the widget tier has no disabled state of its own.
UI::Color availabilityAccent(bool available)
{
    const auto& theme = UI::defaultTheme();

    return theme.get(available ? UI::ThemeKeys::accent : UI::ThemeKeys::outline);
}

std::string promptStateText(MRT::PromptState state)
{
    switch (state)
    {
        case MRT::PromptState::None:
            return "no prompt";
        case MRT::PromptState::Encoding:
            return "encoding prompt...";
        case MRT::PromptState::Ready:
            return "prompt ready";
        case MRT::PromptState::Failed:
            return "prompt failed";
    }

    return {};
}
} // namespace

ParameterRow::ParameterRow(std::string captionText)
    : caption(std::move(captionText))
{
    caption.setThemeColour(UI::ThemeKeys::dimText);
    caption.setFontSize(smallText);
    value.setFontSize(smallText);
    value.setJustification(UI::Justification::Right);
}

MainRoot::MainRoot(Session& sessionToUse)
    : session(sessionToUse)
{
    title.setFontSize(15.f);
    status.setJustification(UI::Justification::Right);

    for (auto* label: {&status,
                       &modelCaption,
                       &resourcesCaption,
                       &promptCaption,
                       &footer})
    {
        label->setThemeColour(UI::ThemeKeys::dimText);
        label->setFontSize(smallText);
    }

    errorLine.setColour({0.98f, 0.42f, 0.38f, 1.f});
    errorLine.setFontSize(smallText);

    modelField.setText(session.getPaths().model);
    modelField.setPlaceholder("path to an exported .mlxfn, or its folder");
    resourcesField.setText(session.getPaths().resources);
    resourcesField.setPlaceholder("folder holding musiccoca/");
    promptField.setText(session.getPrompt());
    promptField.setPlaceholder("a text prompt, e.g. \"ambient pads with sub bass\"");

    playButton.setToggleable(true);

    temperature.slider.setDefaultValue(
        MRT::temperatureRange.toNormalised(MRT::temperatureRange.defaultValue));
    topK.slider.setDefaultValue(MRT::topKRange.toNormalised(MRT::topKRange.defaultValue));
    guidance.slider.setDefaultValue(
        MRT::guidanceRange.toNormalised(MRT::guidanceRange.defaultValue));

    showSampling(session.getSampling());
    wireControls();

    addChildren({title, status});
    addChildren({modelCaption, modelField, resourcesCaption, resourcesField, loadButton});
    addChildren({promptCaption, promptField, promptButton});

    for (auto* row: {&temperature, &topK, &guidance})
        addChildren({row->caption, row->slider, row->value});

    addChildren({playButton, footer, errorLine});
}

void MainRoot::wireControls()
{
    loadButton.onClick = [this] { loadFromFields(); };
    modelField.onReturnKey = [this](const std::string&) { loadFromFields(); };
    resourcesField.onReturnKey = [this](const std::string&) { loadFromFields(); };

    promptButton.onClick = [this] { applyPrompt(); };
    promptField.onReturnKey = [this](const std::string&) { applyPrompt(); };

    for (auto* row: {&temperature, &topK, &guidance})
        row->slider.onValueChange = [this](float) { applySampling(); };

    playButton.onClick = [this] { togglePlayback(); };
}

void MainRoot::loadFromFields()
{
    session.load({.model = modelField.getText(), .resources = resourcesField.getText()});
    refresh();
}

void MainRoot::applyPrompt()
{
    session.setPrompt(promptField.getText());
    refresh();
}

void MainRoot::applySampling()
{
    // The fields this window has no fader for keep what the engine has.
    auto sampling = session.getSampling();

    sampling.temperature =
        MRT::temperatureRange.fromNormalised(temperature.slider.getValue());
    sampling.topK = (int) MRT::topKRange.fromNormalised(topK.slider.getValue());
    sampling.guidance = MRT::guidanceRange.fromNormalised(guidance.slider.getValue());

    session.setSampling(sampling);

    // Shown as the engine clamped it, which is what it plays.
    showSampling(session.getSampling());
}

// The value labels follow the engine; the faders are set silently so a value
// arriving from it does not come back out as a change.
void MainRoot::showSampling(const MRT::Sampling& sampling)
{
    temperature.slider.setValue(MRT::temperatureRange.toNormalised(sampling.temperature));
    topK.slider.setValue(MRT::topKRange.toNormalised((float) sampling.topK));
    guidance.slider.setValue(MRT::guidanceRange.toNormalised(sampling.guidance));

    setLabelText(temperature.value, formatted("%.2f", sampling.temperature));
    setLabelText(topK.value, std::to_string(sampling.topK));
    setLabelText(guidance.value, formatted("%.2f", sampling.guidance));
}

void MainRoot::togglePlayback()
{
    if (!session.hasModel())
    {
        playButton.setToggleState(false);
        return;
    }

    if (playButton.getToggleState())
    {
        if (!session.play())
            playButton.setToggleState(false);
    }
    else
        session.stop();

    refresh();
}

void MainRoot::refresh()
{
    applyPlayButtonState();

    setLabelText(status, statusText());
    setLabelText(footer, footerText());
    setLabelText(errorLine, session.getLastError());
}

void MainRoot::applyPlayButtonState()
{
    const auto available = session.hasModel();

    if (available != playIsAvailable)
    {
        playIsAvailable = available;
        playButton.setAccentColour(availabilityAccent(available));
    }

    const auto canLoad = session.hasBackend() && session.getState() != ModelState::Loading;

    if (canLoad != loadIsAvailable)
    {
        loadIsAvailable = canLoad;
        loadButton.setAccentColour(availabilityAccent(canLoad));
    }

    const auto playing = session.isPlaying();

    if (playing != playShowsStop)
    {
        playShowsStop = playing;
        playButton.setText(playing ? "Stop" : "Play");
    }

    playButton.setToggleState(playing);
}

// The line a glance at the window is for: what the model is doing, and once it
// plays, whether the device runs at the rate the model renders.
std::string MainRoot::statusText() const
{
    if (!session.hasBackend())
        return session.getEngineName();

    if (session.getState() != ModelState::Ready)
        return session.getStateMessage();

    const auto stream = session.getStreamStatus();
    const auto prompt = promptStateText(session.getPromptState());

    if (!stream.running)
        return session.getEngineName() + "   ready   " + prompt + "   stopped";

    if (!stream.rateMatches)
        return "RATE MISMATCH: device runs at " + std::to_string(stream.sampleRate)
               + " Hz, the model renders " + std::to_string(MRT::engineSampleRate)
               + " Hz - set the output to 48 kHz";

    return std::to_string(stream.sampleRate) + " Hz   "
           + std::to_string(stream.outputChannels) + " ch   block "
           + std::to_string(stream.blockSize) + "   " + prompt + "   playing";
}

std::string MainRoot::footerText() const
{
    const auto stream = session.getStreamStatus();
    const auto metrics = session.getMetrics();

    return formatted("frame %.1f ms", metrics.frameMilliseconds) + "   buffer "
           + std::to_string(metrics.bufferedSamples) + " / "
           + std::to_string(metrics.bufferCapacity) + "   "
           + std::to_string(stream.blocks) + " blocks   "
           + std::to_string(stream.underruns) + " underruns";
}

void MainRoot::paint(UI::Graphics& g)
{
    g.fillAll(UI::defaultTheme().get(UI::ThemeKeys::background));
}

void MainRoot::resized()
{
    auto area = getLocalBounds().inset(padding);

    auto header = area.removeFromTop(22.f);
    title.setBounds(header.removeFromLeft(header.w * 0.3f));
    status.setBounds(header);

    area.removeFromTop(12.f);

    auto modelRow = area.removeFromTop(rowHeight);
    modelCaption.setBounds(modelRow.removeFromLeft(captionWidth));
    modelField.setBounds(modelRow);

    area.removeFromTop(rowGap);

    auto resourcesRow = area.removeFromTop(rowHeight);
    resourcesCaption.setBounds(resourcesRow.removeFromLeft(captionWidth));
    loadButton.setBounds(resourcesRow.removeFromRight(72.f));
    resourcesRow.removeFromRight(8.f);
    resourcesField.setBounds(resourcesRow);

    area.removeFromTop(rowGap * 2.f);

    auto promptRow = area.removeFromTop(rowHeight);
    promptCaption.setBounds(promptRow.removeFromLeft(captionWidth));
    promptButton.setBounds(promptRow.removeFromRight(72.f));
    promptRow.removeFromRight(8.f);
    promptField.setBounds(promptRow);

    for (auto* row: {&temperature, &topK, &guidance})
    {
        area.removeFromTop(rowGap);

        auto line = area.removeFromTop(rowHeight);
        row->caption.setBounds(line.removeFromLeft(captionWidth));
        row->value.setBounds(line.removeFromRight(valueWidth));
        line.removeFromRight(8.f);
        row->slider.setBounds(line);
    }

    area.removeFromTop(rowGap * 2.f);
    playButton.setBounds(area.removeFromTop(rowHeight + 8.f).removeFromLeft(120.f));

    errorLine.setBounds(area.removeFromBottom(lineHeight * 3.f));
    footer.setBounds(area.removeFromBottom(lineHeight));
}

MainPanel::MainPanel(Session& session)
    : root(session)
{
    setFontPointSize(13.f);
    setBackgroundColour(UI::defaultTheme().get(UI::ThemeKeys::background));
    setRootComponent(root);
}
} // namespace MagnetaPlayer
