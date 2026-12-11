#include "Panels.h"

#include <algorithm>
#include <cctype>

namespace MagnetaPlayer
{
namespace
{
std::string upper(std::string text)
{
    for (auto& c: text)
        c = (char) std::toupper((unsigned char) c);

    return text;
}

const auto legendFace = [] { return Style::font(11.f, 500, 1.f); };
} // namespace

void paintPanelFrame(UI::Graphics& g, const UI::Rect& frame, const std::string& legend)
{
    g.setColour(Style::border);
    g.drawRoundedRect(frame, 14.f, 1.f);

    if (legend.empty())
        return;

    // The legend's background cuts the outline, as a fieldset's does.
    g.setFont(legendFace());
    const auto text = upper(legend);
    const auto width = g.measureText(text);
    const auto box = UI::Rect {frame.x + 14.f, frame.y - 8.f, width + 12.f, 16.f};

    g.setColour(Style::background);
    g.fillRect(box);

    g.setColour(Style::legend);
    g.drawText(text, box.inset(6.f, 0.f));
}

std::unique_ptr<IconButton> makePanelResetButton()
{
    auto button = std::make_unique<IconButton>(Icon::Refresh, IconButton::Look::Ghost);
    button->setIconSize(16.f);
    button->setIconColour(UI::Color::white());
    button->setRestingOpacity(0.35f);
    return button;
}

// ---- GlobalControls ------------------------------------------------------------

GlobalControls::GlobalControls()
{
    temperature.setInfo(
        "Scales the unpredictability of the generated music. Lower values keep the "
        "output focused and conservative, while higher values make it more "
        "adventurous");
    topK.setInfo(
        "Restricts the model to choosing from the 'K' most likely next audio "
        "tokens. Lower numbers keep the music safe and predictable; higher numbers "
        "allow for more unexpected, diverse choices.");
    noDrums.setInfo("Encourages the model to not play drums.");
    reset->setTooltip("Reset to defaults");

    addChildren({temperature, topK, noDrums, *reset});
}

void GlobalControls::paint(UI::Graphics& g)
{
    paintPanelFrame(g, getLocalBounds().inset(0.5f), {});
}

void GlobalControls::resized()
{
    auto area = getLocalBounds().inset(16.f, 20.f);

    reset->setBounds({getWidth() - 27.f, 3.f, 24.f, 24.f});

    const auto knobHeight = 70.f;
    const auto top = area.y + (area.h - knobHeight) * 0.5f;

    temperature.setBounds({area.x, top, temperature.getPreferredWidth(), knobHeight});
    area.removeFromLeft(temperature.getPreferredWidth() + 16.f);

    topK.setBounds({area.x, top, topK.getPreferredWidth(), knobHeight});
    area.removeFromLeft(topK.getPreferredWidth() + 16.f + 8.f);

    noDrums.setBounds({area.x, area.center().y - 9.f, 140.f, 18.f});
}

// ---- NoteControls --------------------------------------------------------------

NoteControls::NoteControls()
{
    noteStrength.setStacked(true);
    noteStrength.setInfo(
        "Controls how strongly the model adheres to your input notes. Higher values "
        "force strict compliance, while lower values allow the model more creative "
        "drift.");
    solo.setInfo("Encourages the model to only play the input notes, and not add "
                 "accompaniment.");
    midiGate.setInfo("Gates the output so the model only makes sound when keys are "
                     "pressed. When enabled, the plugin will mute when you release "
                     "all notes.");
    autoStrum.setInfo("Allows the model to continuously retrigger (e.g. strum, bow, "
                      "or arpeggiate) when notes are held.");
    reset->setTooltip("Reset to defaults");

    addChildren({noteStrength, solo, midiGate, autoStrum, *reset});
}

void NoteControls::paint(UI::Graphics& g)
{
    auto frame = getLocalBounds().inset(0.5f);
    frame.removeFromTop(legendSpace);
    paintPanelFrame(g, frame, "Note Controls");
}

void NoteControls::resized()
{
    auto frame = getLocalBounds();
    frame.removeFromTop(legendSpace);

    reset->setBounds({frame.right() - 27.f, frame.y + 3.f, 24.f, 24.f});

    auto area = frame.inset(16.f, 24.f);
    const auto sliderHeight = 46.f;
    const auto toggleHeight = 18.f;

    // justify-content: space-between over the four.
    const auto spare = std::max(0.f, area.h - sliderHeight - toggleHeight * 3.f);
    const auto gap = spare / 3.f;

    noteStrength.setBounds(area.removeFromTop(sliderHeight));

    for (auto* toggle: {&solo, &midiGate, &autoStrum})
    {
        area.removeFromTop(gap);
        toggle->setBounds(area.removeFromTop(toggleHeight));
    }
}

// ---- BankCell -----------------------------------------------------------------------

BankCell::BankCell(std::string labelToUse, bool dotFirstToUse)
    : label(std::move(labelToUse))
    , dotFirst(dotFirstToUse)
{
}

void BankCell::setDot(std::optional<bool> filled)
{
    if (dot != filled)
    {
        dot = filled;
        repaint();
    }
}

void BankCell::setInfo(std::string infoText)
{
    info = std::make_unique<InfoIcon>(std::move(infoText));
    addAndMakeVisible(*info);
    resized();
}

void BankCell::setActive(bool isActive)
{
    if (active != isActive)
    {
        active = isActive;
        repaint();
    }
}

void BankCell::setPressed(bool isPressed)
{
    if (pressed != isPressed)
    {
        pressed = isPressed;
        resized();
        repaint();
    }
}

void BankCell::setEnabled(bool isEnabled)
{
    if (enabled == isEnabled)
        return;

    enabled = isEnabled;

    for (auto& action: actions)
        action->setEnabled(enabled);

    repaint();
}

IconButton& BankCell::addAction(Icon icon)
{
    auto button = std::make_unique<IconButton>(icon, IconButton::Look::Ghost);
    button->setIconSize(18.f);
    button->onPress = [this] { setPressed(true); };
    button->onRelease = [this] { setPressed(false); };

    auto& result = *button;
    addAndMakeVisible(result);
    actions.push_back(std::move(button));
    resized();
    return result;
}

void BankCell::resized()
{
    const auto offset = pressed ? 3.f : 0.f;
    auto right = getWidth() - 4.f;
    const auto size = 28.f;

    // Laid out from the right, so the first added ends up rightmost; the
    // callers add them in reading order, so walk them backwards.
    for (auto i = (int) actions.size() - 1; i >= 0; --i)
    {
        actions[(size_t) i]->setBounds(
            {right - size, (getHeight() - size) * 0.5f + offset, size, size});
        right -= size + 2.f;
    }

    if (info)
        info->setBounds({10.f, (getHeight() - 13.f) * 0.5f + offset, 13.f, 13.f});
}

void BankCell::paint(UI::Graphics& g)
{
    const auto offset = pressed ? 3.f : 0.f;
    const auto cell = getLocalBounds().inset(0.5f).withY(0.5f + offset);
    const auto alpha = enabled ? 1.f : 0.4f;

    g.setColour(Style::grey900);
    g.fillRoundedRect(cell, 8.f);
    g.setColour(Style::border);
    g.drawRoundedRect(cell, 8.f, 1.f);

    if (active)
    {
        g.setColour(Style::mint);
        g.drawRoundedRect(cell.inset(1.5f), 6.5f, 1.f);
    }

    auto x = info ? 10.f + 13.f + 6.f : 12.f;
    const auto centreY = getHeight() * 0.5f + offset;
    const auto face = Style::font(10.f, 500, 0.4f);
    const auto text = upper(label);

    auto paintDot = [&](float dotX)
    {
        g.setColour(UI::Color::black(alpha));
        g.fillRoundedRect({dotX, centreY - 4.f, 8.f, 8.f}, 4.f);
        g.setColour(*dot ? Style::mint.withAlpha(alpha) : UI::Color::white(0.25f * alpha));
        g.fillRoundedRect({dotX + 2.f, centreY - 2.f, 4.f, 4.f}, 2.f);
    };

    if (dot && dotFirst)
    {
        paintDot(x);
        x += 8.f + 10.f;
    }

    g.setFont(face);
    g.setColour(UI::Color::white(alpha));
    const auto width = g.measureText(text);
    g.drawText(text, {x, centreY - 12.f, width + 2.f, 24.f});
    x += width;

    if (dot && !dotFirst)
        paintDot(x + 8.f);
}

// ---- MemoryBanks ------------------------------------------------------------------

MemoryBanks::MemoryBanks()
{
    for (auto i = 0; i < 3; ++i)
    {
        banks[(size_t) i] =
            std::make_unique<BankCell>("Bank " + std::to_string(i + 1), true);
        banks[(size_t) i]->setDot(false);
        saveButtons[(size_t) i] = &banks[(size_t) i]->addAction(Icon::Save);
        loadButtons[(size_t) i] = &banks[(size_t) i]->addAction(Icon::Replay);
        saveButtons[(size_t) i]->setTooltip("Save the current context");
        loadButtons[(size_t) i]->setTooltip("Restore this bank");
        addAndMakeVisible(*banks[(size_t) i]);
    }

    empty.setInfo("Reset audio context to the model's initial state");
    factoryButton = &empty.addAction(Icon::Replay);

    custom.setInfo("Fill the model's audio context with an audio file");
    custom.setDot(false);
    customUploadButton = &custom.addAction(Icon::UploadFile);
    customLoadButton = &custom.addAction(Icon::Replay);
    customUploadButton->setTooltip("Choose an audio file (up to 28 s)");

    silence.setInfo("Fill the model's audio context with silence");
    silenceButton = &silence.addAction(Icon::Replay);

    addChildren({empty, custom, silence, legendInfo});
}

void MemoryBanks::setActiveBank(const std::string& name)
{
    for (auto i = 0; i < 3; ++i)
        banks[(size_t) i]->setActive(name == "bank" + std::to_string(i));

    empty.setActive(name == "factory");
    custom.setActive(name == "custom");
    silence.setActive(name == "silence");
}

void MemoryBanks::paint(UI::Graphics& g)
{
    auto frame = getLocalBounds().inset(0.5f);
    frame.removeFromTop(legendSpace);
    paintPanelFrame(g, frame, "Memory Banks");
}

void MemoryBanks::resized()
{
    auto frame = getLocalBounds();
    frame.removeFromTop(legendSpace);

    // The legend's info icon, after "MEMORY BANKS" and the 6-point gap.
    const auto legendWidth = measureText("MEMORY BANKS", legendFace());
    legendInfo.setBounds({frame.x + 12.f + 6.f + legendWidth + 6.f,
                          frame.y - 6.5f,
                          13.f,
                          13.f});

    auto area = frame.inset(16.f, 24.f);
    const auto columnWidth = (area.w - 8.f) * 0.5f;
    auto left = area.removeFromLeft(columnWidth);
    area.removeFromLeft(8.f);
    auto right = area;

    const auto cellHeight = 45.f;
    const auto gap = std::max(0.f, (left.h - cellHeight * 3.f) * 0.5f);

    for (auto i = 0; i < 3; ++i)
        banks[(size_t) i]->setBounds(
            {left.x, left.y + (float) i * (cellHeight + gap), left.w, cellHeight});

    auto column = std::array<BankCell*, 3> {&empty, &custom, &silence};

    for (auto i = 0; i < 3; ++i)
        column[(size_t) i]->setBounds(
            {right.x, right.y + (float) i * (cellHeight + gap), right.w, cellHeight});
}
} // namespace MagnetaPlayer
