#pragma once

#include "Controls.h"

#include <array>

namespace MagnetaPlayer
{
// The bordered boxes of the right column: a 1-point #36373A outline with
// 14-point corners, and for the lower two a legend set into the top edge the
// way a fieldset's is. The frame sits `legendSpace` below the component's top
// so the legend has room above it.
inline constexpr float legendSpace = 8.f;

void paintPanelFrame(UI::Graphics& g, const UI::Rect& frame, const std::string& legend);

// A small ghost button in a panel's top-right corner putting the panel's
// controls back to their defaults (refresh icon at 35%).
std::unique_ptr<IconButton> makePanelResetButton();

// GlobalControls: Temperature and Top-K knobs, No Drums, and a reset.
class GlobalControls final : public UI::Component
{
public:
    GlobalControls();

    MagentaKnob temperature {"Temperature", 0.f, 3.f, 0.01f};
    MagentaKnob topK {"Top-K Sampling", 1.f, 1024.f, 1.f};
    MagentaToggle noDrums {"No Drums"};
    std::unique_ptr<IconButton> reset = makePanelResetButton();

    void paint(UI::Graphics& g) override;
    void resized() override;
};

// NoteControls: Note Strength, Solo, MIDI Gate, Auto-Strum, and a reset.
class NoteControls final : public UI::Component
{
public:
    NoteControls();

    MagentaSlider noteStrength {"Note Strength", 0.f, 5.f, 0.1f};
    MagentaToggle solo {"Solo"};
    MagentaToggle midiGate {"MIDI Gate"};
    MagentaToggle autoStrum {"Auto-Strum"};
    std::unique_ptr<IconButton> reset = makePanelResetButton();

    void paint(UI::Graphics& g) override;
    void resized() override;
};

// One cell of the memory banks: a label (with a status dot or an info icon)
// and its action buttons, outlined in mint when it is the reset target.
class BankCell final : public UI::Component
{
public:
    BankCell(std::string labelToUse, bool dotFirst);

    void setDot(std::optional<bool> filled);
    void setInfo(std::string infoText);
    void setActive(bool isActive);
    void setPressed(bool isPressed);
    void setEnabled(bool isEnabled);

    // Buttons laid out from the right edge, in the order added.
    IconButton& addAction(Icon icon);

    void paint(UI::Graphics& g) override;
    void resized() override;

private:
    std::string label;
    bool dotFirst;
    std::optional<bool> dot;
    bool active = false;
    bool pressed = false;
    bool enabled = true;
    std::vector<std::unique_ptr<IconButton>> actions;
    std::unique_ptr<InfoIcon> info;
};

// MemoryBanks: three user banks on the left (save, load), and on the right
// Empty (the factory state), Custom (audio-file prefill) and Silence.
class MemoryBanks final : public UI::Component
{
public:
    MemoryBanks();

    std::array<std::unique_ptr<BankCell>, 3> banks;
    std::array<IconButton*, 3> saveButtons {};
    std::array<IconButton*, 3> loadButtons {};

    BankCell empty {"Empty", false};
    BankCell custom {"Custom", false};
    BankCell silence {"Silence", false};
    IconButton* factoryButton = nullptr;
    IconButton* customUploadButton = nullptr;
    IconButton* customLoadButton = nullptr;
    IconButton* silenceButton = nullptr;

    // "factory", "silence", "custom" or "bank0".."bank2": outlined in mint.
    void setActiveBank(const std::string& name);

    void paint(UI::Graphics& g) override;
    void resized() override;

private:
    InfoIcon legendInfo {
        "Snapshots to save and restore the model's audio context (up to the last "
        "20s of music). You can save the current context and restore it at will."};
};
} // namespace MagnetaPlayer
