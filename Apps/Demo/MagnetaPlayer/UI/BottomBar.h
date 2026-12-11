#pragma once

#include "Controls.h"

#include <array>
#include <functional>

namespace MagnetaPlayer
{
// The MRT2 app's PianoKeyboard: white keys with a dark lip, black keys over
// the seams, held notes in the accent, octave labels on the Cs or, while the
// computer keyboard plays, the QWERTY letters on the keys it reaches.
class PianoKeyboard final : public UI::Component
{
public:
    PianoKeyboard(int startNoteToUse = 24, int endNoteToUse = 96);

    // Asked on every paint: whether `note` is held by anything.
    std::function<bool(int)> isNoteHeld = [](int) { return false; };

    std::function<void(int)> onNoteOn = [](int) {};
    std::function<void(int)> onNoteOff = [](int) {};

    // The computer keyboard's base note, or nothing when it is not the input.
    void setQwertyBase(std::optional<int> baseNote);
    void setEnabled(bool isEnabled);

    // Repaints when the held notes changed since the last call.
    void refreshHeld();

    void paint(UI::Graphics& g) override;
    void mouseDown(const UI::MouseEvent& event) override;
    void mouseDrag(const UI::MouseEvent& event) override;
    void mouseUp(const UI::MouseEvent& event) override;

private:
    struct Key
    {
        int note;
        bool black;
        UI::Rect bounds;
    };

    std::vector<Key> layout() const;
    std::optional<int> noteAt(UI::Point position) const;

    int startNote;
    int endNote;
    std::optional<int> qwertyBase;
    std::optional<int> pressedNote;
    bool enabled = true;
    std::array<bool, 128> lastHeld {};
};

// AudioMeter, vertical: two thin bars rising on a log scale over 40 dB, fast
// up and decaying by 5% a frame.
class AudioMeter final : public UI::Component
{
public:
    void setLevels(float left, float right);

    // One animation frame of decay. From a 60 Hz timer.
    void advance();

    void paint(UI::Graphics& g) override;

private:
    float targetLeft = 0.f;
    float targetRight = 0.f;
    float shownLeft = 0.f;
    float shownRight = 0.f;
};

// TimingIndicator, stacked: "FRAME: NN%" (the frame's share of its 40 ms) and
// the buffer-size dropdown, turning red while frames have been dropped for a
// sustained 3 s.
class TimingIndicator final : public UI::Component
{
public:
    TimingIndicator();

    // `frameMilliseconds` <= 0 hides the frame readout.
    void update(float frameMilliseconds,
                std::uint64_t droppedFrames,
                bool isPlaying,
                double now);

    void setBufferSamples(int samples);
    void setFrameEnabled(bool isEnabled);
    void setBufferEnabled(bool isEnabled);

    std::function<void(int samples)> onBufferChange = [](int) {};

    Dropdown buffer {"buffer"};

    void paint(UI::Graphics& g) override;
    void resized() override;

private:
    float frameMs = 0.f;
    int bufferSamples = 4096;
    bool frameEnabled = true;
    bool warning = false;

    std::uint64_t lastDropped = 0;
    double runStart = -1.0;
    double lastDropout = 0.0;
    double warningUntil = 0.0;
    double cooldownUntil = 0.0;
    double clock = 0.0;

    IconShape warningShape {*this};
};

// VolumeControl's pop-out: a rounded panel over the volume button with a
// vertical fader, closed by a click anywhere else. A full-window layer so it
// can catch that click.
class VolumePopup final : public UI::Component
{
public:
    VolumePopup();

    // `anchor` is the button, in the layer's space.
    void open(const UI::Rect& anchor);
    void close();
    bool isOpen() const { return isVisible(); }

    // 0-1 on the fader, -60 to 0 dB.
    void setDecibels(float decibels);
    std::function<void(float decibels)> onChange = [](float) {};
    std::function<void()> onClosed = [] {};

    void paint(UI::Graphics& g) override;
    bool hitTest(UI::Point point) const override;
    void mouseDown(const UI::MouseEvent& event) override;
    void mouseDrag(const UI::MouseEvent& event) override;

private:
    UI::Rect panelArea() const;
    UI::Rect railArea() const;
    void setFromPosition(float y);

    UI::Rect anchor;
    float linear = 1.f;
    bool dragging = false;
};

// The bottom bar: transport on the left, the MIDI input and the piano in the
// middle, timing and the level meter on the right.
class BottomBar final : public UI::Component
{
public:
    BottomBar();

    // Transport.
    IconButton resetButton {Icon::Replay, IconButton::Look::Raised};
    IconButton playButton {Icon::PlayArrow, IconButton::Look::White};
    IconButton volumeButton {Icon::VolumeUp, IconButton::Look::Raised};

    // The piano and what plays it.
    Dropdown midiInput {"MIDI input"};
    IconButton octaveDown {Icon::ChevronLeft, IconButton::Look::Ghost};
    IconButton octaveUp {Icon::ChevronRight, IconButton::Look::Ghost};
    PianoKeyboard piano;

    TimingIndicator timing;
    AudioMeter meter;

    void setPlaying(bool isPlaying);
    void setPlayEnabled(bool isEnabled);
    void setVolumeDecibels(float decibels);

    // The octave rocker shows only while the computer keyboard is the input.
    void setOctave(std::optional<std::string> label, bool canDown, bool canUp);

    void paint(UI::Graphics& g) override;
    void resized() override;

private:
    std::optional<std::string> octaveLabel;
};
} // namespace MagnetaPlayer
