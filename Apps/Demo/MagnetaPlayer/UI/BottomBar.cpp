#include "BottomBar.h"

#include "Model/QwertyKeyboard.h"

#include <MagnetaRT/Engine/Parameters.h>

#include <algorithm>
#include <cmath>

namespace MagnetaPlayer
{
namespace
{
bool isBlackKey(int note)
{
    switch (note % 12)
    {
        case 1:
        case 3:
        case 6:
        case 8:
        case 10:
            return true;
        default:
            return false;
    }
}

constexpr auto keyGap = 2.f;
constexpr auto keyRadius = 3.f;
const auto pianoAccent = [] { return Style::mint; };
} // namespace

// ---- PianoKeyboard --------------------------------------------------------------

PianoKeyboard::PianoKeyboard(int startNoteToUse, int endNoteToUse)
    : startNote(startNoteToUse)
    , endNote(endNoteToUse)
{
    setInterceptsMouseClicks(true);
    setMouseCursor(eacp::Graphics::MouseCursor::PointingHand);
}

void PianoKeyboard::setQwertyBase(std::optional<int> baseNote)
{
    if (qwertyBase != baseNote)
    {
        qwertyBase = baseNote;
        repaint();
    }
}

void PianoKeyboard::setEnabled(bool isEnabled)
{
    if (enabled != isEnabled)
    {
        enabled = isEnabled;
        repaint();
    }
}

void PianoKeyboard::refreshHeld()
{
    auto changed = false;

    for (auto note = startNote; note <= endNote; ++note)
    {
        const auto held = isNoteHeld(note);

        if (held != lastHeld[(size_t) note])
        {
            lastHeld[(size_t) note] = held;
            changed = true;
        }
    }

    if (changed)
        repaint();
}

std::vector<PianoKeyboard::Key> PianoKeyboard::layout() const
{
    auto whiteCount = 0;

    for (auto note = startNote; note <= endNote; ++note)
        if (!isBlackKey(note))
            ++whiteCount;

    const auto bounds = getLocalBounds();
    const auto whiteWidth =
        (bounds.w - (float) (whiteCount - 1) * keyGap) / (float) whiteCount;

    auto keys = std::vector<Key> {};
    auto whiteIndex = 0;

    for (auto note = startNote; note <= endNote; ++note)
    {
        if (isBlackKey(note))
            continue;

        keys.push_back({note,
                        false,
                        {(float) whiteIndex * (whiteWidth + keyGap), 0.f, whiteWidth,
                         bounds.h}});
        ++whiteIndex;
    }

    // Black keys over the seam after the white key below them, 70% as wide.
    whiteIndex = 0;

    for (auto note = startNote; note <= endNote; ++note)
    {
        if (!isBlackKey(note))
        {
            ++whiteIndex;
            continue;
        }

        if (note == startNote)
            continue;

        const auto seam = (float) whiteIndex * (whiteWidth + keyGap) - keyGap * 0.5f;
        const auto width = whiteWidth * 0.7f;
        keys.push_back({note, true, {seam - width * 0.5f, 0.f, width, bounds.h * 0.55f}});
    }

    return keys;
}

std::optional<int> PianoKeyboard::noteAt(UI::Point position) const
{
    const auto keys = layout();

    // Black keys are on top, and last in the layout.
    for (auto key = keys.rbegin(); key != keys.rend(); ++key)
        if (key->bounds.contains(position))
            return key->note;

    return std::nullopt;
}

void PianoKeyboard::mouseDown(const UI::MouseEvent& event)
{
    if (!enabled)
        return;

    if (const auto note = noteAt(event.position))
    {
        pressedNote = note;
        onNoteOn(*note);
    }
}

void PianoKeyboard::mouseDrag(const UI::MouseEvent& event)
{
    if (!pressedNote)
        return;

    const auto note = noteAt(event.position);

    if (note && note != pressedNote)
    {
        onNoteOff(*pressedNote);
        pressedNote = note;
        onNoteOn(*note);
    }
}

void PianoKeyboard::mouseUp(const UI::MouseEvent&)
{
    if (pressedNote)
        onNoteOff(*pressedNote);

    pressedNote.reset();
}

void PianoKeyboard::paint(UI::Graphics& g)
{
    const auto keys = layout();
    const auto alpha = enabled ? 1.f : 0.4f;
    const auto labelFace = Style::font(9.f, 500, 0.3f);

    for (const auto& key: keys)
    {
        const auto held = lastHeld[(size_t) key.note];
        const auto& box = key.bounds;

        if (key.black)
        {
            g.setColour(UI::Color {0.f, 0.f, 0.f, 0.4f * alpha});
            g.drawShadow({box, keyRadius, {0.f, 4.f}, 8.f});
        }

        auto scope = UI::Graphics::ScopedState {g};
        const auto radii = key.black ? UI::CornerRadii {0.f, 0.f, keyRadius, keyRadius}
                                     : UI::CornerRadii::all(keyRadius);
        g.reduceClipRegion(box, radii);

        const auto fill = held ? pianoAccent()
                               : (key.black ? UI::Color::black() : Style::hex(0xfafafa));
        g.setColour(fill.withAlpha(alpha));
        g.fillRect(box);

        const auto lip = box.h * (key.black ? 0.08f / 0.55f * 0.55f : 0.08f);
        g.setColour(key.black ? UI::Color {34.f / 255.f, 126.f / 255.f, 230.f / 255.f,
                                           0.26f * alpha}
                              : UI::Color {0.f, 0.f, 0.f, 0.38f * alpha});
        g.fillRect({box.x, box.bottom() - lip, box.w, lip});

        auto label = std::string {};
        auto labelColour = UI::Color {};

        if (qwertyBase)
        {
            label = QwertyKeyboard::labelForSemitone(key.note - *qwertyBase);
            labelColour = key.black ? (held ? UI::Color::black() : Style::hex(0xfafafa))
                                    : UI::Color::black();
        }
        else if (key.note % 12 == 0)
        {
            label = "C" + std::to_string(key.note / 12 - 1);
            labelColour = UI::Color {0.f, 0.f, 0.f, held ? 0.6f : 0.35f};
        }

        if (label.empty())
            continue;

        g.setFont(labelFace);
        g.setColour(labelColour.withAlpha(labelColour.a * alpha));
        const auto bottomInset = box.h * (key.black ? 0.18f : 0.12f);
        g.drawText(label,
                   {box.x - 4.f, box.bottom() - bottomInset - 11.f, box.w + 8.f, 11.f},
                   UI::Justification::Centred);
    }
}

// ---- AudioMeter -------------------------------------------------------------------

namespace
{
float toLogScale(float linear)
{
    constexpr auto minDb = -40.f;

    if (linear <= 0.0001f)
        return 0.f;

    const auto db = 20.f * std::log10(linear);

    if (db <= minDb)
        return 0.f;

    return (db - minDb) / -minDb;
}
} // namespace

void AudioMeter::setLevels(float left, float right)
{
    targetLeft = toLogScale(left);
    targetRight = toLogScale(right);
}

void AudioMeter::advance()
{
    const auto before = std::make_pair(shownLeft, shownRight);

    auto step = [](float target, float& shown)
    {
        shown = target > shown ? target : shown * 0.95f;

        if (shown < 0.01f)
            shown = 0.f;
    };

    step(targetLeft, shownLeft);
    step(targetRight, shownRight);

    if (before != std::make_pair(shownLeft, shownRight))
        repaint();
}

void AudioMeter::paint(UI::Graphics& g)
{
    const auto bounds = getLocalBounds();
    const auto barWidth = 4.f;
    const auto x0 = bounds.center().x - barWidth - 2.f;

    for (auto i = 0; i < 2; ++i)
    {
        const auto level = std::min(1.f, i == 0 ? shownLeft : shownRight);
        const auto track = UI::Rect {x0 + (float) i * (barWidth + 4.f), 0.f, barWidth,
                                     bounds.h};

        g.setColour(UI::Color {0.5f, 0.5f, 0.5f, 0.25f});
        g.fillRect(track);

        g.setColour(UI::Color::white());
        g.fillRect({track.x, track.bottom() - track.h * level, track.w, track.h * level});
    }
}

// ---- TimingIndicator ------------------------------------------------------------------

namespace
{
std::string bufferLabel(int samples)
{
    return std::to_string((int) std::lround(samples * 1000.0 / MRT::engineSampleRate))
           + " ms";
}

constexpr auto warningHold = 5.0;
constexpr auto cooldown = 5.0;
constexpr auto sustainedWarning = 3.0;
constexpr auto dropoutGrace = 0.4;
} // namespace

TimingIndicator::TimingIndicator()
{
    buffer.setLabel(bufferLabel(bufferSamples));
    buffer.menuMinimumWidth = 100.f;
    buffer.opensAbove = true;
    buffer.buildMenu = [this]
    {
        auto menu = UI::PopupMenu {};

        for (auto samples: MRT::bufferSizeChoices)
            menu.addItem(bufferLabel(samples),
                         [this, samples]
                         {
                             setBufferSamples(samples);
                             warning = false;
                             cooldownUntil = clock + cooldown;
                             onBufferChange(samples);
                         },
                         true,
                         samples == bufferSamples);

        return menu;
    };

    addAndMakeVisible(buffer);
}

void TimingIndicator::setBufferSamples(int samples)
{
    bufferSamples = samples;
    buffer.setLabel(bufferLabel(samples));
}

void TimingIndicator::setFrameEnabled(bool isEnabled)
{
    if (frameEnabled != isEnabled)
    {
        frameEnabled = isEnabled;
        repaint();
    }
}

void TimingIndicator::setBufferEnabled(bool isEnabled)
{
    buffer.setEnabled(isEnabled);
}

void TimingIndicator::update(float frameMilliseconds,
                             std::uint64_t droppedFrames,
                             bool isPlaying,
                             double now)
{
    clock = now;
    const auto wasWarning = warning;
    const auto shownBefore = (int) std::lround(frameMs / 40.f * 100.f);

    if (!isPlaying)
    {
        runStart = -1.0;
        warning = false;
    }
    else if (droppedFrames > lastDropped && now >= cooldownUntil)
    {
        if (runStart < 0.0 || now - lastDropout > dropoutGrace)
            runStart = now;

        lastDropout = now;

        if (now - runStart >= sustainedWarning && !warning)
        {
            warning = true;
            warningUntil = now + warningHold;
            runStart = -1.0;
        }
    }

    lastDropped = droppedFrames;

    if (warning && now >= warningUntil)
        warning = false;

    frameMs = frameMilliseconds;
    buffer.setWarning(warning);

    if (warning != wasWarning || shownBefore != (int) std::lround(frameMs / 40.f * 100.f))
        repaint();
}

void TimingIndicator::resized()
{
    buffer.setBounds({-16.f, 18.f, getWidth() + 16.f, 26.f});
}

void TimingIndicator::paint(UI::Graphics& g)
{
    if (frameMs <= 0.f)
        return;

    const auto alpha = frameEnabled ? 1.f : 0.4f;
    const auto colour = warning ? Style::warning : UI::Color::white(0.7f * alpha);
    const auto face = Style::font(11.f, 500, 0.5f);
    const auto prefix = std::string {"FRAME: "};
    const auto value = std::to_string((int) std::lround(frameMs / 40.f * 100.f));

    g.setFont(face);
    g.setColour(colour);

    auto x = g.drawText(prefix, UI::Point {0.f, 14.f});
    const auto valueWidth = g.measureText("0000");
    const auto actual = g.measureText(value);
    g.drawText(value, UI::Point {x + valueWidth - actual - 2.f, 14.f});
    x += valueWidth;
    x += g.drawText("%", UI::Point {x, 14.f});

    if (warning)
    {
        warningShape.set(Icon::WarningAmber, {x + 4.f, 3.f, 13.f, 13.f});
        warningShape.fill(g, Style::warning);
    }
}

// ---- VolumePopup ------------------------------------------------------------------------

namespace
{
float dbToLinear(float db)
{
    if (db <= -60.f)
        return 0.f;

    return std::clamp((db + 60.f) / 60.f, 0.f, 1.f);
}

float linearToDb(float linear)
{
    if (linear <= 0.f)
        return -60.f;

    return linear * 60.f - 60.f;
}
} // namespace

VolumePopup::VolumePopup()
{
    setInterceptsMouseClicks(true);
    setVisible(false);
}

void VolumePopup::open(const UI::Rect& anchorToUse)
{
    anchor = anchorToUse;
    setVisible(true);
    toFront();
    repaint();
}

void VolumePopup::close()
{
    setVisible(false);
    onClosed();
}

void VolumePopup::setDecibels(float decibels)
{
    linear = dbToLinear(decibels);
    repaint();
}

UI::Rect VolumePopup::panelArea() const
{
    return {anchor.center().x - 20.f, anchor.y - 8.f - 140.f, 40.f, 140.f};
}

UI::Rect VolumePopup::railArea() const
{
    const auto panel = panelArea();
    return {panel.center().x - 3.f, panel.center().y - 50.f, 6.f, 100.f};
}

bool VolumePopup::hitTest(UI::Point) const
{
    return isVisible();
}

void VolumePopup::setFromPosition(float y)
{
    const auto rail = railArea();
    const auto proportion = std::clamp((rail.bottom() - 7.f - y) / (rail.h - 14.f), 0.f, 1.f);
    linear = std::round(proportion * 100.f) / 100.f;
    repaint();
    onChange(linearToDb(linear));
}

void VolumePopup::mouseDown(const UI::MouseEvent& event)
{
    dragging = panelArea().contains(event.position);

    if (!dragging)
    {
        // A press outside closes it; one on the button it came from is the
        // button's own toggle, which would reopen it, so it closes either way.
        close();
        return;
    }

    setFromPosition(event.position.y);
}

void VolumePopup::mouseDrag(const UI::MouseEvent& event)
{
    if (dragging)
        setFromPosition(event.position.y);
}

void VolumePopup::paint(UI::Graphics& g)
{
    const auto panel = panelArea();

    g.setColour(UI::Color {0.f, 0.f, 0.f, 0.3f});
    g.drawShadow({panel, 20.f, {0.f, 8.f}, 24.f});

    g.setColour(Style::raised);
    g.fillRoundedRect(panel, 20.f);

    const auto rail = railArea();
    const auto thumbY = rail.bottom() - 7.f - (rail.h - 14.f) * linear;

    g.setColour(UI::Color::white(0.2f));
    g.fillRoundedRect(rail, 3.f);
    g.setColour(UI::Color::white());
    g.fillRoundedRect({rail.x, thumbY, rail.w, rail.bottom() - thumbY}, 3.f);

    const auto thumb = UI::Rect {rail.center().x - 7.f, thumbY - 7.f, 14.f, 14.f};
    g.setColour(UI::Color {0.f, 0.f, 0.f, 0.4f});
    g.drawShadow({thumb, 7.f, {0.f, 2.f}, 6.f});
    g.setColour(UI::Color::white());
    g.fillRoundedRect(thumb, 7.f);
}

// ---- BottomBar ------------------------------------------------------------------------------

BottomBar::BottomBar()
{
    resetButton.setIconSize(20.f);
    playButton.setIconSize(28.f);
    volumeButton.setIconSize(20.f);
    octaveDown.setIconSize(16.f);
    octaveUp.setIconSize(16.f);

    midiInput.setLed(false);
    midiInput.opensAbove = true;
    midiInput.menuMinimumWidth = 260.f;

    addChildren({resetButton, playButton, volumeButton});
    addChildren({midiInput, octaveDown, octaveUp, piano, timing, meter});
}

void BottomBar::setPlaying(bool isPlaying)
{
    playButton.setIcon(isPlaying ? Icon::Pause : Icon::PlayArrow);
}

void BottomBar::setPlayEnabled(bool isEnabled)
{
    playButton.setEnabled(isEnabled);
}

void BottomBar::setVolumeDecibels(float decibels)
{
    const auto linear = dbToLinear(decibels);

    volumeButton.setIcon(linear <= 0.f     ? Icon::VolumeOff
                         : linear < 0.3f   ? Icon::VolumeMute
                         : linear < 0.7f   ? Icon::VolumeDown
                                           : Icon::VolumeUp);
}

void BottomBar::setOctave(std::optional<std::string> label, bool canDown, bool canUp)
{
    octaveDown.setVisible(label.has_value());
    octaveUp.setVisible(label.has_value());
    octaveDown.setEnabled(canDown);
    octaveUp.setEnabled(canUp);

    if (label != octaveLabel)
    {
        octaveLabel = std::move(label);
        repaint();
    }
}

void BottomBar::paint(UI::Graphics& g)
{
    g.fillAll(Style::grey900);

    if (!octaveLabel)
        return;

    const auto piano = this->piano.getBounds();
    g.setFont(Style::font(11.f, 600, 0.5f));
    g.setColour(UI::Color::white(0.7f));
    g.drawText(*octaveLabel,
               {piano.center().x - 12.f, 8.f, 24.f, 24.f},
               UI::Justification::Centred);
}

void BottomBar::resized()
{
    auto area = getLocalBounds().inset(16.f, 8.f);
    const auto pianoWidth = 682.f;
    const auto side = (area.w - pianoWidth - 32.f) * 0.5f;

    auto transport = area.removeFromLeft(side);
    area.removeFromLeft(16.f);
    auto middle = area.removeFromLeft(pianoWidth);
    area.removeFromLeft(16.f);
    auto meters = area;

    // Transport: reset (40), play (56), volume (40), 8 apart, centred
    // vertically and from the left.
    const auto centreY = transport.center().y;
    resetButton.setBounds({transport.x, centreY - 20.f, 40.f, 40.f});
    playButton.setBounds({transport.x + 48.f, centreY - 28.f, 56.f, 56.f});
    volumeButton.setBounds({transport.x + 112.f, centreY - 20.f, 40.f, 40.f});

    // The piano header: the MIDI dropdown (432 wide, pulled 16 left so its
    // text lines up with the keys) and the octave rocker centred over it.
    midiInput.setBounds({middle.x - 16.f, middle.y, 432.f, 26.f});
    octaveDown.setBounds({middle.center().x - 12.f - 2.f - 24.f, middle.y + 1.f, 24.f, 24.f});
    octaveUp.setBounds({middle.center().x + 12.f + 2.f, middle.y + 1.f, 24.f, 24.f});

    piano.setBounds({middle.x, middle.y + 26.f + 6.f, middle.w, middle.h - 32.f});

    // Right: the timing readout, then the meter at the right edge.
    const auto meterHeight = meters.h * 0.8f;
    meter.setBounds({meters.right() - 14.f, meters.center().y - meterHeight * 0.5f, 14.f,
                     meterHeight});
    timing.setBounds({meters.right() - 14.f - 16.f - 125.f, meters.center().y - 22.f + 7.f,
                      125.f, 44.f});
}
} // namespace MagnetaPlayer
