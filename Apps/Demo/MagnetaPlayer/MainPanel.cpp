#include "MainPanel.h"

#include "Model/AudioFile.h"

#include <eacp/Core/Core.h>

#include <chrono>

namespace MagnetaPlayer
{
namespace
{
// The MRT2 app's fixed page: a 460-point prompt panel beside the controls,
// a 90-point bar along the bottom.
constexpr auto promptPanelWidth = 460.f;
constexpr auto bottomBarHeight = 90.f;
constexpr auto columnPadding = 20.f;
constexpr auto columnGap = 28.f;
constexpr auto globalHeight = 110.f;
constexpr auto noteControlsWidth = 200.f;
constexpr auto lowerRowGap = 18.f;

double secondsNow()
{
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}
} // namespace

MainRoot::MainRoot(Session& sessionToUse)
    : session(sessionToUse)
{
    // Clicking anywhere that is not a text field takes the keyboard back
    // from it, so the computer keyboard plays the piano again.
    setWantsKeyboardFocus(true);
    setInterceptsMouseClicks(true);

    tooltips.setInterceptsMouseClicks(false);

    addChildren({prompts, global, notes, banks, bottom});
    addChildComponent(volumePopup);
    addAndMakeVisible(tooltips);

    wireControls();
    showEngineState();
    updateOctave();
}

bool MainRoot::qwertyIsLive() const
{
    return session.isComputerKeyboardSelected() && session.getCapabilities().midiNotes;
}

void MainRoot::wireControls()
{
    // ---- Global controls ------------------------------------------------------

    global.temperature.onValueChange = [this](float value)
    {
        auto sampling = session.getSampling();
        sampling.temperature = value;
        session.setSampling(sampling);
    };
    global.topK.onValueChange = [this](float value)
    {
        auto sampling = session.getSampling();
        sampling.topK = (int) value;
        session.setSampling(sampling);
    };
    global.noDrums.onChange = [this](bool checked)
    {
        auto generation = session.getGeneration();
        generation.drumless = checked;
        session.setGeneration(generation);
    };
    global.reset->onClick = [this]
    {
        global.temperature.setValue(MRT::temperatureRange.defaultValue, true);
        global.topK.setValue(MRT::topKRange.defaultValue, true);
        global.noDrums.setChecked(false, true);
    };

    // ---- Note controls --------------------------------------------------------

    notes.noteStrength.onValueChange = [this](float value)
    {
        auto sampling = session.getSampling();
        sampling.noteGuidance = value;
        session.setSampling(sampling);
    };
    notes.solo.onChange = [this](bool checked)
    {
        auto generation = session.getGeneration();
        generation.unmaskWidth = checked ? MRT::unmaskWidthSolo : 0;
        session.setGeneration(generation);
    };
    notes.midiGate.onChange = [this](bool checked)
    {
        auto playback = session.getPlayback();
        playback.midiGate = checked;
        session.setPlayback(playback);
    };
    notes.autoStrum.onChange = [this](bool checked)
    {
        // Upstream's Auto-Strum is "onsetmode off": every frame is an onset,
        // so a held note keeps being played again.
        auto generation = session.getGeneration();
        generation.onsetMode = checked ? MRT::OnsetMode::Mask : MRT::OnsetMode::Unmask;
        session.setGeneration(generation);
    };
    notes.reset->onClick = [this]
    {
        notes.noteStrength.setValue(MRT::noteGuidanceRange.defaultValue, true);
        notes.solo.setChecked(false, true);
        notes.midiGate.setChecked(false, true);
        notes.autoStrum.setChecked(true, true);
    };

    // ---- Prompt strength --------------------------------------------------------

    prompts.strength.onValueChange = [this](float value)
    {
        auto sampling = session.getSampling();
        sampling.guidance = value;
        session.setSampling(sampling);
    };
    prompts.onMessage = [this](const std::string& text)
    {
        message = text;
        repaint();
    };

    // ---- Memory banks -----------------------------------------------------------

    for (auto i = 0; i < 3; ++i)
    {
        banks.saveButtons[(size_t) i]->onClick = [this, i] { session.saveBank(i); };
        banks.loadButtons[(size_t) i]->onClick = [this, i]
        {
            session.loadBank(i);
            setActiveBank("bank" + std::to_string(i));
        };
    }

    banks.factoryButton->onClick = [this]
    {
        session.resetToFactory();
        setActiveBank("factory");
    };
    banks.silenceButton->onClick = [this]
    {
        session.silentPrefill();
        setActiveBank("silence");
    };
    banks.customLoadButton->onClick = [this]
    {
        session.reloadCustomPrefill();
        setActiveBank("custom");
    };
    banks.customUploadButton->onClick = [this]
    {
        auto options = eacp::Apps::FilePickerOptions {};
        options.title = "Choose audio to fill the context with";

        for (const auto& extension: getReadableAudioExtensions())
            options.allowedExtensions.push_back(extension);

        eacp::Apps::chooseFileAsync(options,
                                    [this](std::optional<std::string> path)
                                    {
                                        if (!path)
                                            return;

                                        session.prefillFromFile(*path);
                                        setActiveBank("custom");
                                    });
    };

    // ---- Transport ----------------------------------------------------------------

    bottom.resetButton.setTooltip("Reset the audio context");
    bottom.resetButton.onClick = [this] { session.reset(); };
    bottom.playButton.onClick = [this] { session.togglePlayback(); };

    bottom.volumeButton.setTooltip("Volume");
    bottom.volumeButton.onClick = [this]
    {
        if (volumePopup.isOpen())
        {
            volumePopup.close();
            return;
        }

        tooltips.hide();
        const auto button = bottom.volumeButton.getBounds();
        const auto origin = bottom.getBounds();
        volumePopup.setDecibels(session.getPlayback().volumeDecibels);
        volumePopup.open({origin.x + button.x, origin.y + button.y, button.w, button.h});
    };
    volumePopup.onChange = [this](float decibels)
    {
        auto playback = session.getPlayback();
        playback.volumeDecibels = decibels;
        playback.mute = decibels <= MRT::volumeRange.minimum;
        session.setPlayback(playback);
        bottom.setVolumeDecibels(decibels);
    };

    // ---- MIDI and the piano ----------------------------------------------------------

    bottom.midiInput.buildMenu = [this] { return buildMidiMenu(); };

    bottom.octaveDown.onClick = [this]
    {
        releaseQwertyNotes();
        qwerty.octaveDown();
        updateOctave();
    };
    bottom.octaveUp.onClick = [this]
    {
        releaseQwertyNotes();
        qwerty.octaveUp();
        updateOctave();
    };

    bottom.piano.isNoteHeld = [this](int note) { return session.getHeldNotes().isHeld(note); };
    bottom.piano.onNoteOn = [this](int note) { session.noteOn(note); };
    bottom.piano.onNoteOff = [this](int note) { session.noteOff(note); };

    bottom.timing.onBufferChange = [this](int samples)
    {
        auto playback = session.getPlayback();
        playback.bufferSamples = samples;
        session.setPlayback(playback);
    };
}

void MainRoot::showEngineState()
{
    const auto sampling = session.getSampling();
    const auto generation = session.getGeneration();
    const auto playback = session.getPlayback();

    global.temperature.setValue(sampling.temperature);
    global.topK.setValue((float) sampling.topK);
    global.noDrums.setChecked(generation.drumless);

    notes.noteStrength.setValue(sampling.noteGuidance);
    notes.solo.setChecked(generation.unmaskWidth >= MRT::unmaskWidthSolo);
    notes.midiGate.setChecked(playback.midiGate);
    notes.autoStrum.setChecked(generation.onsetMode == MRT::OnsetMode::Mask);

    prompts.strength.setValue(sampling.guidance);

    bottom.setVolumeDecibels(playback.mute ? MRT::volumeRange.minimum
                                           : playback.volumeDecibels);
    bottom.timing.setBufferSamples(playback.bufferSamples);
    lastVolume = playback.volumeDecibels;

    prompts.recommit();
    applyCapabilities(session.getCapabilities());
}

void MainRoot::applyCapabilities(const MRT::Capabilities& can)
{
    const auto loaded = session.hasModel();

    global.temperature.setEnabled(can.temperature);
    global.topK.setEnabled(can.topK);
    global.noDrums.setEnabled(can.drumless);
    global.reset->setEnabled(can.temperature || can.topK || can.drumless);

    notes.noteStrength.setEnabled(can.noteGuidance);
    notes.solo.setEnabled(can.unmaskWidth);
    notes.midiGate.setEnabled(can.midiGate);
    notes.autoStrum.setEnabled(can.onsetMode);
    notes.reset->setEnabled(can.noteGuidance || can.unmaskWidth || can.midiGate
                            || can.onsetMode);

    for (auto i = 0; i < 3; ++i)
    {
        const auto filled = session.isBankFilled(i);
        banks.banks[(size_t) i]->setEnabled(can.contextSnapshots);
        banks.banks[(size_t) i]->setDot(filled);
        banks.saveButtons[(size_t) i]->setEnabled(can.contextSnapshots && loaded);
        banks.loadButtons[(size_t) i]->setEnabled(can.contextSnapshots && loaded && filled);
    }

    banks.empty.setEnabled(can.resetToFactory && loaded);
    banks.silence.setEnabled(can.silentPrefill && loaded);
    banks.custom.setEnabled(can.audioPrefill && loaded);
    banks.custom.setDot(session.hasCustomPrefill());
    banks.customLoadButton->setEnabled(can.audioPrefill && loaded
                                       && session.hasCustomPrefill());

    bottom.resetButton.setEnabled(can.reset && loaded);
    bottom.volumeButton.setEnabled(can.volume);
    bottom.timing.setBufferEnabled(can.bufferSize);
    bottom.timing.setFrameEnabled(can.frameMetrics);
    bottom.piano.setEnabled(can.midiNotes);
    bottom.midiInput.setEnabled(can.midiNotes);
}

void MainRoot::setActiveBank(std::string name)
{
    activeBank = std::move(name);
    banks.setActiveBank(activeBank);
}

UI::PopupMenu MainRoot::buildMidiMenu()
{
    auto menu = UI::PopupMenu {};
    const auto selected = session.getSelectedMidiSource().portId;

    menu.addItem("Computer Keyboard",
                 [this]
                 {
                     session.selectMidiSource(-1);
                     updateOctave();
                 },
                 true,
                 selected < 0);

    const auto& sources = session.getMidiSources();

    if (sources.empty())
        menu.addItem("No physical MIDI devices detected", [] {}, false);

    for (const auto& source: sources)
    {
        const auto portId = source.portId;
        menu.addItem(source.name,
                     [this, portId]
                     {
                         releaseQwertyNotes();
                         session.selectMidiSource(portId);
                         updateOctave();
                     },
                     true,
                     portId == selected);
    }

    return menu;
}

void MainRoot::releaseQwertyNotes()
{
    qwerty.releaseAll([this](int note) { session.noteOff(note); });
}

void MainRoot::updateOctave()
{
    const auto live = qwertyIsLive();

    bottom.setOctave(live ? std::optional<std::string> {qwerty.getOctaveLabel()}
                          : std::nullopt,
                     qwerty.canOctaveDown(),
                     qwerty.canOctaveUp());
    bottom.piano.setQwertyBase(live ? std::optional<int> {qwerty.getBaseNote()}
                                    : std::nullopt);
}

bool MainRoot::keyDown(const UI::KeyEvent& event)
{
    if (!qwertyIsLive() || prompts.isTyping())
        return false;

    const auto& modifiers = event.modifiers;

    if (modifiers.command || modifiers.control || modifiers.alt)
        return false;

    if (event.isRepeat)
        return QwertyKeyboard::semitoneForKey(event.keyCode).has_value();

    if (QwertyKeyboard::isOctaveDown(event.keyCode))
    {
        bottom.octaveDown.onClick();
        return true;
    }

    if (QwertyKeyboard::isOctaveUp(event.keyCode))
    {
        bottom.octaveUp.onClick();
        return true;
    }

    if (const auto note = qwerty.press(event.keyCode))
    {
        session.noteOn(*note);
        return true;
    }

    return false;
}

bool MainRoot::keyUp(const UI::KeyEvent& event)
{
    if (const auto note = qwerty.release(event.keyCode))
    {
        session.noteOff(*note);
        return true;
    }

    return false;
}

void MainRoot::focusLost()
{
    releaseQwertyNotes();
}

void MainRoot::refresh()
{
    clock = secondsNow();

    const auto capabilities = session.getCapabilities();
    applyCapabilities(capabilities);
    prompts.refresh();

    // Transport.
    bottom.setPlaying(session.isPlaying());
    bottom.setPlayEnabled(session.hasModel());
    prompts.setPlaying(session.isPlaying());

    // Meters and timing.
    const auto levels = session.readLevels();
    bottom.meter.setLevels(levels.peakLeft, levels.peakRight);
    bottom.meter.advance();

    const auto metrics = session.getMetrics();
    bottom.timing.update(metrics.frameMilliseconds,
                         metrics.underruns,
                         session.isPlaying(),
                         clock);

    // Notes from every source.
    bottom.piano.refreshHeld();
    bottom.midiInput.setLed(session.getHeldNotes().any());
    bottom.midiInput.setLabel(session.getSelectedMidiSource().name);
    updateOctave();

    // What a bank restore left: a load elsewhere clears the outline.
    if (!session.hasModel() && !activeBank.empty())
        setActiveBank({});

    const auto& status = session.getStatusText();

    if (status != lastSessionStatus)
    {
        lastSessionStatus = status;
        message = status;
    }

    if (const auto text = statusLine(); text != shownStatus)
    {
        shownStatus = text;
        repaint();
    }
}

// A status line under the controls: what the worker is doing, or the last
// thing that went wrong. Upstream has none; its native shell logs.
std::string MainRoot::statusLine() const
{
    auto text = message;

    if (session.getState() == ModelState::Failed)
        text = session.getStateMessage();
    else if (session.getState() == ModelState::Loading)
        text = "Loading " + session.getEngineName() + " model\xE2\x80\xA6";
    else if (!session.hasBackend())
        text = "This build has no model backend";
    else if (session.getState() == ModelState::Unloaded && text.empty())
        text = "Choose a model to start";

    // The model renders 48 kHz and nothing resamples it.
    if (const auto stream = session.getStreamStatus(); stream.running && !stream.rateMatches)
        text = "The output device runs at " + std::to_string(stream.sampleRate)
               + " Hz: set it to 48 kHz in Audio MIDI Setup";

    return text;
}

void MainRoot::paint(UI::Graphics& g)
{
    g.fillAll(Style::background);

    const auto& text = shownStatus;

    if (text.empty())
        return;

    const auto area = UI::Rect {promptPanelWidth + columnPadding,
                                getHeight() - bottomBarHeight - columnPadding + 2.f,
                                getWidth() - promptPanelWidth - columnPadding * 2.f,
                                16.f};
    g.setFont(Style::font(11.f, 500, 0.3f));
    g.setColour(session.getState() == ModelState::Failed ? Style::warning
                                                         : UI::Color::white(0.45f));
    g.drawText(text, area, UI::Justification::Right);
}

void MainRoot::resized()
{
    auto area = getLocalBounds();

    bottom.setBounds(area.removeFromBottom(bottomBarHeight));
    prompts.setBounds(area.removeFromLeft(promptPanelWidth));

    auto column = area.inset(columnPadding);
    global.setBounds(column.removeFromTop(globalHeight));
    column.removeFromTop(columnGap - legendSpace);

    notes.setBounds(column.removeFromLeft(noteControlsWidth));
    column.removeFromLeft(lowerRowGap);
    banks.setBounds(column);

    volumePopup.setBounds(getLocalBounds());
    tooltips.setBounds(getLocalBounds());
}

// ---- MainPanel ----------------------------------------------------------------------

MainPanel::MainPanel(Session& session)
    : root(session)
{
    setTheme(Style::makeTheme());
    setFont(Style::font(13.f, 400));
    setBackgroundColour(Style::background);
    setRootComponent(root);
}
} // namespace MagnetaPlayer
