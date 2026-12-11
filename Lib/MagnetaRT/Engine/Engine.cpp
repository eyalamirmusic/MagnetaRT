#include "Engine.h"

namespace MRT
{
Capabilities Capabilities::all()
{
    auto all = Capabilities {};

    all.textPrompts = true;
    all.multiplePrompts = true;
    all.liveReweighting = true;
    all.audioPrompts = true;
    all.perPromptState = true;

    all.temperature = true;
    all.topK = true;
    all.styleGuidance = true;
    all.noteGuidance = true;
    all.drumGuidance = true;

    all.midiNotes = true;
    all.unmaskWidth = true;
    all.drumless = true;
    all.onsetMode = true;
    all.seedRotation = true;

    all.volume = true;
    all.midiGate = true;
    all.bufferSize = true;

    all.reset = true;
    all.resetToFactory = true;
    all.contextSnapshots = true;
    all.silentPrefill = true;
    all.audioPrefill = true;

    all.frameMetrics = true;

    return all;
}

void Engine::setPrompt(const std::string& text)
{
    setPrompts(makeSinglePrompt(text));
}

PromptState Engine::getPromptState() const
{
    auto anyEncoding = false;
    auto anyReady = false;

    for (auto slot = 0; slot < maxPrompts; ++slot)
    {
        switch (getPromptState(slot))
        {
            case PromptState::Failed:
                return PromptState::Failed;
            case PromptState::Encoding:
                anyEncoding = true;
                break;
            case PromptState::Ready:
                anyReady = true;
                break;
            case PromptState::None:
                break;
        }
    }

    if (anyEncoding)
        return PromptState::Encoding;

    return anyReady ? PromptState::Ready : PromptState::None;
}

void Engine::allNotesOff() noexcept
{
    for (auto note = 0; note < midiNoteCount; ++note)
        noteOff(note);
}
} // namespace MRT
