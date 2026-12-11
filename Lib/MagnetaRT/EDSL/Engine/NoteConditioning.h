#pragma once

#include "FrameTokenSource.h"

#include <atomic>
#include <cstdint>

namespace MRT::EDSL
{
// magentart's MidiNoteTracker: a lock-free latch per pitch, so a note pressed
// and released between two frames is still seen as an onset by one frame.
// noteOn/noteOff from any thread (a MIDI or audio thread among them);
// evaluate() from the inference thread only, exactly once per pitch per frame.
class NoteTracker
{
public:
    enum State : std::uint8_t
    {
        Idle = 0,
        Onset = 1,          // pressed, not yet seen by a frame
        Sustain = 2,        // seen, still held
        OnsetReleased = 3   // released before a frame saw the onset
    };

    // MRT's 128 MIDI pitches and its four drum triggers.
    static constexpr int pitchCount = 128 + 4;

    NoteTracker();

    void noteOn(int pitch) noexcept;
    void noteOff(int pitch) noexcept;

    // The state this frame sees, advancing Onset to Sustain and
    // OnsetReleased to Idle.
    State evaluate(int pitch) noexcept;

    // Every pitch back to Idle. Not concurrently with evaluate().
    void clear() noexcept;

private:
    std::atomic<State> states[pitchCount];
};

// The per-frame piano roll of mlx_engine.cpp's populate_condition_tokens:
//
// - unmaskWidth >= 127 ("Solo"): every pitch is written, off = 7 + 0.
// - otherwise every pitch is masked (6), the pitches within unmaskWidth of a
//   held note are unmasked to off (7 + 0), and the held notes themselves
//   are written.
// - A held note is 7 + 3 in OnsetMode::Mask; in OnsetMode::Unmask 7 + 2 on
//   its onset frame and 7 + 1 after.
// - The drums slot is 7 + 0 ("no drums") when drumless, else masked.
//
// Calls tracker.evaluate() exactly once for each of the 128 pitches.
NoteConditions makeNoteConditions(NoteTracker& tracker, const Generation& generation);

// The conditioning magentart's prefill uses: every note masked, drums as
// drumless says.
NoteConditions makePrefillNoteConditions(bool drumless);
} // namespace MRT::EDSL
