#include "NoteConditioning.h"

#include <algorithm>

namespace MRT::EDSL
{
namespace
{
// mlx_engine.h's kNumReservedTokens: raw conditioning token + 7; 6 is masked.
constexpr std::int32_t reserved = 7;
constexpr std::int32_t masked = reserved - 1;
constexpr int pianoPitches = 128;
constexpr int drumsSlot = pianoPitches;

// mlx_engine.cpp's calculate_token.
std::int32_t noteToken(NoteTracker::State state, OnsetMode mode)
{
    if (state == NoteTracker::Idle)
        return 0;

    if (mode == OnsetMode::Unmask)
    {
        const auto onset = state == NoteTracker::Onset || state == NoteTracker::OnsetReleased;
        return onset ? 2 : 1;
    }

    return 3;
}
} // namespace

NoteConditions maskedNoteConditions()
{
    auto conditions = NoteConditions {};
    conditions.fill(masked);
    return conditions;
}

NoteTracker::NoteTracker()
{
    clear();
}

void NoteTracker::noteOn(int pitch) noexcept
{
    if (pitch >= 0 && pitch < pitchCount)
        states[pitch].store(Onset, std::memory_order_relaxed);
}

void NoteTracker::noteOff(int pitch) noexcept
{
    if (pitch < 0 || pitch >= pitchCount)
        return;

    auto expected = states[pitch].load(std::memory_order_relaxed);

    while (true)
    {
        auto desired = expected;

        if (expected == Onset)
            desired = OnsetReleased;
        else if (expected == Sustain)
            desired = Idle;
        else
            break;

        if (states[pitch].compare_exchange_weak(expected, desired, std::memory_order_relaxed))
            break;
    }
}

NoteTracker::State NoteTracker::evaluate(int pitch) noexcept
{
    auto expected = states[pitch].load(std::memory_order_relaxed);

    while (true)
    {
        auto desired = expected;

        if (expected == Onset)
            desired = Sustain;
        else if (expected == OnsetReleased)
            desired = Idle;

        if (desired == expected)
            break;

        if (states[pitch].compare_exchange_weak(expected, desired, std::memory_order_relaxed))
            break;
    }

    return expected;
}

void NoteTracker::clear() noexcept
{
    for (auto& state: states)
        state.store(Idle, std::memory_order_relaxed);
}

NoteConditions makeNoteConditions(NoteTracker& tracker, const Generation& generation)
{
    auto conditions = NoteConditions {};
    const auto width = generation.unmaskWidth;
    const auto mode = generation.onsetMode;

    if (width >= 127)
    {
        for (auto pitch = 0; pitch < pianoPitches; ++pitch)
            conditions[(size_t) pitch] = reserved + noteToken(tracker.evaluate(pitch), mode);
    }
    else
    {
        NoteTracker::State states[pianoPitches];
        int active[pianoPitches];
        auto activeCount = 0;

        for (auto pitch = 0; pitch < pianoPitches; ++pitch)
        {
            conditions[(size_t) pitch] = masked;
            states[pitch] = tracker.evaluate(pitch);

            if (states[pitch] != NoteTracker::Idle)
                active[activeCount++] = pitch;
        }

        for (auto k = 0; k < activeCount; ++k)
        {
            const auto first = std::max(0, active[k] - width);
            const auto last = std::min(pianoPitches, active[k] + width + 1);

            for (auto pitch = first; pitch < last; ++pitch)
                conditions[(size_t) pitch] = reserved;
        }

        for (auto k = 0; k < activeCount; ++k)
        {
            const auto pitch = active[k];
            conditions[(size_t) pitch] = reserved + noteToken(states[pitch], mode);
        }
    }

    conditions[drumsSlot] = generation.drumless ? reserved : masked;
    return conditions;
}

NoteConditions makePrefillNoteConditions(bool drumless)
{
    auto conditions = maskedNoteConditions();
    conditions[drumsSlot] = drumless ? reserved : masked;
    return conditions;
}
} // namespace MRT::EDSL
