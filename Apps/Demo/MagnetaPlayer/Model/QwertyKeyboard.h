#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>

namespace MagnetaPlayer
{
// Playing notes from the computer keyboard, as the MRT2 app's useQwertyMidi:
// A W S E D F T G Y H U J K O L P ; are the semitones up from the base note
// (C3, MIDI 48, at octave offset 0), Z and X step the octave between -2 and
// +4. Keys are named by eacp's KeyCode, which is the key's place on the
// keyboard rather than the character it types.
class QwertyKeyboard
{
public:
    static constexpr int defaultBaseNote = 48;
    static constexpr int minOctaveOffset = -2;
    static constexpr int maxOctaveOffset = 4;
    static constexpr int keyCount = 17;

    // The semitone a key plays, or nothing for a key that plays none.
    static std::optional<int> semitoneForKey(std::uint16_t keyCode);

    // The label drawn on the on-screen key `semitones` above the base note:
    // "A" for 0, "W" for 1 ... ";" for 16; empty past them.
    static std::string labelForSemitone(int semitones);

    static bool isOctaveDown(std::uint16_t keyCode);
    static bool isOctaveUp(std::uint16_t keyCode);

    int getBaseNote() const { return defaultBaseNote + octaveOffset * 12; }
    int getOctaveOffset() const { return octaveOffset; }

    // "C3" for the base note 48.
    std::string getOctaveLabel() const;

    bool canOctaveDown() const { return octaveOffset > minOctaveOffset; }
    bool canOctaveUp() const { return octaveOffset < maxOctaveOffset; }
    void octaveDown();
    void octaveUp();

    // The note a key press starts, remembered so its release ends that note
    // even if the octave moved in between. Nothing for a key that plays no
    // note, a key already down, or a note outside 0-127.
    std::optional<int> press(std::uint16_t keyCode);

    // The note a release ends, or nothing if the key was not playing one.
    std::optional<int> release(std::uint16_t keyCode);

    // Every note still held, released (focus lost, input switched away).
    template <typename Callback>
    void releaseAll(Callback&& onNoteOff)
    {
        for (auto& note: held)
        {
            if (note >= 0)
                onNoteOff(note);

            note = -1;
        }
    }

private:
    static std::optional<int> slotForKey(std::uint16_t keyCode);

    int octaveOffset = 0;

    // The note each key slot is holding, -1 for none.
    std::array<int, keyCount> held = [] {
        auto none = std::array<int, keyCount> {};
        none.fill(-1);
        return none;
    }();
};
} // namespace MagnetaPlayer
