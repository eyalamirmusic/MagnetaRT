// The key map is Magenta RealTime's MRT2 app's (useKeyboardMidi),
// Copyright Google LLC, Apache License 2.0. See ../NOTICE.

#include "QwertyKeyboard.h"

#include <eacp/Graphics/Graphics/Keyboard.h>

namespace MagnetaPlayer
{
namespace
{
namespace KeyCode = eacp::Graphics::KeyCode;

struct KeyMapping
{
    std::uint16_t keyCode;
    const char* label;
};

// Semitone order: index is the semitone above the base note.
constexpr KeyMapping keys[QwertyKeyboard::keyCount] = {
    {KeyCode::A, "A"},
    {KeyCode::W, "W"},
    {KeyCode::S, "S"},
    {KeyCode::E, "E"},
    {KeyCode::D, "D"},
    {KeyCode::F, "F"},
    {KeyCode::T, "T"},
    {KeyCode::G, "G"},
    {KeyCode::Y, "Y"},
    {KeyCode::H, "H"},
    {KeyCode::U, "U"},
    {KeyCode::J, "J"},
    {KeyCode::K, "K"},
    {KeyCode::O, "O"},
    {KeyCode::L, "L"},
    {KeyCode::P, "P"},
    {KeyCode::Semicolon, ";"},
};
} // namespace

std::optional<int> QwertyKeyboard::slotForKey(std::uint16_t keyCode)
{
    for (auto i = 0; i < keyCount; ++i)
        if (keys[i].keyCode == keyCode)
            return i;

    return std::nullopt;
}

std::optional<int> QwertyKeyboard::semitoneForKey(std::uint16_t keyCode)
{
    return slotForKey(keyCode);
}

std::string QwertyKeyboard::labelForSemitone(int semitones)
{
    if (semitones < 0 || semitones >= keyCount)
        return {};

    return keys[semitones].label;
}

bool QwertyKeyboard::isOctaveDown(std::uint16_t keyCode)
{
    return keyCode == KeyCode::Z;
}

bool QwertyKeyboard::isOctaveUp(std::uint16_t keyCode)
{
    return keyCode == KeyCode::X;
}

std::string QwertyKeyboard::getOctaveLabel() const
{
    return "C" + std::to_string(getBaseNote() / 12 - 1);
}

void QwertyKeyboard::octaveDown()
{
    if (canOctaveDown())
        --octaveOffset;
}

void QwertyKeyboard::octaveUp()
{
    if (canOctaveUp())
        ++octaveOffset;
}

std::optional<int> QwertyKeyboard::press(std::uint16_t keyCode)
{
    const auto slot = slotForKey(keyCode);

    if (!slot || held[(size_t) *slot] >= 0)
        return std::nullopt;

    const auto note = getBaseNote() + *slot;

    if (note < 0 || note > 127)
        return std::nullopt;

    held[(size_t) *slot] = note;
    return note;
}

std::optional<int> QwertyKeyboard::release(std::uint16_t keyCode)
{
    const auto slot = slotForKey(keyCode);

    if (!slot || held[(size_t) *slot] < 0)
        return std::nullopt;

    const auto note = held[(size_t) *slot];
    held[(size_t) *slot] = -1;
    return note;
}
} // namespace MagnetaPlayer
