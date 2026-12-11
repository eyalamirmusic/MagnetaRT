#include "Model/AudioFile.h"
#include "Model/PromptDeck.h"
#include "Model/QwertyKeyboard.h"
#include "Model/SurfaceWeights.h"

#include <MagnetaRT/Engine/Parameters.h>
#include <NanoTest/NanoTest.h>

#include <eacp/Graphics/Graphics/Keyboard.h>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <numeric>

using namespace nano;
using namespace MagnetaPlayer;

namespace
{
namespace fs = std::filesystem;
namespace KeyCode = eacp::Graphics::KeyCode;

bool near(float a, float b, float tolerance = 1e-4f)
{
    return std::abs(a - b) <= tolerance;
}

template <typename T>
void writeLittleEndian(std::ofstream& out, T value)
{
    for (auto i = 0u; i < sizeof(T); ++i)
        out.put((char) ((std::uint64_t) value >> (8 * i) & 0xff));
}

// A 16-bit PCM WAV of `frames` frames of a constant per channel.
void writeWav(const fs::path& path, int sampleRate, int channels, int frames)
{
    auto out = std::ofstream {path, std::ios::binary};
    const auto dataBytes = (std::uint32_t) (frames * channels * 2);

    out.write("RIFF", 4);
    writeLittleEndian<std::uint32_t>(out, 36 + dataBytes);
    out.write("WAVEfmt ", 8);
    writeLittleEndian<std::uint32_t>(out, 16);
    writeLittleEndian<std::uint16_t>(out, 1);
    writeLittleEndian<std::uint16_t>(out, (std::uint16_t) channels);
    writeLittleEndian<std::uint32_t>(out, (std::uint32_t) sampleRate);
    writeLittleEndian<std::uint32_t>(out, (std::uint32_t) (sampleRate * channels * 2));
    writeLittleEndian<std::uint16_t>(out, (std::uint16_t) (channels * 2));
    writeLittleEndian<std::uint16_t>(out, 16);
    out.write("data", 4);
    writeLittleEndian<std::uint32_t>(out, dataBytes);

    for (auto frame = 0; frame < frames; ++frame)
        for (auto channel = 0; channel < channels; ++channel)
            writeLittleEndian<std::int16_t>(out, channel == 0 ? 16384 : -16384);
}

struct ScratchFolder
{
    ScratchFolder() { fs::create_directories(root); }
    ~ScratchFolder() { fs::remove_all(root); }

    fs::path root = fs::temp_directory_path() / "MagnetaRT-PlayerModelTests";
};
} // namespace

// ---- PromptDeck ---------------------------------------------------------------

auto tDeckDealsAfterTheOpeningPair = test("PromptDeck/dealsAfterTheOpeningPair") = []
{
    auto deck = PromptDeck {1};

    check(deck.size() == (int) getAllSuggestions().size());
    check(deck.size() > 10);

    // The app opens with the first two; the dice deals from the third.
    check(deck.deal() == deck.at(2));
    check(deck.deal() == deck.at(3));
};

auto tDeckWraps = test("PromptDeck/wraps") = []
{
    auto deck = PromptDeck {1};

    for (auto i = 2; i < deck.size(); ++i)
        deck.deal();

    check(deck.deal() == deck.at(0));
};

// ---- SurfaceWeights -------------------------------------------------------------

auto tWeightsSumToOne = test("SurfaceWeights/sumToOne") = []
{
    const auto weights =
        calculateSurfaceWeights({50.f, 50.f}, {{0.f, 0.f}, {100.f, 0.f}, {30.f, 90.f}});

    check(weights.size() == 3);
    check(near(std::accumulate(weights.begin(), weights.end(), 0.f), 1.f));
};

auto tWeightsFavourTheNearest = test("SurfaceWeights/favourTheNearest") = []
{
    const auto weights = calculateSurfaceWeights({10.f, 0.f}, {{0.f, 0.f}, {100.f, 0.f}});

    check(weights[0] > weights[1]);

    // Inverse square: 10 away against 90 away is 81 to 1.
    check(near(weights[0] / weights[1], 81.f, 0.01f));
};

auto tWeightsOnANode = test("SurfaceWeights/onANode") = []
{
    const auto weights =
        calculateSurfaceWeights({100.2f, 0.f}, {{0.f, 0.f}, {100.f, 0.f}});

    check(weights[0] == 0.f);
    check(weights[1] == 1.f);
};

auto tWeightsEqualDistances = test("SurfaceWeights/equalDistances") = []
{
    const auto weights = calculateSurfaceWeights({50.f, 50.f}, {{0.f, 50.f}, {100.f, 50.f}});

    check(near(weights[0], 0.5f));
    check(near(weights[1], 0.5f));
    check(calculateSurfaceWeights({0.f, 0.f}, {}).empty());
};

// ---- QwertyKeyboard -------------------------------------------------------------

auto tQwertyMap = test("QwertyKeyboard/map") = []
{
    check(QwertyKeyboard::semitoneForKey(KeyCode::A) == 0);
    check(QwertyKeyboard::semitoneForKey(KeyCode::W) == 1);
    check(QwertyKeyboard::semitoneForKey(KeyCode::K) == 12);
    check(QwertyKeyboard::semitoneForKey(KeyCode::Semicolon) == 16);
    check(!QwertyKeyboard::semitoneForKey(KeyCode::Q).has_value());

    check(QwertyKeyboard::labelForSemitone(0) == "A");
    check(QwertyKeyboard::labelForSemitone(16) == ";");
    check(QwertyKeyboard::labelForSemitone(17).empty());
    check(QwertyKeyboard::labelForSemitone(-1).empty());
};

auto tQwertyOctaves = test("QwertyKeyboard/octaves") = []
{
    auto keyboard = QwertyKeyboard {};

    check(keyboard.getBaseNote() == 48);
    check(keyboard.getOctaveLabel() == "C3");

    for (auto i = 0; i < 10; ++i)
        keyboard.octaveDown();

    check(keyboard.getBaseNote() == 24);
    check(!keyboard.canOctaveDown());

    for (auto i = 0; i < 10; ++i)
        keyboard.octaveUp();

    check(keyboard.getBaseNote() == 96);
    check(keyboard.getOctaveLabel() == "C7");
    check(!keyboard.canOctaveUp());
};

auto tQwertyReleasesWhatItPressed = test("QwertyKeyboard/releasesWhatItPressed") = []
{
    auto keyboard = QwertyKeyboard {};

    check(keyboard.press(KeyCode::A) == 48);

    // Held: a second press is the key repeating, not a new note.
    check(!keyboard.press(KeyCode::A).has_value());

    // An octave change while held still releases the note that sounded.
    keyboard.octaveUp();
    check(keyboard.release(KeyCode::A) == 48);
    check(!keyboard.release(KeyCode::A).has_value());

    keyboard.press(KeyCode::S);
    keyboard.press(KeyCode::D);

    auto released = 0;
    keyboard.releaseAll([&](int) { ++released; });
    check(released == 2);
};

// ---- AudioFile ------------------------------------------------------------------

auto tDecodePromptResamplesToMono = test("AudioFile/decodePromptResamplesToMono") = []
{
    auto scratch = ScratchFolder {};
    const auto path = scratch.root / "stereo.wav";

    // One second of stereo at 44.1 kHz, left +0.5 and right -0.5.
    writeWav(path, 44100, 2, 44100);

    const auto decoded = decodeAudioPrompt(path.string());

    check(decoded.ok());
    check(decoded.channels == 1);
    check(std::abs(decoded.frames - MRT::audioPromptSampleRate) <= 2);
    check(decoded.samples.size() == (size_t) decoded.frames);

    // Mixed down, the two channels cancel.
    check(near(decoded.samples[(size_t) decoded.frames / 2], 0.f, 1e-3f));
};

auto tDecodePromptCapsTheLength = test("AudioFile/decodePromptCapsTheLength") = []
{
    auto scratch = ScratchFolder {};
    const auto path = scratch.root / "long.wav";

    writeWav(path, 16000, 1, 16000 * 12);

    const auto decoded = decodeAudioPrompt(path.string());

    check(decoded.ok());
    check(decoded.frames == MRT::audioPromptMaxSamples);
    check(near(decoded.samples.front(), 0.5f, 1e-3f));
};

auto tDecodePrefillIsStereo = test("AudioFile/decodePrefillIsStereo") = []
{
    auto scratch = ScratchFolder {};
    const auto path = scratch.root / "mono.wav";

    writeWav(path, 48000, 1, 4800);

    const auto decoded = decodePrefillAudio(path.string());

    check(decoded.ok());
    check(decoded.channels == 2);
    check(decoded.frames == 4800);
    check(decoded.samples.size() == 9600);
};

auto tDecodeMissingFile = test("AudioFile/missingFile") = []
{
    const auto decoded = decodeAudioPrompt("/nonexistent/clip.wav");

    check(!decoded.ok());
    check(!decoded.error.empty());
    check(fileNameOf("/some/folder/clip.wav") == "clip.wav");
};
