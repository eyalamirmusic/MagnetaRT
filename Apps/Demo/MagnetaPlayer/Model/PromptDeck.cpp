#include "PromptDeck.h"

#include <algorithm>

namespace MagnetaPlayer
{
// Copyright 2026 Google LLC. Licensed under the Apache License, Version 2.0.
// From magenta-realtime v3.0.0, examples/common/react_ui/surface/
// promptSuggestion.ts (PROMPT_SUGGESTIONS, then INSTRUMENT_SUGGESTIONS).
const std::vector<std::string>& getAllSuggestions()
{
    static const auto suggestions = std::vector<std::string> {
        // PROMPT_SUGGESTIONS
        "Dreamy Ambient Pads",
        "Jazz Piano Trio",
        "Electro Synthpop",
        "Chiptune",
        "Synthwave",
        "Jazz Guitar",
        "Saturated Gamelan Choir",
        "Flamenco Nylon Guitar Rasgueado",
        "Reggae Rhythm Guitar",
        "Synthpop Groove Club Mix",
        "Fast Swing Jazz Clarinet and Guitar",
        "Afrobeat Band with Horns and Complex Drums",
        "French House Disco Loops Filter Sweeps",
        "Country Banjo Picking",
        "R&B Smooth Keys",
        "Soft Rock",
        "Cyberpunk Synthwave Mariachi Horns",
        "Trap Beat with Sampled Funk",
        "UK Post-Dubstep String Quartet",
        "African Kalimba",
        "Lo-fi Hip Hop Beat",
        "Smooth Bossa Nova",
        "West African Kora Polyrhythms",
        "Danceable Latin Jazz Salsa with Trombone",
        "Celtic Fiddle Jig",
        "Acoustic Folk Guitar",
        "Church Organ",
        "Surf Rock Guitar",
        "Cavernous Endless Reverb Electric Guitar Swells",
        "Japanese Koto",
        "Gritty Garage Rock",
        "Indian Classical Sitar and Tabla Raga",
        "Middle Eastern Oud and Darbuka Groove",
        "Ambient IDM Glitch Beats",
        "Euphoric Washed-Out Noise Pop Fuzz",
        "Andean Pan Flute Mountain Melody",
        "Balinese Gamelan Metallic Percussion",
        "Dark Cinematic Soundtrack",
        "Brazilian Samba Batucada Percussion Ensemble",
        // INSTRUMENT_SUGGESTIONS
        "Heavily Digitally Distorted Harp Shimmer",
        "Warm Vinyl Crackle Dusty Organ Chords",
        "Supersaw Complextro Chords",
        "Melodramatic Tremolo Mandolin",
        "Trance Arpeggiated Synth",
        "Baroque Cello Meets 90s Trance Euphoria",
        "Polka Accordion",
        "Dubstep Wobble Bass Synth",
        "Medieval Rain",
        "Granular Synthesis Frozen Vocal Textures",
        "Slow Pad Sweeps Up",
        "Cinematic Orchestral Hits",
        "Violin Chamber Ensemble",
        "Fanfare French Horn",
        "Retro Synthwave Analog Lead",
        "Ambient Pad Synthesizer",
        "Bowed Vibraphone Sustained Metallic Ringing",
        "Classical Cello",
        "Delicate Vintage Music Box",
        "Bluegrass Picked Banjo",
        "Gentle Microtonal Flutes",
        "Latin Mallet Marimba",
        "Fingerpicked Acoustic Guitar",
        "Chinese Guzheng",
        "Euphoric Washed-Out Noise Pop Fuzz",
        "Cavernous Endless Reverb Electric Guitar Swells",
        "Orchestral Sustained Oboe",
        "Nylon String Classical Guitar",
    };

    return suggestions;
}

PromptDeck::PromptDeck(unsigned seed)
    : cards(getAllSuggestions())
    , generator(seed)
{
    std::shuffle(cards.begin(), cards.end(), generator);
}

const std::string& PromptDeck::at(int index) const
{
    return cards[(size_t) index % cards.size()];
}

int PromptDeck::size() const
{
    return (int) cards.size();
}

const std::string& PromptDeck::deal()
{
    if (next >= size())
        next = 0;

    return cards[(size_t) next++];
}

const std::string& PromptDeck::random()
{
    auto pick = std::uniform_int_distribution<int> {0, size() - 1};
    return getAllSuggestions()[(size_t) pick(generator)];
}
} // namespace MagnetaPlayer
