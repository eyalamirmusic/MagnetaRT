#pragma once

#include <random>
#include <string>
#include <vector>

namespace MagnetaPlayer
{
// The MRT2 app's prompt suggestions, PROMPT_SUGGESTIONS followed by
// INSTRUMENT_SUGGESTIONS, in upstream's order. Copied from
// examples/common/react_ui/surface/promptSuggestion.ts of
// magenta-realtime v3.0.0, Copyright 2026 Google LLC, Apache-2.0 (see NOTICE).
const std::vector<std::string>& getAllSuggestions();

// A shuffled copy of the suggestions dealt one at a time, as the MRT2 app
// deals them: the first two seed the starting prompts, the dice button deals
// from the third on, and the deck starts over at the end.
class PromptDeck
{
public:
    explicit PromptDeck(unsigned seed = std::random_device {}());

    // The card at `index` of this deck's order.
    const std::string& at(int index) const;
    int size() const;

    // The next card for the dice button, wrapping at the end.
    const std::string& deal();

    // Any suggestion at random, as a double-click on the surface picks one.
    const std::string& random();

private:
    std::vector<std::string> cards;
    int next = 2;
    std::mt19937 generator;
};
} // namespace MagnetaPlayer
