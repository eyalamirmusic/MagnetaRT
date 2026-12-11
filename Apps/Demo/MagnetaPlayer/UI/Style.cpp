#include "Style.h"

#include <array>

namespace MagnetaPlayer::Style
{
UI::Color hex(unsigned rgb, float alpha)
{
    return UI::Color::fromRGB(rgb, alpha);
}

UI::Color promptColour(int colorIndex)
{
    // LIGHT_BLUE, ROSE, YELLOW, TEAL, LAVENDER, PERIWINKLE, PINK, SKY_BLUE.
    static const auto colours = std::array<UI::Color, promptColourCount> {
        hex(0x7fb2ff),
        hex(0xff4c8d),
        hex(0xffc23c),
        hex(0x84f3ed),
        hex(0xae5cff),
        hex(0x7c89ff),
        hex(0xff70f9),
        hex(0x81d5fa),
    };

    const auto index = ((colorIndex % promptColourCount) + promptColourCount)
                       % promptColourCount;
    return colours[(size_t) index];
}

UI::Font font(float pointSize, int weight, float letterSpacing)
{
    auto result = UI::Font {};
    result.family = UI::defaultUIFontFamily();
    result.pointSize = pointSize;
    // Weights are upstream's CSS ones, for Google Sans. The system face runs
    // heavier at the same number, so medium text is set a step lighter to
    // keep the page's grey-on-grey balance.
    result.weight = weight == 500 ? 400 : weight;
    result.letterSpacing = letterSpacing;
    return result;
}

UI::Theme makeTheme()
{
    auto theme = UI::Theme {};

    theme.set(UI::ThemeKeys::background, background);
    theme.set(UI::ThemeKeys::panel, menuBackground);
    theme.set(UI::ThemeKeys::outline, UI::Color {1.f, 1.f, 1.f, 0.f});
    theme.set(UI::ThemeKeys::text, foreground);
    theme.set(UI::ThemeKeys::dimText, muted);
    theme.set(UI::ThemeKeys::accent, accent);
    theme.set(UI::ThemeKeys::accentDim, UI::Color {1.f, 1.f, 1.f, 0.08f});
    theme.set(UI::ThemeKeys::accentText, foreground);
    theme.set(UI::ThemeKeys::hover, UI::Color {1.f, 1.f, 1.f, 0.08f});
    theme.set(UI::ThemeKeys::pressed, UI::Color {1.f, 1.f, 1.f, 0.15f});
    theme.set(UI::ThemeKeys::font, font(13.f, 400));

    return theme;
}

UI::PopupMenuStyle menuStyle()
{
    auto style = UI::PopupMenuStyle {};

    style.background = menuBackground;
    style.outline = UI::Color {0.f, 0.f, 0.f, 0.f};
    style.text = hex(0xf3f4f6);
    style.disabledText = hex(0xf3f4f6, 0.5f);
    style.highlight = UI::Color {1.f, 1.f, 1.f, 0.08f};
    style.highlightedText = hex(0xf3f4f6);
    style.separator = UI::Color {1.f, 1.f, 1.f, 0.08f};
    style.tick = mint;
    style.headerText = muted;
    style.arrow = muted;
    style.font = font(13.f, 400);
    style.itemHeight = 42.f;
    style.padding = 0.f;
    style.cornerRadius = 8.f;
    style.outlineThickness = 0.f;
    style.highlightCornerRadius = 0.f;
    style.textInset = 16.f;
    style.tickWidth = 18.f;

    return style;
}
} // namespace MagnetaPlayer::Style
