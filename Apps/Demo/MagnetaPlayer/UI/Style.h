#pragma once

#include <eacp/UI/UI.h>

namespace MagnetaPlayer
{
namespace UI = eacp::UI;

// The MRT2 app's look: the tokens of examples/common/react_ui/styles
// (shared.css, colors.ts, theme.ts) and the MRT2 overrides in
// examples/mrt2/ui/src/index.css, as colours and fonts.
namespace Style
{
UI::Color hex(unsigned rgb, float alpha = 1.f);

// --color-bg of the MRT2 app (its index.css overrides the shared #202124).
inline const UI::Color background = hex(0x1a1a1d);

// The bottom bar, the view switcher's track and the bank cells: GREY_900.
inline const UI::Color grey900 = hex(0x202124);

// The prompt panel's own background.
inline const UI::Color promptPanel = hex(0x16171a);

inline const UI::Color surface = hex(0x2a2b2e);
inline const UI::Color raised = hex(0x36373a);
inline const UI::Color raisedHover = hex(0x424346);
inline const UI::Color buttonHover = hex(0x444649);
inline const UI::Color border = hex(0x36373a);
inline const UI::Color foreground = hex(0xffffff);
inline const UI::Color muted = UI::Color {1.f, 1.f, 1.f, 0.45f};
inline const UI::Color legend = hex(0xa3a3a5);
inline const UI::Color accent = hex(0x1e70e6);
inline const UI::Color mint = hex(0x71fade);
inline const UI::Color knobTrack = hex(0x373737);
inline const UI::Color warning = hex(0xef4444);
inline const UI::Color menuBackground = hex(0x2e2e2e);
inline const UI::Color tooltipBackground = hex(0xeeeeee);
inline const UI::Color tooltipText = hex(0x111111);
inline const UI::Color midiLed = hex(0x4caf50);

// ALL_COLORS, the prompt colours in the order rows take them.
UI::Color promptColour(int colorIndex);
inline constexpr int promptColourCount = 8;

// Google Sans in upstream. Not openly licensed, so the platform's own UI face
// stands in for it (San Francisco on macOS); `weight` is CSS's.
UI::Font font(float pointSize, int weight = 500, float letterSpacing = 0.f);

// The host's theme: what the stock widgets read (a TextEditor's placeholder,
// caret and selection; a popup menu's panel).
UI::Theme makeTheme();

// A popup menu drawn as MagentaDropdown's MUI menu: #2e2e2e, rounded, rows
// 42 points high, the selected one lighter.
UI::PopupMenuStyle menuStyle();
} // namespace Style
} // namespace MagnetaPlayer
