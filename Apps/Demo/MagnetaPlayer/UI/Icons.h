#pragma once

#include "Style.h"

#include <string_view>

namespace MagnetaPlayer
{
// The Material icons the MRT2 app shows (Material Icons and Material Symbols,
// Google, Apache-2.0 - see NOTICE), as their 24x24 SVG path data, drawn as
// eacp paths rather than through an icon font.
enum class Icon
{
    Add,
    AudioFile,
    Casino,
    Check,
    ChevronLeft,
    ChevronRight,
    Close,
    DeleteOutline,
    FolderOpen,
    Info,
    KeyboardArrowDown,
    Pause,
    PlayArrow,
    Refresh,
    Replay,
    Save,
    Upload,
    UploadFile,
    VolumeDown,
    VolumeMute,
    VolumeOff,
    VolumeUp,
    WarningAmber
};

std::string_view getIconPathData(Icon icon);

// `icon` fitted into `area` (its 24-unit square scaled to the smaller side,
// centred), as a path to fill.
eacp::GPUWidgets::Path makeIconPath(Icon icon, const UI::Rect& area);

// A PathShape holding one icon, rebuilt only when the icon or its area
// changes.
class IconShape
{
public:
    explicit IconShape(UI::Component& owner);

    void set(Icon icon, const UI::Rect& area);
    void fill(UI::Graphics& g, const UI::Color& colour) const;

private:
    UI::PathShape shape;
    bool hasIcon = false;
    Icon current = Icon::Add;
    UI::Rect currentArea;
};
} // namespace MagnetaPlayer
