#include "Icons.h"

#include <eacp/SVG/SVGPathParser.h>

#include <algorithm>
#include <string>

namespace MagnetaPlayer
{
// Path data of Google's Material Icons (baseline and outlined sets), on their
// 24x24 grid. Copyright Google LLC, Apache License 2.0.
std::string_view getIconPathData(Icon icon)
{
    switch (icon)
    {
        case Icon::Add:
            return "M19 13h-6v6h-2v-6H5v-2h6V5h2v6h6v2z";
        case Icon::AudioFile:
            return "M14 2H6c-1.1 0-1.99.9-1.99 2L4 20c0 1.1.89 2 1.99 2H18c1.1 0 "
                   "2-.9 2-2V8l-6-6zm2 11h-3v3.75c0 1.24-1.01 2.25-2.25 2.25S8.5 "
                   "17.99 8.5 16.75s1.01-2.25 2.25-2.25c.46 0 .89.14 1.25.38V11h4v2"
                   "zm-3-4V3.5L18.5 9H13z";
        case Icon::Casino:
            return "M19 3H5c-1.1 0-2 .9-2 2v14c0 1.1.9 2 2 2h14c1.1 0 2-.9 2-2V5c0"
                   "-1.1-.9-2-2-2zm0 16H5V5h14v14zM7.5 18c.83 0 1.5-.67 1.5-1.5S8.33"
                   " 15 7.5 15 6 15.67 6 16.5 6.67 18 7.5 18zm0-9C8.33 9 9 8.33 9 "
                   "7.5S8.33 6 7.5 6 6 6.67 6 7.5 6.67 9 7.5 9zm4.5 4.5c.83 0 1.5-"
                   ".67 1.5-1.5s-.67-1.5-1.5-1.5-1.5.67-1.5 1.5.67 1.5 1.5 1.5zm4.5"
                   " 4.5c.83 0 1.5-.67 1.5-1.5s-.67-1.5-1.5-1.5-1.5.67-1.5 1.5.67 "
                   "1.5 1.5 1.5zm0-9c.83 0 1.5-.67 1.5-1.5S17.33 6 16.5 6 15 6.67 "
                   "15 7.5s.67 1.5 1.5 1.5z";
        case Icon::Check:
            return "M9 16.17L4.83 12l-1.42 1.41L9 19 21 7l-1.41-1.41z";
        case Icon::ChevronLeft:
            return "M15.41 7.41L14 6l-6 6 6 6 1.41-1.41L10.83 12z";
        case Icon::ChevronRight:
            return "M10 6L8.59 7.41 13.17 12l-4.58 4.59L10 18l6-6z";
        case Icon::Close:
            return "M19 6.41L17.59 5 12 10.59 6.41 5 5 6.41 10.59 12 5 17.59 6.41 "
                   "19 12 13.41 17.59 19 19 17.59 13.41 12z";
        case Icon::DeleteOutline:
            return "M6 19c0 1.1.9 2 2 2h8c1.1 0 2-.9 2-2V7H6v12zM8 9h8v10H8V9zm7.5"
                   "-5l-1-1h-5l-1 1H5v2h14V4h-3.5z";
        case Icon::FolderOpen:
            return "M20 6h-8l-2-2H4c-1.1 0-1.99.9-1.99 2L2 18c0 1.1.9 2 2 2h16c1.1"
                   " 0 2-.9 2-2V8c0-1.1-.9-2-2-2zm0 12H4V8h16v10z";
        case Icon::Info:
            return "M11 7h2v2h-2zm0 4h2v6h-2zm1-9C6.48 2 2 6.48 2 12s4.48 10 10 10"
                   " 10-4.48 10-10S17.52 2 12 2zm0 18c-4.41 0-8-3.59-8-8s3.59-8 8-"
                   "8 8 3.59 8 8-3.59 8-8 8z";
        case Icon::KeyboardArrowDown:
            return "M7.41 8.59L12 13.17l4.59-4.58L18 10l-6 6-6-6 1.41-1.41z";
        case Icon::Pause:
            return "M6 19h4V5H6v14zm8-14v14h4V5h-4z";
        case Icon::PlayArrow:
            return "M8 5v14l11-7z";
        case Icon::Refresh:
            return "M17.65 6.35C16.2 4.9 14.21 4 12 4c-4.42 0-7.99 3.58-7.99 8s3.57"
                   " 8 7.99 8c3.73 0 6.84-2.55 7.73-6h-2.08c-.82 2.33-3.04 4-5.65 "
                   "4-3.31 0-6-2.69-6-6s2.69-6 6-6c1.66 0 3.14.69 4.22 1.78L13 11h7"
                   "V4l-2.35 2.35z";
        case Icon::Replay:
            return "M12 5V1L7 6l5 5V7c3.31 0 6 2.69 6 6s-2.69 6-6 6-6-2.69-6-6H4c0"
                   " 4.42 3.58 8 8 8s8-3.58 8-8-3.58-8-8-8z";
        case Icon::Save:
            return "M17 3H5c-1.11 0-2 .9-2 2v14c0 1.1.89 2 2 2h14c1.1 0 2-.9 2-2V7"
                   "l-4-4zm2 16H5V5h11.17L19 7.83V19zm-7-7c-1.66 0-3 1.34-3 3s1.34 "
                   "3 3 3 3-1.34 3-3-1.34-3-3-3zM6 6h9v4H6z";
        case Icon::Upload:
            return "M5 20h14v-2H5v2zm0-10h4v6h6v-6h4l-7-7-7 7z";
        case Icon::UploadFile:
            return "M14 2H6c-1.1 0-1.99.9-1.99 2L4 20c0 1.1.89 2 1.99 2H18c1.1 0 "
                   "2-.9 2-2V8l-6-6zm4 18H6V4h7v5h5v11zM8 15.01l1.41 1.41L11 14.84"
                   "V19h2v-4.16l1.59 1.59L16 15.01 12.01 11 8 15.01z";
        case Icon::VolumeDown:
            return "M18.5 12c0-1.77-1.02-3.29-2.5-4.03v8.05c1.48-.73 2.5-2.25 2.5-"
                   "4.02zM5 9v6h4l5 5V4L9 9H5z";
        case Icon::VolumeMute:
            return "M7 9v6h4l5 5V4l-5 5H7z";
        case Icon::VolumeOff:
            return "M16.5 12c0-1.77-1.02-3.29-2.5-4.03v2.21l2.45 2.45c.03-.2.05-.41"
                   ".05-.63zm2.5 0c0 .94-.2 1.82-.54 2.64l1.51 1.51C20.63 14.91 21 "
                   "13.5 21 12c0-4.28-2.99-7.86-7-8.77v2.06c2.89.86 5 3.54 5 6.71z"
                   "M4.27 3L3 4.27 7.73 9H3v6h4l5 5v-6.73l4.25 4.25c-.67.52-1.42.93"
                   "-2.25 1.18v2.06c1.38-.31 2.63-.95 3.69-1.81L19.73 21 21 19.73l-"
                   "9-9L4.27 3zM12 4L9.91 6.09 12 8.18V4z";
        case Icon::VolumeUp:
            return "M3 9v6h4l5 5V4L7 9H3zm13.5 3c0-1.77-1.02-3.29-2.5-4.03v8.05c1.48"
                   "-.73 2.5-2.25 2.5-4.02zM14 3.23v2.06c2.89.86 5 3.54 5 6.71s-2.11"
                   " 5.85-5 6.71v2.06c4.01-.91 7-4.49 7-8.77s-2.99-7.86-7-8.77z";
        case Icon::WarningAmber:
            return "M12 5.99L19.53 19H4.47L12 5.99M12 2L1 21h22L12 2zm1 14h-2v2h2v-"
                   "2zm0-6h-2v4h2v-4z";
    }

    return {};
}

eacp::GPUWidgets::Path makeIconPath(Icon icon, const UI::Rect& area)
{
    const auto side = std::min(area.w, area.h);
    const auto scale = side / 24.f;

    auto path = eacp::GPUWidgets::Path {};

    // Flattened at the authored size, so the tolerance is the drawn one
    // divided by the scale (see Path::transformed).
    path.setFlatness(0.15f / std::max(scale, 0.01f));
    eacp::SVG::parseSVGPathInto(std::string {getIconPathData(icon)}, path);

    const auto x = area.x + (area.w - side) * 0.5f;
    const auto y = area.y + (area.h - side) * 0.5f;

    using eacp::GPUWidgets::AffineTransform;

    return path.transformed(AffineTransform::scaling(scale, scale)
                                .then(AffineTransform::translation(x, y)));
}

IconShape::IconShape(UI::Component& owner)
    : shape(owner)
{
}

void IconShape::set(Icon icon, const UI::Rect& area)
{
    if (hasIcon && icon == current && UI::sameRect(area, currentArea))
        return;

    hasIcon = true;
    current = icon;
    currentArea = area;
    shape.setPath(makeIconPath(icon, area));
}

void IconShape::fill(UI::Graphics& g, const UI::Color& colour) const
{
    if (!hasIcon)
        return;

    g.setColour(colour);
    g.fillPath(shape);
}
} // namespace MagnetaPlayer
