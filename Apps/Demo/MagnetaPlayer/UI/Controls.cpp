#include "Controls.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <numbers>
#include <sstream>

namespace MagnetaPlayer
{
namespace
{
constexpr auto pi = std::numbers::pi_v<float>;

TooltipLayer* tooltipLayer = nullptr;

UI::Rect rootBoundsOf(const UI::Component& component)
{
    const auto origin = component.localPointToRoot({0.f, 0.f});
    return {origin.x, origin.y, component.getWidth(), component.getHeight()};
}

UI::Rect rootBoundsOf(const UI::Component& component, const UI::Rect& local)
{
    const auto origin = component.localPointToRoot({local.x, local.y});
    return {origin.x, origin.y, local.w, local.h};
}

float snapped(float value, float minimum, float maximum, float step)
{
    if (step > 0.f)
        value = minimum + std::round((value - minimum) / step) * step;

    return std::clamp(value, minimum, maximum);
}

void drawSliderThumb(UI::Graphics& g, UI::Point centre, float radius, float alpha)
{
    const auto box = UI::Rect {centre.x - radius, centre.y - radius, radius * 2.f,
                               radius * 2.f};

    g.setColour(UI::Color {0.f, 0.f, 0.f, 0.3f * alpha});
    g.drawShadow({box, radius, {0.f, 1.f}, 3.f});

    g.setColour(UI::Color::white(alpha));
    g.fillRoundedRect(box, radius);
}

// A rounded-cap arc as a stroke, angles clockwise from 12 o'clock in degrees.
eacp::GPUWidgets::Path arcPath(UI::Point centre,
                               float radius,
                               float fromDegrees,
                               float toDegrees)
{
    auto path = eacp::GPUWidgets::Path {};
    path.setFlatness(0.1f);
    path.addCentredArc(centre.x,
                       centre.y,
                       radius,
                       radius,
                       0.f,
                       fromDegrees * pi / 180.f,
                       toDegrees * pi / 180.f,
                       true);
    return path;
}

eacp::GPUWidgets::StrokeStyle roundStroke(float width)
{
    auto style = eacp::GPUWidgets::StrokeStyle {};
    style.width = width;
    style.cap = eacp::GPUWidgets::LineCap::Round;
    style.join = eacp::GPUWidgets::LineJoin::Round;
    return style;
}

std::string formatStepped(float value, float step)
{
    if (step >= 1.f)
        return std::to_string((int) std::lround(value));

    const auto decimals = std::max(0, (int) -std::floor(std::log10(step)));
    auto stream = std::ostringstream {};
    stream.setf(std::ios::fixed);
    stream.precision(decimals);
    stream << value;
    return stream.str();
}

constexpr auto infoSize = 13.f;
constexpr auto infoOpacity = 0.3f;
} // namespace

// ---- Control ----------------------------------------------------------------

Control::Control()
{
    setInterceptsMouseClicks(true);
}

void Control::setEnabled(bool shouldBeEnabled)
{
    if (enabled == shouldBeEnabled)
        return;

    enabled = shouldBeEnabled;
    repaint();
}

void Control::setTooltip(std::string text)
{
    tooltip = std::move(text);
}

void Control::mouseEnter(const UI::MouseEvent&)
{
    if (!tooltip.empty())
        if (auto* layer = TooltipLayer::get())
            layer->show(tooltip, rootBoundsOf(*this));
}

void Control::mouseExit(const UI::MouseEvent&)
{
    if (auto* layer = TooltipLayer::get())
        layer->hide();
}

UI::Color Control::faded(const UI::Color& colour) const
{
    return colour.withAlpha(colour.a * alpha());
}

// ---- TooltipLayer ------------------------------------------------------------

TooltipLayer::TooltipLayer()
{
    tooltipLayer = this;
    setPaintingIsUnclipped(true);
}

TooltipLayer::~TooltipLayer()
{
    if (tooltipLayer == this)
        tooltipLayer = nullptr;
}

TooltipLayer* TooltipLayer::get()
{
    return tooltipLayer;
}

void TooltipLayer::show(const std::string& textToShow, const UI::Rect& anchorToUse)
{
    text = textToShow;
    anchor = anchorToUse;
    waited = 0.0;
    pending = true;

    if (showing)
    {
        showing = false;
        repaint();
    }

    startAnimating();
}

void TooltipLayer::hide()
{
    pending = false;
    stopAnimating();

    if (showing)
    {
        showing = false;
        repaint();
    }
}

bool TooltipLayer::advanceAnimation(double seconds)
{
    waited += seconds;

    if (!pending || waited < 0.35)
        return pending;

    pending = false;
    showing = true;
    toFront();
    repaint();
    return false;
}

std::vector<std::string> TooltipLayer::wrap(const std::string& toWrap, float width) const
{
    auto lines = std::vector<std::string> {};
    auto words = std::istringstream {toWrap};
    auto word = std::string {};
    auto line = std::string {};
    const auto face = Style::font(12.f, 400);

    while (words >> word)
    {
        const auto candidate = line.empty() ? word : line + " " + word;

        if (!line.empty() && measureText(candidate, face) > width)
        {
            lines.push_back(line);
            line = word;
        }
        else
            line = candidate;
    }

    if (!line.empty())
        lines.push_back(line);

    return lines;
}

void TooltipLayer::paint(UI::Graphics& g)
{
    if (!showing || text.empty())
        return;

    constexpr auto maxTextWidth = 276.f;
    constexpr auto lineHeight = 18.f;
    constexpr auto padX = 12.f;
    constexpr auto padY = 10.f;
    constexpr auto edge = 12.f;
    constexpr auto arrow = 6.f;

    const auto face = Style::font(12.f, 400);
    const auto lines = wrap(text, maxTextWidth);

    auto textWidth = 0.f;
    for (const auto& line: lines)
        textWidth = std::max(textWidth, measureText(line, face));

    const auto w = textWidth + padX * 2.f;
    const auto h = (float) lines.size() * lineHeight + padY * 2.f;
    const auto bounds = getLocalBounds();

    auto above = anchor.y - h - arrow - 2.f >= edge;
    auto y = above ? anchor.y - h - arrow - 2.f : anchor.bottom() + arrow + 2.f;
    auto x = std::clamp(anchor.x + anchor.w * 0.5f - w * 0.5f,
                        edge,
                        std::max(edge, bounds.w - edge - w));

    const auto box = UI::Rect {x, y, w, h};

    g.setColour(UI::Color {0.f, 0.f, 0.f, 0.25f});
    g.drawShadow({box, 8.f, {0.f, 10.f}, 15.f, -3.f});

    g.setColour(Style::tooltipBackground);
    g.fillRoundedRect(box, 8.f);

    // The arrow: a small square turned on its corner would need a rotation,
    // so a stack of narrowing bars stands in for the triangle.
    const auto tipX = std::clamp(anchor.x + anchor.w * 0.5f, x + 10.f, x + w - 10.f);

    for (auto i = 0; i < (int) arrow; ++i)
    {
        const auto half = arrow - (float) i;
        const auto rowY = above ? box.bottom() + (float) i : box.y - (float) i - 1.f;
        g.fillRect({tipX - half, rowY, half * 2.f, 1.f});
    }

    g.setFont(face);
    g.setColour(Style::tooltipText);

    for (auto i = 0u; i < lines.size(); ++i)
        g.drawText(lines[i],
                   {x + padX, y + padY + (float) i * lineHeight, textWidth, lineHeight});
}

// ---- IconButton ----------------------------------------------------------------

IconButton::IconButton(Icon iconToUse, Look lookToUse)
    : icon(iconToUse)
    , look(lookToUse)
{
    setMouseCursor(eacp::Graphics::MouseCursor::PointingHand);
}

void IconButton::setIcon(Icon newIcon)
{
    if (icon == newIcon)
        return;

    icon = newIcon;
    updateIcon();
    repaint();
}

void IconButton::setIconSize(float points)
{
    iconSize = points;
    updateIcon();
    repaint();
}

void IconButton::setIconColour(const UI::Color& colour)
{
    iconColour = colour;
    repaint();
}

void IconButton::setHoverIconColour(const UI::Color& colour)
{
    hoverIconColour = colour;
    repaint();
}

void IconButton::setRestingOpacity(float opacity)
{
    restingOpacity = opacity;
    repaint();
}

void IconButton::setSpinning(bool shouldSpin)
{
    if (spinning == shouldSpin)
        return;

    spinning = shouldSpin;

    if (spinning)
        startAnimating();
    else
        stopAnimating();

    repaint();
}

void IconButton::setCornerRadius(std::optional<float> radius)
{
    cornerRadius = radius;
    repaint();
}

void IconButton::updateIcon()
{
    const auto bounds = getLocalBounds();
    shape.set(icon,
              {bounds.center().x - iconSize * 0.5f,
               bounds.center().y - iconSize * 0.5f,
               iconSize,
               iconSize});
}

void IconButton::resized()
{
    updateIcon();
}

bool IconButton::advanceAnimation(double seconds)
{
    spinAngle = std::fmod(spinAngle + (float) seconds * 360.f / 0.7f, 360.f);
    repaint();
    return spinning;
}

void IconButton::paint(UI::Graphics& g)
{
    const auto bounds = getLocalBounds();
    const auto over = isMouseOver() && isEnabled();
    const auto radius = cornerRadius.value_or(std::min(bounds.w, bounds.h) * 0.5f);
    const auto opacity = alpha() * (over ? 1.f : restingOpacity);

    auto background = UI::Color {0.f, 0.f, 0.f, 0.f};
    auto foreground = UI::Color {1.f, 1.f, 1.f, 0.9f};

    switch (look)
    {
        case Look::Ghost:
            if (over)
                background = UI::Color {1.f, 1.f, 1.f, 0.08f};
            break;
        case Look::Raised:
            background = over ? Style::buttonHover : Style::raised;
            break;
        case Look::White:
            background = UI::Color::white();
            foreground = UI::Color::black();
            break;
    }

    if (iconColour)
        foreground = *iconColour;

    if (over && hoverIconColour)
        foreground = *hoverIconColour;
    else if (over && look != Look::White && !iconColour)
        foreground = UI::Color::white();

    if (background.a > 0.f)
    {
        g.setColour(background.withAlpha(background.a * opacity));
        g.fillRoundedRect(bounds, radius);
    }

    if (spinning && !over)
    {
        const auto centre = bounds.center();
        spinner.setStroke(arcPath(centre, 6.25f, spinAngle, spinAngle + 180.f),
                          roundStroke(1.5f));
        g.setColour(foreground.withAlpha(foreground.a * opacity));
        g.fillPath(spinner);
        return;
    }

    shape.fill(g, foreground.withAlpha(foreground.a * opacity));
}

void IconButton::mouseEnter(const UI::MouseEvent& event)
{
    Control::mouseEnter(event);
    repaint();
}

void IconButton::mouseExit(const UI::MouseEvent& event)
{
    Control::mouseExit(event);
    repaint();
}

void IconButton::mouseDown(const UI::MouseEvent&)
{
    if (!accepts())
        return;

    down = true;
    onPress();
}

void IconButton::mouseUp(const UI::MouseEvent& event)
{
    if (!down)
        return;

    down = false;
    onRelease();

    if (getLocalBounds().contains(event.position))
        onClick();
}

// ---- PillSlider ------------------------------------------------------------------

PillSlider::PillSlider()
{
    setMouseCursor(eacp::Graphics::MouseCursor::PointingHand);
}

void PillSlider::setColour(const UI::Color& newColour)
{
    colour = newColour;
    repaint();
}

void PillSlider::setValue(float newValue, bool notify)
{
    newValue = std::clamp(newValue, 0.f, 1.f);

    if (newValue == value)
        return;

    value = newValue;
    repaint();

    if (notify)
        onValueChange(value);
}

void PillSlider::setFromPosition(float x)
{
    const auto thumb = getHeight();
    const auto travel = std::max(1.f, getWidth() - thumb);
    setValue(std::round((x - thumb * 0.5f) / travel * 100.f) / 100.f, true);
}

void PillSlider::mouseDown(const UI::MouseEvent& event)
{
    if (accepts())
        setFromPosition(event.position.x);
}

void PillSlider::mouseDrag(const UI::MouseEvent& event)
{
    if (accepts())
        setFromPosition(event.position.x);
}

void PillSlider::paint(UI::Graphics& g)
{
    const auto bounds = getLocalBounds();
    const auto height = bounds.h;
    const auto radius = height * 0.5f;
    const auto thumbCentre = radius + (bounds.w - height) * value;

    g.setColour(faded(Style::raised));
    g.fillRoundedRect(bounds, radius);

    // The CSS gradient's hard stop sits under the thumb's centre.
    g.setColour(faded(colour));
    g.fillRoundedRect({0.f, 0.f, thumbCentre + radius, height}, radius);

    drawSliderThumb(g, {thumbCentre, radius}, radius, alpha());
}

// ---- MagentaSlider ----------------------------------------------------------------

MagentaSlider::MagentaSlider(std::string labelToUse,
                             float minimumToUse,
                             float maximumToUse,
                             float stepToUse)
    : label(std::move(labelToUse))
    , minimum(minimumToUse)
    , maximum(maximumToUse)
    , step(stepToUse)
    , value(minimumToUse)
{
}

void MagentaSlider::setInfo(std::string infoText)
{
    info = std::move(infoText);
    resized();
    repaint();
}

void MagentaSlider::setStacked(bool shouldStack)
{
    stacked = shouldStack;
    resized();
    repaint();
}

void MagentaSlider::setValue(float newValue, bool notify)
{
    newValue = snapped(newValue, minimum, maximum, step);

    if (newValue == value)
        return;

    value = newValue;
    repaint();

    if (notify)
        onValueChange(value);
}

UI::Rect MagentaSlider::infoArea() const
{
    const auto labelWidth = measureText(label, Style::font(12.f, 500, 0.56f));
    const auto lineY = stacked ? 0.f : (getHeight() - 16.f) * 0.5f;
    return {labelWidth + 4.f, lineY + 1.5f, infoSize, infoSize};
}

UI::Rect MagentaSlider::trackArea() const
{
    const auto bounds = getLocalBounds();

    if (stacked)
        return {0.f, 16.f + 10.f, bounds.w, 20.f};

    const auto labelEnd = info.empty() ? measureText(label, Style::font(12.f, 500, 0.56f))
                                       : infoArea().right();
    const auto x = labelEnd + 8.f;
    return {x, (bounds.h - 20.f) * 0.5f, std::max(0.f, bounds.w - x), 20.f};
}

void MagentaSlider::resized()
{
    if (!info.empty())
        infoShape.set(Icon::Info, infoArea());
}

void MagentaSlider::setFromPosition(float x)
{
    const auto track = trackArea();
    const auto travel = std::max(1.f, track.w - 20.f);
    const auto proportion = std::clamp((x - track.x - 10.f) / travel, 0.f, 1.f);
    setValue(minimum + proportion * (maximum - minimum), true);
}

void MagentaSlider::mouseDown(const UI::MouseEvent& event)
{
    if (accepts() && trackArea().inset(0.f, -4.f).contains(event.position))
        setFromPosition(event.position.x);
}

void MagentaSlider::mouseDrag(const UI::MouseEvent& event)
{
    if (accepts() && trackArea().inset(0.f, -4.f).contains(event.downPosition))
        setFromPosition(event.position.x);
}

void MagentaSlider::mouseMove(const UI::MouseEvent& event)
{
    const auto over = !info.empty() && infoArea().inset(-3.f).contains(event.position);

    if (over == overInfo)
        return;

    overInfo = over;

    if (auto* layer = TooltipLayer::get())
    {
        if (over)
            layer->show(info, rootBoundsOf(*this, infoArea()));
        else
            layer->hide();
    }
}

void MagentaSlider::mouseExit(const UI::MouseEvent& event)
{
    overInfo = false;
    Control::mouseExit(event);
}

void MagentaSlider::paint(UI::Graphics& g)
{
    const auto bounds = getLocalBounds();
    const auto labelFace = Style::font(12.f, 500, 0.56f);
    const auto lineY = stacked ? 0.f : (bounds.h - 16.f) * 0.5f;

    g.setFont(labelFace);
    g.setColour(faded(UI::Color::white(0.7f)));
    g.drawText(label, {0.f, lineY, bounds.w, 16.f});

    if (!info.empty())
        infoShape.fill(g, faded(UI::Color::white(infoOpacity)));

    const auto track = trackArea();
    const auto proportion = (value - minimum) / (maximum - minimum);
    const auto thumbX = track.x + 10.f + (track.w - 20.f) * proportion;
    const auto rail = UI::Rect {track.x, track.center().y - 3.f, track.w, 6.f};

    g.setColour(faded(Style::raised));
    g.fillRoundedRect(rail, 3.f);

    g.setColour(faded(Style::mint));
    g.fillRoundedRect({rail.x, rail.y, thumbX - rail.x, rail.h}, 3.f);

    drawSliderThumb(g, {thumbX, track.center().y}, 10.f, alpha());
}

// ---- MagentaKnob ------------------------------------------------------------------

namespace
{
constexpr auto knobView = 80.f;
constexpr auto knobTrackRadius = 31.5f;
constexpr auto knobBodyRadius = 19.5f;
constexpr auto knobArcStart = 225.f;
constexpr auto knobArcSweep = 270.f;
constexpr auto knobSensitivity = 200.f;
} // namespace

MagentaKnob::MagentaKnob(std::string labelToUse,
                         float minimumToUse,
                         float maximumToUse,
                         float stepToUse,
                         float knobSizeToUse)
    : label(std::move(labelToUse))
    , minimum(minimumToUse)
    , maximum(maximumToUse)
    , step(stepToUse)
    , value(minimumToUse)
    , knobSize(knobSizeToUse)
{
}

void MagentaKnob::setInfo(std::string infoText)
{
    info = std::move(infoText);
    resized();
}

void MagentaKnob::setValue(float newValue, bool notify)
{
    newValue = snapped(newValue, minimum, maximum, step);

    if (newValue == value)
        return;

    value = newValue;
    rebuild();
    repaint();

    if (notify)
        onValueChange(value);
}

float MagentaKnob::getPreferredWidth() const
{
    const auto labelWidth = measureText(label, Style::font(12.f, 500, 0.56f));
    return knobSize + 8.f + labelWidth + (info.empty() ? 0.f : 4.f + infoSize);
}

UI::Rect MagentaKnob::infoArea() const
{
    const auto labelWidth = measureText(label, Style::font(12.f, 500, 0.56f));
    const auto top = (getHeight() - 36.f) * 0.5f;
    return {knobSize + 8.f + labelWidth + 4.f, top + 1.5f, infoSize, infoSize};
}

void MagentaKnob::resized()
{
    rebuild();

    if (!info.empty())
        infoShape.set(Icon::Info, infoArea());
}

void MagentaKnob::rebuild()
{
    const auto scale = knobSize / knobView;
    const auto centre = UI::Point {knobSize * 0.5f, getHeight() * 0.5f};
    const auto proportion = (value - minimum) / (maximum - minimum);
    const auto end = knobArcStart + knobArcSweep * proportion;

    track.setStroke(arcPath(centre,
                            knobTrackRadius * scale,
                            knobArcStart,
                            knobArcStart + knobArcSweep),
                    roundStroke(2.f * scale));

    if (proportion > 0.005f)
        arc.setStroke(arcPath(centre, knobTrackRadius * scale, knobArcStart, end),
                      roundStroke(2.f * scale));
    else
        arc.clear();

    auto circle = eacp::GPUWidgets::Path {};
    circle.setFlatness(0.1f);
    circle.addEllipse({centre.x - knobBodyRadius * scale,
                       centre.y - knobBodyRadius * scale,
                       knobBodyRadius * 2.f * scale,
                       knobBodyRadius * 2.f * scale});
    body.setStroke(circle, roundStroke(2.f * scale));

    const auto radians = end * pi / 180.f;
    const auto reach = (knobBodyRadius - 2.f) * scale;
    auto line = eacp::GPUWidgets::Path {};
    line.moveTo(centre);
    line.lineTo({centre.x + reach * std::sin(radians),
                 centre.y - reach * std::cos(radians)});
    pointer.setStroke(line, roundStroke(2.f * scale));
}

bool MagentaKnob::hitTest(UI::Point) const
{
    return true;
}

void MagentaKnob::mouseDown(const UI::MouseEvent& event)
{
    const auto scale = knobSize / knobView;
    const auto centre = UI::Point {knobSize * 0.5f, getHeight() * 0.5f};
    const auto distance = std::hypot(event.position.x - centre.x,
                                     event.position.y - centre.y);

    if (!accepts() || distance > (knobTrackRadius + 5.f) * scale)
        return;

    valueAtDragStart = value;
    setMouseCursor(eacp::Graphics::MouseCursor::ResizeUpDown);
}

void MagentaKnob::mouseDrag(const UI::MouseEvent& event)
{
    if (!accepts())
        return;

    const auto scale = knobSize / knobView;
    const auto centre = UI::Point {knobSize * 0.5f, getHeight() * 0.5f};
    const auto distance = std::hypot(event.downPosition.x - centre.x,
                                     event.downPosition.y - centre.y);

    if (distance > (knobTrackRadius + 5.f) * scale)
        return;

    const auto dy = event.downPosition.y - event.position.y;
    setValue(valueAtDragStart + dy / knobSensitivity * (maximum - minimum), true);
}

void MagentaKnob::mouseUp(const UI::MouseEvent&)
{
    setMouseCursor(eacp::Graphics::MouseCursor::Default);
}

void MagentaKnob::mouseMove(const UI::MouseEvent& event)
{
    const auto over = !info.empty() && infoArea().inset(-3.f).contains(event.position);

    if (over == overInfo)
        return;

    overInfo = over;

    if (auto* layer = TooltipLayer::get())
    {
        if (over)
            layer->show(info, rootBoundsOf(*this, infoArea()));
        else
            layer->hide();
    }
}

void MagentaKnob::mouseExit(const UI::MouseEvent& event)
{
    overInfo = false;
    Control::mouseExit(event);
}

void MagentaKnob::paint(UI::Graphics& g)
{
    g.setColour(faded(Style::knobTrack));
    g.fillPath(track);
    g.fillPath(body);

    g.setColour(faded(Style::mint));
    g.fillPath(arc);

    g.setColour(faded(UI::Color::white()));
    g.fillPath(pointer);

    const auto x = knobSize + 8.f;
    const auto top = (getHeight() - 36.f) * 0.5f;

    g.setFont(Style::font(12.f, 500, 0.56f));
    g.setColour(faded(UI::Color::white(0.7f)));
    g.drawText(label, {x, top, getWidth() - x, 16.f});

    if (!info.empty())
        infoShape.fill(g, faded(UI::Color::white(infoOpacity)));

    g.setFont(Style::font(14.f, 600));
    g.setColour(faded(Style::mint));
    g.drawText(formatStepped(value, step), {x, top + 18.f, getWidth() - x, 18.f});
}

// ---- MagentaToggle ------------------------------------------------------------------

namespace
{
// MagentaToggle's em sizes at its default 12px.
constexpr auto toggleTrackWidth = 26.f;
constexpr auto toggleTrackHeight = 12.f;
constexpr auto toggleOutline = 2.f;
constexpr auto toggleThumb = 8.f;
constexpr auto toggleGap = 10.f;
} // namespace

MagentaToggle::MagentaToggle(std::string labelToUse)
    : label(std::move(labelToUse))
{
    setMouseCursor(eacp::Graphics::MouseCursor::PointingHand);
}

void MagentaToggle::setInfo(std::string infoText)
{
    info = std::move(infoText);
    repaint();
}

void MagentaToggle::setChecked(bool shouldBeChecked, bool notify)
{
    if (checked == shouldBeChecked)
        return;

    checked = shouldBeChecked;
    repaint();

    if (notify)
        onChange(checked);
}

float MagentaToggle::labelWidth() const
{
    return measureText(label, Style::font(12.f, 500, 0.56f));
}

UI::Rect MagentaToggle::infoArea() const
{
    const auto x = toggleOutline + toggleTrackWidth + toggleGap + labelWidth() + 6.f;
    return {x, (getHeight() - infoSize) * 0.5f, infoSize, infoSize};
}

void MagentaToggle::mouseUp(const UI::MouseEvent& event)
{
    const auto toggleEnd = toggleOutline + toggleTrackWidth + toggleGap + labelWidth();

    if (accepts() && event.position.x <= toggleEnd + 2.f
        && getLocalBounds().contains(event.position))
        setChecked(!checked, true);
}

void MagentaToggle::mouseMove(const UI::MouseEvent& event)
{
    const auto over = !info.empty() && infoArea().inset(-3.f).contains(event.position);

    if (over != overInfo)
    {
        overInfo = over;

        if (auto* layer = TooltipLayer::get())
        {
            if (over)
                layer->show(info, rootBoundsOf(*this, infoArea()));
            else
                layer->hide();
        }
    }

    repaint();
}

void MagentaToggle::mouseExit(const UI::MouseEvent& event)
{
    overInfo = false;
    Control::mouseExit(event);
    repaint();
}

void MagentaToggle::paint(UI::Graphics& g)
{
    const auto centreY = getHeight() * 0.5f;
    const auto onColour = checked ? Style::mint : UI::Color::white();
    const auto track = UI::Rect {toggleOutline,
                                 centreY - toggleTrackHeight * 0.5f,
                                 toggleTrackWidth,
                                 toggleTrackHeight};

    // CSS outline: drawn outside the track's box.
    g.setColour(faded(onColour));
    g.drawRoundedRect(track.inset(-toggleOutline),
                      toggleTrackHeight * 0.5f + toggleOutline,
                      toggleOutline);

    const auto thumbX = track.x + (checked ? 16.f : 2.f);
    g.fillRoundedRect({thumbX, track.y + 2.f, toggleThumb, toggleThumb},
                      toggleThumb * 0.5f);

    const auto labelX = track.right() + toggleOutline + toggleGap - toggleOutline;
    const auto hovered = isMouseOver() && !overInfo && isEnabled();

    g.setFont(Style::font(12.f, 500, 0.56f));
    g.setColour(faded(UI::Color::white(hovered ? 1.f : 0.7f)));
    g.drawText(label, {labelX, 0.f, labelWidth() + 4.f, getHeight()});

    if (!info.empty())
    {
        infoShape.set(Icon::Info, infoArea());
        infoShape.fill(g, faded(UI::Color::white(infoOpacity)));
    }
}

// ---- InfoIcon ----------------------------------------------------------------------

InfoIcon::InfoIcon(std::string infoText)
{
    setTooltip(std::move(infoText));
}

void InfoIcon::resized()
{
    shape.set(Icon::Info, getLocalBounds());
}

void InfoIcon::mouseEnter(const UI::MouseEvent& event)
{
    Control::mouseEnter(event);
}

void InfoIcon::paint(UI::Graphics& g)
{
    shape.fill(g, UI::Color::white(infoOpacity));
}

// ---- Dropdown ------------------------------------------------------------------------

namespace
{
constexpr auto dropdownPadX = 16.f;
constexpr auto dropdownFontSize = 12.f;
} // namespace

Dropdown::Dropdown(std::string prefixToUse)
    : prefix(std::move(prefixToUse))
{
    // MagentaDropdown sets its prefix in capitals (text-transform).
    for (auto& c: prefix)
        c = (char) std::toupper((unsigned char) c);

    setMouseCursor(eacp::Graphics::MouseCursor::PointingHand);
}

void Dropdown::setLabel(std::string newLabel, bool dimmed)
{
    if (label == newLabel && labelDimmed == dimmed)
        return;

    label = std::move(newLabel);
    labelDimmed = dimmed;
    resized();
    repaint();
}

void Dropdown::setWarning(bool shouldWarn)
{
    if (warning != shouldWarn)
    {
        warning = shouldWarn;
        repaint();
    }
}

void Dropdown::setLed(std::optional<bool> lit)
{
    if (led != lit)
    {
        led = lit;
        resized();
        repaint();
    }
}

float Dropdown::getContentWidth() const
{
    const auto prefixFace = Style::font(dropdownFontSize, 700, 0.6f);
    const auto labelFace = Style::font(dropdownFontSize, 500);
    auto width = dropdownPadX * 2.f + measureText(prefix + ":", prefixFace) + 6.f
                 + measureText(label, labelFace) + 3.f + 16.f - 4.f;

    if (led)
        width += 8.f + 6.f;

    return width;
}

void Dropdown::resized()
{
    const auto width = std::min(getContentWidth(), getWidth());
    const auto x = width - dropdownPadX + 4.f - 16.f;
    chevron.set(Icon::KeyboardArrowDown, {x, (getHeight() - 16.f) * 0.5f, 16.f, 16.f});
}

void Dropdown::mouseUp(const UI::MouseEvent& event)
{
    if (!accepts() || !getLocalBounds().contains(event.position))
        return;

    if (auto* layer = TooltipLayer::get())
        layer->hide();

    menu = buildMenu();

    auto options = UI::PopupMenuOptions {};
    options.minimumWidth = menuMinimumWidth;
    options.placement = opensAbove ? UI::PopupMenuPlacement::Above
                                   : UI::PopupMenuPlacement::Below;
    options.style = Style::menuStyle();

    const auto width = std::min(getContentWidth(), getWidth());
    menu.showAt(*this, {0.f, 0.f, width, getHeight()}, options);
}

void Dropdown::paint(UI::Graphics& g)
{
    const auto bounds = getLocalBounds();
    const auto width = std::min(getContentWidth(), bounds.w);
    const auto pill = UI::Rect {0.f, 0.f, width, bounds.h};

    if (isMouseOver() && isEnabled())
    {
        g.setColour(UI::Color {1.f, 1.f, 1.f, 0.12f});
        g.fillRoundedRect(pill, bounds.h * 0.5f);
    }

    auto text = warning ? Style::warning : UI::Color {1.f, 1.f, 1.f, 0.9f};
    auto x = dropdownPadX;

    if (led)
    {
        g.setColour(faded(*led ? Style::midiLed : UI::Color::white(0.35f)));
        g.fillRoundedRect({x, bounds.center().y - 4.f, 8.f, 8.f}, 4.f);
        x += 8.f + 6.f;
    }

    const auto prefixFace = Style::font(dropdownFontSize, 700, 0.6f);
    const auto prefixText = prefix + ":";
    const auto prefixWidth = measureText(prefixText, prefixFace);

    g.setFont(prefixFace);
    g.setColour(faded(text.withAlpha(text.a * 0.7f)));
    g.drawText(prefixText, {x, 0.f, prefixWidth + 2.f, bounds.h});
    x += prefixWidth + 6.f;

    // Long labels end where the chevron starts (upstream ends them in an
    // ellipsis; the clip stands in for one).
    const auto chevronX = width - dropdownPadX + 4.f - 16.f;

    {
        auto scope = UI::Graphics::ScopedState {g};
        g.reduceClipRegion({x, 0.f, std::max(0.f, chevronX - 3.f - x), bounds.h});
        g.setFont(Style::font(dropdownFontSize, 500));
        g.setColour(faded(labelDimmed ? text.withAlpha(0.5f) : text));
        g.drawText(label, {x, 0.f, bounds.w, bounds.h});
    }

    chevron.fill(g, faded(text.withAlpha(text.a * 0.6f)));
}

// ---- Text fields -----------------------------------------------------------------------

void styleTextField(UI::TextEditor& editor, float pointSize)
{
    editor.setDrawsFrame(false);
    editor.setFont(Style::font(pointSize, 500));
    editor.setColour(Style::foreground);
    editor.setAccentColour(Style::accent);
}
} // namespace MagnetaPlayer
