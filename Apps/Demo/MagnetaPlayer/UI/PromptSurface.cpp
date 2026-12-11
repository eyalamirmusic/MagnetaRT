// A port of Magenta RealTime's MRT2 PromptSurface, Copyright Google LLC,
// Apache License 2.0. See ../NOTICE.

#include "PromptSurface.h"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace MagnetaPlayer
{
namespace
{
constexpr auto promptRadius = 15.f;
constexpr auto listenerRadius = 15.f;
constexpr auto strokeWidth = 3.f;
constexpr auto dragThreshold = 3.f;
constexpr auto dashMinSpeed = 20.f;
constexpr auto dashMaxSpeed = 100.f;
constexpr auto labelFontSize = 11.f;
constexpr auto labelMaxWidth = 150.f;
constexpr auto pi = std::numbers::pi_v<float>;

eacp::GPUWidgets::StrokeStyle stroke(float width)
{
    auto style = eacp::GPUWidgets::StrokeStyle {};
    style.width = width;
    style.cap = eacp::GPUWidgets::LineCap::Butt;
    return style;
}

std::string labelText(const SurfaceNode& node)
{
    return node.isAudio ? "\xE2\x99\xAA " + node.label : node.label;
}
} // namespace

PromptSurface::PromptSurface()
{
    setInterceptsMouseClicks(true);
    setWantsKeyboardFocus(true);

    for (auto i = 0; i < maxNodes; ++i)
    {
        positions[(size_t) i] = defaultSurfacePosition(i);
        lines[(size_t) i] = std::make_unique<UI::PathShape>(*this);
        pies[(size_t) i] = std::make_unique<UI::PathShape>(*this);
        spinners[(size_t) i] = std::make_unique<UI::PathShape>(*this);
    }

    styleTextField(editor, labelFontSize);
    editor.onReturnKey = [this](const std::string&) { finishEditing(true); };
    editor.onEscapeKey = [this] { finishEditing(false); };
    editor.onFocusChange = [this](bool focused)
    {
        if (!focused)
            finishEditing(true);
    };
    addChildComponent(editor);
}

void PromptSurface::setNodes(const std::vector<SurfaceNode>& newNodes)
{
    nodes = newNodes;

    if (selected && *selected >= (int) nodes.size())
        selected.reset();

    updateAnimation();
    repaint();
}

void PromptSurface::setPlaying(bool isPlaying)
{
    if (playing != isPlaying)
    {
        playing = isPlaying;
        updateAnimation();
    }
}

void PromptSurface::placeNextNode(int index, SurfacePoint position)
{
    if (index >= 0 && index < maxNodes)
        positions[(size_t) index] = position;
}

void PromptSurface::removeNodeAt(int index)
{
    if (index < 0 || index >= maxNodes)
        return;

    for (auto i = index; i + 1 < maxNodes; ++i)
        positions[(size_t) i] = positions[(size_t) i + 1];

    positions[maxNodes - 1] = defaultSurfacePosition(maxNodes - 1);
    selected.reset();
}

UI::Point PromptSurface::toPixels(SurfacePoint point) const
{
    return {point.x * getWidth(), (1.f - point.y) * getHeight()};
}

SurfacePoint PromptSurface::toNormalised(UI::Point point) const
{
    return {point.x / std::max(1.f, getWidth()),
            1.f - point.y / std::max(1.f, getHeight())};
}

std::vector<float> PromptSurface::computeWeights() const
{
    auto points = std::vector<SurfacePoint> {};

    for (auto i = 0u; i < nodes.size(); ++i)
    {
        const auto pixel = toPixels(positions[i]);
        points.push_back({pixel.x, pixel.y});
    }

    const auto listenerPixel = toPixels(listener);
    return calculateSurfaceWeights({listenerPixel.x, listenerPixel.y}, points);
}

void PromptSurface::notifyWeights()
{
    onWeightsChange(computeWeights());
}

UI::Rect PromptSurface::labelBounds(int index) const
{
    const auto face = Style::font(labelFontSize, 500);
    const auto text = labelText(nodes[(size_t) index]);
    const auto textWidth = std::min(labelMaxWidth - 24.f, measureText(text, face));
    const auto width = textWidth + 24.f;
    const auto height = 22.f;
    const auto centre = toPixels(positions[(size_t) index]);
    return {centre.x - width * 0.5f, centre.y - promptRadius - 6.f - height, width,
            height};
}

UI::Rect PromptSurface::binBounds() const
{
    const auto reveal = (float) std::clamp(binReveal, 0.0, 1.0);
    const auto x = -64.f + (16.f + 64.f) * reveal;
    return {x, getHeight() * 0.5f - 24.f, 48.f, 48.f};
}

std::optional<int> PromptSurface::nodeAt(UI::Point position) const
{
    for (auto i = (int) nodes.size() - 1; i >= 0; --i)
    {
        const auto centre = toPixels(positions[(size_t) i]);

        if (std::hypot(position.x - centre.x, position.y - centre.y) <= promptRadius + 2.f)
            return i;
    }

    return std::nullopt;
}

bool PromptSurface::listenerAt(UI::Point position) const
{
    const auto centre = toPixels(listener);
    return std::hypot(position.x - centre.x, position.y - centre.y) <= listenerRadius + 2.f;
}

void PromptSurface::resized()
{
    binIcon.set(Icon::DeleteOutline, {0.f, 0.f, 20.f, 20.f});
}

void PromptSurface::updateAnimation()
{
    const auto anyLoading =
        std::any_of(nodes.begin(), nodes.end(), [](const auto& node) { return node.loading; });

    if (playing || anyLoading || draggingNode || binReveal > 0.0)
        startAnimating();
}

bool PromptSurface::advanceAnimation(double seconds)
{
    clock += seconds;

    const auto weights = computeWeights();

    if (playing)
        for (auto i = 0u; i < nodes.size(); ++i)
            dashOffsets[i] += (float) seconds
                              * (dashMinSpeed + (dashMaxSpeed - dashMinSpeed) * weights[i]);

    loadingAngle = std::fmod(loadingAngle + (float) seconds * 360.f, 360.f);

    // The bin slides in 200 ms into a node drag, and out when it ends.
    const auto wantBin = draggingNode && didDrag && clock - pressTime >= 0.2;
    const auto before = binReveal;
    binReveal = std::clamp(binReveal + (wantBin ? seconds : -seconds) / 0.25, 0.0, 1.0);

    const auto anyLoading =
        std::any_of(nodes.begin(), nodes.end(), [](const auto& node) { return node.loading; });

    repaint();
    return playing || anyLoading || draggingNode.has_value() || binReveal > 0.0
           || before != binReveal;
}

void PromptSurface::mouseDown(const UI::MouseEvent& event)
{
    grabKeyboardFocus();
    didDrag = false;
    pressTime = clock;

    // A text label is a field: a click edits it.
    for (auto i = (int) nodes.size() - 1; i >= 0; --i)
    {
        if (!nodes[(size_t) i].isAudio && labelBounds(i).contains(event.position))
        {
            beginEditing(i);
            return;
        }
    }

    if (const auto node = nodeAt(event.position))
    {
        if (selected != node)
            selected.reset();

        draggingNode = node;
        const auto centre = toPixels(positions[(size_t) *node]);
        grabOffset = {event.position.x - centre.x, event.position.y - centre.y};
        startAnimating();
        repaint();
        return;
    }

    if (listenerAt(event.position))
    {
        selected.reset();
        draggingListener = true;
        const auto centre = toPixels(listener);
        grabOffset = {event.position.x - centre.x, event.position.y - centre.y};
        repaint();
        return;
    }

    selected.reset();
    repaint();
}

void PromptSurface::mouseDrag(const UI::MouseEvent& event)
{
    if (!draggingNode && !draggingListener)
        return;

    const auto dx = event.position.x - event.downPosition.x;
    const auto dy = event.position.y - event.downPosition.y;

    if (!didDrag && std::hypot(dx, dy) < dragThreshold)
        return;

    didDrag = true;

    const auto radius = draggingListener ? listenerRadius : promptRadius;
    const auto x = std::clamp(event.position.x - grabOffset.x, radius, getWidth() - radius);
    const auto y = std::clamp(event.position.y - grabOffset.y, radius, getHeight() - radius);

    if (draggingNode)
    {
        positions[(size_t) *draggingNode] = toNormalised({x, y});
        overBin = binReveal > 0.5 && binBounds().contains(event.position);
    }
    else
        listener = toNormalised({x, y});

    notifyWeights();
    repaint();
}

void PromptSurface::mouseUp(const UI::MouseEvent& event)
{
    const auto node = draggingNode;
    draggingNode.reset();
    draggingListener = false;

    if (node && didDrag && binReveal > 0.5 && binBounds().contains(event.position))
    {
        overBin = false;
        onDeletePrompt(*node);
        repaint();
        return;
    }

    overBin = false;

    if (node && !didDrag)
        selected = node;

    repaint();
}

void PromptSurface::mouseDoubleClick(const UI::MouseEvent& event)
{
    if (nodeAt(event.position) || listenerAt(event.position)
        || (int) nodes.size() >= maxNodes)
        return;

    const auto pad = promptRadius + 10.f;
    const auto x = std::clamp(event.position.x, pad, getWidth() - pad);
    const auto y = std::clamp(event.position.y, pad, getHeight() - pad);
    onAddPrompt(toNormalised({x, y}));
}

bool PromptSurface::keyDown(const UI::KeyEvent& event)
{
    const auto isDelete = event.keyCode == UI::KeyCode::Delete
                          || event.keyCode == UI::KeyCode::ForwardDelete;

    if (!isDelete || !selected)
        return false;

    const auto index = *selected;
    selected.reset();
    onDeletePrompt(index);
    return true;
}

void PromptSurface::beginEditing(int index)
{
    editing = index;
    textBeforeEdit = nodes[(size_t) index].label;

    auto bounds = labelBounds(index);
    const auto width = std::max(bounds.w, 120.f);
    editor.setBounds({bounds.center().x - width * 0.5f, bounds.y, width, bounds.h});
    editor.setText(textBeforeEdit);
    editor.setVisible(true);
    editor.grabKeyboardFocus();
    editor.selectAll();
    repaint();
}

void PromptSurface::finishEditing(bool commit)
{
    if (!editing)
        return;

    const auto index = *editing;
    editing.reset();
    editor.setVisible(false);

    auto text = editor.getText();
    text.erase(0, text.find_first_not_of(" \t"));
    text.erase(text.find_last_not_of(" \t") + 1);

    if (commit && !text.empty() && text != textBeforeEdit)
        onTextChange(index, text);

    grabKeyboardFocus();
    repaint();
}

void PromptSurface::paint(UI::Graphics& g)
{
    const auto weights = computeWeights();
    const auto listenerCentre = toPixels(listener);

    // Influence lines: opacity is the weight.
    for (auto i = 0u; i < nodes.size(); ++i)
    {
        const auto centre = toPixels(positions[i]);
        auto path = eacp::GPUWidgets::Path {};
        path.moveTo(listenerCentre);
        path.lineTo(centre);

        auto dash = eacp::GPUWidgets::DashPattern {};
        dash.lengths = {5.f, 5.f};
        dash.offset = dashOffsets[i];

        lines[i]->setStroke(eacp::GPUWidgets::dashPath(path, dash), stroke(1.f));
        g.setColour(Style::promptColour(nodes[i].colorIndex).withAlpha(weights[i]));
        g.fillPath(*lines[i]);
    }

    // The bin, under the nodes.
    if (binReveal > 0.0)
    {
        auto bin = binBounds();

        if (overBin)
            bin = bin.inset(-bin.w * 0.2f);

        g.setColour(overBin ? Style::hex(0xdc2626) : Style::raised);
        g.fillRoundedRect(bin, bin.w * 0.5f);

        auto scope = UI::Graphics::ScopedState {g};
        g.translate(bin.center().x - 10.f, bin.center().y - 10.f);
        binIcon.fill(g, Style::muted);
    }

    for (auto i = 0u; i < nodes.size(); ++i)
    {
        const auto colour = Style::promptColour(nodes[i].colorIndex);
        const auto centre = toPixels(positions[i]);
        const auto ring = promptRadius + 4.f;

        if (selected && *selected == (int) i)
        {
            g.setColour(colour);
            g.drawRoundedRect({centre.x - ring, centre.y - ring, ring * 2.f, ring * 2.f},
                              ring,
                              1.f);
        }

        if (nodes[i].loading)
        {
            auto arc = eacp::GPUWidgets::Path {};
            arc.setFlatness(0.1f);
            const auto from = loadingAngle * pi / 180.f;
            arc.addCentredArc(centre.x, centre.y, ring, ring, 0.f, from, from + 0.4f * pi * 2.f * 0.5f, true);
            spinners[i]->setStroke(arc, stroke(2.f));
            g.setColour(colour);
            g.fillPath(*spinners[i]);
        }

        const auto body = UI::Rect {centre.x - promptRadius, centre.y - promptRadius,
                                    promptRadius * 2.f, promptRadius * 2.f};
        g.setColour(Style::background);
        g.fillRoundedRect(body, promptRadius);
        g.setColour(colour);
        g.drawRoundedRect(body.inset(-strokeWidth * 0.5f), promptRadius + strokeWidth * 0.5f,
                          strokeWidth);

        // The weight as a pie from 12 o'clock.
        const auto pieRadius = promptRadius - 3.f;
        const auto w = weights[i];

        if (w > 0.001f)
        {
            auto pie = eacp::GPUWidgets::Path {};
            pie.setFlatness(0.1f);
            pie.addPieSegment({centre.x - pieRadius, centre.y - pieRadius, pieRadius * 2.f,
                               pieRadius * 2.f},
                              0.f,
                              std::min(w, 0.9999f) * 2.f * pi,
                              0.f);
            pies[i]->setPath(pie);
            g.fillPath(*pies[i]);
        }
    }

    // The listener, on top.
    g.setColour(UI::Color::white());
    g.fillRoundedRect({listenerCentre.x - listenerRadius, listenerCentre.y - listenerRadius,
                       listenerRadius * 2.f, listenerRadius * 2.f},
                      listenerRadius);

    // Labels over their nodes.
    const auto face = Style::font(labelFontSize, 500);
    g.setFont(face);

    for (auto i = 0; i < (int) nodes.size(); ++i)
    {
        if (editing && *editing == i)
            continue;

        const auto box = labelBounds(i);
        g.setColour(UI::Color {0.f, 0.f, 0.f, 0.5f});
        g.fillRoundedRect(box, 11.f);

        // text-overflow: ellipsis.
        auto text = labelText(nodes[(size_t) i]);
        const auto room = box.w - 24.f;

        if (g.measureText(text) > room + 0.5f)
        {
            const auto ellipsis = std::string {"\xE2\x80\xA6"};

            while (!text.empty() && g.measureText(text + ellipsis) > room)
            {
                text.pop_back();

                // Never leave half a UTF-8 sequence behind.
                while (!text.empty() && ((unsigned char) text.back() & 0xC0) == 0x80)
                    text.pop_back();

                if (!text.empty() && ((unsigned char) text.back() & 0xC0) == 0xC0)
                    text.pop_back();
            }

            text += ellipsis;
        }

        g.setColour(UI::Color::white());
        g.drawText(text, box.inset(12.f, 0.f));
    }
}
} // namespace MagnetaPlayer
