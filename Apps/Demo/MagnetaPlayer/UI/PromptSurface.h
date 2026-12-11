#pragma once

#include "Controls.h"
#include "Model/SurfaceWeights.h"

#include <array>
#include <functional>

namespace MagnetaPlayer
{
// One prompt as the surface draws it.
struct SurfaceNode
{
    std::string label;
    int colorIndex = 0;
    bool isAudio = false;
    bool loading = false;
};

// The MRT2 app's 2D prompt surface (PromptSurface in its "no physics" mode):
// a node per prompt and a white listener, the prompts blended by
// inverse-distance weighting from the listener. Each node shows its share as
// a pie and a dashed line to the listener whose opacity is the weight, the
// dashes running while the music plays.
//
// Drag a node or the listener to move it; double-click empty space for a new
// prompt (a random suggestion) there; click a node to select it and press
// Delete, or drag it onto the bin that slides in from the left. Double-click
// a text prompt's label to edit it.
class PromptSurface final : public UI::Component
{
public:
    static constexpr int maxNodes = 6;

    PromptSurface();

    // The prompts, in row order. Positions are kept per index, normalised with
    // y up, as upstream stores them.
    void setNodes(const std::vector<SurfaceNode>& nodes);

    void setPlaying(bool isPlaying);

    // The weights the current layout gives, one per node.
    std::vector<float> computeWeights() const;

    // Moved or edited by the user.
    std::function<void(const std::vector<float>& weights)> onWeightsChange =
        [](const std::vector<float>&) {};
    std::function<void(SurfacePoint position)> onAddPrompt = [](SurfacePoint) {};
    std::function<void(int index)> onDeletePrompt = [](int) {};
    std::function<void(int index, const std::string& text)> onTextChange =
        [](int, const std::string&) {};

    // A node at `index` is about to be added at `position` (normalised).
    void placeNextNode(int index, SurfacePoint position);

    // The node at `index` was removed: the ones after it move up a slot.
    void removeNodeAt(int index);

    void paint(UI::Graphics& g) override;
    void resized() override;
    void mouseDown(const UI::MouseEvent& event) override;
    void mouseDrag(const UI::MouseEvent& event) override;
    void mouseUp(const UI::MouseEvent& event) override;
    void mouseDoubleClick(const UI::MouseEvent& event) override;
    bool keyDown(const UI::KeyEvent& event) override;
    bool advanceAnimation(double seconds) override;

private:
    UI::Point toPixels(SurfacePoint point) const;
    SurfacePoint toNormalised(UI::Point point) const;
    UI::Rect labelBounds(int index) const;
    UI::Rect binBounds() const;
    std::optional<int> nodeAt(UI::Point position) const;
    bool listenerAt(UI::Point position) const;
    void notifyWeights();
    void beginEditing(int index);
    void finishEditing(bool commit);
    void updateAnimation();

    std::vector<SurfaceNode> nodes;
    std::array<SurfacePoint, maxNodes> positions {};
    SurfacePoint listener = defaultListenerPosition;

    std::optional<int> selected;
    std::optional<int> draggingNode;
    bool draggingListener = false;
    bool didDrag = false;
    UI::Point grabOffset;
    bool overBin = false;
    double binReveal = 0.0;
    double pressTime = 0.0;
    double clock = 0.0;
    bool playing = false;
    float loadingAngle = 0.f;

    std::array<float, maxNodes> dashOffsets {};
    std::array<std::unique_ptr<UI::PathShape>, maxNodes> lines;
    std::array<std::unique_ptr<UI::PathShape>, maxNodes> pies;
    std::array<std::unique_ptr<UI::PathShape>, maxNodes> spinners;
    IconShape binIcon {*this};

    UI::TextEditor editor;
    std::optional<int> editing;
    std::string textBeforeEdit;
};
} // namespace MagnetaPlayer
