#pragma once

#include "Icons.h"
#include "Style.h"

#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace MagnetaPlayer
{
// The MRT2 app's controls, drawn as its React components and CSS draw them:
// MagentaSlider, MagentaToggle, Knob, the MUI icon buttons with the app's
// theme, MagentaDropdown and MUI's tooltip. eacp's stock widgets are final and
// themed their own way, so these are components of their own; the text fields
// are eacp's TextEditor with its frame off.

// A control that can be greyed out: drawn at 40% (MUI's disabled opacity) and
// deaf to the pointer, which is how a control the engine cannot honour shows.
class Control : public UI::Component
{
public:
    Control();

    void setEnabled(bool shouldBeEnabled);
    bool isEnabled() const { return enabled; }

    // A tooltip shown above the control after a short hover (MUI's 350 ms).
    void setTooltip(std::string text);
    const std::string& getTooltip() const { return tooltip; }

    void mouseEnter(const UI::MouseEvent&) override;
    void mouseExit(const UI::MouseEvent&) override;

protected:
    float alpha() const { return enabled ? 1.f : 0.4f; }
    UI::Color faded(const UI::Color& colour) const;

    // Whether a press should be acted on.
    bool accepts() const { return enabled; }

private:
    bool enabled = true;
    std::string tooltip;
};

// Shows the one tooltip there is, over everything: the root's last child.
class TooltipLayer final : public UI::Component
{
public:
    TooltipLayer();
    ~TooltipLayer() override;

    static TooltipLayer* get();

    // `anchor` in the root's space.
    void show(const std::string& text, const UI::Rect& anchor);
    void hide();

    void paint(UI::Graphics& g) override;
    bool advanceAnimation(double seconds) override;

private:
    std::vector<std::string> wrap(const std::string& text, float width) const;

    std::string text;
    UI::Rect anchor;
    double waited = 0.0;
    bool pending = false;
    bool showing = false;
};

// MUI's IconButton under the app's theme: round, an icon in it.
class IconButton final : public Control
{
public:
    enum class Look
    {
        // Transparent, the hover a faint white (variant="ghost").
        Ghost,

        // The raised grey (#36373a), lighter on hover - the default IconButton.
        Raised,

        // The transport's white play button with a black icon.
        White
    };

    explicit IconButton(Icon iconToUse, Look lookToUse = Look::Ghost);

    void setIcon(Icon newIcon);
    void setIconSize(float points);
    void setIconColour(const UI::Color& colour);
    void setHoverIconColour(const UI::Color& colour);

    // The resting opacity of the whole button (the panels' reset buttons sit
    // at 35%).
    void setRestingOpacity(float opacity);

    // A spinner in place of the icon while something is busy, the icon back
    // while the pointer is over it (PromptRow's loading state).
    void setSpinning(bool shouldSpin);

    // The press pushes the button down, the way the memory bank cells move.
    void setCornerRadius(std::optional<float> radius);

    std::function<void()> onClick = [] {};
    std::function<void()> onPress = [] {};
    std::function<void()> onRelease = [] {};

    void paint(UI::Graphics& g) override;
    void resized() override;
    void mouseEnter(const UI::MouseEvent& event) override;
    void mouseExit(const UI::MouseEvent& event) override;
    void mouseDown(const UI::MouseEvent&) override;
    void mouseUp(const UI::MouseEvent& event) override;
    bool advanceAnimation(double seconds) override;

private:
    void updateIcon();

    Icon icon;
    Look look;
    float iconSize = 18.f;
    std::optional<UI::Color> iconColour;
    std::optional<UI::Color> hoverIconColour;
    std::optional<float> cornerRadius;
    float restingOpacity = 1.f;
    bool spinning = false;
    bool down = false;
    float spinAngle = 0.f;

    IconShape shape {*this};
    UI::PathShape spinner {*this};
};

// The prompt rows' weight slider: a 20-point pill filled with the prompt's
// colour up to a white thumb.
class PillSlider final : public Control
{
public:
    PillSlider();

    void setColour(const UI::Color& colour);

    // 0-1, silent unless asked.
    void setValue(float newValue, bool notify = false);
    float getValue() const { return value; }

    std::function<void(float)> onValueChange = [](float) {};

    void paint(UI::Graphics& g) override;
    void mouseDown(const UI::MouseEvent& event) override;
    void mouseDrag(const UI::MouseEvent& event) override;

private:
    void setFromPosition(float x);

    UI::Color colour = Style::mint;
    float value = 1.f;
};

// The MRT2 MagentaSlider: a caption and an info icon, beside the slider or
// above it, and a 6-point track filled in mint up to a white 20-point thumb.
class MagentaSlider final : public Control
{
public:
    MagentaSlider(std::string labelToUse,
                  float minimumToUse,
                  float maximumToUse,
                  float stepToUse);

    void setInfo(std::string infoText);
    void setStacked(bool shouldStack);

    void setValue(float newValue, bool notify = false);
    float getValue() const { return value; }

    std::function<void(float)> onValueChange = [](float) {};

    void paint(UI::Graphics& g) override;
    void resized() override;
    void mouseDown(const UI::MouseEvent& event) override;
    void mouseDrag(const UI::MouseEvent& event) override;
    void mouseMove(const UI::MouseEvent& event) override;
    void mouseExit(const UI::MouseEvent& event) override;

private:
    UI::Rect trackArea() const;
    UI::Rect infoArea() const;
    void setFromPosition(float x);

    std::string label;
    std::string info;
    float minimum;
    float maximum;
    float step;
    float value;
    bool stacked = false;
    bool overInfo = false;

    IconShape infoShape {*this};
};

// The MRT2 Knob: a 270-degree arc, the value arc in mint, a ring and a white
// pointer, with the caption, info icon and value beside it. Dragged up and
// down, 200 points for the whole range.
class MagentaKnob final : public Control
{
public:
    MagentaKnob(std::string labelToUse,
                float minimumToUse,
                float maximumToUse,
                float stepToUse,
                float knobSizeToUse = 70.f);

    void setInfo(std::string infoText);

    void setValue(float newValue, bool notify = false);
    float getValue() const { return value; }

    std::function<void(float)> onValueChange = [](float) {};

    void paint(UI::Graphics& g) override;
    void resized() override;
    bool hitTest(UI::Point point) const override;
    void mouseDown(const UI::MouseEvent& event) override;
    void mouseDrag(const UI::MouseEvent& event) override;
    void mouseUp(const UI::MouseEvent&) override;
    void mouseMove(const UI::MouseEvent& event) override;
    void mouseExit(const UI::MouseEvent& event) override;

    // How wide the knob and its text are, for laying it out.
    float getPreferredWidth() const;

private:
    void rebuild();
    UI::Rect infoArea() const;

    std::string label;
    std::string info;
    float minimum;
    float maximum;
    float step;
    float value;
    float knobSize;
    float valueAtDragStart = 0.f;
    bool overInfo = false;

    UI::PathShape track {*this};
    UI::PathShape arc {*this};
    UI::PathShape body {*this};
    UI::PathShape pointer {*this};
    IconShape infoShape {*this};
};

// MagentaToggle: an outlined pill with a dot that slides over and turns mint,
// the caption after it and an info icon.
class MagentaToggle final : public Control
{
public:
    explicit MagentaToggle(std::string labelToUse);

    void setInfo(std::string infoText);

    void setChecked(bool shouldBeChecked, bool notify = false);
    bool isChecked() const { return checked; }

    std::function<void(bool)> onChange = [](bool) {};

    void paint(UI::Graphics& g) override;
    void mouseUp(const UI::MouseEvent& event) override;
    void mouseMove(const UI::MouseEvent& event) override;
    void mouseExit(const UI::MouseEvent& event) override;

private:
    UI::Rect infoArea() const;
    float labelWidth() const;

    std::string label;
    std::string info;
    bool checked = false;
    bool overInfo = false;

    IconShape infoShape {*this};
};

// An info icon on its own, for a panel legend.
class InfoIcon final : public Control
{
public:
    explicit InfoIcon(std::string infoText);

    void paint(UI::Graphics& g) override;
    void resized() override;
    void mouseEnter(const UI::MouseEvent& event) override;

private:
    IconShape shape {*this};
};

// MagentaDropdown's trigger: a ghost pill reading "PREFIX: label" and a
// chevron, opening a menu below or above it.
class Dropdown final : public Control
{
public:
    explicit Dropdown(std::string prefixToUse);

    void setLabel(std::string newLabel, bool dimmed = false);
    void setWarning(bool shouldWarn);

    // A dot before the prefix, lit or not (MidiSelector's activity LED).
    void setLed(std::optional<bool> lit);

    // The menu to show, built when the trigger is clicked.
    std::function<UI::PopupMenu()> buildMenu = [] { return UI::PopupMenu {}; };
    bool opensAbove = false;
    float menuMinimumWidth = 240.f;

    // How wide the trigger's content is, for laying it out.
    float getContentWidth() const;

    void paint(UI::Graphics& g) override;
    void resized() override;
    void mouseUp(const UI::MouseEvent& event) override;

private:
    std::string prefix;
    std::string label;
    bool labelDimmed = false;
    bool warning = false;
    std::optional<bool> led;

    UI::PopupMenu menu;
    IconShape chevron {*this};
};

// The text editor every field in the app is: eacp's TextEditor without its
// frame, in the app's face, with what upstream does on blur and Return.
void styleTextField(UI::TextEditor& editor, float pointSize = 13.f);
} // namespace MagnetaPlayer
