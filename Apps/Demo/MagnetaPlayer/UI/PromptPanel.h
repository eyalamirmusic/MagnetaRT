#pragma once

#include "Controls.h"
#include "PromptSurface.h"
#include "Session.h"

#include "Model/PromptDeck.h"

#include <functional>
#include <memory>
#include <vector>

namespace MagnetaPlayer
{
// The "Prompts" / "Surface" tabs at the top of the prompt panel.
class ViewSwitcher final : public UI::Component
{
public:
    ViewSwitcher();

    void setSelected(int index);
    int getSelected() const { return selected; }
    void setSurfaceEnabled(bool isEnabled);

    std::function<void(int)> onChange = [](int) {};

    float getPreferredWidth() const;

    void paint(UI::Graphics& g) override;
    void mouseUp(const UI::MouseEvent& event) override;
    void mouseMove(const UI::MouseEvent& event) override;
    void mouseExit(const UI::MouseEvent& event) override;

private:
    UI::Rect tabArea(int index) const;

    int selected = 0;
    int hovered = -1;
    bool surfaceEnabled = true;
};

// One prompt row: the text (or the audio file's name) in a raised box with a
// close button, and the weight slider in the prompt's colour.
class PromptRow final : public UI::Component
{
public:
    PromptRow();

    // What the row shows. `encoding` spins the close button; `failed` marks
    // a prompt the encoder refused.
    void show(const PromptEntry& entry, bool encoding, bool failed, bool isLive);

    void setTextEditable(bool canEdit);
    void setWeightEnabled(bool isEnabled);
    bool isEditing() const { return field.hasKeyboardFocus(); }

    std::function<void(const std::string&)> onTextCommit = [](const std::string&) {};
    std::function<void(float)> onWeightChange = [](float) {};
    std::function<void()> onRemove = [] {};

    void paint(UI::Graphics& g) override;
    void resized() override;
    void mouseEnter(const UI::MouseEvent&) override { repaint(); }
    void mouseExit(const UI::MouseEvent&) override { repaint(); }

private:
    UI::Rect boxArea() const;
    void commit();

    UI::TextEditor field;
    IconButton close {Icon::Close, IconButton::Look::Ghost};
    PillSlider weight;
    IconShape audioIcon {*this};

    bool isAudio = false;
    bool failed = false;
    bool live = true;
    std::string committedText;
    std::string audioName;
};

// The left half of the window: the view switcher and the model selector, the
// prompt list or the surface, the new-prompt bar and Prompt Strength.
//
// It keeps the prompt rows - the MRT2 app's `prompts` state - and hands them
// to the session whenever they change.
class PromptPanel final : public UI::Component
{
public:
    explicit PromptPanel(Session& sessionToUse);

    // What changed on a tick: encoding states, the model, capabilities.
    void refresh();

    // Hands every row to the engine again (after a model load).
    void recommit();

    void setPlaying(bool isPlaying) { surface.setPlaying(isPlaying); }

    // The "Surface" tab, as if clicked.
    void showSurfaceView() { showSurface(true); }

    // Whether a text field in the panel has the keyboard, so the computer
    // keyboard leaves the piano alone.
    bool isTyping() const;

    // Something to tell the user (an audio file that would not decode).
    std::function<void(const std::string&)> onMessage = [](const std::string&) {};

    MagentaSlider strength {"Prompt Strength", 0.f, 5.f, 0.1f};

    void paint(UI::Graphics& g) override;
    void resized() override;

private:
    class ListContent final : public UI::Component
    {
    public:
        void resized() override;
        std::vector<std::unique_ptr<PromptRow>>* rows = nullptr;
    };

    int maxRows() const { return MRT::maxPrompts; }
    void addTextPrompt(const std::string& text, std::optional<SurfacePoint> at = {});
    void addAudioPrompt(const std::string& path);
    void removeRow(int index);
    void commitPrompts();
    void commitWeights();
    void rebuildRows();
    void updateRows();
    void updateSurface();
    void updateInputBar();
    void showSurface(bool shouldShow);
    void submitInput();
    UI::PopupMenu buildModelMenu();
    void loadModelFolder(const std::string& folder);

    Session& session;
    PromptDeck deck;

    std::vector<PromptEntry> rows;
    int nextId = 1;
    int nextColour = 0;

    ViewSwitcher switcher;
    Dropdown modelSelector {"model"};

    UI::Viewport viewport;
    ListContent listContent;
    std::vector<std::unique_ptr<PromptRow>> rowViews;

    PromptSurface surface;
    bool showingSurface = false;

    UI::TextEditor input;
    IconButton dice {Icon::Casino, IconButton::Look::Ghost};
    IconButton upload {Icon::Upload, IconButton::Look::Ghost};
    IconButton add {Icon::Add, IconButton::Look::Raised};

    MRT::Capabilities capabilities;
};
} // namespace MagnetaPlayer
