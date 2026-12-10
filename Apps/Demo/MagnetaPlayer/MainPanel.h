#pragma once

#include "Session.h"

#include <eacp/UI/UI.h>

#include <string>

namespace MagnetaPlayer
{
namespace UI = eacp::UI;

// A caption, a fader and the value it is at, for one sampling parameter.
struct ParameterRow
{
    explicit ParameterRow(std::string caption);

    UI::Label caption;
    UI::Slider slider;
    UI::Label value;
};

// The window's one component tree: where the model is, what to play, how to
// sample it, and whether it is playing.
class MainRoot final : public UI::Component
{
public:
    explicit MainRoot(Session& sessionToUse);

    // Everything that changes on a tick.
    void refresh();

    void paint(UI::Graphics& g) override;
    void resized() override;

private:
    void wireControls();
    void loadFromFields();
    void applyPrompt();
    void applySampling();
    void togglePlayback();

    void applyPlayButtonState();
    void showSampling(const MRT::Sampling& sampling);

    std::string statusText() const;
    std::string footerText() const;

    Session& session;

    UI::Label title {"MagnetaRT"};
    UI::Label status;

    UI::Label modelCaption {"model"};
    UI::TextEditor modelField;
    UI::Label resourcesCaption {"resources"};
    UI::TextEditor resourcesField;
    UI::Button loadButton {"Load"};

    UI::Label promptCaption {"prompt"};
    UI::TextEditor promptField;
    UI::Button promptButton {"Set"};

    ParameterRow temperature {"temperature"};
    ParameterRow topK {"top-k"};
    ParameterRow guidance {"guidance"};

    UI::Button playButton {"Play"};

    UI::Label footer;
    UI::Label errorLine;

    // What the button is already showing, so a tick that changed nothing
    // about it does not repaint it.
    // Start as the default accent draws them, so the first refresh greys
    // whichever is not available yet.
    bool playIsAvailable = true;
    bool playShowsStop = false;
    bool loadIsAvailable = true;
};

class MainPanel final : public UI::ComponentHost
{
public:
    explicit MainPanel(Session& session);

    void refresh() { root.refresh(); }

private:
    MainRoot root;
};
} // namespace MagnetaPlayer
