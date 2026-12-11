#pragma once

#include "Session.h"
#include "UI/BottomBar.h"
#include "UI/Panels.h"
#include "UI/PromptPanel.h"

#include "Model/QwertyKeyboard.h"

#include <string>

namespace MagnetaPlayer
{
// The window's one component tree, laid out as the MRT2 app's App.tsx lays
// out its page: the prompt panel on the left, the global controls, note
// controls and memory banks on the right, the transport, piano and meters
// along the bottom.
//
// Every control talks to the Session, and every control the active engine's
// Capabilities do not offer is greyed out.
class MainRoot final : public UI::Component
{
public:
    explicit MainRoot(Session& sessionToUse);

    // Everything that changes on a tick. From the window's timer.
    void refresh();

    // Puts the controls where the engine is (after a load).
    void showEngineState();

    // Switches the prompt panel to the 2D surface, where the engine allows it.
    void showSurface() { prompts.showSurfaceView(); }

    void paint(UI::Graphics& g) override;
    void resized() override;
    bool keyDown(const UI::KeyEvent& event) override;
    bool keyUp(const UI::KeyEvent& event) override;
    void focusLost() override;

private:
    void wireControls();
    void applyCapabilities(const MRT::Capabilities& capabilities);
    UI::PopupMenu buildMidiMenu();
    void releaseQwertyNotes();
    void updateOctave();
    void setActiveBank(std::string name);
    bool qwertyIsLive() const;
    std::string statusLine() const;

    Session& session;

    PromptPanel prompts {session};
    GlobalControls global;
    NoteControls notes;
    MemoryBanks banks;
    BottomBar bottom;
    VolumePopup volumePopup;
    TooltipLayer tooltips;

    QwertyKeyboard qwerty;
    std::string message;
    std::string lastSessionStatus;
    std::string shownStatus;
    std::string activeBank;
    double clock = 0.0;
    float lastVolume = 0.f;
};

class MainPanel final : public UI::ComponentHost
{
public:
    explicit MainPanel(Session& session);

    void refresh() { root.refresh(); }
    void showEngineState() { root.showEngineState(); }
    void showSurface() { root.showSurface(); }

private:
    MainRoot root;
};
} // namespace MagnetaPlayer
