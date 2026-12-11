#include "PromptPanel.h"

#include "Model/AudioFile.h"

#include <eacp/Core/Core.h>

#include <algorithm>
#include <cmath>
#include <filesystem>

namespace MagnetaPlayer
{
namespace
{
constexpr auto headerTop = 12.f;
constexpr auto headerHeight = 32.f;
constexpr auto sidePadding = 16.f;
constexpr auto rowHeight = 40.f;
constexpr auto rowGap = 10.f;
constexpr auto promptBoxWidth = 224.f;
constexpr auto inputHeight = 44.f;
constexpr auto strengthHeight = 20.f;

std::string trimmed(std::string text)
{
    const auto first = text.find_first_not_of(" \t\r\n");

    if (first == std::string::npos)
        return {};

    const auto last = text.find_last_not_of(" \t\r\n");
    return text.substr(first, last - first + 1);
}

std::string folderName(const std::string& path)
{
    auto location = std::filesystem::path {path};

    if (location.extension() == ".mlxfn")
        location = location.parent_path();

    return location.filename().string();
}
} // namespace

// ---- ViewSwitcher ----------------------------------------------------------

namespace
{
const char* const tabNames[] = {"Prompts", "Surface"};
const auto tabFace = [] { return Style::font(14.f, 600); };
} // namespace

ViewSwitcher::ViewSwitcher()
{
    setInterceptsMouseClicks(true);
    setMouseCursor(eacp::Graphics::MouseCursor::PointingHand);
}

float ViewSwitcher::getPreferredWidth() const
{
    return tabArea(1).right() + 2.f;
}

UI::Rect ViewSwitcher::tabArea(int index) const
{
    auto x = 2.f;

    for (auto i = 0; i < index; ++i)
        x += measureText(tabNames[i], tabFace()) + 28.f;

    return {x, 2.f, measureText(tabNames[index], tabFace()) + 28.f, getHeight() - 4.f};
}

void ViewSwitcher::setSelected(int index)
{
    if (selected != index)
    {
        selected = index;
        repaint();
    }
}

void ViewSwitcher::setSurfaceEnabled(bool isEnabled)
{
    if (surfaceEnabled != isEnabled)
    {
        surfaceEnabled = isEnabled;
        repaint();
    }
}

void ViewSwitcher::mouseUp(const UI::MouseEvent& event)
{
    for (auto i = 0; i < 2; ++i)
    {
        if (!tabArea(i).contains(event.position) || i == selected)
            continue;

        if (i == 1 && !surfaceEnabled)
            return;

        setSelected(i);
        onChange(i);
    }
}

void ViewSwitcher::mouseMove(const UI::MouseEvent& event)
{
    auto now = -1;

    for (auto i = 0; i < 2; ++i)
        if (tabArea(i).contains(event.position))
            now = i;

    if (now != hovered)
    {
        hovered = now;
        repaint();
    }
}

void ViewSwitcher::mouseExit(const UI::MouseEvent&)
{
    hovered = -1;
    repaint();
}

void ViewSwitcher::paint(UI::Graphics& g)
{
    const auto width = getPreferredWidth();
    g.setColour(Style::grey900);
    g.fillRoundedRect({0.f, 0.f, width, getHeight()}, 6.f);

    g.setFont(tabFace());

    for (auto i = 0; i < 2; ++i)
    {
        const auto tab = tabArea(i);
        const auto isSelected = i == selected;
        const auto enabled = i == 0 || surfaceEnabled;

        if (isSelected)
        {
            g.setColour(Style::hex(0xe8eaed));
            g.fillRoundedRect(tab, 4.f);
        }

        auto colour = isSelected ? Style::hex(0x1a1a1d)
                      : (hovered == i && enabled) ? UI::Color::white()
                                                  : Style::hex(0xa3a3a5);

        if (!enabled)
            colour = colour.withAlpha(0.4f);

        g.setColour(colour);
        g.drawText(tabNames[i], tab, UI::Justification::Centred);
    }
}

// ---- PromptRow ----------------------------------------------------------------

PromptRow::PromptRow()
{
    styleTextField(field, 13.f);
    field.setPlaceholder("Add a prompt");
    field.onReturnKey = [this](const std::string&)
    {
        commit();
        field.giveAwayKeyboardFocus();
    };
    field.onEscapeKey = [this]
    {
        field.setText(committedText);
        field.giveAwayKeyboardFocus();
    };
    field.onFocusChange = [this](bool focused)
    {
        if (!focused)
            commit();
    };

    close.setIconSize(18.f);
    close.setIconColour(UI::Color::white(0.7f));
    close.setTooltip("Remove prompt");
    close.onClick = [this] { onRemove(); };

    weight.onValueChange = [this](float value) { onWeightChange(value); };

    addChildren({field, close, weight});
}

void PromptRow::show(const PromptEntry& entry, bool encoding, bool isFailed, bool isLive)
{
    const auto changed = isAudio != entry.isAudio || failed != isFailed || live != isLive
                         || audioName != entry.text;

    isAudio = entry.isAudio;
    failed = isFailed;
    live = isLive;
    audioName = entry.text;

    field.setVisible(!isAudio);

    if (!field.hasKeyboardFocus() && committedText != entry.text)
    {
        committedText = entry.text;
        field.setText(entry.text);
    }

    field.setColour(failed ? Style::warning : Style::foreground);
    close.setSpinning(encoding);
    weight.setColour(Style::promptColour(entry.colorIndex));

    if (!weight.isEnabled() || std::abs(weight.getValue() - entry.weight) > 1e-4f)
        weight.setValue(entry.weight);

    if (changed)
    {
        resized();
        repaint();
    }
}

void PromptRow::setTextEditable(bool canEdit)
{
    field.setReadOnly(!canEdit);
}

void PromptRow::setWeightEnabled(bool isEnabled)
{
    weight.setEnabled(isEnabled);
}

void PromptRow::commit()
{
    const auto text = trimmed(field.getText());

    if (text == committedText)
        return;

    // An emptied row keeps what it had: upstream's input reverts too.
    if (text.empty())
    {
        field.setText(committedText);
        return;
    }

    committedText = text;
    onTextCommit(text);
}

UI::Rect PromptRow::boxArea() const
{
    return {0.f, 0.f, promptBoxWidth, getHeight()};
}

void PromptRow::resized()
{
    const auto box = boxArea();
    close.setBounds({box.right() - 4.f - 32.f, box.center().y - 16.f, 32.f, 32.f});

    // TextEditor insets its text by 6 points; upstream's starts 16 in.
    const auto textX = 16.f - 6.f;
    field.setBounds({textX, 0.f, box.right() - 36.f - textX, box.h});
    audioIcon.set(Icon::AudioFile, {16.f, box.center().y - 9.f, 18.f, 18.f});

    const auto sliderX = box.right() + 16.f;
    weight.setBounds({sliderX, box.center().y - 10.f, getWidth() - sliderX, 20.f});
}

void PromptRow::paint(UI::Graphics& g)
{
    const auto box = boxArea();
    const auto alpha = live ? 1.f : 0.45f;

    g.setColour((isMouseOver() ? Style::raisedHover : Style::raised).withAlpha(alpha));
    g.fillRoundedRect(box, 5.f);

    if (failed)
    {
        g.setColour(Style::warning.withAlpha(0.8f));
        g.drawRoundedRect(box.inset(0.5f), 5.f, 1.f);
    }

    if (!isAudio)
        return;

    audioIcon.fill(g, UI::Color::white(0.7f * alpha));

    auto scope = UI::Graphics::ScopedState {g};
    const auto textArea = UI::Rect {16.f + 18.f + 8.f, 0.f,
                                    box.right() - 36.f - 42.f, box.h};
    g.reduceClipRegion(textArea);
    g.setFont(Style::font(13.f, 500));
    g.setColour((failed ? Style::warning : Style::foreground).withAlpha(alpha));
    g.drawText(audioName, textArea);
}

// ---- PromptPanel ----------------------------------------------------------------

void PromptPanel::ListContent::resized()
{
    if (rows == nullptr)
        return;

    auto y = sidePadding;

    for (auto& row: *rows)
    {
        row->setBounds({sidePadding, y, getWidth() - sidePadding * 2.f, rowHeight});
        y += rowHeight + rowGap;
    }
}

PromptPanel::PromptPanel(Session& sessionToUse)
    : session(sessionToUse)
{
    capabilities = session.getCapabilities();

    switcher.onChange = [this](int index) { showSurface(index == 1); };

    modelSelector.buildMenu = [this] { return buildModelMenu(); };
    modelSelector.menuMinimumWidth = 215.f;

    listContent.rows = &rowViews;
    viewport.setContent(listContent);
    viewport.setDrawsBackground(false);
    viewport.setScrollbarsShown(false, true);

    auto scrollbar = UI::ScrollbarStyle {};
    scrollbar.track = UI::Color::transparent();
    scrollbar.thumb = UI::Color::white(0.2f);
    scrollbar.thickness = 6.f;
    viewport.setScrollbarStyle(scrollbar);

    surface.onWeightsChange = [this](const std::vector<float>& weights)
    {
        for (auto i = 0u; i < rows.size() && i < weights.size(); ++i)
            rows[i].weight = weights[i];

        commitWeights();
        updateRows();
    };
    surface.onAddPrompt = [this](SurfacePoint at) { addTextPrompt(deck.deal(), at); };
    surface.onDeletePrompt = [this](int index) { removeRow(index); };
    surface.onTextChange = [this](int index, const std::string& text)
    {
        if (index < (int) rows.size() && !rows[(size_t) index].isAudio)
        {
            rows[(size_t) index].text = text;
            commitPrompts();
            updateRows();
            updateSurface();
        }
    };

    styleTextField(input, 13.f);
    input.setPlaceholder("Type a prompt or upload a sample");
    input.onReturnKey = [this](const std::string&) { submitInput(); };
    input.onTextChange = [this](const std::string&) { updateInputBar(); };
    input.onEscapeKey = [this] { input.giveAwayKeyboardFocus(); };

    dice.setIconSize(20.f);
    dice.setIconColour(Style::muted);
    dice.setTooltip("Random prompt");
    dice.onClick = [this] { addTextPrompt(deck.deal()); };

    upload.setIconSize(20.f);
    upload.setIconColour(Style::muted);
    upload.setTooltip("Upload an audio prompt (WAV, FLAC or MP3)");
    upload.onClick = [this]
    {
        auto options = eacp::Apps::FilePickerOptions {};
        options.title = "Choose an audio prompt";

        for (const auto& extension: getReadableAudioExtensions())
            options.allowedExtensions.push_back(extension);

        eacp::Apps::chooseFileAsync(options,
                                    [this](std::optional<std::string> path)
                                    {
                                        if (path)
                                            addAudioPrompt(*path);
                                    });
    };

    add.setIconSize(20.f);
    add.setIconColour(UI::Color::white());
    add.setTooltip("Add prompt");
    add.onClick = [this] { submitInput(); };

    strength.setInfo("Controls how strongly the model adheres to your prompts. Higher "
                     "values follow them more closely; lower values give the model "
                     "more freedom.");

    addChildren({switcher, modelSelector, viewport, surface, input, dice, upload, add,
                 strength});
    surface.setVisible(false);

    // Upstream starts with the deck's first two suggestions at full weight.
    for (auto i = 0; i < 2; ++i)
    {
        rows.push_back({nextId++, deck.at(i), 1.f, false, nextColour++, nullptr});
    }

    rebuildRows();
    commitPrompts();
    refresh();
}

bool PromptPanel::isTyping() const
{
    if (input.hasKeyboardFocus())
        return true;

    for (const auto& row: rowViews)
        if (row->isEditing())
            return true;

    return false;
}

void PromptPanel::recommit()
{
    commitPrompts();
}

void PromptPanel::commitPrompts()
{
    session.setPrompts(rows);
}

void PromptPanel::commitWeights()
{
    if (capabilities.liveReweighting)
        session.setPromptWeights(rows);
    else
        session.setPrompts(rows);
}

void PromptPanel::addTextPrompt(const std::string& text, std::optional<SurfacePoint> at)
{
    if ((int) rows.size() >= maxRows() || text.empty())
        return;

    if (at)
        surface.placeNextNode((int) rows.size(), *at);

    rows.push_back({nextId++, text, 1.f, false, nextColour++ % Style::promptColourCount,
                    nullptr});
    rebuildRows();

    if (showingSurface)
    {
        const auto weights = surface.computeWeights();

        for (auto i = 0u; i < rows.size() && i < weights.size(); ++i)
            rows[i].weight = weights[i];
    }

    commitPrompts();
    updateRows();
    updateSurface();
    updateInputBar();
}

void PromptPanel::addAudioPrompt(const std::string& path)
{
    if ((int) rows.size() >= maxRows())
        return;

    const auto id = nextId++;
    rows.push_back({id, fileNameOf(path), 1.f, true,
                    nextColour++ % Style::promptColourCount, nullptr});
    rebuildRows();
    commitPrompts();
    updateSurface();
    updateInputBar();

    session.decodeAudioPrompt(
        path,
        [this, id](Session::AudioClip clip, const std::string& error)
        {
            const auto row = std::find_if(rows.begin(),
                                          rows.end(),
                                          [id](const auto& entry) { return entry.id == id; });

            if (row == rows.end())
                return;

            if (clip == nullptr)
            {
                onMessage(error.empty() ? "Could not read the audio file" : error);
                removeRow((int) (row - rows.begin()));
                return;
            }

            row->audio = std::move(clip);
            commitPrompts();
            updateRows();
            updateSurface();
        });
}

void PromptPanel::removeRow(int index)
{
    if (index < 0 || index >= (int) rows.size())
        return;

    rows.erase(rows.begin() + index);
    surface.removeNodeAt(index);
    rebuildRows();

    if (showingSurface)
    {
        const auto weights = surface.computeWeights();

        for (auto i = 0u; i < rows.size() && i < weights.size(); ++i)
            rows[i].weight = weights[i];
    }

    commitPrompts();
    updateRows();
    updateSurface();
    updateInputBar();
}

void PromptPanel::submitInput()
{
    const auto text = trimmed(input.getText());

    if (text.empty() || (int) rows.size() >= maxRows())
        return;

    input.setText({});
    addTextPrompt(text);
}

void PromptPanel::rebuildRows()
{
    while (rowViews.size() > rows.size())
    {
        listContent.removeChildComponent(*rowViews.back());
        rowViews.pop_back();
    }

    while (rowViews.size() < rows.size())
    {
        auto row = std::make_unique<PromptRow>();
        const auto index = (int) rowViews.size();

        row->onTextCommit = [this, index](const std::string& text)
        {
            if (index < (int) rows.size())
            {
                rows[(size_t) index].text = text;
                commitPrompts();
                updateSurface();
            }
        };
        row->onWeightChange = [this, index](float value)
        {
            if (index < (int) rows.size())
            {
                rows[(size_t) index].weight = value;
                commitWeights();
                updateSurface();
            }
        };
        row->onRemove = [this, index] { removeRow(index); };

        listContent.addAndMakeVisible(*row);
        rowViews.push_back(std::move(row));
    }

    const auto height = sidePadding * 2.f
                        + (float) rows.size() * (rowHeight + rowGap) - rowGap;
    listContent.setBounds({0.f, 0.f, viewport.getWidth(), std::max(height, 0.f)});
    viewport.setContentSize(viewport.getWidth(), std::max(height, 0.f));
    listContent.resized();
    updateRows();
}

void PromptPanel::updateRows()
{
    // An engine without multiplePrompts plays only the heaviest active text
    // slot (the first of equals), as MRT::Capabilities says.
    auto playing = -1;

    for (auto i = 0u; i < rows.size(); ++i)
    {
        const auto& entry = rows[i];

        if (!entry.isAudio && entry.weight > 0.f
            && (playing < 0 || entry.weight > rows[(size_t) playing].weight))
            playing = (int) i;
    }

    for (auto i = 0u; i < rows.size(); ++i)
    {
        const auto& entry = rows[i];
        const auto state = session.getPromptState((int) i);
        const auto encoding = (entry.isAudio && entry.audio == nullptr)
                              || state == MRT::PromptState::Encoding;
        const auto failed = state == MRT::PromptState::Failed;

        const auto live = capabilities.multiplePrompts || (int) i == playing;
        const auto canEditText = entry.isAudio ? false : capabilities.textPrompts;

        auto& view = *rowViews[i];
        view.show(entry, encoding && session.hasModel(), failed, live);
        view.setTextEditable(canEditText);
        view.setWeightEnabled(!showingSurface && live
                              && (capabilities.liveReweighting || capabilities.textPrompts));
    }
}

void PromptPanel::updateSurface()
{
    auto nodes = std::vector<SurfaceNode> {};

    for (auto i = 0u; i < rows.size(); ++i)
    {
        const auto& entry = rows[i];
        const auto state = session.getPromptState((int) i);
        nodes.push_back({entry.text,
                         entry.colorIndex,
                         entry.isAudio,
                         session.hasModel()
                             && ((entry.isAudio && entry.audio == nullptr)
                                 || state == MRT::PromptState::Encoding)});
    }

    surface.setNodes(nodes);
}

void PromptPanel::updateInputBar()
{
    const auto full = (int) rows.size() >= maxRows();
    const auto hasText = !trimmed(input.getText()).empty();

    input.setPlaceholder(full ? "6 prompts maximum" : "Type a prompt or upload a sample");
    input.setReadOnly(full || !capabilities.textPrompts);
    dice.setEnabled(!full && capabilities.textPrompts);
    upload.setEnabled(!full && capabilities.audioPrompts);
    add.setEnabled(!full && hasText && capabilities.textPrompts);
    repaint();
}

void PromptPanel::showSurface(bool shouldShow)
{
    showingSurface = shouldShow;
    switcher.setSelected(shouldShow ? 1 : 0);
    viewport.setVisible(!shouldShow);
    surface.setVisible(shouldShow);

    if (shouldShow)
    {
        updateSurface();
        const auto weights = surface.computeWeights();

        for (auto i = 0u; i < rows.size() && i < weights.size(); ++i)
            rows[i].weight = weights[i];

        commitWeights();
    }

    updateRows();
}

void PromptPanel::refresh()
{
    const auto now = session.getCapabilities();

    if (now != capabilities)
    {
        capabilities = now;
        updateInputBar();
    }

    const auto surfaceAllowed = capabilities.multiplePrompts && capabilities.liveReweighting;
    switcher.setSurfaceEnabled(surfaceAllowed);

    if (showingSurface && !surfaceAllowed)
        showSurface(false);

    strength.setEnabled(capabilities.styleGuidance);

    updateRows();

    if (showingSurface)
        updateSurface();

    // The model selector.
    switch (session.getState())
    {
        case ModelState::Unloaded:
            modelSelector.setLabel("Select model\xE2\x80\xA6", true);
            modelSelector.setWarning(false);
            break;
        case ModelState::Loading:
            modelSelector.setLabel("Loading " + folderName(session.getPaths().model)
                                       + "\xE2\x80\xA6",
                                   true);
            modelSelector.setWarning(false);
            break;
        case ModelState::Ready:
            modelSelector.setLabel(folderName(session.getPaths().model));
            modelSelector.setWarning(false);
            break;
        case ModelState::Failed:
            modelSelector.setLabel(folderName(session.getPaths().model));
            modelSelector.setWarning(true);
            break;
    }

    modelSelector.setTooltip(session.getState() == ModelState::Failed
                                 ? session.getStateMessage()
                                 : session.getEngineName() + " engine");
    modelSelector.setEnabled(session.hasBackend()
                             && session.getState() != ModelState::Loading);
}

void PromptPanel::loadModelFolder(const std::string& folder)
{
    auto paths = session.getPaths();
    paths.model = folder;

    if (paths.resources.empty())
        paths.resources = MRT::getDefaultModelPaths().resources;

    paths.prefillEncoder.clear();
    session.load(paths);
}

UI::PopupMenu PromptPanel::buildModelMenu()
{
    auto menu = UI::PopupMenu {};
    const auto directory = session.getModelsDirectory();
    const auto current = folderName(session.getPaths().model);
    const auto models = session.findLocalModels();

    for (const auto& name: models)
    {
        const auto path = (std::filesystem::path {directory} / name).string();
        menu.addItem(name,
                     [this, path] { loadModelFolder(path); },
                     true,
                     session.hasModel() && name == current);
    }

    if (models.empty())
        menu.addItem("No models in " + directory, [] {}, false);

    menu.addSeparator();
    menu.addItem("Select custom folder\xE2\x80\xA6",
                 [this]
                 {
                     auto options = eacp::Apps::FilePickerOptions {};
                     options.title = "Choose a model folder";
                     options.initialDirectory = session.getModelsDirectory();
                     eacp::Apps::chooseDirectoryAsync(
                         options,
                         [this](std::optional<std::string> folder)
                         {
                             if (folder)
                                 loadModelFolder(*folder);
                         });
                 });
    menu.addItem("Select resources folder\xE2\x80\xA6",
                 [this]
                 {
                     auto options = eacp::Apps::FilePickerOptions {};
                     options.title = "Choose the resources folder (holding musiccoca/)";
                     options.initialDirectory = MRT::getMagentaHome();
                     eacp::Apps::chooseDirectoryAsync(
                         options,
                         [this](std::optional<std::string> folder)
                         {
                             if (!folder)
                                 return;

                             auto paths = session.getPaths();
                             paths.resources = *folder;
                             session.load(paths);
                         });
                 });

    return menu;
}

void PromptPanel::paint(UI::Graphics& g)
{
    g.fillAll(Style::promptPanel);

    // The new-prompt bar's field.
    const auto bar = input.getBounds();
    const auto wrapper = UI::Rect {sidePadding, bar.y, add.getBounds().x - 10.f - sidePadding,
                                   bar.h};
    const auto full = (int) rows.size() >= maxRows();

    g.setColour(Style::raised.withAlpha(full ? 0.45f : 1.f));
    g.fillRoundedRect(wrapper, 5.f);
}

void PromptPanel::resized()
{
    auto area = getLocalBounds();

    // Header.
    switcher.setBounds({sidePadding, headerTop, switcher.getPreferredWidth(), headerHeight});
    modelSelector.setBounds({area.w - sidePadding - 215.f, headerTop, 215.f, headerHeight});
    area.removeFromTop(headerTop + headerHeight);

    // The new-prompt bar at the bottom (padding 10 16), Prompt Strength over
    // it (padding 10 16 0).
    auto bar = area.removeFromBottom(inputHeight + 20.f).inset(sidePadding, 10.f);
    strength.setBounds(area.removeFromBottom(strengthHeight).inset(sidePadding, 0.f));
    area.removeFromBottom(10.f);

    add.setBounds({bar.right() - 36.f, bar.center().y - 18.f, 36.f, 36.f});
    const auto wrapperRight = bar.right() - 36.f - 10.f;
    upload.setBounds({wrapperRight - 4.f - 36.f, bar.center().y - 18.f, 36.f, 36.f});
    dice.setBounds({wrapperRight - 4.f - 72.f, bar.center().y - 18.f, 36.f, 36.f});
    input.setBounds({bar.x + 10.f, bar.y, dice.getBounds().x - bar.x - 14.f, bar.h});

    // The list or the surface.
    viewport.setBounds(area);
    surface.setBounds(area.inset(sidePadding, 8.f));
    rebuildRows();
}
} // namespace MagnetaPlayer
