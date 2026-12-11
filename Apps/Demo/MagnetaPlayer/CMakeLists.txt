# The app's logic that draws nothing: the prompt deck, the surface blend, the
# QWERTY map and the audio-file decoder. A library of its own so the tests
# reach it without a window.
add_library(magneta-player-model STATIC
        Model/AudioFile.cpp
        Model/PromptDeck.cpp
        Model/QwertyKeyboard.cpp
        Model/SurfaceWeights.cpp)

target_include_directories(magneta-player-model PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

# miniaudio is MakeASound's, built with its implementation; its decoder reads
# WAV, FLAC and MP3 and converts the rate and channel count in one pass.
target_link_libraries(magneta-player-model
        PUBLIC MagnetaRT
        PRIVATE miniaudio eacp-graphics)
magneta_set_default_warnings_level(magneta-player-model)

add_executable(MagnetaPlayer
        Main.cpp
        MainPanel.cpp
        Session.cpp
        UI/BottomBar.cpp
        UI/Controls.cpp
        UI/Icons.cpp
        UI/Panels.cpp
        UI/PromptPanel.cpp
        UI/PromptSurface.cpp
        UI/Style.cpp)

target_link_libraries(MagnetaPlayer PRIVATE magneta-player-model MagnetaRT eacp-ui eacp-svg)

set(BUNDLE_ID "com.eacp.magnetart.player")

set_target_properties(MagnetaPlayer PROPERTIES
        MACOSX_BUNDLE TRUE
        MACOSX_BUNDLE_BUNDLE_NAME "MagnetaRT"
        MACOSX_BUNDLE_GUI_IDENTIFIER ${BUNDLE_ID}
        XCODE_ATTRIBUTE_PRODUCT_BUNDLE_IDENTIFIER ${BUNDLE_ID})

eacp_set_gui_subsystem(MagnetaPlayer)
magneta_set_default_target_setting(MagnetaPlayer)

# MLX finds its Metal kernels in mlx.metallib beside the executable, here
# Contents/MacOS. The weights are not bundled: they are hundreds of MB to GBs
# and live where Magenta RealTime's tools put them (see README.md).
magneta_copy_mlx_metallib(MagnetaPlayer)
