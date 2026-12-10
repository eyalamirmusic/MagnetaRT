add_executable(MagnetaPlayer
        Main.cpp
        MainPanel.cpp
        Session.cpp)

target_link_libraries(MagnetaPlayer PRIVATE MagnetaRT eacp-ui)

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
