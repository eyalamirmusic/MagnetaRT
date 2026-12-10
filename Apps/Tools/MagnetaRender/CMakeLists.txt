add_executable(MagnetaRender
        Main.cpp)

# MakeASoundFiles for the WAV writer. No audio device is opened: the engine is
# pulled from directly, so this runs headless and makes no sound.
target_link_libraries(MagnetaRender PRIVATE MagnetaRT MakeASoundFiles)

magneta_set_default_target_setting(MagnetaRender)

# MLX finds its Metal kernels in mlx.metallib beside the executable.
magneta_copy_mlx_metallib(MagnetaRender)
