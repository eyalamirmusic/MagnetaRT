add_subdirectory(Core)

# The seam every backend sits behind: model paths, sampling parameters, and the
# lock-free render call the audio thread makes. Names no backend of its own,
# so it builds everywhere; NullEngine is the silent one that also does.
add_subdirectory(Engine)

# Magenta RealTime through magentart::core: MLX on Metal, Apple Silicon only.
# The eacp GPU-DSL rewrite of the models will be a sibling of this directory.
if (TARGET magentart::core)
    add_subdirectory(Magenta)
endif ()

# Which engine createDefaultEngine() hands out, decided by what was built.
add_subdirectory(Backends)

# The output device: MakeASound at 48 kHz stereo, pulling from an Engine.
add_subdirectory(Audio)

# The whole library, for consumers that don't want to name the modules they use.
add_library(MagnetaRT INTERFACE)
target_link_libraries(MagnetaRT INTERFACE
        magneta-core
        magneta-engine
        magneta-backends
        magneta-audio)
