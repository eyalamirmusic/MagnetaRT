add_subdirectory(Core)

# The seam every backend sits behind: model paths, sampling parameters, and the
# lock-free render call the audio thread makes. Names no backend of its own,
# so it builds everywhere; NullEngine is the silent one that also does.
add_subdirectory(Engine)

# Magenta RealTime through magentart::core: MLX on Metal, Apple Silicon only.
if (TARGET magentart::core)
    add_subdirectory(Magenta)
endif ()

# The models rewritten in eacp's GPU DSL: ComputeProgram kernels over eacp-gpu,
# which is cross-platform, so this builds everywhere the Magenta backend does
# not. The kernels themselves are not in the MagnetaRT target.
add_subdirectory(EDSL)

# The Engine over the EDSL models (EDSLEngine). Built by default so the
# backends can hand it out on request — createEngine(EngineKind::EDSL), or
# MAGNETA_ENGINE=edsl for createDefaultEngine() — while the default engine
# stays Magenta wherever that is built.
option(MAGNETA_RT_ENABLE_EDSL_ENGINE "Build the eacp GPU-DSL engine backend (EDSLEngine)" ON)

if (MAGNETA_RT_ENABLE_EDSL_ENGINE)
    add_subdirectory(EDSL/Engine)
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
