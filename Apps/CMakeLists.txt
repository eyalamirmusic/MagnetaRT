set(CMAKE_FOLDER Apps)

# The player needs eacp's widget tier, which eacp builds on macOS and Windows,
# and a backend that generates something — which today is Magenta RealTime on
# Apple Silicon only. Once the models run on eacp's GPU DSL the second
# condition goes away.
if (TARGET eacp-ui AND TARGET magneta-magenta)
    add_subdirectory(Demo)
else ()
    message(STATUS "MagnetaRT: MagnetaPlayer skipped (needs eacp-ui and the "
            "Magenta backend, which is macOS/Apple Silicon only)")
endif ()

# Headless tools: no window and no audio device, only a backend that generates.
if (TARGET magneta-magenta)
    add_subdirectory(Tools)
else ()
    message(STATUS "MagnetaRT: MagnetaRender skipped (needs the Magenta "
            "backend, which is macOS/Apple Silicon only)")
endif ()
