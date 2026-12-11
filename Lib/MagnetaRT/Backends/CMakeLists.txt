add_library(magneta-backends STATIC)

target_link_libraries(magneta-backends PUBLIC magneta-engine)

# Decided here, once, from what Lib/MagnetaRT/CMakeLists.txt built, so a caller
# asks createDefaultEngine() rather than testing a macro of its own.
if (TARGET magneta-magenta)
    target_link_libraries(magneta-backends PRIVATE magneta-magenta)
    target_compile_definitions(magneta-backends PRIVATE MAGNETA_RT_HAS_MAGENTA=1)
else ()
    target_compile_definitions(magneta-backends PRIVATE MAGNETA_RT_HAS_MAGENTA=0)
endif ()

if (TARGET magneta-edsl-engine)
    target_link_libraries(magneta-backends PRIVATE magneta-edsl-engine)
    target_compile_definitions(magneta-backends PRIVATE MAGNETA_RT_HAS_EDSL=1)
else ()
    target_compile_definitions(magneta-backends PRIVATE MAGNETA_RT_HAS_EDSL=0)
endif ()

target_sources(magneta-backends PRIVATE
        Backends.cpp)

magneta_set_default_target_setting(magneta-backends)
magneta_enable_unity_build(magneta-backends)
magneta_add_ide_sources(magneta-backends)
