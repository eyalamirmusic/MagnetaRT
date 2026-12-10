add_library(magneta-core STATIC)

# Lib/ is the include root, so a header of ours is spelled
# <MagnetaRT/Core/Core.h>, beside eacp's own <eacp/...>.
target_include_directories(magneta-core PUBLIC ${CMAKE_CURRENT_LIST_DIR}/../../)

target_link_libraries(magneta-core PUBLIC eacp-core)

target_sources(magneta-core PRIVATE
        Utils/Version.cpp)

# The one place the library's own version lives is project(), so read it from
# there rather than keeping a second copy in the source that can drift.
target_compile_definitions(magneta-core PRIVATE
        MAGNETA_RT_VERSION_MAJOR=${PROJECT_VERSION_MAJOR}
        MAGNETA_RT_VERSION_MINOR=${PROJECT_VERSION_MINOR}
        MAGNETA_RT_VERSION_PATCH=${PROJECT_VERSION_PATCH})

magneta_set_default_target_setting(magneta-core)
magneta_enable_unity_build(magneta-core)
magneta_add_ide_sources(magneta-core)
