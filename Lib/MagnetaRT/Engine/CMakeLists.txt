add_library(magneta-engine STATIC)

target_link_libraries(magneta-engine PUBLIC magneta-core)

target_sources(magneta-engine PRIVATE
        ContextFiles.cpp
        Engine.cpp
        ModelFiles.cpp
        NullEngine.cpp
        Parameters.cpp)

magneta_set_default_target_setting(magneta-engine)
magneta_enable_unity_build(magneta-engine)
magneta_add_ide_sources(magneta-engine)
