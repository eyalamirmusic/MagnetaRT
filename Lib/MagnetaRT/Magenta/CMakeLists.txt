add_library(magneta-magenta STATIC)

# magentart::core is PRIVATE: MLX, TFLite and SentencePiece stay behind
# MagentaEngine's pointer to the runner, so nothing above this module includes
# a header of theirs or needs their include paths.
target_link_libraries(magneta-magenta
        PUBLIC magneta-engine
        PRIVATE magentart::core)

target_sources(magneta-magenta PRIVATE
        MagentaEngine.cpp)

magneta_set_default_target_setting(magneta-magenta)
magneta_enable_unity_build(magneta-magenta)
magneta_add_ide_sources(magneta-magenta)
