add_library(magneta-edsl-engine STATIC)

# The Engine over the EDSL models: magneta-edsl's kernels and decoder behind
# MRT::Engine. A module of its own, beside the kernels rather than in
# magneta-edsl, so the kernel library stays free of the engine seam and the
# backends pick this up only when asked to (MAGNETA_RT_ENABLE_EDSL_ENGINE).
target_link_libraries(magneta-edsl-engine PUBLIC magneta-engine magneta-edsl)

target_sources(magneta-edsl-engine PRIVATE
        DepthformerTokenSource.cpp
        EDSLEngine.cpp
        MusicCoCaEncoder.cpp
        NoteConditioning.cpp
        ReplayTokenSource.cpp)

# MusicCoCa's text tower runs on TFLite and SentencePiece. For now they are the
# targets magenta-realtime fetches, so prompts encode where the Magenta backend
# is built; elsewhere MusicCoCaEncoder::isAvailable() is false and a text
# prompt reports Failed. PRIVATE: no header of theirs leaves this module.
if (TARGET tensorflow-lite AND TARGET sentencepiece)
    target_link_libraries(magneta-edsl-engine PRIVATE tensorflow-lite sentencepiece)
    target_include_directories(magneta-edsl-engine PRIVATE
            $<TARGET_PROPERTY:sentencepiece,SOURCE_DIR>)
    target_compile_definitions(magneta-edsl-engine PRIVATE MAGNETA_EDSL_HAS_MUSICCOCA=1)
else ()
    target_compile_definitions(magneta-edsl-engine PRIVATE MAGNETA_EDSL_HAS_MUSICCOCA=0)
endif ()

magneta_set_default_target_setting(magneta-edsl-engine)
magneta_enable_unity_build(magneta-edsl-engine)
magneta_add_ide_sources(magneta-edsl-engine)
