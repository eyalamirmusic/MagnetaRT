# NO_MAIN: these reach the GPU, so they run inside eacp's event loop through
# the shared entry point in Tests/Support. eacp-cpu-compute runs the same
# kernels through eacp's CPU interpreter, which needs no device, so every check
# also runs on a machine without one.
magneta_add_test_executable(EDSLTests
        NO_MAIN
        SOURCES
        RMSNormTests.cpp
        LM/AttentionTests.cpp
        LM/Bench.cpp
        LM/DepthformerTests.cpp
        LM/EmbeddingTests.cpp
        LM/MatVecTests.cpp
        LM/NormTests.cpp
        LM/PointwiseTests.cpp
        LM/SamplerTests.cpp
        ${MAGNETA_GPU_TEST_MAIN}
        TARGETS magneta-edsl magneta-engine eacp-cpu-compute)

# The SpectroStream codec's kernels, in an executable of their own so the codec
# and the LM can be built and iterated on independently.
magneta_add_test_executable(EDSLCodecTests
        NO_MAIN
        SOURCES
        Codec/ConvTests.cpp
        Codec/DecoderTimingTests.cpp
        Codec/EDSLEngineTests.cpp
        Codec/EDSLParityTests.cpp
        Codec/ElementwiseTests.cpp
        Codec/InverseStftTests.cpp
        Codec/MusicCoCaTests.cpp
        Codec/SafeTensorsTests.cpp
        Codec/SpectroStreamDecoderTests.cpp
        Codec/SpectroStreamEncoderTests.cpp
        ${MAGNETA_GPU_TEST_MAIN}
        TARGETS magneta-edsl magneta-edsl-engine magneta-engine eacp-cpu-compute)

# MusicCoCaTests compares the EDSL encoder's tokens with magentart's own, where
# magentart is built.
if (TARGET magentart::core)
    target_link_libraries(EDSLCodecTests PRIVATE magentart::core)
    target_compile_definitions(EDSLCodecTests PRIVATE MAGNETA_TEST_HAS_MAGENTART=1)
    magneta_copy_mlx_metallib(EDSLCodecTests)
else ()
    target_compile_definitions(EDSLCodecTests PRIVATE MAGNETA_TEST_HAS_MAGENTART=0)
endif ()
