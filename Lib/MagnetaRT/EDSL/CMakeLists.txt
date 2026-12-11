add_library(magneta-edsl STATIC)

# eacp-gpu PUBLIC: every kernel here is a ComputeProgram whose uniforms and
# buffers are in the signatures of whatever holds one, so eacp's GPU headers
# and its Metal / D3D12 / Vulkan link line are part of this module's interface.
# The /Zc:preprocessor that EACP_SHADER needs on MSVC rides along the same way,
# being PUBLIC on eacp-gpu.
target_link_libraries(magneta-edsl PUBLIC magneta-core eacp-gpu)

target_sources(magneta-edsl PRIVATE
        RMSNorm.cpp)

# The depthformer LM's kernels.
target_sources(magneta-edsl PRIVATE
        LM/Attention.cpp
        LM/Depthformer.cpp
        LM/Embedding.cpp
        LM/MatVec.cpp
        LM/Norms.cpp
        LM/Pointwise.cpp
        LM/QuantizedWeights.cpp
        LM/Sampler.cpp)

# Its own translation unit: its file-local helpers would collide with the
# codec's in a unity batch.
set_source_files_properties(LM/Depthformer.cpp PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)

# The SpectroStream codec's kernels.
target_sources(magneta-edsl PRIVATE
        Codec/Conv2d.cpp
        Codec/InverseStft.cpp
        Codec/SpectroStreamDecoder.cpp
        Codec/SpectroStreamEncoder.cpp)

# Its own translation unit, as the decoder's twin: their file-local layer
# tables share names.
set_source_files_properties(Codec/SpectroStreamEncoder.cpp PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)

# Weight files, shared by the codec and the LM.
target_sources(magneta-edsl PRIVATE
        Weights/SafeTensors.cpp)

magneta_set_default_target_setting(magneta-edsl)
magneta_enable_unity_build(magneta-edsl)
magneta_add_ide_sources(magneta-edsl)
