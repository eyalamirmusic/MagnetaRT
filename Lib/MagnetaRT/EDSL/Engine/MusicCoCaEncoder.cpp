#include "MusicCoCaEncoder.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <vector>

#if MAGNETA_EDSL_HAS_MUSICCOCA
#include "sentencepiece_processor.h"
#include "tensorflow/lite/c/c_api.h"
#include "tensorflow/lite/delegates/xnnpack/xnnpack_delegate.h"
#endif

namespace MRT::EDSL
{
// --- NumpyRandomState ---------------------------------------------------------

NumpyRandomState::NumpyRandomState(std::uint32_t seed)
{
    key[0] = seed;

    for (auto i = 1; i < stateSize; ++i)
        key[i] = 1812433253u * (key[i - 1] ^ (key[i - 1] >> 30)) + (std::uint32_t) i;

    position = stateSize;
}

void NumpyRandomState::randn(float* out, int count)
{
    for (auto i = 0; i < count; ++i)
        out[i] = (float) nextGauss();
}

void NumpyRandomState::generate()
{
    constexpr auto m = 397;
    constexpr std::uint32_t matrixA = 0x9908b0dfu;
    constexpr std::uint32_t upper = 0x80000000u;
    constexpr std::uint32_t lower = 0x7fffffffu;

    auto twist = [&](int i, int next, int far)
    {
        auto y = (key[i] & upper) | (key[next] & lower);
        key[i] = key[far] ^ (y >> 1) ^ ((y & 1u) ? matrixA : 0u);
    };

    auto i = 0;

    for (; i < stateSize - m; ++i)
        twist(i, i + 1, i + m);

    for (; i < stateSize - 1; ++i)
        twist(i, i + 1, i + m - stateSize);

    twist(stateSize - 1, 0, m - 1);
    position = 0;
}

std::uint32_t NumpyRandomState::nextUInt32()
{
    if (position == stateSize)
        generate();

    auto y = key[position++];
    y ^= y >> 11;
    y ^= (y << 7) & 0x9d2c5680u;
    y ^= (y << 15) & 0xefc60000u;
    y ^= y >> 18;
    return y;
}

double NumpyRandomState::nextDouble()
{
    auto a = nextUInt32() >> 5;
    auto b = nextUInt32() >> 6;
    return (a * 67108864.0 + b) / 9007199254740992.0;
}

double NumpyRandomState::nextGauss()
{
    if (hasGauss)
    {
        hasGauss = false;
        return gauss;
    }

    double f, x1, x2, r2;

    do
    {
        x1 = 2.0 * nextDouble() - 1.0;
        x2 = 2.0 * nextDouble() - 1.0;
        r2 = x1 * x1 + x2 * x2;
    } while (r2 >= 1.0 || r2 == 0.0);

    f = std::sqrt(-2.0 * std::log(r2) / r2);
    gauss = f * x1;
    hasGauss = true;
    return f * x2;
}

// --- MusicCoCaEncoder ---------------------------------------------------------

namespace
{
// magentart's l2_normalize_musiccoca_embedding: float sum of squares in order.
void normalize(float* embedding)
{
    auto squares = 0.f;

    for (auto i = 0; i < musicCoCaEmbeddingDimension; ++i)
        squares += embedding[i] * embedding[i];

    auto scale = squares > 0.f ? 1.f / std::sqrt(squares) : 1.f;

    for (auto i = 0; i < musicCoCaEmbeddingDimension; ++i)
        embedding[i] *= scale;
}
} // namespace

#if MAGNETA_EDSL_HAS_MUSICCOCA

namespace
{
constexpr auto maxSequenceLength = 128;
constexpr auto bosId = 1;
constexpr auto embeddingBytes = (size_t) musicCoCaEmbeddingDimension * sizeof(float);

// One .tflite model with its interpreter, on XNNPACK with one thread as
// magentart's make_tflite_options sets it up.
struct Model
{
    TfLiteModel* model = nullptr;
    TfLiteInterpreterOptions* options = nullptr;
    TfLiteDelegate* delegate = nullptr;
    TfLiteInterpreter* interpreter = nullptr;

    bool load(const std::string& path)
    {
        model = TfLiteModelCreateFromFile(path.c_str());

        if (model == nullptr)
            return false;

        auto xnn = TfLiteXNNPackDelegateOptionsDefault();
        xnn.num_threads = 1;
        delegate = TfLiteXNNPackDelegateCreate(&xnn);

        options = TfLiteInterpreterOptionsCreate();
        TfLiteInterpreterOptionsSetNumThreads(options, 1);

        if (delegate != nullptr)
            TfLiteInterpreterOptionsAddDelegate(options, delegate);

        interpreter = TfLiteInterpreterCreate(model, options);
        return interpreter != nullptr
               && TfLiteInterpreterAllocateTensors(interpreter) == kTfLiteOk;
    }

    ~Model()
    {
        if (interpreter != nullptr)
            TfLiteInterpreterDelete(interpreter);

        if (options != nullptr)
            TfLiteInterpreterOptionsDelete(options);

        if (model != nullptr)
            TfLiteModelDelete(model);

        if (delegate != nullptr)
            TfLiteXNNPackDelegateDelete(delegate);
    }
};
} // namespace

struct MusicCoCaEncoder::Impl
{
    std::string error;
    sentencepiece::SentencePieceProcessor tokenizer;
    Model textEncoder, mapper, quantizer, audioPreprocessor, musicEncoder;
    bool valid = false;
    bool mapperLoaded = false;
    bool audioLoaded = false;

    bool fail(const std::string& message)
    {
        error = "MusicCoCa: " + message;
        return false;
    }

    bool load(const std::string& resources)
    {
        const auto dir = std::filesystem::path {resources} / "musiccoca";

        if (auto status = tokenizer.Load((dir / "spm.model").string()); !status.ok())
            return fail("the tokenizer did not load from " + (dir / "spm.model").string()
                        + ": " + status.ToString());

        if (!textEncoder.load((dir / "text_encoder.tflite").string()))
            return fail("the text encoder did not load from "
                        + (dir / "text_encoder.tflite").string());

        if (!quantizer.load((dir / "pretrained_vector_quantizer.tflite").string()))
            return fail("the quantizer did not load from "
                        + (dir / "pretrained_vector_quantizer.tflite").string());

        // Optional, as in magentart: older bundles have no mapper.
        mapperLoaded = std::filesystem::exists(dir / "mapper.tflite")
                       && mapper.load((dir / "mapper.tflite").string());

        // Optional too: the audio tower, for audio prompts.
        audioLoaded = std::filesystem::exists(dir / "audio_preprocessor.tflite")
                      && std::filesystem::exists(dir / "music_encoder.tflite")
                      && audioPreprocessor.load((dir / "audio_preprocessor.tflite").string())
                      && musicEncoder.load((dir / "music_encoder.tflite").string());

        return true;
    }

    // mlx_engine.cpp encode_audio_prompt, step for step.
    bool embedAudio(const float* samples, int count, float* out)
    {
        if (!audioLoaded)
            return fail("no audio encoder (audio_preprocessor.tflite, music_encoder.tflite)");

        if (samples == nullptr || count <= 0)
            return fail("no audio to encode");

        auto* prepInput = TfLiteInterpreterGetInputTensor(audioPreprocessor.interpreter, 0);

        if (prepInput == nullptr)
            return fail("the audio preprocessor has no input");

        const auto prepInputBytes = TfLiteTensorByteSize(prepInput);
        const auto sampleBytes = (size_t) count * sizeof(float);
        std::memset(TfLiteTensorData(prepInput), 0, prepInputBytes);
        std::memcpy(TfLiteTensorData(prepInput), samples, std::min(sampleBytes, prepInputBytes));

        if (TfLiteInterpreterInvoke(audioPreprocessor.interpreter) != kTfLiteOk)
            return fail("the audio preprocessor failed");

        const auto* prepOutput =
            TfLiteInterpreterGetOutputTensor(audioPreprocessor.interpreter, 0);
        auto* encoderInput = TfLiteInterpreterGetInputTensor(musicEncoder.interpreter, 0);

        if (prepOutput == nullptr || encoderInput == nullptr)
            return fail("the music encoder's input is missing");

        const auto encoderInputBytes = TfLiteTensorByteSize(encoderInput);
        std::memset(TfLiteTensorData(encoderInput), 0, encoderInputBytes);
        std::memcpy(TfLiteTensorData(encoderInput),
                    TfLiteTensorData(prepOutput),
                    std::min(TfLiteTensorByteSize(prepOutput), encoderInputBytes));

        if (TfLiteInterpreterInvoke(musicEncoder.interpreter) != kTfLiteOk)
            return fail("the music encoder failed");

        const auto* output = TfLiteInterpreterGetOutputTensor(musicEncoder.interpreter, 0);

        if (output == nullptr || TfLiteTensorByteSize(output) != embeddingBytes)
            return fail("the music encoder's output is not a 768-d embedding");

        std::memcpy(out, TfLiteTensorData(output), embeddingBytes);
        normalize(out);
        return true;
    }

    bool embed(const std::string& text, float* out)
    {
        auto lower = text;

        for (auto& c: lower)
            c = (char) std::tolower((unsigned char) c);

        auto ids = std::vector<int> {};
        tokenizer.Encode(lower, &ids);
        ids.insert(ids.begin(), bosId);

        auto inputIds = std::vector<std::int32_t>(maxSequenceLength, 0);
        auto paddings = std::vector<float>(maxSequenceLength, 1.f);

        for (size_t i = 0; i < ids.size() && i < (size_t) maxSequenceLength; ++i)
        {
            inputIds[i] = ids[i];
            paddings[i] = 0.f;
        }

        // The inputs by type, as magentart finds them: int32 ids, float paddings.
        auto* interpreter = textEncoder.interpreter;

        for (auto i = 0; i < TfLiteInterpreterGetInputTensorCount(interpreter); ++i)
        {
            auto* tensor = TfLiteInterpreterGetInputTensor(interpreter, i);

            if (TfLiteTensorType(tensor) == kTfLiteInt32)
                std::memcpy(TfLiteTensorData(tensor),
                            inputIds.data(),
                            maxSequenceLength * sizeof(std::int32_t));

            if (TfLiteTensorType(tensor) == kTfLiteFloat32)
                std::memcpy(TfLiteTensorData(tensor),
                            paddings.data(),
                            maxSequenceLength * sizeof(float));
        }

        if (TfLiteInterpreterInvoke(interpreter) != kTfLiteOk)
            return fail("the text encoder failed");

        const auto* output = TfLiteInterpreterGetOutputTensor(interpreter, 0);
        std::memcpy(out, TfLiteTensorData(output), embeddingBytes);

        if (!applyMapper(out))
            normalize(out);

        return true;
    }

    bool applyMapper(float* embedding)
    {
        if (!mapperLoaded)
            return false;

        auto* interpreter = mapper.interpreter;

        if (TfLiteInterpreterGetInputTensorCount(interpreter) < 2)
            return false;

        auto* embeddingIn = TfLiteInterpreterGetInputTensor(interpreter, 0);
        auto* noiseIn = TfLiteInterpreterGetInputTensor(interpreter, 1);

        if (embeddingIn == nullptr || noiseIn == nullptr
            || TfLiteTensorByteSize(embeddingIn) != embeddingBytes
            || TfLiteTensorByteSize(noiseIn) != embeddingBytes)
            return false;

        // Seed 0, a fresh generator every prompt: the Python reference's
        // use_mapper=True, seed=0.
        float noise[musicCoCaEmbeddingDimension];
        NumpyRandomState {0}.randn(noise, musicCoCaEmbeddingDimension);

        std::memcpy(TfLiteTensorData(embeddingIn), embedding, embeddingBytes);
        std::memcpy(TfLiteTensorData(noiseIn), noise, embeddingBytes);

        if (TfLiteInterpreterInvoke(interpreter) != kTfLiteOk)
            return false;

        const auto* output = TfLiteInterpreterGetOutputTensor(interpreter, 0);

        if (output == nullptr || TfLiteTensorByteSize(output) != embeddingBytes)
            return false;

        std::memcpy(embedding, TfLiteTensorData(output), embeddingBytes);
        normalize(embedding);
        return true;
    }

    bool quantize(const float* embedding, StyleTokens& tokens)
    {
        auto* interpreter = quantizer.interpreter;
        auto* input = TfLiteInterpreterGetInputTensor(interpreter, 0);
        auto* data = (float*) TfLiteTensorData(input);

        // A blend is not unit-norm even when each prompt is; magentart
        // normalizes the quantizer's input itself.
        std::memcpy(data, embedding, embeddingBytes);
        normalize(data);

        if (TfLiteInterpreterInvoke(interpreter) != kTfLiteOk)
            return fail("the quantizer failed");

        const auto* output = TfLiteInterpreterGetOutputTensor(interpreter, 0);

        if (TfLiteTensorByteSize(output) < sizeof(std::int32_t) * styleTokenCount)
            return fail("the quantizer's output is not 12 tokens");

        const auto* values = (const std::int32_t*) TfLiteTensorData(output);

        for (auto i = 0; i < styleTokenCount; ++i)
            tokens[(size_t) i] = values[i];

        return true;
    }
};

bool MusicCoCaEncoder::isAvailable()
{
    return true;
}

MusicCoCaEncoder::MusicCoCaEncoder(const std::string& resourcesDirectory)
    : impl(std::make_unique<Impl>())
{
    impl->valid = impl->load(resourcesDirectory);
}

bool MusicCoCaEncoder::embed(const std::string& text, float* embedding)
{
    return impl->valid && impl->embed(text, embedding);
}

bool MusicCoCaEncoder::encode(const std::string& text, StyleTokens& tokens)
{
    if (!impl->valid)
        return false;

    float embedding[musicCoCaEmbeddingDimension];

    // One prompt at weight 1: magentart's blend is 1.0 * embedding, exactly.
    return impl->embed(text, embedding) && impl->quantize(embedding, tokens);
}

bool MusicCoCaEncoder::hasMapper() const
{
    return impl->mapperLoaded;
}

bool MusicCoCaEncoder::hasAudioEncoder() const
{
    return impl->valid && impl->audioLoaded;
}

bool MusicCoCaEncoder::quantize(const float* embedding, StyleTokens& tokens)
{
    return impl->valid && impl->quantize(embedding, tokens);
}

bool MusicCoCaEncoder::embedAudio(const float* samples, int count, float* embedding)
{
    return impl->valid && impl->embedAudio(samples, count, embedding);
}

#else // !MAGNETA_EDSL_HAS_MUSICCOCA

struct MusicCoCaEncoder::Impl
{
    std::string error = "MusicCoCa: this build has no TFLite / SentencePiece "
                        "(they come with the Magenta backend for now)";
    bool valid = false;
};

bool MusicCoCaEncoder::isAvailable()
{
    return false;
}

MusicCoCaEncoder::MusicCoCaEncoder(const std::string&)
    : impl(std::make_unique<Impl>())
{
}

bool MusicCoCaEncoder::embed(const std::string&, float*)
{
    return false;
}

bool MusicCoCaEncoder::encode(const std::string&, StyleTokens&)
{
    return false;
}

bool MusicCoCaEncoder::hasMapper() const
{
    return false;
}

bool MusicCoCaEncoder::hasAudioEncoder() const
{
    return false;
}

bool MusicCoCaEncoder::quantize(const float*, StyleTokens&)
{
    return false;
}

bool MusicCoCaEncoder::embedAudio(const float*, int, float*)
{
    return false;
}

#endif

MusicCoCaEncoder::~MusicCoCaEncoder() = default;

bool MusicCoCaEncoder::isValid() const
{
    return impl->valid;
}

const std::string& MusicCoCaEncoder::error() const
{
    return impl->error;
}
} // namespace MRT::EDSL
