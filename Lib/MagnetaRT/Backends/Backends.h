#pragma once

#include <MagnetaRT/Engine/Engine.h>
#include <MagnetaRT/Core/Common.h>

#include <optional>
#include <string_view>

namespace MRT
{
// The engines a build can have.
enum class EngineKind
{
    // Magenta RealTime through magentart's MLX runner: Apple Silicon only.
    Magenta,

    // Magenta RealTime rewritten in eacp's GPU DSL (EDSLEngine): the
    // Depthformer LM and the SpectroStream decoder on the GPU
    // (MAGNETA_EDSL_SOURCE=replay plays recorded codec tokens instead).
    EDSL,

    // Silence.
    Null
};

// Whether this build has an engine that generates anything: Magenta RealTime
// on Apple Silicon Macs, and nothing elsewhere yet (the EDSL engine does not
// count until its LM is in).
bool hasModelBackend();

// Whether `kind` was built.
bool hasEngine(EngineKind kind);

// "magenta", "edsl", "null" (any case) to a kind; nothing for anything else.
std::optional<EngineKind> parseEngineKind(std::string_view name);

// That engine, or nullptr when it was not built.
OwningPointer<Engine> createEngine(EngineKind kind);

// The best engine the build has: a MagentaEngine where it was built, and a
// NullEngine where it was not. $MAGNETA_ENGINE (magenta, edsl or null) picks
// another one explicitly, when that one was built.
OwningPointer<Engine> createDefaultEngine();
} // namespace MRT
