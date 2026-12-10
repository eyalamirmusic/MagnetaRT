#pragma once

#include <MagnetaRT/Engine/Engine.h>
#include <MagnetaRT/Core/Common.h>

namespace MRT
{
// Whether this build has an engine that generates anything: Magenta RealTime
// on Apple Silicon Macs, and nothing elsewhere yet.
bool hasModelBackend();

// The best engine the build has: a MagentaEngine where it was built, and a
// NullEngine where it was not. The eacp GPU-DSL backend, when it exists, is
// chosen here too.
OwningPointer<Engine> createDefaultEngine();
} // namespace MRT
