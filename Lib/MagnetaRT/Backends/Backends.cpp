#include "Backends.h"

#include <MagnetaRT/Engine/NullEngine.h>

#if MAGNETA_RT_HAS_MAGENTA
#include <MagnetaRT/Magenta/MagentaEngine.h>
#endif

#if MAGNETA_RT_HAS_EDSL
#include <MagnetaRT/EDSL/Engine/EDSLEngine.h>
#endif

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <string>

namespace MRT
{
bool hasModelBackend()
{
    return MAGNETA_RT_HAS_MAGENTA != 0;
}

bool hasEngine(EngineKind kind)
{
    switch (kind)
    {
        case EngineKind::Magenta:
            return MAGNETA_RT_HAS_MAGENTA != 0;
        case EngineKind::EDSL:
            return MAGNETA_RT_HAS_EDSL != 0;
        case EngineKind::Null:
            return true;
    }

    return false;
}

std::optional<EngineKind> parseEngineKind(std::string_view name)
{
    auto lower = std::string {name};
    std::transform(lower.begin(),
                   lower.end(),
                   lower.begin(),
                   [](unsigned char c) { return (char) std::tolower(c); });

    if (lower == "magenta")
        return EngineKind::Magenta;

    if (lower == "edsl")
        return EngineKind::EDSL;

    if (lower == "null")
        return EngineKind::Null;

    return std::nullopt;
}

OwningPointer<Engine> createEngine(EngineKind kind)
{
    switch (kind)
    {
        case EngineKind::Magenta:
#if MAGNETA_RT_HAS_MAGENTA
            return makeOwned<MagentaEngine>();
#else
            return {};
#endif
        case EngineKind::EDSL:
#if MAGNETA_RT_HAS_EDSL
            return makeOwned<EDSL::EDSLEngine>();
#else
            return {};
#endif
        case EngineKind::Null:
            return makeOwned<NullEngine>();
    }

    return {};
}

OwningPointer<Engine> createDefaultEngine()
{
    if (const auto* requested = std::getenv("MAGNETA_ENGINE"); requested && *requested)
        if (const auto kind = parseEngineKind(requested); kind && hasEngine(*kind))
            return createEngine(*kind);

#if MAGNETA_RT_HAS_MAGENTA
    return makeOwned<MagentaEngine>();
#else
    return makeOwned<NullEngine>();
#endif
}
} // namespace MRT
