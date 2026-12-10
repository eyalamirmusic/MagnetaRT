#include "Backends.h"

#include <MagnetaRT/Engine/NullEngine.h>

#if MAGNETA_RT_HAS_MAGENTA
#include <MagnetaRT/Magenta/MagentaEngine.h>
#endif

namespace MRT
{
bool hasModelBackend()
{
    return MAGNETA_RT_HAS_MAGENTA != 0;
}

OwningPointer<Engine> createDefaultEngine()
{
#if MAGNETA_RT_HAS_MAGENTA
    return makeOwned<MagentaEngine>();
#else
    return makeOwned<NullEngine>();
#endif
}
} // namespace MRT
