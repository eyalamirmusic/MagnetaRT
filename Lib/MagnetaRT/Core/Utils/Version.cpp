#include "Version.h"

namespace MRT
{
std::string toString(const Version& version)
{
    return std::to_string(version.major) + "." + std::to_string(version.minor) + "."
           + std::to_string(version.patch);
}

Version getLibraryVersion()
{
    return {MAGNETA_RT_VERSION_MAJOR, MAGNETA_RT_VERSION_MINOR, MAGNETA_RT_VERSION_PATCH};
}
} // namespace MRT
