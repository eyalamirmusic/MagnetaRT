#pragma once

#include "Engine.h"

#include <optional>
#include <string>

namespace MRT
{
// The MRT2 app's memory banks: a few numbered places to keep a model context
// (Engine::saveContext) across launches.
inline constexpr int contextSlotCount = 3;

// $MAGENTA_HOME/magenta-rt-v3/MagnetaRT/contexts (see getMagentaHome).
std::string getContextDirectory();

// <contexts>/slot<N>.context, N from 1. Empty for a slot out of range.
std::string getContextSlotPath(int slot);

// Writes the bytes as they are, creating the folder; false when it could not.
bool writeContextFile(const std::string& path, const ContextSnapshot& snapshot);

// Nothing when there is no such file or it could not be read.
std::optional<ContextSnapshot> readContextFile(const std::string& path);

bool hasContextFile(const std::string& path);
} // namespace MRT
