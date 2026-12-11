#pragma once

#include "Parameters.h"

#include <string>

namespace MRT
{
// Where Magenta RealTime's own tools put the weights — `mrt models init` and
// `mrt models download` — so a machine that has run them needs no paths at all:
//
//   $MAGENTA_HOME/magenta-rt-v3/            ($MAGENTA_HOME defaults to
//     resources/musiccoca/*.tflite, spm.model    ~/Documents/Magenta)
//     models/<name>/<name>.mlxfn
std::string getMagentaHome();

// The small model, the one that runs in real time on any Apple Silicon Mac.
inline constexpr auto defaultModelName = "mrt2_small";

ModelPaths getDefaultModelPaths();

// The `.mlxfn` a path names: the path itself when it is one, the first
// `*.mlxfn` inside it when it is a directory, and empty when there is neither.
std::string findModelFile(const std::string& path);

// The SpectroStream encoder audio prefill needs (spectrostream_encoder.mlxfn,
// the one with a fixed 28 s input): paths.prefillEncoder when set, else
// beside the model, else in resources/spectrostream; empty when there is none.
inline constexpr auto prefillEncoderName = "spectrostream_encoder.mlxfn";
std::string findPrefillEncoder(const ModelPaths& paths);

// What is missing for `paths` to load, in words for a status line; empty when
// both are there. Checks the files, not their contents.
std::string describeMissingFiles(const ModelPaths& paths);
} // namespace MRT
