#pragma once

#include <MagnetaRT/Core/Core.h>

#include <eacp/GPU/GPU.h>

namespace MRT::EDSL
{
// The EDSL vocabulary every kernel in this directory is declared in, brought in
// by name the way Core/Common.h brings in ea_data_structures'. The intrinsics
// and operators need no import: their arguments are eacp::GPU types, so ADL
// finds them.
using eacp::GPU::Bool;
using eacp::GPU::ComputePass;
using eacp::GPU::ComputeProgram;
using eacp::GPU::Float;
using eacp::GPU::InputBuffer;
using eacp::GPU::OutputBuffer;
using eacp::GPU::UInt;
using eacp::GPU::UIntInputBuffer;
using eacp::GPU::UIntOutputBuffer;
using eacp::GPU::Uniform;
using eacp::GPU::Var;
} // namespace MRT::EDSL
