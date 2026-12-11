#pragma once

// The Magenta RealTime models rewritten in eacp's GPU DSL: ComputeProgram
// kernels that run on Metal, D3D12, Vulkan and WebGPU alike, and on eacp's CPU
// interpreter. Everything lives in namespace MRT::EDSL.

#include "KernelTypes.h"
#include "Reduce.h"
#include "RMSNorm.h"
#include "LM/LM.h"
#include "Codec/Codec.h"
#include "Weights/SafeTensors.h"
