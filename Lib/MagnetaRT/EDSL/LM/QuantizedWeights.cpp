#include "QuantizedWeights.h"

#include <eacp/GPU/Codegen/PackedScalars.h>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace MRT::EDSL
{
namespace
{
int roundedUp(int count, int multiple)
{
    return (count + multiple - 1) / multiple * multiple;
}
} // namespace

float fromBFloat16(std::uint16_t bits)
{
    return eacp::GPU::bfloat16ToFloat(bits);
}

std::uint16_t toBFloat16(float value)
{
    return eacp::GPU::bfloat16FromFloat(value);
}

std::uint8_t Affine8Matrix::quantized(int row, int column) const
{
    auto element = (std::size_t) row * (std::size_t) columns + (std::size_t) column;
    auto word = words[(int) (element / 4)];
    return (std::uint8_t) ((word >> (8 * (element % 4))) & 0xffu);
}

float Affine8Matrix::weight(int row, int column) const
{
    auto group = row * groupsPerRow() + column / groupSize;
    auto scale = fromBFloat16(scales[group]);
    auto bias = fromBFloat16(biases[group]);
    return scale * (float) quantized(row, column) + bias;
}

float Affine8Matrix::weightAsBFloat16(int row, int column) const
{
    return fromBFloat16(toBFloat16(weight(row, column)));
}

float BFloat16Matrix::weight(int row, int column) const
{
    return fromBFloat16(values[row * columns + column]);
}

Affine8Matrix quantizeAffine8(const Vector<float>& values, int rows, int columns)
{
    auto matrix = Affine8Matrix {};
    matrix.rows = rows;
    matrix.columns = columns;

    auto groupCount = rows * matrix.groupsPerRow();
    matrix.words.resize(rows * columns / 4);
    matrix.scales.resize(roundedUp(groupCount, 4));
    matrix.biases.resize(roundedUp(groupCount, 4));

    for (auto i = 0; i < matrix.words.size(); ++i)
        matrix.words[i] = 0u;

    for (auto i = 0; i < matrix.scales.size(); ++i)
    {
        matrix.scales[i] = 0;
        matrix.biases[i] = 0;
    }

    for (auto row = 0; row < rows; ++row)
    {
        for (auto group = 0; group < matrix.groupsPerRow(); ++group)
        {
            auto first = row * columns + group * Affine8Matrix::groupSize;
            auto low = values[first];
            auto high = values[first];

            for (auto i = 0; i < Affine8Matrix::groupSize; ++i)
            {
                low = std::min(low, values[first + i]);
                high = std::max(high, values[first + i]);
            }

            // MLX: the edge of larger magnitude is where q = 0 sits, and the
            // scale is signed so the other edge lands at q = 255.
            auto lowIsEdge = std::abs(low) > std::abs(high);
            auto scale = std::max((high - low) / 255.f, 1e-7f);
            scale = lowIsEdge ? scale : -scale;
            auto edge = lowIsEdge ? low : high;

            auto scaleBits = toBFloat16(scale);
            auto biasBits = toBFloat16(edge);
            auto storedScale = fromBFloat16(scaleBits);
            auto storedBias = fromBFloat16(biasBits);

            auto groupIndex = row * matrix.groupsPerRow() + group;
            matrix.scales[groupIndex] = scaleBits;
            matrix.biases[groupIndex] = biasBits;

            for (auto i = 0; i < Affine8Matrix::groupSize; ++i)
            {
                auto q = std::round((values[first + i] - storedBias) / storedScale);
                auto byte = (std::uint32_t) std::clamp(q, 0.f, 255.f);
                auto element = (std::size_t) first + (std::size_t) i;
                matrix.words[(int) (element / 4)] |= byte << (8 * (element % 4));
            }
        }
    }

    return matrix;
}

BFloat16Matrix toBFloat16(const Vector<float>& values, int rows, int columns)
{
    auto matrix = BFloat16Matrix {};
    matrix.rows = rows;
    matrix.columns = columns;
    matrix.values.resize(roundedUp(rows * columns, 8));

    for (auto i = 0; i < matrix.values.size(); ++i)
        matrix.values[i] = i < rows * columns ? toBFloat16(values[i]) : 0;

    return matrix;
}

Vector<float> asFloatWords(const Vector<std::uint32_t>& words)
{
    auto floats = Vector<float>();
    floats.resize(words.size());

    if (words.size() > 0)
        std::memcpy(floats.data(), words.data(), sizeof(float) * words.size());

    return floats;
}

Vector<float> asFloatWords(const Vector<std::uint16_t>& halves)
{
    auto floats = Vector<float>();
    floats.resize((halves.size() + 1) / 2);

    for (auto i = 0; i < floats.size(); ++i)
        floats[i] = 0.f;

    if (halves.size() > 0)
        std::memcpy(floats.data(), halves.data(), sizeof(std::uint16_t) * halves.size());

    return floats;
}
} // namespace MRT::EDSL
