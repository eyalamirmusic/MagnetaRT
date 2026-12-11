#include "RMSNorm.h"

namespace MRT::EDSL
{
RMSNorm::RMSNorm(Scale scaleToUse, int laneCount)
    : ReducingProgram(laneCount)
    , scale(scaleToUse)
{
    epsilon = defaultEpsilon;
    compile();
}

void RMSNorm::define()
{
    auto lane = localId();
    auto base = groupId() * rowLength;
    auto width = toFloat(rowLength);

    auto squares = var(0.f);
    auto summing = var(lane);

    loop(summing.get() < rowLength,
         [&]
         {
             auto value = input[base + summing.get()];
             squares += value * value;
             summing += lanes;
         });

    auto inverseRms = var(rsqrt(foldSum(squares.get()) / width + epsilon));
    auto writing = var(lane);

    loop(writing.get() < rowLength,
         [&]
         {
             auto at = base + writing.get();
             auto column = writing.get();
             auto normalised = input[at] * inverseRms.get();

             if (scale == Scale::OnePlusWeight)
                 write(output, at, normalised * (1.f + weight[column]));
             else
                 write(output, at, normalised * weight[column]);

             writing += lanes;
         });
}
} // namespace MRT::EDSL
