#pragma once

#include "KernelTypes.h"

namespace MRT::EDSL
{
// The base of every kernel here that gives a whole group of threads to one row
// rather than one thread: each thread walks a strided share of the row, and
// the group folds what the threads are left holding — every thread contributes
// one value and every thread gets the whole group's fold back.
//
// A group is the unit, so dispatchRows() dispatches rowCount groups and lanes
// is the stride a thread walks its row at. The constructor names the group
// width and lanes reads it back from groupShape(), so a kernel dispatched over
// one row can take a wider group than one dispatched over many.
//
// A group reduction is a barrier, and a barrier removes the generated bounds
// guard, so a kernel built on this is always dispatched over whole groups and
// bounds itself: every walk stops at the row length, and every reduction is
// reached by every thread of the group.
struct ReducingProgram : ComputeProgram
{
    explicit ReducingProgram(int laneCount = groupWidth)
        : ComputeProgram({laneCount})
        , lanes((unsigned) groupShape().x)
    {
    }

    void dispatchRows(ComputePass& pass, int rowCount)
    {
        pass.dispatch(*this, rowCount * (int) lanes);
    }

    // The threads one group holds: what a strided walk steps by, and how many
    // threads per row a dispatch asks for.
    const unsigned lanes;

protected:
    // The group's fold, through the SIMD-group intrinsic when this group is
    // one SIMD group (no threadgroup scratch, no barrier) and through the
    // whole-group one otherwise — simdSum over a wider group would hand each
    // SIMD group its own answer rather than the row's. Every fold must sit
    // where control flow is uniform, outside the strided walk that feeds it.
    Float foldSum(const Float& value)
    {
        return foldsInOneSimdGroup() ? simdSum(value) : groupSum(value);
    }

    Float foldMax(const Float& value)
    {
        return foldsInOneSimdGroup() ? simdMax(value) : groupMax(value);
    }

    bool foldsInOneSimdGroup() const { return lanes <= (unsigned) simdWidth; }
};
} // namespace MRT::EDSL
