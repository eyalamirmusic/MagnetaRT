#include "Harness.h"

using namespace nano;
using namespace MRT;
using namespace MRT::EDSL;

namespace
{
using Op = Pointwise::Op;

void checkPointwise(Op op, int count)
{
    auto values = spreadValues(count, 111u, 40.f);
    const auto addend = spreadValues(count, 112u, 3.f);
    const auto cap = 30.f;
    const auto factor = -1.75f;

    // The tails: tanh GELU at large |x| (saturates to x and 0, no NaN), and
    // the cap far past its knee.
    values[0] = 900.f;
    values[1] = -900.f;

    auto expected = Vector<double>();

    for (auto i = 0; i < count; ++i)
    {
        auto x = (double) values[i];

        switch (op)
        {
            case Op::GeluTanh:
                expected.push_back(geluTanhReference(x));
                break;
            case Op::Softcap:
                expected.push_back(softcapReference(x, cap));
                break;
            case Op::Add:
                expected.push_back(x + addend[i]);
                break;
            case Op::Scale:
                expected.push_back(x * factor);
                break;
            case Op::Copy:
                expected.push_back(addend[i]);
                break;
            case Op::AverageBFloat16:
                expected.push_back(fromBFloat16(toBFloat16((float) ((x + addend[i]) * 0.5))));
                break;
        }
    }

    auto kernel = Pointwise {op};

    forEachBackend(
        [&](bool onDevice)
        {
            auto run = KernelRun {onDevice};

            if (op == Op::Add || op == Op::Copy || op == Op::AverageBFloat16)
                run.in(kernel.addend, addend);

            auto output = run.out(kernel.values, values);

            kernel.count = (unsigned) count;
            kernel.cap = cap;
            kernel.factor = factor;
            run.dispatch(kernel, count);

            allClose(run.floatsOf(output), expected, 1e-5, run.name());
        });
}
} // namespace

auto tPointwise = test("EDSL/LM/Pointwise/ops") = []
{
    for (const auto op: {Op::GeluTanh, Op::Softcap, Op::Add, Op::Scale, Op::Copy, Op::AverageBFloat16})
        for (const auto count: {77, 4097})
            checkPointwise(op, count);
};
