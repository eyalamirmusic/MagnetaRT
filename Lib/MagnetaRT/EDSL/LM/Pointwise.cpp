#include "Pointwise.h"

#include "Activations.h"

namespace MRT::EDSL
{
Pointwise::Pointwise(Op opToUse)
    : op(opToUse)
{
    count = 0u;
    cap = 30.f;
    factor = 1.f;
    compile();
}

void Pointwise::define()
{
    auto i = threadId();

    ifThen(i < count,
           [&]
           {
               auto x = values[i];

               switch (op)
               {
                   case Op::GeluTanh:
                       write(values, i, geluTanh(x));
                       break;
                   case Op::Softcap:
                       write(values, i, softcap(x, cap));
                       break;
                   case Op::Add:
                       write(values, i, x + addend[i]);
                       break;
                   case Op::Scale:
                       write(values, i, x * factor);
                       break;
                   case Op::Copy:
                       write(values, i, addend[i]);
                       break;
                   case Op::AverageBFloat16:
                       write(values, i, roundToBFloat16((x + addend[i]) * 0.5f));
                       break;
               }
           });
}

void Pointwise::dispatch(ComputePass& pass, int countToUse)
{
    count = (unsigned) countToUse;
    pass.dispatch(*this, countToUse);
}
} // namespace MRT::EDSL
