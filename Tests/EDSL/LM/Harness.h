#pragma once

#include "../Common.h"

#include <deque>
#include <functional>

namespace MRT::EDSL
{
// One kernel run, on the CPU interpreter or on the device, from the same
// description: the LM kernels bind four to eight buffers each, and spelling
// the two bind paths out per test is where tests drift. Each test builds a
// Run per backend, names its inputs and outputs against the kernel's own
// members, dispatches a thread count, and reads the outputs back.
class KernelRun
{
public:
    explicit KernelRun(bool onDevice)
        : device(onDevice)
    {
    }

    const char* name() const { return device ? "gpu" : "cpu"; }

    void in(Uniform<InputBuffer>& slot, const Vector<float>& values)
    {
        auto& kept = floats.emplace_back(values);
        bindings.set(slot, spanOf(std::as_const(kept)));

        if (device)
            slot = deviceBuffer(kept.data(), sizeof(float) * (std::size_t) kept.size());
    }

    void in(Uniform<UIntInputBuffer>& slot, const Vector<std::uint32_t>& values)
    {
        auto& kept = uints.emplace_back(values);
        bindings.set(slot, spanOf(std::as_const(kept)));

        if (device)
            slot = deviceBuffer(kept.data(), sizeof(std::uint32_t) * (std::size_t) kept.size());
    }

    // An output, holding `initial` before the dispatch (what an in-place
    // kernel reads). Returns the handle to read it back by.
    int out(Uniform<OutputBuffer>& slot, const Vector<float>& initial)
    {
        auto& kept = floats.emplace_back(initial);
        bindings.set(slot, spanOf(kept));
        outputs.push_back({&kept, nullptr, nullptr});

        if (device)
        {
            slot = deviceBuffer(kept.data(), sizeof(float) * (std::size_t) kept.size());
            outputs.back().buffer = &buffers.back();
        }

        return (int) outputs.size() - 1;
    }

    int out(Uniform<UIntOutputBuffer>& slot, const Vector<std::uint32_t>& initial)
    {
        auto& kept = uints.emplace_back(initial);
        bindings.set(slot, spanOf(kept));
        outputs.push_back({nullptr, &kept, nullptr});

        if (device)
        {
            slot = deviceBuffer(kept.data(), sizeof(std::uint32_t) * (std::size_t) kept.size());
            outputs.back().buffer = &buffers.back();
        }

        return (int) outputs.size() - 1;
    }

    // Dispatches `threads` threads (1D). `dispatchOnDevice`, when given,
    // records the GPU dispatch itself (a kernel's own dispatch helper);
    // otherwise pass.dispatch(kernel, threads).
    template <typename Kernel>
    bool dispatch(Kernel& kernel,
                  int threads,
                  std::function<void(eacp::GPU::ComputePass&)> dispatchOnDevice = {})
    {
        if (!device)
        {
            auto executor = eacp::GPU::CpuCompute::Executor {kernel};
            nano::check(executor.isValid(), "cpu: " + executor.reason());

            if (!executor.isValid())
                return false;

            auto ran = executor.dispatch(bindings, threads);
            nano::check(ran, "cpu: the dispatch ran");
            return ran;
        }

        kernel.prepare();
        nano::check(kernel.isValid(), "gpu: the pipeline built");

        if (!kernel.isValid())
            return false;

        auto commands = eacp::GPU::Device::shared().makeCommandBuffer();

        {
            auto pass = commands.beginCompute();

            if (dispatchOnDevice)
                dispatchOnDevice(pass);
            else
                pass.dispatch(kernel, threads);
        }

        commands.commit();

        for (auto& output: outputs)
        {
            if (output.floats != nullptr)
                output.buffer->read(output.floats->data(),
                                    (int) sizeof(float) * output.floats->size());
            else
                output.buffer->read(output.uints->data(),
                                    (int) sizeof(std::uint32_t) * output.uints->size());
        }

        return true;
    }

    const Vector<float>& floatsOf(int handle) const { return *outputs[handle].floats; }
    const Vector<std::uint32_t>& uintsOf(int handle) const { return *outputs[handle].uints; }

private:
    struct Output
    {
        Vector<float>* floats;
        Vector<std::uint32_t>* uints;
        eacp::GPU::Buffer* buffer;
    };

    eacp::GPU::Buffer& deviceBuffer(const void* data, std::size_t bytes)
    {
        // Never empty: a zero-length storage buffer is not something every
        // backend makes.
        static constexpr std::uint32_t nothing[4] {};

        if (bytes == 0)
            return buffers.emplace_back(eacp::GPU::Device::shared().makeBuffer(
                nothing, (std::int64_t) sizeof(nothing), eacp::GPU::BufferUsage::Storage));

        return buffers.emplace_back(eacp::GPU::Device::shared().makeBuffer(
            data, (std::int64_t) bytes, eacp::GPU::BufferUsage::Storage));
    }

    bool device;
    eacp::GPU::CpuCompute::Bindings bindings;
    std::deque<Vector<float>> floats;
    std::deque<Vector<std::uint32_t>> uints;
    std::deque<eacp::GPU::Buffer> buffers;
    std::vector<Output> outputs;
};

// Both backends, the device one only where there is a device.
inline void forEachBackend(const std::function<void(bool onDevice)>& body)
{
    body(false);

    if (hasDevice())
        body(true);
}

// Every element within tolerance (relative, as isClose), reporting the first
// miss with its index and both values.
inline bool allClose(const Vector<float>& actual,
                     const Vector<double>& expected,
                     double tolerance,
                     const std::string& what)
{
    if (actual.size() != expected.size())
    {
        nano::check(false, what + ": size mismatch");
        return false;
    }

    for (auto i = 0; i < actual.size(); ++i)
    {
        if (!isClose(actual[i], expected[i], tolerance))
        {
            nano::check(false,
                        what + ": element " + std::to_string(i) + " is "
                            + std::to_string(actual[i]) + ", expected "
                            + std::to_string(expected[i]));
            return false;
        }
    }

    return true;
}

inline Vector<std::uint32_t> uintsFilledWith(int count, std::uint32_t value)
{
    auto values = Vector<std::uint32_t>();
    values.resize(count);

    for (auto i = 0; i < count; ++i)
        values[i] = value;

    return values;
}
} // namespace MRT::EDSL
