// CPU / GPU differences of HEaaN, in one place. Select the GPU build with: cmake .. -DUSE_GPU=ON
#pragma once

#ifdef USE_GPU
#include <HEaaN/heaan.hpp>
#else
#include <HEaaN/Bootstrapper.hpp>
#include <HEaaN/HEaaN.hpp>
#endif
#include <HEaaN/device/CudaTools.hpp>
#include <HEaaN/device/Device.hpp>
#include <iostream>
#include <vector>

#ifdef USE_GPU
constexpr bool kUseGpu = true;
#else
constexpr bool kUseGpu = false;
#endif

inline void printMode() {
    std::cout << "=========\n" << (kUseGpu ? "GPU MODE\n" : "CPU MODE\n") << "=========\n";
}

// Wait until the GPU has finished all work (GPU calls return early, so call this before reading a clock).
inline void syncDevice() {
#ifdef USE_GPU
    HEaaN::CudaTools::cudaDeviceSynchronize();
#endif
}

// Prepare the keys / constants needed for bootstrapping. Call before genCommonKeys().
inline void prepareBootstrap(const HEaaN::Context &context, HEaaN::KeyGenerator &keygen, HEaaN::u64 log_slots) {
#ifdef USE_GPU
    (void)keygen;
    HEaaN::makeBootstrappable(context, log_slots);
#else
    (void)context;
    keygen.genRotKeysForBootstrap(log_slots);
#endif
}

class Bootstrapper {
public:
#ifdef USE_GPU
    Bootstrapper(const HEaaN::HomEvaluator &eval, HEaaN::u64) : eval_(eval) {}
    void bootstrap(const HEaaN::Ciphertext &in, HEaaN::Ciphertext &out) const { eval_.bootstrap(in, out, true); }

private:
    const HEaaN::HomEvaluator &eval_;
#else
    Bootstrapper(const HEaaN::HomEvaluator &eval, HEaaN::u64 log_slots) : boot_(eval, log_slots) {}
    void bootstrap(const HEaaN::Ciphertext &in, HEaaN::Ciphertext &out) const { boot_.bootstrap(in, out); }

private:
    HEaaN::Bootstrapper boot_;
#endif
};

// Move a ciphertext, message or key pack (or a nested vector of them) to a device.
template <class T> void moveTo(HEaaN::DeviceType device, T &x) { x.to(device); }
template <class T> void moveTo(HEaaN::DeviceType device, std::vector<T> &xs) {
    for (auto &x : xs) moveTo(device, x);
}

// In the GPU build, move all arguments to the GPU / back to the CPU. In the CPU build, do nothing.
template <class... Ts> void toGpu(Ts &...xs) {
    if constexpr (kUseGpu) (moveTo(HEaaN::DeviceType::GPU, xs), ...);
}
template <class... Ts> void toCpu(Ts &...xs) {
    if constexpr (kUseGpu) (moveTo(HEaaN::DeviceType::CPU, xs), ...);
}
