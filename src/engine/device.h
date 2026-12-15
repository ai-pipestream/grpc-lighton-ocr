#pragma once

#include <string>
#include <string_view>
#include <vector>

struct ggml_backend_device;

namespace lighton {

// Typed form of GRPC_LIGHTON_DEVICE. One device, named exactly; never a list.
struct DeviceSpec {
  enum class Backend { cpu, openvino, cuda, metal, sycl };
  Backend backend = Backend::cpu;
  // OpenVINO runtime id, or the exact ggml name for a native accelerator.
  // Empty selects the first device of the requested native backend.
  std::string id;

  constexpr bool accelerated() const { return backend != Backend::cpu; }
  constexpr bool openvino() const { return backend == Backend::openvino; }
  std::string to_string() const;
  bool operator==(const DeviceSpec&) const = default;
};

// Accepts cpu, openvino:GPU, openvino:GPU.<n> and openvino:CPU. Everything
// else throws std::invalid_argument, including the routing devices AUTO,
// HETERO, MULTI and BATCH and any comma list: those let the runtime move work
// to another device without telling the caller.
DeviceSpec parse_device(std::string_view text);

// With no backend, preserve the original cpu / openvino:<id> syntax.
// CUDA, Metal and SYCL take an optional exact ggml device name.
DeviceSpec parse_backend_device(std::string_view backend, std::string_view device);

// True when this binary carries the ggml OpenVINO backend.
bool openvino_built();

// OpenVINO device ids the runtime offers in this process, sorted. Throws
// std::runtime_error in a build without the OpenVINO backend.
std::vector<std::string> openvino_available_devices();

// Selects the device in ggml and returns its handle; nullptr for cpu. For an
// OpenVINO device this must run before anything else touches the ggml backend
// registry, because the backend reads its device once, at registration.
// Throws std::runtime_error when the build lacks the requested backend, when the
// device is not present, or when ggml selected a different one.
ggml_backend_device* select_device(const DeviceSpec& spec);

// The reported device: "cpu", or "openvino:<id> - <name>" where the name is
// the one ggml reports. Other accelerators report the ggml device name.
std::string describe_device(const DeviceSpec& spec, ggml_backend_device* device);

}  // namespace lighton
