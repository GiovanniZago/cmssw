#ifndef PhysicsTools_ONNXRuntimeAlpaka_interface_SessionOptions_h
#define PhysicsTools_ONNXRuntimeAlpaka_interface_SessionOptions_h

#include <optional>
#include <type_traits>

#include <alpaka/alpaka.hpp>

#include <onnxruntime/onnxruntime_cxx_api.h>

#include "FWCore/ServiceRegistry/interface/Service.h"
#include "PhysicsTools/ONNXRuntime/interface/Backend.h"
#include "PhysicsTools/ONNXRuntime/interface/ONNXInterface.h"
#include "PhysicsTools/ONNXRuntimeAlpaka/interface/Exception.h"

namespace cms::Ort::alpakatools {
  namespace detail {
    template <alpaka::concepts::Queue TQueue>
    constexpr Backend queueBackend() {
#ifdef ALPAKA_ACC_GPU_CUDA_ENABLED
      if constexpr (std::is_same_v<alpaka::Dev<TQueue>, alpaka::DevCudaRt>)
        return Backend::cuda;
#endif
#ifdef ALPAKA_ACC_GPU_HIP_ENABLED
      if constexpr (std::is_same_v<alpaka::Dev<TQueue>, alpaka::DevHipRt>)
        return Backend::rocm;
#endif
      return Backend::cpu;
    }
  }  // namespace detail

  // Build the ONNX Runtime session options to run the inference on the device and in the queue given.
  //
  // This plays the role of the QueueGuard in PyTorchAlpaka: ONNX Runtime cannot switch to a different stream at each
  // inference call, so the stream underlying the alpaka queue must be bound to the session when it is created, using
  // the "user_compute_stream" option of the CUDA, TensorRT or MIGraphX execution provider.
  // All the kernels and memory operations of the session are then submitted to that stream, asynchronously.
  template <alpaka::concepts::Queue TQueue>
  ::Ort::SessionOptions sessionOptions(TQueue const& queue, std::optional<Backend> requested = std::nullopt) {
    constexpr auto queue_backend = detail::queueBackend<TQueue>();
    const auto backend = requested.value_or(queue_backend);
    if (backend != queue_backend and not(backend == Backend::tensorRT and queue_backend == Backend::cuda)) {
      detail::throwException(
          "UnavailableAccelerator",
          std::string(backendName(backend)) + " cannot run on an alpaka " + backendName(queue_backend) + " queue.");
    }

    edm::Service<cms::Ort::ONNXInterface> onnx;
    if constexpr (queue_backend == Backend::cpu) {
      return onnx->sessionOptions(backend);
    } else {
      return onnx->sessionOptions(backend, alpaka::getDev(queue).getNativeHandle(), queue.getNativeHandle());
    }
  }

}  // namespace cms::Ort::alpakatools

#endif  // PhysicsTools_ONNXRuntimeAlpaka_interface_SessionOptions_h
