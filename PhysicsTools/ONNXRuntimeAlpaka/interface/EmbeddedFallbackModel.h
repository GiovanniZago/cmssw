#ifndef PhysicsTools_ONNXRuntimeAlpaka_interface_EmbeddedFallbackModel_h
#define PhysicsTools_ONNXRuntimeAlpaka_interface_EmbeddedFallbackModel_h

#include <optional>
#include <string>
#include <utility>

#include "PhysicsTools/ONNXRuntime/interface/Backend.h"

namespace cms::Ort::alpakatools {
  // A runtime-only TensorRT installation can only execute precompiled context nodes.
  bool isEPContextModel(const std::string& path);

  struct EmbeddedFallbackModel {
    std::string data;
    std::string precision;  // Empty for legacy bundles.
  };

  // Plain ONNX files return nullopt. Invalid bundles and denied backends throw.
  std::optional<EmbeddedFallbackModel> readEmbeddedFallbackModel(const std::string& path, Backend backend);

  // Preserve the original CUDA fallback reader API.
  inline std::optional<std::string> readEmbeddedFallbackModel(const std::string& path) {
    if (auto model = readEmbeddedFallbackModel(path, Backend::cuda))
      return std::move(model->data);
    return std::nullopt;
  }
}  // namespace cms::Ort::alpakatools

#endif
