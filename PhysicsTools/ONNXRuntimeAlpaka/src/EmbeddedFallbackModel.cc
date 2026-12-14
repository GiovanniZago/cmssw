#include "PhysicsTools/ONNXRuntimeAlpaka/interface/EmbeddedFallbackModel.h"

#include <cstdint>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>
#include <openssl/sha.h>

namespace cms::Ort::alpakatools {
  namespace {
    // Both checks skip large protobuf fields (engine bytes or fallback payload) by seeking.
    std::uint64_t readPbVarint(std::istream& in) {
      std::uint64_t value = 0;
      for (unsigned shift = 0; shift <= 63; shift += 7) {
        const int c = in.get();
        if (c == EOF)
          throw std::runtime_error("Truncated ONNX protobuf varint");
        const auto byte = static_cast<unsigned char>(c);
        if (shift == 63 and byte > 1)
          throw std::runtime_error("Invalid ONNX protobuf varint");
        value |= static_cast<std::uint64_t>(byte & 0x7f) << shift;
        if ((byte & 0x80) == 0)
          return value;
      }
      throw std::runtime_error("Overlong ONNX protobuf varint");
    }

    std::streampos fieldEnd(std::istream& in, std::uint64_t length, std::streampos limit) {
      const auto here = in.tellg();
      if (here < 0 or here > limit or length > static_cast<std::uint64_t>(limit - here))
        throw std::runtime_error("Truncated ONNX protobuf field");
      return here + static_cast<std::streamoff>(length);
    }

    std::string readPbBytes(std::istream& in, std::uint64_t length) {
      // Avoid allocating unbounded memory for malformed metadata.
      constexpr std::uint64_t maxMetadataBytes = 1024ULL * 1024 * 1024;
      if (length > maxMetadataBytes)
        throw std::runtime_error("Embedded ONNX fallback metadata exceeds 1 GiB");
      std::string data(static_cast<std::size_t>(length), '\0');
      if (!in.read(data.data(), static_cast<std::streamsize>(length)))
        throw std::runtime_error("Truncated ONNX metadata");
      return data;
    }

    void skipPbField(std::istream& in, std::uint64_t wireType, std::streampos limit) {
      if (wireType == 0) {
        (void)readPbVarint(in);
      } else if (wireType == 1) {
        in.seekg(fieldEnd(in, 8, limit));
      } else if (wireType == 2) {
        in.seekg(fieldEnd(in, readPbVarint(in), limit));
      } else if (wireType == 5) {
        in.seekg(fieldEnd(in, 4, limit));
      } else {
        throw std::runtime_error("Unsupported ONNX protobuf wire type");
      }
      if (not in or in.tellg() > limit)
        throw std::runtime_error("Invalid ONNX protobuf field");
    }

    bool matchesString(std::istream& in, std::string_view expected) {
      return readPbVarint(in) == expected.size() and readPbBytes(in, expected.size()) == expected;
    }

    // Inspect NodeProto.op_type (4) and domain (7). The provider validates the context
    // attributes and deserializes the engine, so skip the attributes here.
    bool isContextNode(std::istream& in, std::streampos end) {
      bool context = false;
      bool microsoft = false;
      while (in.tellg() < end) {
        const auto tag = readPbVarint(in);
        if (tag == (4 << 3 | 2)) {
          if (context or not matchesString(in, "EPContext"))
            return false;
          context = true;
        } else if (tag == (7 << 3 | 2)) {
          if (microsoft or not matchesString(in, "com.microsoft"))
            return false;
          microsoft = true;
        } else {
          skipPbField(in, tag & 7, end);
        }
      }
      return in.tellg() == end and context and microsoft;
    }

    bool isContextGraph(std::istream& in, std::streampos end) {
      bool hasNodes = false;
      while (in.tellg() < end) {
        const auto tag = readPbVarint(in);
        if (tag == (1 << 3 | 2)) {  // GraphProto.node
          if (not isContextNode(in, fieldEnd(in, readPbVarint(in), end)))
            return false;
          hasNodes = true;
        } else {
          skipPbField(in, tag & 7, end);
        }
      }
      return in.tellg() == end and hasNodes;
    }

    std::pair<std::string, std::string> parsePbStringPair(std::string bytes) {
      const std::streampos end = bytes.size();
      std::istringstream in(std::move(bytes), std::ios::in | std::ios::binary);
      std::optional<std::string> key, value;
      while (in.peek() != EOF) {
        const auto tag = readPbVarint(in);
        const auto field = tag >> 3;
        if (field == 0)
          throw std::runtime_error("Invalid ONNX metadata entry");
        if (field == 1 or field == 2) {
          auto& item = field == 1 ? key : value;
          if (item or (tag & 7) != 2)
            throw std::runtime_error("Duplicate or invalid ONNX metadata field");
          item = readPbBytes(in, readPbVarint(in));
        } else {
          skipPbField(in, tag & 7, end);
        }
      }
      if (not key or not value)
        throw std::runtime_error("Incomplete ONNX metadata entry");
      return {std::move(*key), std::move(*value)};
    }

    std::string decodePbBase64(std::string_view encoded) {
      if (encoded.empty() or (encoded.size() % 4 != 0))
        throw std::runtime_error("Invalid Base64 encoded fallback model");
      auto value = [](char c) -> int {
        if (c >= 'A' and c <= 'Z')
          return c - 'A';
        if (c >= 'a' and c <= 'z')
          return c - 'a' + 26;
        if (c >= '0' and c <= '9')
          return c - '0' + 52;
        if (c == '+')
          return 62;
        if (c == '/')
          return 63;
        return -1;
      };
      std::string decoded;
      decoded.reserve(encoded.size() / 4 * 3);
      for (std::size_t i = 0; i < encoded.size(); i += 4) {
        const bool last = (i + 4 == encoded.size());
        const int a = value(encoded[i]);
        const int b = value(encoded[i + 1]);
        const int c = encoded[i + 2] == '=' ? -2 : value(encoded[i + 2]);
        const int d = encoded[i + 3] == '=' ? -2 : value(encoded[i + 3]);
        if (a < 0 or b < 0 or c == -1 or d == -1 or (c == -2 and d != -2) or ((c == -2 or d == -2) and not last) or
            (c == -2 and (b & 0xf) != 0) or (d == -2 and c >= 0 and (c & 0x3) != 0))
          throw std::runtime_error("Invalid Base64 encoded fallback model");
        decoded.push_back(static_cast<char>((a << 2) | (b >> 4)));
        if (c >= 0) {
          decoded.push_back(static_cast<char>(((b & 15) << 4) | (c >> 2)));
          if (d >= 0)
            decoded.push_back(static_cast<char>(((c & 3) << 6) | d));
        }
      }
      return decoded;
    }

    using Metadata = std::map<std::string, std::string>;

    Metadata readMetadata(const std::string& path) {
      std::ifstream in(path, std::ios::binary | std::ios::ate);
      if (not in)
        throw std::runtime_error("Cannot open ONNX model: " + path);
      const auto end = in.tellg();
      in.seekg(0);
      Metadata metadata;
      while (in.peek() != EOF) {
        const auto tag = readPbVarint(in);
        if ((tag >> 3) == 0)
          throw std::runtime_error("Invalid top-level ONNX protobuf tag");
        if ((tag >> 3) != 14) {  // ModelProto.metadata_props
          skipPbField(in, tag & 7, end);
          continue;
        }
        if ((tag & 7) != 2)
          throw std::runtime_error("Invalid ONNX metadata wire type");
        auto entry = parsePbStringPair(readPbBytes(in, readPbVarint(in)));
        if (not metadata.insert(std::move(entry)).second)
          throw std::runtime_error("Duplicate ONNX metadata key");
      }
      return metadata;
    }

    std::string sha256(const std::string& data) {
      unsigned char digest[SHA256_DIGEST_LENGTH];
      if (not SHA256(reinterpret_cast<const unsigned char*>(data.data()), data.size(), digest))
        throw std::runtime_error("Failed to compute SHA-256 of embedded ONNX model");
      constexpr char hex[] = "0123456789abcdef";
      std::string result;
      result.reserve(2 * SHA256_DIGEST_LENGTH);
      for (auto byte : digest) {
        result += hex[byte >> 4];
        result += hex[byte & 15];
      }
      return result;
    }

    // The default JSON parser silently keeps the last occurrence of a duplicate key.
    nlohmann::json parseManifest(const std::string& text) {
      using Event = nlohmann::json::parse_event_t;
      std::vector<std::set<std::string>> keys;
      return nlohmann::json::parse(text, [&](int, Event event, const nlohmann::json& value) {
        if (event == Event::object_start)
          keys.emplace_back();
        else if (event == Event::object_end)
          keys.pop_back();
        else if (event == Event::key and not keys.back().insert(value.get<std::string>()).second)
          throw std::runtime_error("Duplicate key in ONNX fallback manifest");
        return true;
      });
    }
  }  // namespace

  bool isEPContextModel(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (not in)
      throw std::runtime_error("Cannot open ONNX model: " + path);
    const auto end = in.tellg();
    in.seekg(0);
    bool hasGraph = false;
    while (in.tellg() < end) {
      const auto tag = readPbVarint(in);
      if (tag == (7 << 3 | 2)) {  // ModelProto.graph
        if (hasGraph or not isContextGraph(in, fieldEnd(in, readPbVarint(in), end)))
          return false;
        hasGraph = true;
      } else {
        skipPbField(in, tag & 7, end);
      }
    }
    return hasGraph;
  }

  std::optional<EmbeddedFallbackModel> readEmbeddedFallbackModel(const std::string& path, Backend backend) {
    const auto metadata = readMetadata(path);
    const auto format = metadata.find("cmssw.tensorrt_fallback.format");
    const auto manifest = metadata.find("cmssw.tensorrt_fallback.manifest");
    const auto payload = metadata.find("cmssw.tensorrt_fallback.onnx_base64");
    const auto legacyHash = metadata.find("cmssw.tensorrt_fallback.sha256");
    if (format == metadata.end()) {
      if (manifest != metadata.end() or payload != metadata.end() or legacyHash != metadata.end())
        throw std::runtime_error("Missing ONNX fallback format");
      return std::nullopt;
    }

    // The original bundles only supported CUDA fallback and had no backend manifest.
    if (format->second == "onnx-base64-v1") {
      if (manifest != metadata.end() or payload == metadata.end())
        throw std::runtime_error("Malformed legacy ONNX fallback metadata");
      if (backend != Backend::cuda)
        throw std::runtime_error("Legacy ONNX fallback requires CUDA");
      auto data = decodePbBase64(payload->second);
      if (legacyHash != metadata.end() and legacyHash->second != sha256(data))
        throw std::runtime_error("Legacy ONNX fallback SHA-256 mismatch");
      return EmbeddedFallbackModel{std::move(data), ""};
    }

    if (format->second != "p2scout-model-exporter-v0")
      throw std::runtime_error("Unsupported ONNX fallback format: " + format->second);
    if (manifest == metadata.end())
      throw std::runtime_error("Missing ONNX fallback manifest");

    const auto model = parseManifest(manifest->second);
    const auto precision = model.at("precision").get<std::string>();
    if (precision != "fp32" and precision != "fp16" and precision != "bf16" and precision != "int8" and
        precision != "fp8")
      throw std::runtime_error("Unknown ONNX fallback precision: " + precision);

    const auto& backends = model.at("backends");
    // get<bool>() rejects numeric and string flags, even for the unrequested backend.
    const bool cpu = backends.at("cpu").get<bool>();
    const bool cuda = backends.at("cuda").get<bool>();
    const auto& fallback = model.at("fallback");
    if (cpu or cuda) {
      if (payload == metadata.end() or not fallback.is_object() or not fallback.at("bytes").is_number_unsigned() or
          not fallback.at("sha256").is_string())
        throw std::runtime_error("Missing or invalid ONNX fallback descriptor or payload");
    } else if (not fallback.is_null() or payload != metadata.end()) {
      throw std::runtime_error("TensorRT-only bundle must have a null fallback and no payload");
    }

    const bool enabled = (backend == Backend::cpu and cpu) or (backend == Backend::cuda and cuda);
    if (not enabled)
      throw std::runtime_error(std::string(backendName(backend)) + " backend disabled for " + precision + " model");

    auto data = decodePbBase64(payload->second);
    if (fallback.at("bytes") != data.size())
      throw std::runtime_error("ONNX fallback byte count mismatch");
    if (fallback.at("sha256") != sha256(data))
      throw std::runtime_error("ONNX fallback SHA-256 mismatch");
    return EmbeddedFallbackModel{std::move(data), precision};
  }
}  // namespace cms::Ort::alpakatools
