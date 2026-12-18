#ifndef GUFO_MODELS_MISTRAL5_PYTHON_JSON_HPP_
#define GUFO_MODELS_MISTRAL5_PYTHON_JSON_HPP_

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::mistral5 {

/// A JSON value as CPython's `json.loads` builds it, for re-serialising the
/// JSON that mistral-common dumps into prompts (tool definitions, tool-call
/// arguments, model settings): integers and floats stay apart, and an object
/// keeps a repeated key at its first position with its last value.
struct PyJson {
  enum class Kind : std::uint8_t {
    kNull,
    kBool,
    kInt,
    kFloat,
    kString,
    kArray,
    kObject,
  };

  Kind kind{Kind::kNull};
  bool boolean{false};
  /// kInt: the decimal digits with an optional '-' (never "-0");
  /// kString: the UTF-8 text.
  std::string text;
  double number{0.0};
  /// kArray: the items; kObject: the values, parallel to `keys`.
  std::vector<PyJson> items;
  std::vector<std::string> keys;

  [[nodiscard]] static PyJson String(std::string value);
  [[nodiscard]] static PyJson Object();
  /// Sets `key` as a Python dict does: an existing key keeps its position.
  void Set(std::string key, PyJson value);
  /// The value of `key` in an object, or null.
  [[nodiscard]] const PyJson* Find(std::string_view key) const;
};

/// `json.loads(text)`, or nullopt where it raises: invalid JSON, an integer
/// of more than 4300 digits, or nesting deeper than kMaxPyJsonDepth (CPython
/// raises RecursionError somewhere near its recursion limit). NaN, Infinity
/// and -Infinity are accepted; a lone surrogate escape becomes U+FFFD, as
/// the tokenizer encodes it.
[[nodiscard]] std::optional<PyJson> ParsePyJson(std::string_view text);
inline constexpr int kMaxPyJsonDepth = 900;

/// `json.dumps(value, ensure_ascii=False)`.
[[nodiscard]] std::string DumpPyJson(const PyJson& value);
void AppendPyJson(std::string& out, const PyJson& value);
/// A JSON string literal as `json.dumps(..., ensure_ascii=False)` writes it.
void AppendPyJsonString(std::string& out, std::string_view utf8);
/// `repr(float)`: the shortest round-trip digits, fixed notation for decimal
/// exponents from -4 to 15 (with ".0" when integral), else "1e-05" style.
[[nodiscard]] std::string PythonFloatRepr(double value);

}  // namespace gufo::models::mistral5

#endif  // GUFO_MODELS_MISTRAL5_PYTHON_JSON_HPP_
