#include "python_json.hpp"

#include <charconv>
#include <cmath>
#include <cstdlib>
#include <system_error>
#include <utility>

namespace gufo::models::mistral5 {
namespace {

constexpr std::size_t kMaxIntDigits = 4300;  // sys.get_int_max_str_digits()

void AppendUtf8(std::string& out, std::uint32_t cp) {
  if (cp < 0x80) {
    out.push_back(static_cast<char>(cp));
  } else if (cp < 0x800) {
    out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else if (cp < 0x10000) {
    out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else {
    out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  }
}

// CPython's json scanner (Modules/_json.c) on UTF-8 input.
class Parser {
public:
  explicit Parser(std::string_view text) : text_(text) {}

  std::optional<PyJson> Document() {
    SkipWhitespace();
    PyJson value;
    if (!Value(&value, 0))
      return std::nullopt;
    SkipWhitespace();
    if (pos_ != text_.size())
      return std::nullopt;  // "Extra data"
    return value;
  }

private:
  bool AtEnd() const { return pos_ >= text_.size(); }
  char Peek() const { return text_[pos_]; }
  bool Consume(std::string_view literal) {
    if (text_.substr(pos_, literal.size()) != literal)
      return false;
    pos_ += literal.size();
    return true;
  }
  void SkipWhitespace() {
    while (!AtEnd() && (Peek() == ' ' || Peek() == '\t' || Peek() == '\n' ||
                        Peek() == '\r'))
      ++pos_;
  }

  bool Value(PyJson* out, int depth) {
    if (AtEnd())
      return false;
    switch (Peek()) {
      case '"':
        out->kind = PyJson::Kind::kString;
        return String(&out->text);
      case '{':
        return Object(out, depth + 1);
      case '[':
        return Array(out, depth + 1);
      case 'n':
        out->kind = PyJson::Kind::kNull;
        return Consume("null");
      case 't':
        out->kind = PyJson::Kind::kBool;
        out->boolean = true;
        return Consume("true");
      case 'f':
        out->kind = PyJson::Kind::kBool;
        out->boolean = false;
        return Consume("false");
      case 'N':
        out->kind = PyJson::Kind::kFloat;
        out->number = std::nan("");
        return Consume("NaN");
      case 'I':
        out->kind = PyJson::Kind::kFloat;
        out->number = HUGE_VAL;
        return Consume("Infinity");
      default:
        if (Consume("-Infinity")) {
          out->kind = PyJson::Kind::kFloat;
          out->number = -HUGE_VAL;
          return true;
        }
        return Number(out);
    }
  }

  bool Number(PyJson* out) {
    const std::size_t start = pos_;
    const auto digit = [&](std::size_t at) {
      return at < text_.size() && text_[at] >= '0' && text_[at] <= '9';
    };
    std::size_t at = pos_;
    if (at < text_.size() && text_[at] == '-')
      ++at;
    if (!digit(at))
      return false;
    if (text_[at] == '0') {
      ++at;
    } else {
      while (digit(at))
        ++at;
    }
    bool is_float = false;
    if (at < text_.size() && text_[at] == '.' && digit(at + 1)) {
      is_float = true;
      at += 2;
      while (digit(at))
        ++at;
    }
    if (at < text_.size() && (text_[at] == 'e' || text_[at] == 'E')) {
      std::size_t exp = at + 1;
      if (exp < text_.size() && (text_[exp] == '+' || text_[exp] == '-'))
        ++exp;
      if (digit(exp)) {
        is_float = true;
        at = exp;
        while (digit(at))
          ++at;
      }
    }
    pos_ = at;
    const std::string_view token = text_.substr(start, at - start);
    if (!is_float) {
      const bool negative = token.front() == '-';
      const std::string_view digits = token.substr(negative ? 1 : 0);
      if (digits.size() > kMaxIntDigits)
        return false;
      out->kind = PyJson::Kind::kInt;
      out->text = digits == "0" ? std::string("0") : std::string(token);
      return true;
    }
    out->kind = PyJson::Kind::kFloat;
    double value = 0.0;
    const auto [end, ec] =
        std::from_chars(token.data(), token.data() + token.size(), value);
    if (ec == std::errc::result_out_of_range) {
      // float() overflows to infinity and underflows to zero; strtod does
      // the same, and the token holds no locale-dependent characters
      // beyond '.', which the C locale every Gufo process runs in reads.
      value = std::strtod(std::string(token).c_str(), nullptr);
    } else if (ec != std::errc() || end != token.data() + token.size()) {
      return false;
    }
    out->number = value;
    return true;
  }

  bool Hex4(std::uint32_t* value) {
    if (pos_ + 4 > text_.size())
      return false;
    std::uint32_t result = 0;
    for (int i = 0; i < 4; ++i) {
      const char c = text_[pos_ + i];
      result <<= 4;
      if (c >= '0' && c <= '9')
        result |= static_cast<std::uint32_t>(c - '0');
      else if (c >= 'a' && c <= 'f')
        result |= static_cast<std::uint32_t>(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F')
        result |= static_cast<std::uint32_t>(c - 'A' + 10);
      else
        return false;
    }
    pos_ += 4;
    *value = result;
    return true;
  }

  bool String(std::string* out) {
    ++pos_;  // '"'
    out->clear();
    while (true) {
      if (AtEnd())
        return false;
      const auto c = static_cast<unsigned char>(Peek());
      if (c == '"') {
        ++pos_;
        return true;
      }
      if (c < 0x20)
        return false;  // strict=True: "Invalid control character"
      if (c != '\\') {
        out->push_back(static_cast<char>(c));
        ++pos_;
        continue;
      }
      ++pos_;
      if (AtEnd())
        return false;
      const char escape = Peek();
      ++pos_;
      switch (escape) {
        case '"':
          out->push_back('"');
          break;
        case '\\':
          out->push_back('\\');
          break;
        case '/':
          out->push_back('/');
          break;
        case 'b':
          out->push_back('\b');
          break;
        case 'f':
          out->push_back('\f');
          break;
        case 'n':
          out->push_back('\n');
          break;
        case 'r':
          out->push_back('\r');
          break;
        case 't':
          out->push_back('\t');
          break;
        case 'u': {
          std::uint32_t cp = 0;
          if (!Hex4(&cp))
            return false;
          if (cp >= 0xD800 && cp <= 0xDBFF && Consume("\\u")) {
            const std::size_t low_start = pos_ - 2;
            std::uint32_t low = 0;
            if (!Hex4(&low))
              return false;
            if (low >= 0xDC00 && low <= 0xDFFF) {
              cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
            } else {
              pos_ = low_start;  // the second escape stands alone
            }
          }
          if (cp >= 0xD800 && cp <= 0xDFFF)
            cp = 0xFFFD;  // a lone surrogate; the tokenizer replaces it
          AppendUtf8(*out, cp);
          break;
        }
        default:
          return false;
      }
    }
  }

  bool Array(PyJson* out, int depth) {
    if (depth > kMaxPyJsonDepth)
      return false;
    ++pos_;
    out->kind = PyJson::Kind::kArray;
    SkipWhitespace();
    if (!AtEnd() && Peek() == ']') {
      ++pos_;
      return true;
    }
    while (true) {
      SkipWhitespace();
      PyJson item;
      if (!Value(&item, depth))
        return false;
      out->items.push_back(std::move(item));
      SkipWhitespace();
      if (AtEnd())
        return false;
      if (Peek() == ']') {
        ++pos_;
        return true;
      }
      if (Peek() != ',')
        return false;
      ++pos_;
    }
  }

  bool Object(PyJson* out, int depth) {
    if (depth > kMaxPyJsonDepth)
      return false;
    ++pos_;
    out->kind = PyJson::Kind::kObject;
    SkipWhitespace();
    if (!AtEnd() && Peek() == '}') {
      ++pos_;
      return true;
    }
    while (true) {
      SkipWhitespace();
      if (AtEnd() || Peek() != '"')
        return false;
      std::string key;
      if (!String(&key))
        return false;
      SkipWhitespace();
      if (AtEnd() || Peek() != ':')
        return false;
      ++pos_;
      SkipWhitespace();
      PyJson value;
      if (!Value(&value, depth))
        return false;
      out->Set(std::move(key), std::move(value));
      SkipWhitespace();
      if (AtEnd())
        return false;
      if (Peek() == '}') {
        ++pos_;
        return true;
      }
      if (Peek() != ',')
        return false;
      ++pos_;
    }
  }

  std::string_view text_;
  std::size_t pos_{0};
};

}  // namespace

PyJson PyJson::String(std::string value) {
  PyJson result;
  result.kind = Kind::kString;
  result.text = std::move(value);
  return result;
}

PyJson PyJson::Object() {
  PyJson result;
  result.kind = Kind::kObject;
  return result;
}

void PyJson::Set(std::string key, PyJson value) {
  for (std::size_t i = 0; i < keys.size(); ++i) {
    if (keys[i] == key) {
      items[i] = std::move(value);
      return;
    }
  }
  keys.push_back(std::move(key));
  items.push_back(std::move(value));
}

const PyJson* PyJson::Find(std::string_view key) const {
  if (kind != Kind::kObject)
    return nullptr;
  for (std::size_t i = 0; i < keys.size(); ++i) {
    if (keys[i] == key)
      return &items[i];
  }
  return nullptr;
}

std::optional<PyJson> ParsePyJson(std::string_view text) {
  return Parser(text).Document();
}

std::string PythonFloatRepr(double value) {
  if (std::isnan(value))
    return "NaN";
  if (std::isinf(value))
    return value > 0 ? "Infinity" : "-Infinity";
  if (value == 0.0)
    return std::signbit(value) ? "-0.0" : "0.0";
  char buffer[64];
  const auto result = std::to_chars(buffer, buffer + sizeof(buffer), value,
                                    std::chars_format::scientific);
  const std::string_view sci(buffer,
                             static_cast<std::size_t>(result.ptr - buffer));
  std::string out;
  std::size_t at = 0;
  if (sci[at] == '-') {
    out.push_back('-');
    ++at;
  }
  const std::size_t e = sci.find('e');
  std::string digits;
  for (std::size_t i = at; i < e; ++i) {
    if (sci[i] != '.')
      digits.push_back(sci[i]);
  }
  int exponent = 0;
  std::from_chars(sci.data() + e + (sci[e + 1] == '+' ? 2 : 1),
                  sci.data() + sci.size(), exponent);
  const int decpt = exponent + 1;
  const int ndigits = static_cast<int>(digits.size());
  if (decpt > -4 && decpt <= 16) {
    if (decpt <= 0) {
      out += "0.";
      out.append(static_cast<std::size_t>(-decpt), '0');
      out += digits;
    } else if (decpt >= ndigits) {
      out += digits;
      out.append(static_cast<std::size_t>(decpt - ndigits), '0');
      out += ".0";
    } else {
      out += digits.substr(0, static_cast<std::size_t>(decpt));
      out.push_back('.');
      out += digits.substr(static_cast<std::size_t>(decpt));
    }
    return out;
  }
  out.push_back(digits[0]);
  if (ndigits > 1) {
    out.push_back('.');
    out += digits.substr(1);
  }
  const int shown = decpt - 1;
  out.push_back('e');
  out.push_back(shown < 0 ? '-' : '+');
  const int magnitude = shown < 0 ? -shown : shown;
  if (magnitude < 10)
    out.push_back('0');
  out += std::to_string(magnitude);
  return out;
}

void AppendPyJsonString(std::string& out, std::string_view utf8) {
  static constexpr char kHex[] = "0123456789abcdef";
  out.push_back('"');
  for (const char ch : utf8) {
    const auto c = static_cast<unsigned char>(ch);
    switch (c) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\b':
        out += "\\b";
        break;
      case '\f':
        out += "\\f";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (c < 0x20) {
          out += "\\u00";
          out.push_back(kHex[c >> 4]);
          out.push_back(kHex[c & 0xF]);
        } else {
          out.push_back(ch);
        }
    }
  }
  out.push_back('"');
}

void AppendPyJson(std::string& out, const PyJson& value) {
  switch (value.kind) {
    case PyJson::Kind::kNull:
      out += "null";
      return;
    case PyJson::Kind::kBool:
      out += value.boolean ? "true" : "false";
      return;
    case PyJson::Kind::kInt:
      out += value.text;
      return;
    case PyJson::Kind::kFloat:
      out += PythonFloatRepr(value.number);
      return;
    case PyJson::Kind::kString:
      AppendPyJsonString(out, value.text);
      return;
    case PyJson::Kind::kArray:
      out.push_back('[');
      for (std::size_t i = 0; i < value.items.size(); ++i) {
        if (i != 0)
          out += ", ";
        AppendPyJson(out, value.items[i]);
      }
      out.push_back(']');
      return;
    case PyJson::Kind::kObject:
      out.push_back('{');
      for (std::size_t i = 0; i < value.items.size(); ++i) {
        if (i != 0)
          out += ", ";
        AppendPyJsonString(out, value.keys[i]);
        out += ": ";
        AppendPyJson(out, value.items[i]);
      }
      out.push_back('}');
      return;
  }
}

std::string DumpPyJson(const PyJson& value) {
  std::string out;
  AppendPyJson(out, value);
  return out;
}

}  // namespace gufo::models::mistral5
