#include "tekken.hpp"

#include <unicode/uchar.h>

#include <algorithm>
#include <cstring>
#include <fstream>
#include <functional>
#include <gufo/ext/json.hpp>
#include <iterator>
#include <limits>
#include <queue>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace gufo::models::mistral5 {

namespace {

/// `config.pattern` of Tekken v15. SplitPieces implements exactly this.
constexpr std::string_view kPattern =
    R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

constexpr std::int32_t kMaxRank = std::numeric_limits<std::int32_t>::max();
/// Pieces longer than this merge with a heap instead of linear scans.
constexpr std::size_t kHeapMergeBytes = 128;

// ---------------------------------------------------------------- UTF-8

/// Length of the valid UTF-8 sequence at `i`, or 0 when it is ill-formed; in
/// that case `*subpart` is the length of its maximal ill-formed subpart
/// (at least 1).
std::size_t SequenceLength(std::string_view s, std::size_t i,
                           std::size_t* subpart) {
  const auto b0 = static_cast<std::uint8_t>(s[i]);
  if (b0 < 0x80U)
    return 1;
  std::size_t need = 0;
  std::uint8_t lo = 0x80U;
  std::uint8_t hi = 0xBFU;
  if (b0 >= 0xC2U && b0 <= 0xDFU) {
    need = 1;
  } else if (b0 >= 0xE0U && b0 <= 0xEFU) {
    need = 2;
    if (b0 == 0xE0U)
      lo = 0xA0U;
    if (b0 == 0xEDU)
      hi = 0x9FU;
  } else if (b0 >= 0xF0U && b0 <= 0xF4U) {
    need = 3;
    if (b0 == 0xF0U)
      lo = 0x90U;
    if (b0 == 0xF4U)
      hi = 0x8FU;
  } else {
    *subpart = 1;
    return 0;
  }
  for (std::size_t k = 1; k <= need; ++k) {
    if (i + k >= s.size()) {
      *subpart = k;
      return 0;
    }
    const auto b = static_cast<std::uint8_t>(s[i + k]);
    const std::uint8_t min = k == 1 ? lo : 0x80U;
    const std::uint8_t max = k == 1 ? hi : 0xBFU;
    if (b < min || b > max) {
      *subpart = k;
      return 0;
    }
  }
  return need + 1;
}

struct Codepoint {
  std::size_t offset;
  std::uint32_t length;
  std::uint32_t flags;
  char32_t value;
};

// Code point classes of the split pattern.
enum : std::uint32_t {
  kUpper = 1U << 0U,   ///< [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]
  kLower = 1U << 1U,   ///< [\p{Ll}\p{Lm}\p{Lo}\p{M}]
  kLetter = 1U << 2U,  ///< \p{L}
  kNumber = 1U << 3U,  ///< \p{N}
  kSpace = 1U << 4U,   ///< \s: Unicode White_Space (25 code points)
  kCrLf = 1U << 5U,    ///< [\r\n]
};

std::uint32_t Classify(char32_t c) {
  const auto mask = U_GET_GC_MASK(static_cast<UChar32>(c));
  std::uint32_t flags = 0;
  if ((mask & (U_GC_LU_MASK | U_GC_LT_MASK | U_GC_LM_MASK | U_GC_LO_MASK |
               U_GC_M_MASK)) != 0)
    flags |= kUpper;
  if ((mask & (U_GC_LL_MASK | U_GC_LM_MASK | U_GC_LO_MASK | U_GC_M_MASK)) != 0)
    flags |= kLower;
  if ((mask & U_GC_L_MASK) != 0)
    flags |= kLetter;
  if ((mask & U_GC_N_MASK) != 0)
    flags |= kNumber;
  if (u_hasBinaryProperty(static_cast<UChar32>(c), UCHAR_WHITE_SPACE) != 0)
    flags |= kSpace;
  if (c == '\r' || c == '\n')
    flags |= kCrLf;
  return flags;
}

/// Code points of valid UTF-8.
std::vector<Codepoint> DecodeValid(std::string_view text) {
  std::vector<Codepoint> out;
  out.reserve(text.size());
  std::size_t i = 0;
  while (i < text.size()) {
    std::size_t subpart = 0;
    const std::size_t length = SequenceLength(text, i, &subpart);
    if (length == 0)
      throw std::logic_error("SplitPieces: text is not valid UTF-8");
    const auto b0 = static_cast<std::uint8_t>(text[i]);
    char32_t value = length == 1 ? b0 : (b0 & (0x7FU >> length));
    for (std::size_t k = 1; k < length; ++k)
      value = (value << 6U) | (static_cast<std::uint8_t>(text[i + k]) & 0x3FU);
    out.push_back(
        {i, static_cast<std::uint32_t>(length), Classify(value), value});
    i += length;
  }
  return out;
}

using Match = std::optional<std::size_t>;

/// End (in code points) of the piece that starts at code point `i`. Each
/// alternative reproduces the backtracking of a Perl-style engine on
/// kPattern; the alternatives are tried in order.
std::size_t PieceEnd(const std::vector<Codepoint>& c, std::size_t i) {
  const std::size_t n = c.size();
  auto has = [&](std::size_t k, std::uint32_t flag) {
    return k < n && (c[k].flags & flag) != 0;
  };
  // [^\r\n\p{L}\p{N}]
  auto prefix = [&](std::size_t k) {
    return k < n && (c[k].flags & (kCrLf | kLetter | kNumber)) == 0;
  };

  // 1: P? U* W+. U* first takes its longest run, then gives code points back
  // until W+ can start; W+ then runs as far as it can.
  auto upper_then_lower = [&](std::size_t j) -> Match {
    std::size_t k = j;
    while (has(k, kUpper))
      ++k;
    for (std::size_t p = k;; --p) {
      if (has(p, kLower)) {
        std::size_t e = p;
        while (has(e, kLower))
          ++e;
        return e;
      }
      if (p == j)
        return std::nullopt;
    }
  };
  if (prefix(i)) {
    if (const Match e = upper_then_lower(i + 1))
      return *e;
  }
  if (const Match e = upper_then_lower(i))
    return *e;

  // 2: P? U+ W*; W* cannot fail, so there is no backtracking.
  auto upper_run = [&](std::size_t j) -> Match {
    if (!has(j, kUpper))
      return std::nullopt;
    std::size_t k = j;
    while (has(k, kUpper))
      ++k;
    while (has(k, kLower))
      ++k;
    return k;
  };
  if (prefix(i)) {
    if (const Match e = upper_run(i + 1))
      return *e;
  }
  if (const Match e = upper_run(i))
    return *e;

  // 3: N{1,3}(?=(?:N{3})*(?!N)): digits in groups of three counted from the
  // end of the run, so the first group takes the remainder. (4, N{1,2},
  // is unreachable.)
  if (has(i, kNumber)) {
    std::size_t k = i;
    while (has(k, kNumber))
      ++k;
    return i + (k - i - 1) % 3 + 1;
  }

  // 5: ' '? Q+ [\r\n/]* with Q = [^\s\p{L}\p{N}].
  auto punctuation = [&](std::size_t j) -> Match {
    auto other = [&](std::size_t k) {
      return k < n && (c[k].flags & (kSpace | kLetter | kNumber)) == 0;
    };
    if (!other(j))
      return std::nullopt;
    std::size_t k = j;
    while (other(k))
      ++k;
    while (k < n &&
           (c[k].value == '\r' || c[k].value == '\n' || c[k].value == '/'))
      ++k;
    return k;
  };
  if (c[i].value == ' ') {
    if (const Match e = punctuation(i + 1))
      return *e;
  }
  if (const Match e = punctuation(i))
    return *e;

  if (has(i, kSpace)) {
    std::size_t k = i;
    while (has(k, kSpace))
      ++k;
    // 6: \s*[\r\n]+ ends after the run's last CR or LF.
    for (std::size_t p = k; p-- > i;) {
      if (has(p, kCrLf))
        return p + 1;
    }
    // 7: \s+(?!\S) leaves the last space before a non-space to the next
    // piece.
    if (k == n)
      return k;
    if (k - 1 > i)
      return k - 1;
    // 8: \s+.
    return k;
  }
  return i + 1;  // Unreachable: every code point falls in an alternative.
}

// ---------------------------------------------------------------- base64

std::optional<std::string> DecodeBase64(std::string_view text) {
  auto value = [](char ch) -> int {
    if (ch >= 'A' && ch <= 'Z')
      return ch - 'A';
    if (ch >= 'a' && ch <= 'z')
      return ch - 'a' + 26;
    if (ch >= '0' && ch <= '9')
      return ch - '0' + 52;
    if (ch == '+')
      return 62;
    if (ch == '/')
      return 63;
    return -1;
  };
  if (text.size() % 4 != 0)
    return std::nullopt;
  std::string out;
  out.reserve(text.size() / 4 * 3);
  for (std::size_t i = 0; i < text.size(); i += 4) {
    std::uint32_t bits = 0;
    int pad = 0;
    for (std::size_t k = 0; k < 4; ++k) {
      const char ch = text[i + k];
      if (ch == '=' && i + 4 == text.size() && k >= 2) {
        ++pad;
        bits <<= 6U;
        continue;
      }
      const int v = value(ch);
      if (v < 0 || pad > 0)
        return std::nullopt;
      bits = (bits << 6U) | static_cast<std::uint32_t>(v);
    }
    out.push_back(static_cast<char>((bits >> 16U) & 0xFFU));
    if (pad < 2)
      out.push_back(static_cast<char>((bits >> 8U) & 0xFFU));
    if (pad < 1)
      out.push_back(static_cast<char>(bits & 0xFFU));
  }
  return out;
}

class LoadError : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

void Require(bool condition, const std::string& message) {
  if (!condition)
    throw LoadError("tekken.json: " + message);
}

void RequireVocab(bool condition, const std::string& message) {
  if (!condition)
    throw LoadError("Tekken vocabulary: " + message);
}

}  // namespace

struct Tekken::Ranks {
  /// Regular token bytes -> rank (ID - num_special).
  std::unordered_map<std::string_view, std::int32_t> by_bytes;
  std::unordered_map<std::string_view, TokenId> special_by_name;

  [[nodiscard]] std::int32_t Find(std::string_view bytes) const {
    const auto it = by_bytes.find(bytes);
    return it == by_bytes.end() ? kMaxRank : it->second;
  }
};

Tekken::Tekken() : ranks_(std::make_unique<Ranks>()) {}
Tekken::~Tekken() = default;

std::shared_ptr<const Tekken> Tekken::Load(std::string_view path,
                                           std::string* error) {
  try {
    std::ifstream file{std::string(path), std::ios::binary};
    Require(static_cast<bool>(file), "cannot read " + std::string(path));
    const std::string text((std::istreambuf_iterator<char>(file)),
                           std::istreambuf_iterator<char>());
    const json::Value root = json::parse(text);
    Require(root.is_object(), "not a JSON object");
    const json::Value* config = root.find("config");
    Require(config != nullptr && config->is_object(), "lacks config");
    const json::Value* version = config->find("version");
    Require(
        version != nullptr && version->is_string() && version->str() == "v15",
        "config.version is not \"v15\"");
    const json::Value* pattern = config->find("pattern");
    Require(pattern != nullptr && pattern->is_string() &&
                pattern->str() == kPattern,
            "config.pattern differs from Tekken v15's");
    const std::size_t num_special =
        config->find("default_num_special_tokens") != nullptr
            ? config->find("default_num_special_tokens")->as_size(0)
            : 0;
    const std::size_t vocab_size =
        config->find("default_vocab_size") != nullptr
            ? config->find("default_vocab_size")->as_size(0)
            : 0;
    Require(num_special > 0 && vocab_size > num_special,
            "config lacks default_num_special_tokens or default_vocab_size");

    const json::Value* specials = root.find("special_tokens");
    const json::Value* vocab = root.find("vocab");
    Require(specials != nullptr && specials->is_array() &&
                specials->size() == num_special,
            "special_tokens does not hold default_num_special_tokens entries");
    Require(vocab != nullptr && vocab->is_array() &&
                vocab->size() + num_special >= vocab_size,
            "vocab is shorter than default_vocab_size");

    std::vector<std::string> pieces(vocab_size);
    for (std::size_t i = 0; i < num_special; ++i) {
      const json::Value& entry = specials->items()[i];
      const json::Value* rank = entry.find("rank");
      const json::Value* name = entry.find("token_str");
      Require(rank != nullptr && rank->as_size(num_special) == i &&
                  name != nullptr && name->is_string(),
              "special token " + std::to_string(i) + " is malformed");
      pieces[i] = name->str();
    }
    // The constructor keeps the first vocab_size - num_special ranks.
    for (std::size_t r = 0; r + num_special < vocab_size; ++r) {
      const json::Value& entry = vocab->items()[r];
      const json::Value* rank = entry.find("rank");
      const json::Value* bytes = entry.find("token_bytes");
      Require(rank != nullptr && rank->as_size(vocab_size) == r &&
                  bytes != nullptr && bytes->is_string(),
              "vocab entry " + std::to_string(r) + " is malformed");
      std::optional<std::string> decoded = DecodeBase64(bytes->str());
      Require(decoded.has_value() && !decoded->empty(),
              "vocab entry " + std::to_string(r) + " is not base64");
      pieces[num_special + r] = std::move(*decoded);
    }
    return FromPieces(std::move(pieces), static_cast<std::int32_t>(num_special),
                      error);
  } catch (const std::exception& failure) {
    if (error != nullptr)
      *error = failure.what();
    return nullptr;
  }
}

std::shared_ptr<const Tekken> Tekken::FromPieces(
    std::vector<std::string> pieces, std::int32_t num_special,
    std::string* error) {
  try {
    const auto count = static_cast<std::int32_t>(pieces.size());
    RequireVocab(num_special > 0 && count > num_special + 256,
                 "too few tokens");
    std::shared_ptr<Tekken> tekken(new Tekken());
    tekken->num_special_ = num_special;
    tekken->pieces_ = std::move(pieces);
    for (std::int32_t r = 0; r < 256; ++r) {
      const std::string& piece = tekken->pieces_[num_special + r];
      RequireVocab(
          piece.size() == 1 && static_cast<std::uint8_t>(piece[0]) == r,
          "the first 256 ranks are not the single bytes");
    }
    Ranks& ranks = *tekken->ranks_;
    ranks.by_bytes.reserve(static_cast<std::size_t>(count - num_special));
    for (std::int32_t id = num_special; id < count; ++id) {
      RequireVocab(!tekken->pieces_[id].empty(),
                   "token " + std::to_string(id) + " is empty");
      const bool inserted =
          ranks.by_bytes.emplace(tekken->pieces_[id], id - num_special).second;
      RequireVocab(inserted, "duplicate token bytes at rank " +
                                 std::to_string(id - num_special));
    }
    for (std::int32_t id = 0; id < num_special; ++id)
      ranks.special_by_name.emplace(tekken->pieces_[id], id);
    const auto bos = tekken->SpecialId("<s>");
    const auto eos = tekken->SpecialId("</s>");
    RequireVocab(bos.has_value() && eos.has_value(), "lacks <s> or </s>");
    tekken->bos_ = *bos;
    tekken->eos_ = *eos;
    return tekken;
  } catch (const std::exception& failure) {
    if (error != nullptr)
      *error = failure.what();
    return nullptr;
  }
}

std::optional<TokenId> Tekken::SpecialId(std::string_view name) const {
  const auto it = ranks_->special_by_name.find(name);
  if (it == ranks_->special_by_name.end())
    return std::nullopt;
  return it->second;
}

std::string_view Tekken::Piece(TokenId id) const {
  if (id < 0 || static_cast<std::size_t>(id) >= pieces_.size())
    return {};
  return pieces_[static_cast<std::size_t>(id)];
}

void Tekken::EncodePiece(std::string_view bytes,
                         std::vector<TokenId>* out) const {
  const Ranks& ranks = *ranks_;
  const std::int32_t whole = ranks.Find(bytes);
  if (whole != kMaxRank) {
    out->push_back(whole + num_special_);
    return;
  }
  const std::size_t n = bytes.size();
  auto rank_of = [&](std::size_t begin, std::size_t end) {
    return ranks.Find(bytes.substr(begin, end - begin));
  };

  if (n <= kHeapMergeBytes) {
    // tiktoken's _byte_pair_merge: parts[k] = (start, rank of merging part k
    // with part k + 1); always merge the lowest rank, leftmost on ties.
    std::vector<std::pair<std::size_t, std::int32_t>> parts;
    parts.reserve(n + 1);
    for (std::size_t k = 0; k + 1 < n; ++k)
      parts.emplace_back(k, rank_of(k, k + 2));
    parts.emplace_back(n - 1, kMaxRank);
    parts.emplace_back(n, kMaxRank);
    auto rank_at = [&](std::size_t k) {
      return k + 3 < parts.size() ? rank_of(parts[k].first, parts[k + 3].first)
                                  : kMaxRank;
    };
    while (parts.size() > 1) {
      std::int32_t best = kMaxRank;
      std::size_t at = 0;
      for (std::size_t k = 0; k + 1 < parts.size(); ++k) {
        if (parts[k].second < best) {
          best = parts[k].second;
          at = k;
        }
      }
      if (best == kMaxRank)
        break;
      if (at > 0)
        parts[at - 1].second = rank_at(at - 1);
      parts[at].second = rank_at(at);
      parts.erase(parts.begin() + static_cast<std::ptrdiff_t>(at) + 1);
    }
    for (std::size_t k = 0; k + 1 < parts.size(); ++k)
      out->push_back(rank_of(parts[k].first, parts[k + 1].first) +
                     num_special_);
    return;
  }

  // The same merges with a heap: nodes are the parts, in position order, so
  // (rank, node) orders ties leftmost first like the scan above.
  std::vector<std::size_t> start(n + 1);
  std::vector<std::size_t> next(n + 1);
  std::vector<std::size_t> prev(n + 1);
  std::vector<std::int32_t> rank(n + 1, kMaxRank);
  std::vector<bool> alive(n + 1, true);
  for (std::size_t k = 0; k <= n; ++k) {
    start[k] = k;
    next[k] = k + 1;
    prev[k] = k == 0 ? n + 1 : k - 1;
  }
  // rank[k]: merging node k with its successor (both must be real parts).
  auto merged_rank = [&](std::size_t k) {
    if (k >= n)
      return kMaxRank;
    const std::size_t m = next[k];
    if (m >= n)
      return kMaxRank;
    return rank_of(start[k], start[next[m]]);
  };
  using Entry = std::pair<std::int32_t, std::size_t>;
  std::priority_queue<Entry, std::vector<Entry>, std::greater<>> heap;
  for (std::size_t k = 0; k + 1 < n; ++k) {
    rank[k] = merged_rank(k);
    if (rank[k] != kMaxRank)
      heap.emplace(rank[k], k);
  }
  while (!heap.empty()) {
    const auto [r, k] = heap.top();
    heap.pop();
    if (!alive[k] || rank[k] != r)
      continue;  // Stale entry.
    const std::size_t m = next[k];
    alive[m] = false;
    next[k] = next[m];
    if (next[m] <= n)
      prev[next[m]] = k;
    rank[k] = merged_rank(k);
    if (rank[k] != kMaxRank)
      heap.emplace(rank[k], k);
    if (k > 0) {
      const std::size_t p = prev[k];
      rank[p] = merged_rank(p);
      if (rank[p] != kMaxRank)
        heap.emplace(rank[p], p);
    }
  }
  for (std::size_t k = 0; k < n; k = next[k])
    out->push_back(rank_of(start[k], start[next[k]]) + num_special_);
}

std::vector<TokenId> Tekken::Encode(std::string_view text) const {
  std::string clean;
  std::string_view valid = text;
  std::size_t i = 0;
  while (i < text.size()) {
    std::size_t subpart = 0;
    const std::size_t length = SequenceLength(text, i, &subpart);
    if (length == 0) {
      clean = ReplaceInvalidUtf8(text);
      valid = clean;
      break;
    }
    i += length;
  }
  std::vector<TokenId> out;
  out.reserve(valid.size() / 3 + 1);
  for (const std::string_view piece : SplitPieces(valid))
    EncodePiece(piece, &out);
  return out;
}

std::optional<std::string> Tekken::Decode(std::span<const TokenId> ids,
                                          SpecialPolicy policy) const {
  std::string out;
  std::string run;
  auto flush = [&] {
    out += ReplaceInvalidUtf8(run);
    run.clear();
  };
  for (const TokenId id : ids) {
    if (id < 0 || static_cast<std::size_t>(id) >= pieces_.size())
      return std::nullopt;
    if (IsSpecial(id)) {
      flush();
      if (policy == SpecialPolicy::kKeep)
        out += pieces_[static_cast<std::size_t>(id)];
      continue;
    }
    run += pieces_[static_cast<std::size_t>(id)];
  }
  flush();
  return out;
}

std::vector<std::string_view> SplitPieces(std::string_view text) {
  const std::vector<Codepoint> cps = DecodeValid(text);
  std::vector<std::string_view> pieces;
  std::size_t i = 0;
  while (i < cps.size()) {
    const std::size_t end = PieceEnd(cps, i);
    const std::size_t begin_byte = cps[i].offset;
    const std::size_t end_byte =
        end < cps.size() ? cps[end].offset : text.size();
    pieces.push_back(text.substr(begin_byte, end_byte - begin_byte));
    i = end;
  }
  return pieces;
}

std::string ReplaceInvalidUtf8(std::string_view bytes) {
  std::string out;
  out.reserve(bytes.size());
  std::size_t i = 0;
  while (i < bytes.size()) {
    std::size_t subpart = 0;
    const std::size_t length = SequenceLength(bytes, i, &subpart);
    if (length == 0) {
      out += "\xEF\xBF\xBD";
      i += subpart;
      continue;
    }
    out.append(bytes.substr(i, length));
    i += length;
  }
  return out;
}

}  // namespace gufo::models::mistral5
