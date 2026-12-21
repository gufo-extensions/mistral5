// The MXINT8 copies of the checkpoint's BF16 matrices against the BF16
// matrices, by the next-token distributions over texts (teacher-forced):
//
//   mistral5_weights_probe MODEL [--weights mxint8|bf16]
//                          (--save FILE | --compare FILE) [--tokens N]
//                          [--prefill ROWS] TEXT...
//
// MODEL is the checkpoint directory or a GGUF file (--weights, default
// mxint8 as for the server, then has no effect). Each TEXT file's first N
// tokens (default 2048) after BOS run through verify passes of eight tokens,
// which keep every position's logits, or (--prefill) through prefill passes of
// ROWS tokens, of which only each pass's last position counts: the matrix-core
// products and the prefill attention, from 9 rows on. A file saved with
// --prefill holds rows only at those positions, so compare it with the same
// ROWS.
// --save writes, per position, the 32 most likely next tokens with their
// log probabilities and the log probability of the text's own next token.
// --compare reads such a file (made with the other weights) and prints, per
// text and over all: how often the two pick the same most likely token, the
// KL divergence of the saved distribution to this one (its 32 most likely
// tokens and the rest as one outcome: a lower bound of the full divergence)
// and both perplexities of the text.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "engine.hpp"
#include "gguf_model.hpp"
#include "tekken.hpp"

namespace m5 = gufo::models::mistral5;

namespace {

constexpr std::size_t kTop = 32;
constexpr std::uint32_t kPass = 8;
constexpr std::uint32_t kMagic = 0x3857354DU;  // "M5W8"

void Check(bool ok, const std::string& what) {
  if (!ok)
    throw std::runtime_error(what);
}

/// One position: the next token's distribution as far as it is kept.
struct Row {
  float next{0.0F};  ///< log probability of the text's next token
  std::int32_t ids[kTop]{};
  float logprobs[kTop]{};
};

/// Log-softmax of `logits`: the row of the text's next token.
Row Summarize(std::span<const float> logits, std::int32_t next) {
  const float top = *std::max_element(logits.begin(), logits.end());
  double sum = 0.0;
  for (const float v : logits)
    sum += std::exp(static_cast<double>(v - top));
  const double log_z = static_cast<double>(top) + std::log(sum);
  std::vector<std::int32_t> order(kTop);
  // The kTop largest, best first: a sorted insertion per candidate that
  // beats the current last.
  std::size_t kept = 0;
  for (std::size_t i = 0; i < logits.size(); ++i) {
    if (kept == kTop && logits[i] <= logits[order[kTop - 1]])
      continue;
    std::size_t at = std::min(kept, kTop - 1);
    while (at > 0 && logits[order[at - 1]] < logits[i]) {
      order[at] = order[at - 1];
      --at;
    }
    order[at] = static_cast<std::int32_t>(i);
    kept = std::min(kept + 1, kTop);
  }
  Row row;
  row.next = static_cast<float>(logits[next] - log_z);
  for (std::size_t k = 0; k < kTop; ++k) {
    row.ids[k] = order[k];
    row.logprobs[k] = static_cast<float>(logits[order[k]] - log_z);
  }
  return row;
}

struct Text {
  std::vector<std::int32_t> tokens;  ///< BOS, then N tokens
  std::vector<Row> rows;             ///< after tokens `positions`
  std::vector<std::size_t> positions;
  /// This run's log probabilities of the saved rows' tokens (--compare).
  std::vector<std::vector<float>> at_saved;
};

/// Runs `text.tokens` through the session, in verify passes or (`prefill`
/// rows > 0) prefill passes; fills `text.rows` and, with `saved`,
/// `text.at_saved`.
void Run(m5::Session& session, std::size_t vocab, std::size_t prefill,
         Text& text, const Text* saved) {
  std::string error;
  Check(session.Reset(&error), "reset: " + error);
  std::vector<float> logits(vocab);
  const auto record = [&](std::size_t position) {
    const std::int32_t next = text.tokens[position + 1];
    text.rows.push_back(Summarize(logits, next));
    text.positions.push_back(position);
    if (saved != nullptr) {
      const Row& s = saved->rows[position];
      Check(!std::isnan(s.next),
            "the saved file has no row at position " +
                std::to_string(position) +
                ": compare with the --prefill it was saved with");
      std::vector<float> values(kTop);
      const float shift = text.rows.back().next - logits[next];  // -log Z
      for (std::size_t k = 0; k < kTop; ++k)
        values[k] = logits[s.ids[k]] + shift;
      text.at_saved.push_back(std::move(values));
    }
  };
  Check(session.Append(std::span(text.tokens.data(), 1), logits, &error),
        "append: " + error);
  record(0);
  const std::size_t last = text.tokens.size() - 1;  // positions 0 .. last-1
  if (prefill > 0) {
    for (std::size_t first = 1; first < last; first += prefill) {
      const std::size_t count = std::min(prefill, last - first);
      Check(session.Append(std::span(text.tokens.data() + first, count), logits,
                           &error),
            "append: " + error);
      if (saved == nullptr) {
        // A saved file keeps a row per position: NaN marks the skipped ones.
        Row skipped;
        skipped.next = std::numeric_limits<float>::quiet_NaN();
        text.rows.insert(text.rows.end(), count - 1, skipped);
      }
      record(first + count - 1);
    }
    return;
  }
  for (std::size_t first = 1; first < last; first += kPass) {
    const std::size_t count = std::min<std::size_t>(kPass, last - first);
    Check(session.Verify(std::span(text.tokens.data() + first, count), &error),
          "verify: " + error);
    for (std::size_t r = 0; r < count; ++r) {
      Check(session.ReadVerifyLogits(r, logits, &error), "read: " + error);
      record(first + r);
    }
    Check(session.Keep(count, &error), "keep: " + error);
  }
}

template<typename T>
void Put(std::ofstream& out, const T* data, std::size_t count) {
  out.write(reinterpret_cast<const char*>(data),
            static_cast<std::streamsize>(count * sizeof(T)));
}

template<typename T>
void Get(std::ifstream& in, T* data, std::size_t count) {
  in.read(reinterpret_cast<char*>(data),
          static_cast<std::streamsize>(count * sizeof(T)));
  Check(static_cast<bool>(in), "truncated file");
}

void Save(const std::string& path, const std::vector<Text>& texts) {
  std::ofstream out(path, std::ios::binary);
  Check(static_cast<bool>(out), "cannot write " + path);
  const std::uint32_t head[2] = {kMagic,
                                 static_cast<std::uint32_t>(texts.size())};
  Put(out, head, 2);
  for (const Text& t : texts) {
    const auto n = static_cast<std::uint32_t>(t.tokens.size());
    Put(out, &n, 1);
    Put(out, t.tokens.data(), t.tokens.size());
    Put(out, t.rows.data(), t.rows.size());
  }
  Check(static_cast<bool>(out), "cannot write " + path);
}

std::vector<Text> Load(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  Check(static_cast<bool>(in), "cannot read " + path);
  std::uint32_t head[2];
  Get(in, head, 2);
  Check(head[0] == kMagic, path + " is not a weights_probe file");
  std::vector<Text> texts(head[1]);
  for (Text& t : texts) {
    std::uint32_t n = 0;
    Get(in, &n, 1);
    t.tokens.resize(n);
    Get(in, t.tokens.data(), n);
    t.rows.resize(n - 1);
    Get(in, t.rows.data(), n - 1);
  }
  return texts;
}

struct Stats {
  std::size_t positions{0};
  std::size_t same_top{0};
  double saved_nll{0.0};
  double nll{0.0};
  std::vector<double> kl;

  void Add(const Row& saved, const Row& mine, const std::vector<float>& at) {
    ++positions;
    same_top += saved.ids[0] == mine.ids[0] ? 1 : 0;
    saved_nll -= saved.next;
    nll -= mine.next;
    double p_kept = 0.0;
    double q_kept = 0.0;
    double d = 0.0;
    for (std::size_t k = 0; k < kTop; ++k) {
      const double p = std::exp(static_cast<double>(saved.logprobs[k]));
      p_kept += p;
      q_kept += std::exp(static_cast<double>(at[k]));
      d += p * (static_cast<double>(saved.logprobs[k]) - at[k]);
    }
    const double p_rest = std::max(0.0, 1.0 - p_kept);
    const double q_rest = std::max(1e-30, 1.0 - q_kept);
    if (p_rest > 0.0)
      d += p_rest * (std::log(p_rest) - std::log(q_rest));
    kl.push_back(std::max(0.0, d));
  }

  void Merge(const Stats& o) {
    positions += o.positions;
    same_top += o.same_top;
    saved_nll += o.saved_nll;
    nll += o.nll;
    kl.insert(kl.end(), o.kl.begin(), o.kl.end());
  }

  void Print(const std::string& name) const {
    std::vector<double> sorted = kl;
    std::sort(sorted.begin(), sorted.end());
    double mean = 0.0;
    for (const double v : sorted)
      mean += v;
    mean /= static_cast<double>(sorted.size());
    const auto at = [&](double q) {
      return sorted[std::min(sorted.size() - 1,
                             static_cast<std::size_t>(q * sorted.size()))];
    };
    std::printf(
        "%-12s %5zu positions  same top-1 %6.2f %%  KL mean %.5f median "
        "%.5f p99 %.4f max %.3f  perplexity saved %.4f, this %.4f\n",
        name.c_str(), positions,
        100.0 * static_cast<double>(same_top) / static_cast<double>(positions),
        mean, at(0.5), at(0.99), sorted.back(),
        std::exp(saved_nll / static_cast<double>(positions)),
        std::exp(nll / static_cast<double>(positions)));
  }
};

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 2) {
      std::cerr << "usage: mistral5_weights_probe MODEL [--weights "
                   "mxint8|bf16] (--save FILE | --compare FILE) [--tokens N] "
                   "[--prefill ROWS] TEXT...\n";
      return 2;
    }
    const std::string model_dir = argv[1];
    std::string weights = "mxint8";
    std::size_t prefill = 0;
    std::string save;
    std::string compare;
    std::size_t tokens = 2048;
    std::vector<std::string> files;
    for (int i = 2; i < argc; ++i) {
      const std::string a = argv[i];
      const auto value = [&]() -> std::string {
        Check(i + 1 < argc, a + " needs a value");
        return argv[++i];
      };
      if (a == "--weights")
        weights = value();
      else if (a == "--save")
        save = value();
      else if (a == "--compare")
        compare = value();
      else if (a == "--tokens")
        tokens = std::stoul(value());
      else if (a == "--prefill")
        prefill = std::stoul(value());
      else
        files.push_back(a);
    }
    Check(weights == "mxint8" || weights == "bf16",
          "--weights takes mxint8 or bf16");
    Check(save.empty() != compare.empty(), "give --save or --compare");
    Check(prefill == 0 || prefill > kPass, "--prefill takes more than 8 rows");
    Check(!files.empty() && tokens >= 2, "no texts");

    std::string error;
    const auto tokenizer = m5::LoadTokenizer(model_dir, &error);
    Check(tokenizer != nullptr, "tokenizer: " + error);
    std::vector<Text> texts(files.size());
    for (std::size_t f = 0; f < files.size(); ++f) {
      std::ifstream in(files[f], std::ios::binary);
      Check(static_cast<bool>(in), "cannot read " + files[f]);
      const std::string content((std::istreambuf_iterator<char>(in)),
                                std::istreambuf_iterator<char>());
      const auto ids = tokenizer->Encode(content);
      Check(ids.size() >= tokens,
            files[f] + " has only " + std::to_string(ids.size()) + " tokens");
      texts[f].tokens.push_back(tokenizer->bos());
      texts[f].tokens.insert(texts[f].tokens.end(), ids.begin(),
                             ids.begin() + static_cast<std::ptrdiff_t>(tokens));
    }
    std::vector<Text> saved;
    if (!compare.empty()) {
      saved = Load(compare);
      Check(saved.size() == texts.size(),
            "the saved file has " + std::to_string(saved.size()) + " texts");
      for (std::size_t f = 0; f < texts.size(); ++f)
        Check(saved[f].tokens == texts[f].tokens,
              files[f] + ": not the saved file's tokens");
    }

    const auto model =
        m5::Model::Load(model_dir,
                        {.max_context = static_cast<std::uint32_t>(tokens + 64),
                         .mtp_drafts = kPass - 1,
                         .bf16_weights = weights == "bf16"},
                        &error);
    Check(model != nullptr, "load failed: " + error);
    auto session =
        model->CreateSession(static_cast<std::uint32_t>(tokens + 64), &error);
    Check(session != nullptr, "session: " + error);
    const std::size_t vocab = model->config().vocab_size;

    Stats all;
    for (std::size_t f = 0; f < texts.size(); ++f) {
      Run(*session, vocab, prefill, texts[f],
          saved.empty() ? nullptr : &saved[f]);
      if (saved.empty())
        continue;
      Stats one;
      for (std::size_t i = 0; i < texts[f].rows.size(); ++i)
        one.Add(saved[f].rows[texts[f].positions[i]], texts[f].rows[i],
                texts[f].at_saved[i]);
      one.Print(std::filesystem::path(files[f]).filename().string());
      all.Merge(one);
    }
    if (!save.empty()) {
      Save(save, texts);
      std::cout << "saved " << texts.size() << " texts of " << tokens
                << " tokens (" << weights << " weights) to " << save << "\n";
    } else {
      all.Print("all");
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "mistral5_weights_probe: " << e.what() << "\n";
    return 1;
  }
}
