// llama.cpp's next-token distributions against a `mistral5_weights_probe
// --save` file, teacher-forced over the same tokens:
//
//   llama_kl MODEL.gguf --compare SAVED [--save OUT] [--cpu] [--batch N]
//
// Every text of SAVED runs through llama.cpp in batches of N tokens
// (default 512) with every position's logits. Per text and over all, the
// line mistral5_weights_probe --compare prints: how often both pick the same
// most likely token, the KL divergence of the saved distribution (its 32
// most likely tokens and the rest as one outcome) to llama.cpp's, and both
// perplexities. --save writes llama.cpp's own rows in the same format, for
// `mistral5_weights_probe --compare` the other way round.
//
// Builds against a llama.cpp checkout (see README.md); it does not link
// Gufo.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "llama.h"

namespace {

constexpr std::size_t kTop = 32;
constexpr std::uint32_t kMagic = 0x3857354DU;  // "M5W8"

void Check(bool ok, const std::string& what) {
  if (!ok)
    throw std::runtime_error(what);
}

struct Row {
  float next{0.0F};
  std::int32_t ids[kTop]{};
  float logprobs[kTop]{};
};

struct Text {
  std::vector<std::int32_t> tokens;
  std::vector<Row> rows;
  std::vector<std::vector<float>> at_saved;
};

Row Summarize(std::span<const float> logits, std::int32_t next) {
  const float top = *std::max_element(logits.begin(), logits.end());
  double sum = 0.0;
  for (const float v : logits)
    sum += std::exp(static_cast<double>(v - top));
  const double log_z = static_cast<double>(top) + std::log(sum);
  std::vector<std::int32_t> order(kTop);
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

template<typename T>
void Get(std::ifstream& in, T* data, std::size_t count) {
  in.read(reinterpret_cast<char*>(data),
          static_cast<std::streamsize>(count * sizeof(T)));
  Check(static_cast<bool>(in), "truncated file");
}

template<typename T>
void Put(std::ofstream& out, const T* data, std::size_t count) {
  out.write(reinterpret_cast<const char*>(data),
            static_cast<std::streamsize>(count * sizeof(T)));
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
    if (argc < 4) {
      std::fprintf(stderr,
                   "usage: %s MODEL.gguf --compare SAVED [--save OUT] [--cpu] "
                   "[--batch N]\n",
                   argv[0]);
      return 2;
    }
    std::string compare, save;
    bool cpu = false;
    std::uint32_t batch_tokens = 512;
    for (int i = 2; i < argc; ++i) {
      const std::string a = argv[i];
      if (a == "--compare" && i + 1 < argc)
        compare = argv[++i];
      else if (a == "--save" && i + 1 < argc)
        save = argv[++i];
      else if (a == "--batch" && i + 1 < argc)
        batch_tokens = static_cast<std::uint32_t>(std::stoul(argv[++i]));
      else if (a == "--cpu")
        cpu = true;
      else
        throw std::runtime_error("unknown argument " + a);
    }
    Check(!compare.empty(), "--compare is required");
    const std::vector<Text> saved = Load(compare);
    std::size_t longest = 0;
    for (const Text& t : saved)
      longest = std::max(longest, t.tokens.size());

    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = cpu ? 0 : 999;
    llama_model* model = llama_model_load_from_file(argv[1], mp);
    Check(model != nullptr, std::string("failed to load ") + argv[1]);
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    auto cp = llama_context_default_params();
    cp.n_ctx = static_cast<std::uint32_t>(longest + 64);
    cp.n_batch = batch_tokens;
    cp.n_ubatch = batch_tokens;
    cp.n_seq_max = 1;
    cp.op_offload = !cpu;
    llama_context* ctx = llama_init_from_model(model, cp);
    Check(ctx != nullptr, "failed to create the context");
    llama_batch batch =
        llama_batch_init(static_cast<std::int32_t>(batch_tokens), 0, 1);

    std::vector<Text> mine(saved.size());
    Stats all;
    for (std::size_t f = 0; f < saved.size(); ++f) {
      const Text& s = saved[f];
      Text& t = mine[f];
      t.tokens = s.tokens;
      llama_memory_clear(llama_get_memory(ctx), true);
      const std::size_t last = s.tokens.size() - 1;  // positions 0 .. last-1
      Stats one;
      for (std::size_t first = 0; first < last; first += batch_tokens) {
        const std::size_t count =
            std::min<std::size_t>(batch_tokens, last - first);
        for (std::size_t i = 0; i < count; ++i) {
          batch.token[i] = s.tokens[first + i];
          batch.pos[i] = static_cast<llama_pos>(first + i);
          batch.n_seq_id[i] = 1;
          batch.seq_id[i][0] = 0;
          batch.logits[i] = 1;
        }
        batch.n_tokens = static_cast<std::int32_t>(count);
        Check(llama_decode(ctx, batch) == 0, "llama_decode failed");
        for (std::size_t i = 0; i < count; ++i) {
          const std::size_t p = first + i;
          const float* row = llama_get_logits_ith(ctx, static_cast<int>(i));
          const std::span<const float> logits(row, vocab);
          const std::int32_t next = s.tokens[p + 1];
          t.rows.push_back(Summarize(logits, next));
          const float shift = t.rows.back().next - logits[next];
          std::vector<float> values(kTop);
          for (std::size_t k = 0; k < kTop; ++k)
            values[k] = logits[s.rows[p].ids[k]] + shift;
          one.Add(s.rows[p], t.rows.back(), values);
        }
      }
      one.Print("text " + std::to_string(f));
      all.Merge(one);
    }
    all.Print("all");
    if (!save.empty())
      Save(save, mine);
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
  } catch (const std::exception& failure) {
    std::fprintf(stderr, "llama_kl: %s\n", failure.what());
    return 1;
  }
}
