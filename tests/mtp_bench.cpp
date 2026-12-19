// MTP drafting on the GPU: speed and acceptance, greedy.
//
//   mistral5_mtp_bench MODEL_DIR [--drafts N] [--confidence C] [--tokens T]
//                      [--effort E] [--weights mxint8|bf16]
//
// Each built-in chat prompt (reasoning effort E, default high) is prefilled
// and decoded T tokens (default 256) one token per pass, then again
// speculatively: the MTP module drafts up to N tokens (default 3) after the
// greedy token, fewer where the product of their probabilities falls below
// C (default 0: never), one verify pass checks them, the session keeps the
// greedy prefix.
// Both decodes must give the same tokens. Prints, per prompt and in total,
// the tokens per second of both, the time of a one-token pass, of a draft
// round and of a verify pass, and the acceptance per draft depth.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <span>
#include <string>
#include <vector>

#include "chat_template.hpp"
#include "engine.hpp"
#include "tekken.hpp"

namespace m5 = gufo::models::mistral5;
namespace ext = gufo::ext;

namespace {

using Clock = std::chrono::steady_clock;

double Seconds(Clock::time_point since) {
  return std::chrono::duration<double>(Clock::now() - since).count();
}

std::int32_t ArgMax(std::span<const float> logits) {
  return static_cast<std::int32_t>(
      std::max_element(logits.begin(), logits.end()) - logits.begin());
}

constexpr const char* kPrompts[] = {
    "Erkläre in fünf Sätzen, wie ein Kühlschrank funktioniert.",
    "Write a Python function that parses an ISO 8601 date string without "
    "external libraries, with docstring and tests.",
    "Summarize the main differences between TCP and UDP in a short table and "
    "explain when to use each.",
    "Translate into English and explain the grammar: 'Wenn ich Zeit gehabt "
    "hätte, wäre ich gekommen.'",
};

struct Totals {
  std::size_t tokens{0};
  double plain_s{0};
  double spec_s{0};
  std::size_t rounds{0};
  std::size_t drafted{0};
  double draft_s{0};
  double verify_s{0};
  std::vector<std::size_t> offered;   ///< drafts offered at each depth
  std::vector<std::size_t> accepted;  ///< and accepted

  void Add(const Totals& o) {
    tokens += o.tokens;
    plain_s += o.plain_s;
    spec_s += o.spec_s;
    rounds += o.rounds;
    drafted += o.drafted;
    draft_s += o.draft_s;
    verify_s += o.verify_s;
    for (std::size_t d = 0; d < offered.size(); ++d) {
      offered[d] += o.offered[d];
      accepted[d] += o.accepted[d];
    }
  }

  void Print(const char* name) const {
    std::size_t kept = 0;
    for (const std::size_t a : accepted)
      kept += a;
    std::printf(
        "%-6s %4zu tok  plain %6.2f tok/s (%.1f ms/pass)  mtp %6.2f tok/s  "
        "%.2f of %.2f drafts kept/round  draft %.1f ms/round  verify %.1f "
        "ms\n",
        name, tokens, tokens / plain_s, 1e3 * plain_s / tokens, tokens / spec_s,
        rounds ? double(kept) / rounds : 0.0,
        rounds ? double(drafted) / rounds : 0.0,
        rounds ? 1e3 * draft_s / rounds : 0.0,
        rounds ? 1e3 * verify_s / rounds : 0.0);
    std::printf("       accepted per depth:");
    for (std::size_t d = 0; d < offered.size(); ++d)
      std::printf(" %zu/%zu", accepted[d], offered[d]);
    std::printf("\n");
  }
};

bool Fail(const std::string& what) {
  std::cerr << "FAIL: " << what << "\n";
  return false;
}

bool RunPrompt(m5::Model& model, m5::Session& session,
               const std::vector<std::int32_t>& prompt, std::size_t tokens,
               std::uint32_t drafts, float confidence, Totals& out) {
  std::string error;
  const std::size_t vocab = model.config().vocab_size;
  std::vector<float> logits(vocab);

  // One token per pass.
  if (!session.Reset(&error) || !session.Append(prompt, logits, &error))
    return Fail("prefill: " + error);
  std::vector<std::int32_t> plain;
  auto t0 = Clock::now();
  for (std::size_t i = 0; i < tokens; ++i) {
    plain.push_back(ArgMax(logits));
    if (!session.Append(std::span(&plain.back(), 1), logits, &error))
      return Fail("decode: " + error);
  }
  out.plain_s = Seconds(t0);
  out.tokens = tokens;

  // Speculative.
  if (!session.Reset(&error) || !session.Append(prompt, logits, &error))
    return Fail("prefill: " + error);
  std::vector<std::int32_t> spec;
  std::vector<std::int32_t> round(drafts + 1);
  t0 = Clock::now();
  while (spec.size() < tokens) {
    round[0] = ArgMax(logits);
    const std::size_t room =
        std::min<std::size_t>(drafts, tokens - spec.size() - 1);
    if (room == 0) {
      spec.push_back(round[0]);
      if (!session.Append(std::span(&spec.back(), 1), logits, &error))
        return Fail("decode: " + error);
      continue;
    }
    std::size_t drafted = 0;
    auto t1 = Clock::now();
    if (!session.Draft(round[0], std::span(round).subspan(1, room), confidence,
                       &drafted, &error))
      return Fail("draft: " + error);
    out.draft_s += Seconds(t1);
    out.drafted += drafted;
    const std::span<std::int32_t> pass(round.data(), 1 + drafted);
    t1 = Clock::now();
    if (!session.Verify(pass, &error))
      return Fail("verify: " + error);
    out.verify_s += Seconds(t1);
    ++out.rounds;
    std::size_t kept = 1;
    spec.push_back(round[0]);
    for (; kept < pass.size(); ++kept) {
      if (!session.ReadVerifyLogits(kept - 1, logits, &error))
        return Fail("read: " + error);
      const std::int32_t next = ArgMax(logits);
      ++out.offered[kept - 1];
      if (next != pass[kept])
        break;
      ++out.accepted[kept - 1];
      spec.push_back(next);
    }
    if (!session.Keep(kept, &error) || !session.ReadLogits(logits, &error))
      return Fail("keep: " + error);
  }
  out.spec_s = Seconds(t0);
  if (spec != plain) {
    const auto at = std::mismatch(spec.begin(), spec.end(), plain.begin());
    return Fail("speculative decoding differs from one-token passes at token " +
                std::to_string(at.first - spec.begin()));
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: mistral5_mtp_bench MODEL_DIR [--drafts N] "
                 "[--confidence C] [--tokens T] [--effort low|high|max] "
                 "[--weights mxint8|bf16]\n";
    return 2;
  }
  const std::string model_dir = argv[1];
  std::uint32_t drafts = 3;
  std::size_t tokens = 256;
  std::string effort = "high";
  float confidence = 0.0F;
  bool bf16_weights = false;
  for (int i = 2; i + 1 < argc; i += 2) {
    const std::string flag = argv[i];
    if (flag == "--drafts")
      drafts = static_cast<std::uint32_t>(std::stoul(argv[i + 1]));
    else if (flag == "--confidence")
      confidence = std::stof(argv[i + 1]);
    else if (flag == "--tokens")
      tokens = std::stoul(argv[i + 1]);
    else if (flag == "--effort")
      effort = argv[i + 1];
    else if (flag == "--weights" && (std::string(argv[i + 1]) == "bf16" ||
                                     std::string(argv[i + 1]) == "mxint8"))
      bf16_weights = std::string(argv[i + 1]) == "bf16";
    else {
      std::cerr << "unknown option " << flag << "\n";
      return 2;
    }
  }
  std::string error;
  const auto tokenizer = m5::Tekken::Load(
      (std::filesystem::path(model_dir) / "tekken.json").string(), &error);
  if (!tokenizer) {
    std::cerr << "tokenizer: " << error << "\n";
    return 1;
  }
  auto model = m5::Model::Load(
      model_dir,
      {.max_context = 8192, .mtp_drafts = drafts, .bf16_weights = bf16_weights},
      &error);
  if (!model) {
    std::cerr << "load failed: " << error << "\n";
    return 1;
  }
  auto session = model->CreateSession(8192, &error);
  if (!session) {
    std::cerr << "session: " << error << "\n";
    return 1;
  }
  m5::ChatEncodeOptions options;
  options.effort = effort == "low"   ? m5::ReasoningEffort::kLow
                   : effort == "max" ? m5::ReasoningEffort::kMax
                                     : m5::ReasoningEffort::kHigh;
  Totals all{.offered = std::vector<std::size_t>(drafts),
             .accepted = std::vector<std::size_t>(drafts)};
  int index = 0;
  for (const char* text : kPrompts) {
    ext::ChatRequest request;
    request.messages.emplace_back(ext::ChatRole::kUser, text);
    const auto encoded = m5::EncodeChat(*tokenizer, request, options, &error);
    if (!encoded) {
      std::cerr << "prompt: " << error << "\n";
      return 1;
    }
    const std::vector<std::int32_t> prompt(encoded->tokens.begin(),
                                           encoded->tokens.end());
    Totals one{.offered = std::vector<std::size_t>(drafts),
               .accepted = std::vector<std::size_t>(drafts)};
    if (!RunPrompt(*model, *session, prompt, tokens, drafts, confidence, one))
      return 1;
    one.Print(("p" + std::to_string(index++)).c_str());
    all.Add(one);
  }
  all.Print("all");
  return 0;
}
