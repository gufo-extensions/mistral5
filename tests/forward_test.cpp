// The HIP trunk against the CPU reference, and against itself.
//
//   mistral5_forward_test [MODEL]  (default: $GUFO_MISTRAL5_MODEL)
//
// Every case of tests/fixtures/forward_golden.json
// (tools/reference/forward.py --fixture) appends its prompt, then the
// reference's greedy ids one at a time. Each pass must pick the reference's
// best token, or either of its best two where they lie within kTieMargin,
// and the reference's 16 best logits may differ by kLogitTolerance at most
// (BF16 activations: the two sides round in different orders).
//
// Then the session is reset twice. It appends the prompt one token per
// pass, and then the prompt again with the first greedy ids as one pass.
// Each result must equal the first run's bit for bit: a token's numbers
// must not depend on the width of the pass that carries it, whether that
// pass is a prefill pass (up to kMaxPrefillPassTokens tokens), a decode pass
// of one token or a verification pass of up to kMaxPassTokens tokens.
// Finally the prompt runs in four groups of blocks while a second session
// appends the greedy ids between them (Session::SetPrefillYield); both must
// again match the first run bit for bit.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "engine.hpp"

namespace m5 = gufo::models::mistral5;
namespace json = gufo::json;

namespace {

// Measured 2026-12-18 with the matrix-core products and attention (prefill
// passes of up to 2048 tokens): largest error among the reference's 16 best
// logits 1.19 for both chat_high and harbor_topk32. The figure follows near
// ties (expert routing, BF16 roundings) more than the kernels' precision:
// over that day's changes of rounding points it ranged from 0.41 to 1.57
// (chat_high) and from 0.88 to 1.30 (harbor_topk32), and the earlier row-sum
// products gave 0.55 and 1.09. The per-block comparison of
// tools/reference/forward.py --check-blocks measures precision. The two
// greedy flips in a 60-step chat run had reference gaps of 0.14 and 0.40.
constexpr float kTieMargin = 1.0F;
constexpr float kLogitTolerance = 2.0F;

void Check(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

std::vector<std::int32_t> Ids(const json::Value& array) {
  std::vector<std::int32_t> ids;
  for (const auto& v : array.items())
    ids.push_back(static_cast<std::int32_t>(v.as_size()));
  return ids;
}

std::size_t ArgMax(const std::vector<float>& v) {
  return static_cast<std::size_t>(std::max_element(v.begin(), v.end()) -
                                  v.begin());
}

struct Pass {
  std::vector<std::int32_t> ids;  ///< the reference's 16 best, best first
  std::vector<float> logits;
};

struct Case {
  std::string name;
  std::uint32_t index_top_k{0};
  std::vector<std::int32_t> prompt;
  std::vector<std::int32_t> generated;
  std::vector<Pass> passes;
};

std::vector<Case> LoadCases() {
  std::ifstream in(GUFO_MISTRAL5_FORWARD_GOLDEN);
  Check(static_cast<bool>(in), "cannot read " GUFO_MISTRAL5_FORWARD_GOLDEN);
  std::stringstream buffer;
  buffer << in.rdbuf();
  const json::Value fixture = json::parse(buffer.str());
  std::vector<Case> cases;
  for (const auto& entry : fixture.find("cases")->items()) {
    Case c;
    c.name = entry.member_str("name");
    c.index_top_k =
        static_cast<std::uint32_t>(entry.member_size("index_top_k"));
    c.prompt = Ids(*entry.find("prompt_ids"));
    c.generated = Ids(*entry.find("generated_ids"));
    for (const auto& p : entry.find("passes")->items()) {
      Pass pass;
      pass.ids = Ids(*p.find("ids"));
      for (const auto& v : p.find("logits")->items())
        pass.logits.push_back(static_cast<float>(v.as_double()));
      c.passes.push_back(std::move(pass));
    }
    Check(!c.prompt.empty() && !c.passes.empty(), c.name + ": empty case");
    cases.push_back(std::move(c));
  }
  return cases;
}

/// Checks one pass against the reference; returns the largest logit error.
float CheckPass(const Case& c, std::size_t index,
                const std::vector<float>& logits) {
  const Pass& want = c.passes[index];
  float worst = 0.0F;
  for (std::size_t i = 0; i < want.ids.size(); ++i)
    worst = std::max(worst, std::fabs(logits[want.ids[i]] - want.logits[i]));
  const auto got = static_cast<std::int32_t>(ArgMax(logits));
  const bool tie = want.logits[0] - want.logits[1] < kTieMargin;
  Check(got == want.ids[0] || (tie && got == want.ids[1]),
        c.name + " pass " + std::to_string(index) + ": picks " +
            std::to_string(got) + ", the reference " +
            std::to_string(want.ids[0]));
  Check(worst <= kLogitTolerance, c.name + " pass " + std::to_string(index) +
                                      ": logits differ by " +
                                      std::to_string(worst));
  return worst;
}

void RunCase(m5::Model& model, const Case& c) {
  std::string error;
  const auto context = static_cast<std::uint32_t>(
      std::max<std::size_t>(1024, c.prompt.size() + c.generated.size() + 8));
  auto session = model.CreateSession(context, &error);
  Check(session != nullptr, error);
  const std::size_t vocab = model.config().vocab_size;

  // Against the reference: the prompt in prefill passes, then one token per
  // pass.
  std::vector<std::vector<float>> runs;
  std::vector<float> logits(vocab);
  Check(session->Append(c.prompt, logits, &error), error);
  float worst = CheckPass(c, 0, logits);
  runs.push_back(logits);
  const std::size_t steps = std::min(c.generated.size(), c.passes.size() - 1);
  for (std::size_t i = 0; i < steps; ++i) {
    Check(session->Append(std::span(&c.generated[i], 1), logits, &error),
          error);
    worst = std::max(worst, CheckPass(c, i + 1, logits));
    runs.push_back(logits);
  }

  // The prompt one token per pass.
  Check(session->Reset(&error), error);
  for (const std::int32_t id : c.prompt)
    Check(session->Append(std::span(&id, 1), logits, &error), error);
  Check(std::memcmp(logits.data(), runs[0].data(), vocab * 4) == 0,
        c.name + ": the prompt one token per pass differs from its prefill");

  // Against itself: the prompt again, then the first greedy ids in one pass.
  Check(session->Reset(&error), error);
  Check(session->Append(c.prompt, logits, &error), error);
  Check(std::memcmp(logits.data(), runs[0].data(), vocab * 4) == 0,
        c.name + ": the prompt's logits differ between two runs");
  const std::size_t batch = std::min(steps, m5::kMaxPassTokens);
  if (batch > 0) {
    Check(session->Append(std::span(c.generated.data(), batch), logits, &error),
          error);
    Check(std::memcmp(logits.data(), runs[batch].data(), vocab * 4) == 0,
          c.name + ": " + std::to_string(batch) +
              " tokens in one pass differ from one per pass");
  }

  // The prompt in groups of blocks, while a peer session that holds the
  // prompt appends the greedy ids, one between two groups.
  auto peer = model.CreateSession(context, &error);
  Check(peer != nullptr, error);
  Check(peer->Append(c.prompt, logits, &error), error);
  Check(session->Reset(&error), error);
  constexpr std::size_t kGroups = 4;
  std::size_t yields = 0;
  std::size_t peer_mismatches = 0;
  std::vector<float> peer_logits(vocab);
  session->SetPrefillYield(kGroups, [&] {
    if (yields < steps) {
      Check(
          peer->Append(std::span(&c.generated[yields], 1), peer_logits, &error),
          error);
      if (std::memcmp(peer_logits.data(), runs[yields + 1].data(), vocab * 4) !=
          0)
        ++peer_mismatches;
    }
    ++yields;
  });
  const bool grouped = session->Append(c.prompt, logits, &error);
  session->SetPrefillYield(1, {});
  Check(grouped, error);
  Check(yields == kGroups - 1, c.name + ": the prompt yielded " +
                                   std::to_string(yields) + " times, not " +
                                   std::to_string(kGroups - 1));
  Check(std::memcmp(logits.data(), runs[0].data(), vocab * 4) == 0,
        c.name + ": the prompt in groups of blocks differs from its prefill");
  Check(peer_mismatches == 0,
        c.name + ": a peer's decode passes between the groups differ");

  std::cout << c.name << ": " << c.prompt.size() << " prompt tokens, " << steps
            << " greedy steps, largest logit error " << worst
            << ", prefill, one-token and " << batch
            << "-token passes agree, also in " << kGroups
            << " groups of blocks with a peer decoding in between\n";
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const char* model_dir =
        argc > 1 ? argv[1] : std::getenv("GUFO_MISTRAL5_MODEL");
    if (model_dir == nullptr || *model_dir == '\0') {
      std::cout << "SKIP: GUFO_MISTRAL5_MODEL is not set\n";
      return 77;
    }
    const auto cases = LoadCases();
    // One load per indexer setting; a second model would not fit beside the
    // first.
    std::map<std::uint32_t, std::vector<const Case*>> by_top_k;
    for (const auto& c : cases)
      by_top_k[c.index_top_k].push_back(&c);
    for (const auto& [top_k, group] : by_top_k) {
      std::string error;
      auto model = m5::Model::Load(
          model_dir, {.max_context = 8192, .index_top_k = top_k}, &error);
      Check(model != nullptr, "load failed: " + error);
      for (const Case* c : group)
        RunCase(*model, *c);
    }
    std::cout << "mistral5 forward: " << cases.size()
              << " cases match the reference\n";
    return 0;
  } catch (const std::exception& failure) {
    std::cerr << "FAIL: " << failure.what() << "\n";
    return 1;
  }
}
