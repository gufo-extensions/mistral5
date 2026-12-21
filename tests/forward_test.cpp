// The HIP trunk against the CPU reference, and against itself.
//
//   mistral5_forward_test [--weights mxint8|bf16] [MODEL]
//                         (default: $GUFO_MISTRAL5_MODEL)
//
// Every case of tests/fixtures/forward_golden.json
// (tools/reference/forward.py --fixture) appends its prompt, then the
// reference's greedy ids one at a time. Each pass must pick the reference's
// best token, or another of its 16 best within kTieMargin of the best,
// and the reference's 16 best logits may differ by kLogitTolerance at most
// (BF16 activations: the two sides round in different orders).
//
// Then the session is reset twice. It appends the prompt one token per
// pass, which must meet the reference's tolerances (decode passes round
// differently from prefill passes), and then the prompt again with the
// first greedy ids as one pass, which must equal the first run bit for bit:
// a token's numbers must not depend on the width of a decode or
// verification pass (up to kMaxPassTokens tokens) that carries it.
// Then the prompt runs in four groups of blocks while a second session
// appends the greedy ids between them (Session::SetPrefillYield); both must
// again match the first run bit for bit. Then the prompt runs as one pass
// with checkpoints inside it (Session::AppendThrough): each exposed state
// must equal what a pass ending at its boundary leaves, bit for bit.
//
// The model loads with its MTP module. Where the reference stored MTP drafts
// (forward.py --mtp), each greedy step first drafts kDrafts tokens after the
// reference's next token: the drafts' logits may differ by kDraftTolerance
// at most for as long as the drafts agree, and each draft must be the
// reference's best or within kDraftTieMargin of it. Finally the greedy ids are
// decoded speculatively, teacher-forced: draft, verify the anchor and drafts in
// one pass, keep the drafts that are the reference's next ids. Every kept row's
// logits, and the frontier's after the rollback of the rest, must equal the
// one-token passes' bit for bit; also for copies (verify passes of up to
// kMaxPassTokens greedy ids, every other one with a wrong last token). With a
// head screen (MXINT8 or Q8_0 head), the same with screened verify rows and
// greedy appends: each row's argmax and finite logits must equal the one-token
// passes', every row left out must lie below the largest, and the completed
// frontier must equal the whole row.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <iostream>
#include <map>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "engine.hpp"
#include "kernels/rocm/kernels.hpp"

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
// The MXINT8 copies of the BF16 matrices (the default weights) gave 0.68
// (chat_high) and 1.19 (harbor_topk32) on 2026-12-18, so both kinds of
// weights are held to the same limits.
constexpr float kTieMargin = 1.0F;
constexpr float kLogitTolerance = 2.0F;
// Drafts run the MTP module on the trunk's last hidden state, through its
// FP8 matrices and an MXINT8 copy of the head, and each builds on the one
// before: their logits erred by up to 1.94 against the reference
// (harbor_topk32 with BF16 weights, 2026-12-20; 1.71 before the pair-plane
// expert products changed the rounding), so two candidates that err in
// opposite directions can trade places across a larger gap than kTieMargin
// (seen: a reference gap of 1.56, errors +1.17 and -0.42). A draft only
// chooses what verification checks, never the output.
constexpr float kDraftTieMargin = kLogitTolerance;
// The same compounding sets the drafts' own limit. A row is compared only
// while the drafts before it agree with the reference's, so the rows that
// are compared change with the trunk's rounding: on 2026-12-20, after the
// prefill passes' GDP recurrence changed its summation order (each GDP
// block's own error unchanged at a median of 9e-5 relative, `forward.py
// --check-blocks`), harbor_topk32's drafts agreed in all 24 rows instead of
// 21 of 23, and the newly compared third draft of step 2 erred by 2.98.
constexpr float kDraftTolerance = 3.5F;
/// MTP drafts per step, the module's training depth.
constexpr std::uint32_t kDrafts = 3;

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

struct Pass {
  std::vector<std::int32_t> ids;  ///< the reference's 16 best, best first
  std::vector<float> logits;
};

/// The reference's MTP chain after one greedy token.
struct MtpStep {
  std::vector<std::int32_t> drafts;
  std::vector<Pass> passes;
};

struct Case {
  std::string name;
  std::uint32_t index_top_k{0};
  std::vector<std::int32_t> prompt;
  std::vector<std::int32_t> generated;
  std::vector<Pass> passes;
  std::vector<MtpStep> mtp;
};

Pass ReadPass(const json::Value& p) {
  Pass pass;
  pass.ids = Ids(*p.find("ids"));
  for (const auto& v : p.find("logits")->items())
    pass.logits.push_back(static_cast<float>(v.as_double()));
  return pass;
}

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
    for (const auto& p : entry.find("passes")->items())
      c.passes.push_back(ReadPass(p));
    if (const auto* mtp = entry.find("mtp")) {
      for (const auto& m : mtp->items()) {
        MtpStep step;
        step.drafts = Ids(*m.find("drafts"));
        for (const auto& p : m.find("passes")->items())
          step.passes.push_back(ReadPass(p));
        Check(step.drafts.size() == kDrafts, c.name + ": MTP steps of " +
                                                 std::to_string(kDrafts) +
                                                 " drafts expected");
        c.mtp.push_back(std::move(step));
      }
    }
    Check(!c.prompt.empty() && !c.passes.empty(), c.name + ": empty case");
    cases.push_back(std::move(c));
  }
  return cases;
}

/// Checks logits against a reference pass; returns the largest error among
/// the reference's 16 best.
float CheckLogits(const Pass& want, std::span<const float> logits,
                  const std::string& what, float tie_margin = kTieMargin,
                  float tolerance = kLogitTolerance) {
  float worst = 0.0F;
  for (std::size_t i = 0; i < want.ids.size(); ++i)
    worst = std::max(worst, std::fabs(logits[want.ids[i]] - want.logits[i]));
  const auto got = static_cast<std::int32_t>(
      std::max_element(logits.begin(), logits.end()) - logits.begin());
  // A near tie in the reference may go either way.
  const auto rank = static_cast<std::size_t>(
      std::find(want.ids.begin(), want.ids.end(), got) - want.ids.begin());
  const bool tie =
      rank < want.ids.size() && want.logits[0] - want.logits[rank] < tie_margin;
  Check(got == want.ids[0] || tie,
        what + ": picks " + std::to_string(got) + " (" +
            std::to_string(logits[got]) + "; the reference's " +
            (rank < want.ids.size() ? "rank " + std::to_string(rank) + ", " +
                                          std::to_string(want.logits[rank])
                                    : std::string("beyond its 16 best")) +
            "), the reference " + std::to_string(want.ids[0]) + " (" +
            std::to_string(logits[want.ids[0]]) + "; the reference's " +
            std::to_string(want.logits[0]) + ")");
  Check(worst <= tolerance,
        what + ": logits differ by " + std::to_string(worst));
  return worst;
}

float CheckPass(const Case& c, std::size_t index,
                const std::vector<float>& logits) {
  return CheckLogits(c.passes[index], logits,
                     c.name + " pass " + std::to_string(index));
}

struct DraftCheck {
  float worst{0.0F};
  std::size_t rows{0};    ///< draft rows compared
  std::size_t agreed{0};  ///< drafts equal to the reference's
};

/// Drafts after `anchor` against the reference's chain, row by row while
/// the drafts agree (a near tie may pick the reference's second best; the
/// rows after it then see other inputs).
void CheckDrafts(m5::Session& session, const Case& c, std::size_t step,
                 DraftCheck& check) {
  const MtpStep& want = c.mtp[step];
  std::vector<std::int32_t> drafts(kDrafts);
  std::vector<float> logits;
  std::string error;
  std::size_t drafted = 0;
  Check(session.Draft(c.generated[step], drafts, 0.0F, &drafted, &error,
                      &logits) &&
            drafted == kDrafts,
        error);
  const std::size_t vocab = logits.size() / kDrafts;
  for (std::size_t j = 0; j < kDrafts; ++j) {
    const std::span<const float> row(logits.data() + j * vocab, vocab);
    check.worst = std::max(
        check.worst, CheckLogits(want.passes[j], row,
                                 c.name + " step " + std::to_string(step) +
                                     " draft " + std::to_string(j),
                                 kDraftTieMargin, kDraftTolerance));
    ++check.rows;
    if (drafts[j] != want.drafts[j])
      return;
    ++check.agreed;
  }
}

/// The session's private continuation state as the adapter captures it:
/// logits, each GDP block's conv window and state, the MTP hidden.
std::vector<std::byte> PrivateState(const m5::Model& model,
                                    const m5::Session& session) {
  const m5::Config& config = model.config();
  std::vector<std::byte> bytes;
  const auto read = [&](m5::ContinuationTensor tensor, std::uint32_t layer,
                        std::size_t size) {
    const std::size_t at = bytes.size();
    bytes.resize(at + size);
    Check(hipMemcpy(bytes.data() + at, session.ContinuationData(tensor, layer),
                    size, hipMemcpyDeviceToHost) == hipSuccess,
          "could not read the session's state");
  };
  read(m5::ContinuationTensor::kLogits, 0, config.vocab_size * 4);
  const auto gdp =
      static_cast<std::uint32_t>(config.Count(m5::MixerKind::kGdp));
  for (std::uint32_t layer = 0; layer < gdp; ++layer) {
    read(m5::ContinuationTensor::kConv, layer,
         (m5::rocm::kGdpConv - 1) * m5::rocm::kGdpChannels * 2);
    read(m5::ContinuationTensor::kGdpState, layer,
         m5::rocm::kGdpStateFloats * 4);
  }
  if (model.MtpDrafts() > 0)
    read(m5::ContinuationTensor::kMtpHidden, 0, config.hidden_size * 2);
  return bytes;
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
  DraftCheck drafts;
  for (std::size_t i = 0; i < steps; ++i) {
    // Drafting leaves the trunk as it is.
    if (i < c.mtp.size())
      CheckDrafts(*session, c, i, drafts);
    Check(session->Append(std::span(&c.generated[i], 1), logits, &error),
          error);
    worst = std::max(worst, CheckPass(c, i + 1, logits));
    runs.push_back(logits);
  }

  // The prompt one token per pass: the decode products (the GEMV) round
  // differently from the prefill pass's matrix cores, so against the
  // reference.
  Check(session->Reset(&error), error);
  for (const std::int32_t id : c.prompt)
    Check(session->Append(std::span(&id, 1), logits, &error), error);
  worst = std::max(worst, CheckLogits(c.passes[0], logits,
                                      c.name + ": the prompt one token per "
                                               "pass"));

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

  // The prompt as one pass with checkpoints inside it: each exposed state
  // as a prompt pass ending at its boundary leaves it (Session::Prefill,
  // the prefill arithmetic also for the 3 tokens before the first), bit
  // for bit.
  std::size_t in_pass = 0;
  if (c.prompt.size() > 2 * m5::kMaxPassTokens + 2) {
    const std::vector<std::size_t> boundaries = {3, c.prompt.size() / 2,
                                                 c.prompt.size() - 1};
    std::vector<std::vector<std::byte>> want;
    for (const std::size_t b : boundaries) {
      Check(session->Reset(&error), error);
      Check(session->Prefill(std::span(c.prompt).first(b), {}, {}, &error),
            error);
      want.push_back(PrivateState(model, *session));
    }
    Check(session->Reset(&error), error);
    std::size_t consumed = 0;
    Check(session->AppendThrough(
              c.prompt, {}, boundaries,
              [&](std::size_t i) {
                Check(i == consumed &&
                          session->CapturePosition() == boundaries[i],
                      c.name + ": in-pass checkpoint " + std::to_string(i) +
                          " exposed out of turn");
                Check(PrivateState(model, *session) == want[i],
                      c.name + ": the in-pass checkpoint at " +
                          std::to_string(boundaries[i]) +
                          " differs from a pass ending there");
                ++consumed;
              },
              &error),
          error);
    Check(consumed == boundaries.size() &&
              session->CapturePosition() == c.prompt.size(),
          c.name + ": in-pass checkpoints not all consumed");
    Check(session->ReadLogits(logits, &error), error);
    Check(std::memcmp(logits.data(), runs[0].data(), vocab * 4) == 0,
          c.name + ": the prompt's logits differ with in-pass checkpoints");
    in_pass = boundaries.size();

    // The prompt in short prompt passes, as Gufo ends prefill steps at its
    // cache boundaries: 3 and 2 tokens, then the rest. The state must be
    // the one pass's, bit for bit, or a restored prompt would answer
    // differently from the same prompt prefilled anew.
    const std::vector<std::byte> whole = PrivateState(model, *session);
    Check(session->Reset(&error), error);
    std::size_t first = 0;
    for (const std::size_t n :
         {std::size_t{3}, std::size_t{2}, c.prompt.size() - 5}) {
      Check(session->Prefill(std::span(c.prompt).subspan(first, n), {}, {},
                             &error),
            error);
      first += n;
    }
    Check(PrivateState(model, *session) == whole,
          c.name + ": the prompt in passes of 3, 2 and " +
              std::to_string(c.prompt.size() - 5) +
              " tokens differs from one pass");
  }

  // Speculative decoding of the greedy ids, teacher-forced: the kept rows
  // and the frontier after each rollback against the one-token passes.
  Check(session->Reset(&error), error);
  Check(session->Append(c.prompt, logits, &error), error);
  std::size_t done = 0;
  std::size_t rounds = 0;
  std::size_t proposed = 0;
  std::size_t accepted = 0;
  const auto same = [&](const std::vector<float>& got, std::size_t run,
                        const std::string& what) {
    Check(std::memcmp(got.data(), runs[run].data(), vocab * 4) == 0,
          c.name + ": " + what + " after " + std::to_string(run) +
              " greedy ids differs from the one-token passes");
  };
  while (done < steps) {
    const std::size_t room = std::min<std::size_t>(kDrafts, steps - done - 1);
    if (room == 0) {
      Check(session->Append(std::span(&c.generated[done], 1), logits, &error),
            error);
      same(logits, ++done, "the last token");
      continue;
    }
    std::vector<std::int32_t> tokens(1 + room);
    tokens[0] = c.generated[done];
    // A cut at the runner's kind of confidence shortens some rounds.
    std::size_t drafted = 0;
    Check(session->Draft(tokens[0], std::span(tokens).subspan(1), 0.7F,
                         &drafted, &error) &&
              drafted >= 1 && drafted <= room,
          error);
    tokens.resize(1 + drafted);
    Check(session->Verify(tokens, &error), error);
    std::size_t kept = 1;
    Check(session->ReadVerifyLogits(0, logits, &error), error);
    same(logits, done + 1, "verify row 0");
    while (kept < tokens.size() && tokens[kept] == c.generated[done + kept]) {
      Check(session->ReadVerifyLogits(kept, logits, &error), error);
      same(logits, done + kept + 1, "verify row " + std::to_string(kept));
      ++kept;
    }
    Check(session->Keep(kept, &error), error);
    Check(session->ReadLogits(logits, &error), error);
    same(logits, done + kept, "the frontier");
    ++rounds;
    proposed += drafted;
    accepted += kept - 1;
    done += kept;
  }
  Check(session->Position() == c.prompt.size() + steps,
        c.name + ": speculative decoding ends at the wrong position");

  // Copies (prompt lookup) verify up to kMaxPassTokens tokens without a
  // draft: passes of the greedy ids, every other one with a wrong last
  // token that the rollback drops.
  Check(session->Reset(&error), error);
  Check(session->Append(c.prompt, logits, &error), error);
  std::size_t copies = 0;
  for (done = 0; done < steps; ++copies) {
    const std::size_t width =
        std::min<std::size_t>(m5::kMaxPassTokens, steps - done);
    std::vector<std::int32_t> tokens(
        c.generated.begin() + static_cast<std::ptrdiff_t>(done),
        c.generated.begin() + static_cast<std::ptrdiff_t>(done + width));
    const bool wrong = copies % 2 == 1 && width >= 2;
    if (wrong)
      tokens.back() = static_cast<std::int32_t>(
          (static_cast<std::size_t>(tokens.back()) + 1) % vocab);
    Check(session->Verify(tokens, &error), error);
    const std::size_t kept = wrong ? width - 1 : width;
    for (std::size_t r = 0; r < kept; ++r) {
      Check(session->ReadVerifyLogits(r, logits, &error), error);
      same(logits, done + r + 1, "copy row " + std::to_string(r));
    }
    Check(session->Keep(kept, &error), error);
    Check(session->ReadLogits(logits, &error), error);
    same(logits, done + kept, "the frontier after a copy");
    done += kept;
  }

  // Again with the screened head (greedy passes): each row's argmax and
  // finite logits as the one-token passes', every row left out below the
  // largest, and the frontier completed to the whole row on request.
  std::size_t screened_rows = 0;
  std::size_t candidates = 0;
  if (model.HeadScreened()) {
    const auto screened_same = [&](const std::vector<float>& got,
                                   std::optional<std::int32_t> top,
                                   std::size_t run, const std::string& what) {
      const std::vector<float>& want = runs[run];
      const auto best = static_cast<std::int32_t>(
          std::max_element(want.begin(), want.end()) - want.begin());
      bool ok = top.has_value() && *top == best;
      for (std::size_t r = 0; r < vocab; ++r) {
        if (std::isinf(got[r]) && got[r] < 0.0F) {
          ok = ok && want[r] < want[best];
        } else {
          ++candidates;
          ok = ok && std::memcmp(&got[r], &want[r], sizeof(float)) == 0;
        }
      }
      ++screened_rows;
      Check(ok, c.name + ": screened " + what + " after " +
                    std::to_string(run) +
                    " greedy ids differs from the "
                    "one-token passes");
    };
    Check(session->Reset(&error), error);
    Check(session->Append(c.prompt, logits, &error), error);
    done = 0;
    while (done < steps) {
      const std::size_t room = std::min<std::size_t>(kDrafts, steps - done - 1);
      if (room == 0) {
        Check(session->AppendGreedy(std::span(&c.generated[done], 1), &error),
              error);
        ++done;
      } else {
        std::vector<std::int32_t> tokens(1 + room);
        tokens[0] = c.generated[done];
        std::size_t drafted = 0;
        Check(session->Draft(tokens[0], std::span(tokens).subspan(1), 0.7F,
                             &drafted, &error) &&
                  drafted >= 1,
              error);
        tokens.resize(1 + drafted);
        Check(session->Verify(tokens, &error, true), error);
        std::size_t kept = 0;
        do {
          Check(session->ReadVerifyLogits(kept, logits, &error), error);
          screened_same(logits, session->VerifyArgmax(kept), done + kept + 1,
                        "verify row " + std::to_string(kept));
          ++kept;
        } while (kept < tokens.size() &&
                 tokens[kept] == c.generated[done + kept]);
        Check(session->Keep(kept, &error), error);
        done += kept;
      }
      Check(session->ReadLogits(logits, &error, true), error);
      screened_same(logits, session->FrontierArgmax(), done, "frontier");
      Check(session->ReadLogits(logits, &error), error);
      same(logits, done, "the completed frontier");
      Check(!session->FrontierArgmax(),
            c.name + ": completed logits still count as screened");
    }
  }

  std::cout << c.name << ": " << c.prompt.size() << " prompt tokens, " << steps
            << " greedy steps, largest logit error " << worst
            << ", prefill, one-token and " << batch
            << "-token passes agree, also in " << kGroups
            << " groups of blocks with a peer decoding in between\n";
  if (!c.mtp.empty())
    std::cout << c.name << ": MTP drafts match the reference in "
              << drafts.agreed << " of " << drafts.rows
              << " compared rows, largest logit error " << drafts.worst << "\n";
  if (in_pass > 0)
    std::cout << c.name << ": " << in_pass
              << " checkpoints inside one prefill pass, each as a pass ending "
                 "there\n";
  std::cout << c.name << ": speculative decoding in " << rounds
            << " verify passes, " << accepted << " of " << proposed
            << " drafts kept, every kept row and frontier as one-token "
               "passes\n";
  std::cout << c.name << ": copies in " << copies << " verify passes of up to "
            << m5::kMaxPassTokens << " tokens, as one-token passes\n";
  if (screened_rows > 0)
    std::cout << c.name << ": screened head in " << screened_rows << " rows, "
              << candidates / screened_rows
              << " candidates per row, argmax and candidates as one-token "
                 "passes\n";
  else
    std::cout << c.name << ": no head screen (BF16 head)\n";
}

}  // namespace

int main(int argc, char** argv) {
  try {
    bool bf16_weights = false;
    int arg = 1;
    if (argc > arg + 1 && std::string(argv[arg]) == "--weights") {
      const std::string weights = argv[arg + 1];
      Check(weights == "bf16" || weights == "mxint8",
            "--weights takes mxint8 or bf16");
      bf16_weights = weights == "bf16";
      arg += 2;
    }
    const char* model_dir =
        argc > arg ? argv[arg] : std::getenv("GUFO_MISTRAL5_MODEL");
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
      auto model = m5::Model::Load(model_dir,
                                   {.max_context = 8192,
                                    .index_top_k = top_k,
                                    .mtp_drafts = kDrafts,
                                    .bf16_weights = bf16_weights},
                                   &error);
      Check(model != nullptr, "load failed: " + error);
      for (const Case* c : group)
        RunCase(*model, *c);
    }
    std::cout << "mistral5 forward (" << (bf16_weights ? "BF16" : "MXINT8")
              << " weights): " << cases.size()
              << " cases match the reference\n";
    return 0;
  } catch (const std::exception& failure) {
    std::cerr << "FAIL: " << failure.what() << "\n";
    return 1;
  }
}
