// Tekken against mistral-common (tests/fixtures/tekken_golden.json, written
// by tools/reference/tekken_golden.py).
//
//   mistral5_tekken_test pieces           pre-tokenizer only, no model
//   mistral5_tekken_test encode [MODEL]   IDs and decoding; MODEL or
//                                         GUFO_MISTRAL5_MODEL holds tekken.json

#include "tekken.hpp"

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace m5 = gufo::models::mistral5;
namespace json = gufo::json;

namespace {

void Check(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

// The compiled-in fixture path exists only where the tree was built. A
// packaged test image points GUFO_FIXTURE_DIR at a directory holding it.
json::Value LoadFixture() {
  std::filesystem::path path = GUFO_MISTRAL5_TEKKEN_GOLDEN;
  if (!std::filesystem::exists(path)) {
    if (const char* directory = std::getenv("GUFO_FIXTURE_DIR"))
      path = std::filesystem::path(directory) / path.filename();
  }
  std::ifstream input(path, std::ios::binary);
  Check(static_cast<bool>(input), "cannot open " + path.string());
  std::ostringstream buffer;
  buffer << input.rdbuf();
  return json::parse(buffer.str());
}

std::vector<m5::TokenId> Ids(const json::Value& array) {
  std::vector<m5::TokenId> out;
  for (const auto& v : array.items())
    out.push_back(static_cast<m5::TokenId>(v.as_double()));
  return out;
}

std::string Show(const std::vector<m5::TokenId>& ids) {
  std::string out = "[";
  for (std::size_t i = 0; i < ids.size() && i < 24; ++i)
    out += (i == 0 ? "" : ",") + std::to_string(ids[i]);
  return out + (ids.size() > 24 ? ",...]" : "]");
}

int TestPieces(const json::Value& fixture) {
  int cases = 0;
  for (const json::Value& c : fixture.find("encode")->items()) {
    const json::Value* expected = c.find("pieces");
    if (expected == nullptr || expected->is_null())
      continue;
    const std::string& text = c.find("text")->str();
    const auto pieces = m5::SplitPieces(text);
    std::vector<std::string> got(pieces.begin(), pieces.end());
    std::vector<std::string> want;
    for (const auto& p : expected->items())
      want.push_back(p.str());
    Check(got == want, "pieces of " + c.find("name")->str() + ": got " +
                           std::to_string(got.size()) + " pieces, want " +
                           std::to_string(want.size()));
    ++cases;
  }
  std::cout << "mistral5 tekken pieces: " << cases << " cases ok\n";
  return 0;
}

int TestEncode(const json::Value& fixture, const std::string& model) {
  std::string error;
  const auto tekken = m5::Tekken::Load(
      (std::filesystem::path(model) / "tekken.json").string(), &error);
  Check(tekken != nullptr, "load: " + error);
  Check(tekken->vocab_size() ==
            static_cast<std::int32_t>(fixture.find("vocab_size")->as_double()),
        "vocab size");
  Check(tekken->bos() == 1 && tekken->eos() == 2, "bos/eos");

  int cases = 0;
  for (const json::Value& c : fixture.find("encode")->items()) {
    const std::string& name = c.find("name")->str();
    const std::string& text = c.find("text")->str();
    const auto want = Ids(*c.find("ids"));
    const auto got = tekken->Encode(text);
    Check(got == want,
          "encode " + name + ": got " + Show(got) + ", want " + Show(want));
    const auto decoded = tekken->Decode(got);
    Check(decoded.has_value() && *decoded == c.find("decoded")->str(),
          "decode " + name);
    ++cases;
  }

  const json::Value& specials = *fixture.find("specials");
  for (std::size_t id = 0; id < specials.size(); ++id) {
    const std::vector<m5::TokenId> one{static_cast<m5::TokenId>(id)};
    const auto kept = tekken->Decode(one, m5::SpecialPolicy::kKeep);
    Check(kept.has_value() && *kept == specials.items()[id].str(),
          "special " + std::to_string(id));
    Check(tekken->Decode(one)->empty(), "special ignored");
    Check(tekken->SpecialId(specials.items()[id].str()) ==
              static_cast<m5::TokenId>(id),
          "special id " + std::to_string(id));
  }
  for (const json::Value& c : fixture.find("decode")->items()) {
    const std::string& name = c.find("name")->str();
    const auto ids = Ids(*c.find("ids"));
    const auto ignore = tekken->Decode(ids);
    const auto keep = tekken->Decode(ids, m5::SpecialPolicy::kKeep);
    Check(ignore.has_value() && *ignore == c.find("ignore")->str(),
          "decode ignore " + name);
    Check(keep.has_value() && *keep == c.find("keep")->str(),
          "decode keep " + name);
    ++cases;
  }
  const std::vector<m5::TokenId> outside{tekken->vocab_size()};
  Check(!tekken->Decode(outside).has_value(), "ID past the vocabulary");
  const std::vector<m5::TokenId> negative{-1};
  Check(!tekken->Decode(negative).has_value(), "negative ID");

  // Malformed input encodes as its replacement.
  Check(tekken->Encode("a\xFF"
                       "b") == tekken->Encode("a\xEF\xBF\xBD"
                                              "b"),
        "malformed UTF-8");

  // A 100k-byte piece takes the heap merge and must stay fast.
  const std::string huge(100000, 'q');
  const auto start = std::chrono::steady_clock::now();
  const auto huge_ids = tekken->Encode(huge);
  const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
          .count();
  Check(*tekken->Decode(huge_ids) == huge, "100k piece round trip");
  Check(seconds < 2.0, "100k piece took " + std::to_string(seconds) + " s");

  std::cout << "mistral5 tekken: " << cases << " cases ok\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string mode = argc > 1 ? argv[1] : "";
  try {
    const json::Value fixture = LoadFixture();
    if (mode == "pieces")
      return TestPieces(fixture);
    if (mode == "encode") {
      std::string model = argc > 2 ? argv[2] : "";
      if (model.empty()) {
        if (const char* env = std::getenv("GUFO_MISTRAL5_MODEL"))
          model = env;
      }
      if (model.empty()) {
        std::cout << "SKIP: GUFO_MISTRAL5_MODEL is not set\n";
        return 77;
      }
      return TestEncode(fixture, model);
    }
  } catch (const std::exception& failure) {
    std::cerr << "FAIL: " << failure.what() << "\n";
    return 1;
  }
  std::cerr << "usage: " << argv[0] << " pieces | encode [MODEL]\n";
  return 2;
}
