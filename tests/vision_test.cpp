// Image preprocessing against tools/reference/vision.py
// (tests/fixtures/vision_golden.json): the token grid and the SHA-256 of the
// normalized pixels, bit for bit, for generated images that cover every
// resize path; then the PNG decoding path (alpha over white, eXIf
// orientation) against Gufo's own decoder. `prompt` checks the images of a
// chat prompt (placeholders, offsets, patches, cache identities and their
// realignment) with the model's tekken.json.
//
//   mistral5_vision_test preprocess
//   mistral5_vision_test prompt [MODEL_DIR]   (or GUFO_MISTRAL5_MODEL)

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <gufo/ext/image.hpp>
#include <gufo/ext/json.hpp>
#include <gufo/ext/sha256.hpp>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "tekken.hpp"
#include "tests/vision_generate.hpp"
#include "vision_image.hpp"
#include "vision_prompt.hpp"

namespace m5 = gufo::models::mistral5;
namespace ext = gufo::ext;
namespace json = gufo::json;

namespace {

void Check(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

json::Value LoadFixture() {
  const std::string path = GUFO_MISTRAL5_VISION_GOLDEN;
  std::ifstream input(path, std::ios::binary);
  Check(static_cast<bool>(input), "cannot open " + path);
  std::ostringstream buffer;
  buffer << input.rdbuf();
  return json::parse(buffer.str());
}

using m5::testing::Generate;
using m5::testing::Generated;
using m5::testing::ToRgb;

std::string PixelsSha256(const std::vector<float>& pixels) {
  // vision.py hashes the little-endian float32 bytes in CHW order.
  std::vector<std::uint8_t> bytes(pixels.size() * 4);
  for (std::size_t i = 0; i < pixels.size(); ++i) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &pixels[i], 4);
    for (int b = 0; b < 4; ++b)
      bytes[i * 4 + b] = static_cast<std::uint8_t>(bits >> (8 * b));
  }
  return gufo::crypto::Sha256Hex(bytes);
}

int TestFixture() {
  const json::Value fixture = LoadFixture();
  std::size_t checked = 0;
  for (const auto& entry : fixture.find("cases")->items()) {
    const std::string spec = entry.member_str("image");
    const Generated image = Generate(spec);
    Check(image.width == entry.member_size("width") &&
              image.height == entry.member_size("height"),
          spec + ": size");
    const m5::PreparedImage prepared = m5::PrepareImage(ToRgb(image));
    const auto& tokens = entry.find("tokens")->items();
    Check(prepared.grid.columns == tokens.at(0).as_size() &&
              prepared.grid.rows == tokens.at(1).as_size(),
          spec + ": token grid " + std::to_string(prepared.grid.columns) + "x" +
              std::to_string(prepared.grid.rows));
    Check(prepared.width == 28 * prepared.grid.columns &&
              prepared.height == 28 * prepared.grid.rows,
          spec + ": resized size");
    Check(PixelsSha256(prepared.pixels) == entry.member_str("pixels_sha256"),
          spec + ": pixels differ from mistral-common's");
    ++checked;
  }
  std::cout << "mistral5 vision: " << checked
            << " images preprocess bit-identically to mistral-common\n";

  // The RoPE table as vLLM builds it: [side][side][64][cos, sin].
  const std::string rope = fixture.member_str("rope_sha256");
  Check(!rope.empty(), "the fixture lacks rope_sha256");
  constexpr std::uint32_t kSide = 110;
  constexpr std::uint32_t kPairs = 32;
  std::vector<float> rows;
  std::vector<float> cols;
  m5::VisionRopeTable(128, kSide, 10000.0F, &rows, &cols);
  std::vector<float> table;
  table.reserve(std::size_t{kSide} * kSide * 2 * kPairs * 2);
  for (std::uint32_t r = 0; r < kSide; ++r) {
    for (std::uint32_t q = 0; q < kSide; ++q) {
      table.insert(table.end(), rows.begin() + r * kPairs * 2,
                   rows.begin() + (r + 1) * kPairs * 2);
      table.insert(table.end(), cols.begin() + q * kPairs * 2,
                   cols.begin() + (q + 1) * kPairs * 2);
    }
  }
  Check(PixelsSha256(table) == rope, "the RoPE table differs from torch's");
  std::cout << "mistral5 vision: RoPE table bit-identical to torch's\n";
  return 0;
}

// ------------------------------------------------------------ PNG decoding

std::uint32_t Crc32(std::span<const std::uint8_t> bytes) {
  std::uint32_t crc = 0xFFFFFFFFU;
  for (const std::uint8_t b : bytes) {
    crc ^= b;
    for (int k = 0; k < 8; ++k)
      crc = (crc >> 1) ^ (0xEDB88320U & (0U - (crc & 1U)));
  }
  return ~crc;
}

/// `png` with an eXIf chunk (big-endian TIFF, IFD0 with the orientation)
/// inserted before the first IDAT.
std::vector<std::uint8_t> WithExifOrientation(std::vector<std::uint8_t> png,
                                              unsigned orientation) {
  const std::vector<std::uint8_t> tiff = {
      'M',  'M',
      0,    42,
      0,    0,
      0,    8,  // header, IFD0 at 8
      0,    1,  // one entry
      0x01, 0x12,
      0,    3,
      0,    0,
      0,    1,  // tag 0x112, SHORT, count 1
      0,    static_cast<std::uint8_t>(orientation),
      0,    0,
      0,    0,
      0,    0};  // no next IFD
  std::vector<std::uint8_t> chunk;
  const auto be32 = [&](std::uint32_t v) {
    for (int s = 24; s >= 0; s -= 8)
      chunk.push_back(static_cast<std::uint8_t>(v >> s));
  };
  be32(static_cast<std::uint32_t>(tiff.size()));
  for (const char c : std::string("eXIf"))
    chunk.push_back(static_cast<std::uint8_t>(c));
  chunk.insert(chunk.end(), tiff.begin(), tiff.end());
  be32(Crc32(std::span<const std::uint8_t>(chunk).subspan(4)));
  // IHDR is 8 (signature) + 25 bytes; libpng writes sRGB after it, then IDAT.
  for (std::size_t at = 8; at + 8 <= png.size();) {
    const std::uint32_t length =
        (std::uint32_t{png[at]} << 24) | (std::uint32_t{png[at + 1]} << 16) |
        (std::uint32_t{png[at + 2]} << 8) | png[at + 3];
    if (std::memcmp(png.data() + at + 4, "IDAT", 4) == 0) {
      png.insert(png.begin() + static_cast<std::ptrdiff_t>(at), chunk.begin(),
                 chunk.end());
      return png;
    }
    at += length + 12;
  }
  throw std::runtime_error("no IDAT in the encoded PNG");
}

int TestDecode() {
  // An RGBA PNG: the model's decoder composites onto white exactly as the
  // reference does for an RGBA image.
  const Generated alpha = Generate("gen:alpha:61x37");
  const std::vector<std::uint8_t> png =
      gufo::core::EncodePngRgba(alpha.width, alpha.height, alpha.bytes);
  const m5::RgbImage decoded = m5::DecodeModelImage(png);
  const m5::RgbImage want = ToRgb(alpha);
  Check(decoded.width == want.width && decoded.height == want.height &&
            decoded.rgb == want.rgb,
        "RGBA PNG: composite differs");

  // Orientations: with opaque alpha the composite is the image itself, so
  // the result must match Gufo's DecodeImage, which drops alpha and applies
  // the eXIf orientation.
  Generated opaque = Generate("gen:pattern:13x7");
  std::vector<std::uint8_t> rgba;
  for (std::size_t i = 0; i < opaque.bytes.size(); i += 3) {
    rgba.insert(rgba.end(), opaque.bytes.begin() + i,
                opaque.bytes.begin() + i + 3);
    rgba.push_back(255);
  }
  const std::vector<std::uint8_t> plain =
      gufo::core::EncodePngRgba(opaque.width, opaque.height, rgba);
  for (unsigned orientation = 1; orientation <= 8; ++orientation) {
    const std::vector<std::uint8_t> file =
        WithExifOrientation(plain, orientation);
    Check(m5::PngExifOrientation(file) == orientation,
          "eXIf orientation " + std::to_string(orientation) + " not read");
    const m5::RgbImage ours = m5::DecodeModelImage(file);
    const gufo::core::Image gufo = gufo::core::DecodeImage(file);
    Check(ours.width == gufo.width && ours.height == gufo.height &&
              ours.rgb == gufo.pixels,
          "orientation " + std::to_string(orientation) +
              " differs from Gufo's decoder");
    const bool transposed = orientation >= 5;
    Check(ours.width == (transposed ? opaque.height : opaque.width),
          "orientation " + std::to_string(orientation) + ": width");
  }
  Check(m5::PngExifOrientation(plain) == 1, "orientation without eXIf");

  // Patches: (c, i, j) order, BF16 of the normalized values, zero padding.
  const m5::PreparedImage prepared = m5::PrepareImage(ToRgb(alpha));
  const std::uint32_t patches =
      prepared.PatchColumns(14) * prepared.PatchRows(14);
  std::vector<std::uint16_t> packed(std::size_t{patches} * 640);
  m5::PackPatches(prepared, 14, 640, packed);
  const std::size_t plane = std::size_t{prepared.width} * prepared.height;
  const std::uint32_t q = 3;  // patch column 3 of row 1
  const std::uint32_t r = 1;
  const std::size_t patch = std::size_t{r} * prepared.PatchColumns(14) + q;
  for (std::uint32_t c = 0; c < 3; ++c) {
    for (std::uint32_t i = 0; i < 14; ++i) {
      for (std::uint32_t j = 0; j < 14; ++j) {
        const float v =
            prepared
                .pixels[c * plane + std::size_t{r * 14 + i} * prepared.width +
                        q * 14 + j];
        std::uint32_t bits = 0;
        std::memcpy(&bits, &v, 4);
        const auto want_bits = static_cast<std::uint16_t>(
            (bits + 0x7FFFU + ((bits >> 16) & 1U)) >> 16);
        Check(packed[patch * 640 + c * 196 + i * 14 + j] == want_bits,
              "packed patch value");
      }
    }
  }
  for (std::size_t k = 588; k < 640; ++k)
    Check(packed[patch * 640 + k] == 0, "patch padding");
  std::cout << "mistral5 vision: PNG alpha, eight orientations and patch "
               "packing ok\n";
  return 0;
}

std::shared_ptr<const std::vector<std::uint8_t>> PngOf(
    const std::string& spec) {
  const Generated image = Generate(spec);
  std::vector<std::uint8_t> rgba;
  for (std::size_t i = 0; i < image.bytes.size(); i += 3) {
    rgba.insert(rgba.end(), image.bytes.begin() + i,
                image.bytes.begin() + i + 3);
    rgba.push_back(255);
  }
  return std::make_shared<const std::vector<std::uint8_t>>(
      gufo::core::EncodePngRgba(image.width, image.height, rgba));
}

ext::ChatMessage UserTurn(
    std::string text,
    std::vector<std::pair<std::size_t,
                          std::shared_ptr<const std::vector<std::uint8_t>>>>
        images) {
  ext::ChatMessage message(ext::ChatRole::kUser, std::move(text));
  for (auto& [offset, bytes] : images)
    message.images.push_back({.offset = offset, .bytes = std::move(bytes)});
  return message;
}

m5::VisionPrompt Expand(const m5::Tekken& tokenizer,
                        const ext::ChatRequest& request,
                        std::string_view encoder, bool preprocess) {
  m5::ImageCatalog catalog(tokenizer, m5::ImageTokenConfig{});
  m5::ChatEncodeOptions options;
  options.images = catalog.Placeholders();
  std::string error;
  auto encoded = m5::EncodeChat(tokenizer, request, options, &error);
  Check(encoded.has_value(), "EncodeChat: " + error);
  return m5::ExpandImages(std::move(*encoded), catalog, encoder, preprocess);
}

std::vector<std::uint32_t> Unsigned(std::span<const m5::TokenId> tokens) {
  return {tokens.begin(), tokens.end()};
}

int TestPrompt(int argc, char** argv) {
  const char* model = argc > 2 ? argv[2] : std::getenv("GUFO_MISTRAL5_MODEL");
  if (model == nullptr || *model == '\0') {
    std::cout << "mistral5 vision prompt: GUFO_MISTRAL5_MODEL not set, "
                 "skipped\n";
    return 77;
  }
  std::string error;
  const auto tokenizer = m5::Tekken::Load(
      (std::filesystem::path(model) / "tekken.json").string(), &error);
  Check(tokenizer != nullptr, "tekken.json: " + error);

  // Two images in the first turn, the first one again in the second.
  const auto wide = PngOf("gen:pattern:100x60");
  const auto shapes = PngOf("gen:pattern:224x200");
  ext::ChatRequest request;
  request.messages.push_back(
      UserTurn("Compare  and .", {{8, wide}, {13, shapes}}));
  request.messages.emplace_back(ext::ChatRole::kAssistant, "They differ.");
  request.messages.push_back(UserTurn("Again: ", {{7, wide}}));
  const m5::VisionPrompt prompt = Expand(*tokenizer, request, "enc-a", true);
  Check(prompt.images.size() == 3, "three images");
  const std::vector<m5::ImageGrid> grids = {m5::ImageTokenGrid(100, 60),
                                            m5::ImageTokenGrid(224, 200),
                                            m5::ImageTokenGrid(100, 60)};
  std::uint32_t previous_end = 0;
  for (std::size_t i = 0; i < prompt.images.size(); ++i) {
    const m5::PromptImage& image = prompt.images[i];
    const std::string at = "image " + std::to_string(i + 1) + ": ";
    Check(image.grid.rows == grids[i].rows &&
              image.grid.columns == grids[i].columns && image.grid.rows > 1,
          at + "grid");
    Check(image.offset >= previous_end, at + "offset order");
    previous_end = image.offset + image.tokens;
    Check(image.tokens == image.grid.rows * (image.grid.columns + 1),
          at + "token count");
    Check(previous_end <= prompt.tokens.size(), at + "inside the prompt");
    const m5::TokenId img = prompt.tokens[image.offset];
    std::size_t img_count = 0;
    for (std::uint32_t t = image.offset; t < previous_end; ++t)
      img_count += prompt.tokens[t] == img ? 1 : 0;
    Check(img_count == image.Rows(), at + "[IMG] count");
    for (std::uint32_t k = 0; k < image.Rows(); ++k)
      Check(prompt.tokens[image.RowPosition(k)] == img,
            at + "[IMG] at row position " + std::to_string(k));
    const m5::TokenId row_break =
        prompt.tokens[image.offset + image.grid.columns];
    const m5::TokenId end = prompt.tokens[previous_end - 1];
    Check(row_break != img && end != img && end != row_break,
          at + "[IMG_BREAK] and [IMG_END]");
    for (std::uint32_t r = 0; r + 1 < image.grid.rows; ++r)
      Check(prompt.tokens[image.offset + r * (image.grid.columns + 1) +
                          image.grid.columns] == row_break,
            at + "[IMG_BREAK] after row " + std::to_string(r));
    Check(image.patch_rows == 2 * image.grid.rows &&
              image.patch_columns == 2 * image.grid.columns,
          at + "patch grid");
    Check(image.patches != nullptr &&
              image.patches->size() == std::size_t{image.patch_rows} *
                                           image.patch_columns *
                                           m5::kPatchRowPitch,
          at + "patches");
  }
  Check(prompt.images[0].content == prompt.images[2].content,
        "the same image has one content digest");
  Check(prompt.images[0].content != prompt.images[1].content,
        "different images have different content digests");
  Check(prompt.images[0].patches != prompt.images[2].patches ||
            *prompt.images[0].patches == *prompt.images[2].patches,
        "the same image's patches");

  // Identities: prefixes hold the images before each image.
  Check(prompt.prefix_identities.size() == 3 &&
            prompt.prefix_identities[0].empty() &&
            prompt.prefix_identities[1].size() == 32 &&
            prompt.prefix_identities[2].size() == 32 &&
            prompt.prefix_identities[1] != prompt.prefix_identities[2] &&
            prompt.cache_identity.size() == 32 &&
            prompt.cache_identity != prompt.prefix_identities[2],
        "prefix identities");
  const m5::VisionPrompt sized = Expand(*tokenizer, request, "enc-a", false);
  Check(sized.tokens == prompt.tokens &&
            sized.cache_identity == prompt.cache_identity &&
            sized.prefix_identities == prompt.prefix_identities &&
            sized.images[1].patches == nullptr,
        "sizing a prompt gives its identities without patches");
  Check(Expand(*tokenizer, request, "enc-b", false).cache_identity !=
            prompt.cache_identity,
        "the encoder is part of the identity");
  auto copied = request;  // other buffers with the same bytes
  copied.messages[0].images[1].bytes =
      std::make_shared<const std::vector<std::uint8_t>>(*shapes);
  Check(Expand(*tokenizer, copied, "enc-a", false).cache_identity ==
            prompt.cache_identity,
        "identities follow the pixels, not the buffers");
  auto other = request;
  other.messages[0].images[1].bytes = PngOf("gen:pattern:224x224");
  const m5::VisionPrompt changed = Expand(*tokenizer, other, "enc-a", false);
  Check(changed.prefix_identities[1] == prompt.prefix_identities[1] &&
            changed.prefix_identities[2] != prompt.prefix_identities[2] &&
            changed.cache_identity != prompt.cache_identity,
        "a changed second image keeps the first prefix only");

  // Realignment: tokens inserted before the third image move it.
  const std::vector<std::uint32_t> base = Unsigned(prompt.tokens);
  const m5::PromptImage& second = prompt.images[1];
  const m5::PromptImage& third = prompt.images[2];
  {
    const std::size_t seam = third.offset - 1;
    std::vector<std::uint32_t> tokens(base.begin(), base.begin() + seam);
    tokens.push_back(base[seam - 1]);
    tokens.push_back(base[seam - 1]);
    tokens.insert(tokens.end(), base.begin() + seam, base.end());
    const auto moved = m5::RealignImages(prompt, tokens, seam, seam, seam + 2);
    Check(moved.has_value(), "realign after an insertion");
    Check(moved->images[0].offset == prompt.images[0].offset &&
              moved->images[1].offset == second.offset &&
              moved->images[2].offset == third.offset + 2,
          "realigned offsets");
    Check(moved->prefix_identities[2] == prompt.prefix_identities[2] &&
              moved->cache_identity != prompt.cache_identity,
          "realigned identities follow the moved image");
    Check(moved->images[2].patches == third.patches,
          "realigned images keep their patches");
  }
  {
    // The second image inside a retokenized span [common, seam).
    const std::size_t common = second.offset - 2;
    const std::size_t seam = second.offset + second.tokens + 1;
    std::vector<std::uint32_t> tokens(base.begin(), base.begin() + common);
    tokens.push_back(base[common]);
    tokens.insert(tokens.end(), base.begin() + second.offset,
                  base.begin() + second.offset + second.tokens);
    tokens.push_back(base[seam - 1]);
    tokens.push_back(base[seam - 1]);
    const std::size_t aligned_seam = tokens.size();
    tokens.insert(tokens.end(), base.begin() + seam, base.end());
    const auto moved =
        m5::RealignImages(prompt, tokens, common, seam, aligned_seam);
    Check(moved.has_value(), "realign across an image");
    Check(moved->images[1].offset == common + 1 &&
              moved->images[2].offset == third.offset + aligned_seam - seam,
          "realigned offsets across an image");
    Check(!m5::RealignImages(prompt, tokens, second.offset + 1,
                             second.offset + second.tokens + 1,
                             second.offset + second.tokens + 1)
               .has_value(),
          "an image straddling `common` is not realigned");
  }

  // detail: low fits an image into 512 pixels; the same bytes at full
  // detail keep their grid.
  {
    const auto large = PngOf("gen:pattern:1536x1024");
    auto turn = UserTurn("A  B .", {{2, large}, {5, large}});
    turn.images[1].detail = ext::ChatMessage::ImageDetail::kLow;
    ext::ChatRequest details;
    details.messages.push_back(std::move(turn));
    const m5::VisionPrompt both = Expand(*tokenizer, details, "enc-a", true);
    const m5::ImageGrid full = m5::ImageTokenGrid(1536, 1024);
    const m5::ImageGrid low =
        m5::ImageTokenGrid(1536, 1024, {.max_image_size = 512});
    Check(both.images.size() == 2 && low.columns <= 19 && low.rows < 19 &&
              both.images[0].grid.rows == full.rows &&
              both.images[0].grid.columns == full.columns &&
              both.images[1].grid.rows == low.rows &&
              both.images[1].grid.columns == low.columns,
          "detail: low grid");
    Check(both.images[1].patches->size() ==
              std::size_t{both.images[1].patch_rows} *
                  both.images[1].patch_columns * m5::kPatchRowPitch,
          "detail: low patches");
    Check(both.images[0].content != both.images[1].content,
          "detail: low has its own identity");
  }

  // Images the model cannot read.
  m5::ImageCatalog catalog(*tokenizer, m5::ImageTokenConfig{});
  const m5::ImageTokenizer placeholders = catalog.Placeholders();
  Check(!placeholders({}, &error) && error == "an image has no data",
        "an image without data: " + error);
  const auto broken = std::make_shared<const std::vector<std::uint8_t>>(
      wide->begin(), wide->begin() + 40);
  Check(!placeholders({.bytes = broken}, &error) &&
            error.starts_with("an image cannot be decoded"),
        "a truncated image: " + error);
  std::cout << "mistral5 vision prompt: placeholders, patches, identities "
               "and realignment ok\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "preprocess") {
      TestFixture();
      return TestDecode();
    }
    if (mode == "prompt")
      return TestPrompt(argc, argv);
    std::cerr << "usage: mistral5_vision_test preprocess|prompt [MODEL_DIR]\n";
    return 2;
  } catch (const std::exception& error) {
    std::cerr << "mistral5_vision_test: " << error.what() << "\n";
    return 1;
  }
}
