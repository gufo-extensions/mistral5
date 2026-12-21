// Compares the HIP trunk with the CPU reference (tools/reference/forward.py):
//
//   mistral5_forward_probe MODEL_DIR REFERENCE.safetensors [--steps N]
//                          [--dump TRACE.safetensors] [--image FILE ...]
//                          [--weights mxint8|bf16] [--prompt prefill|decode]
//
// REFERENCE is a `forward.py --save` file: the prompt and greedy ids, the
// logits of every pass and the wide-residual streams after every block at
// the last prompt token. The probe prefills the prompt (in the prefill
// arithmetic, as the runner does; `--prompt decode` appends it instead, in
// passes of up to 8 tokens through the decode kernels), compares the streams
// block by block and the logits, then feeds the reference's generated ids
// one at a time and compares each pass's logits. Exit status 0 when every
// pass picks the reference's greedy token. `--dump` writes the prompt's
// streams after every block at every position ([tokens][blocks][3][hidden],
// F32) for `forward.py --check-blocks`, which runs each block of the
// reference on the trunk's own inputs.
//
// A reference with images (`forward.py --image`) holds their embedding rows
// (`image_rows`, BF16). The probe places those rows at the prompt's [IMG]
// tokens, or, with `--image` (the same files, in order), the rows of the GPU
// encoder, which it compares with the reference's first.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <gufo/ext/platform/mapped_file.hpp>
#include <gufo/ext/safetensors.hpp>
#include <iostream>
#include <map>
#include <span>
#include <string>
#include <vector>

#include "engine.hpp"
#include "vision_encoder.hpp"
#include "vision_image.hpp"
#include "vision_prompt.hpp"

namespace m5 = gufo::models::mistral5;

namespace {

struct RefTensor {
  std::vector<std::uint64_t> shape;
  const std::byte* data{nullptr};
};

template<typename T>
std::vector<T> Values(const RefTensor& t) {
  std::size_t n = 1;
  for (const auto d : t.shape)
    n *= d;
  std::vector<T> out(n);
  std::memcpy(out.data(), t.data, n * sizeof(T));
  return out;
}

std::size_t ArgMax(std::span<const float> v) {
  return static_cast<std::size_t>(std::max_element(v.begin(), v.end()) -
                                  v.begin());
}

struct Diff {
  double max_abs{0.0};
  double rel{0.0};  ///< ||a - b|| / ||b||
};

Diff Compare(std::span<const float> a, std::span<const float> b) {
  Diff d;
  double num = 0.0;
  double den = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double e = static_cast<double>(a[i]) - b[i];
    d.max_abs = std::max(d.max_abs, std::fabs(e));
    num += e * e;
    den += static_cast<double>(b[i]) * b[i];
  }
  d.rel = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
  return d;
}

float Bf16ToFloat(std::uint16_t v) {
  const std::uint32_t bits = std::uint32_t{v} << 16;
  float f = 0.0F;
  std::memcpy(&f, &bits, 4);
  return f;
}

std::vector<std::uint8_t> ReadFile(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), {}};
}

/// Device memory freed at scope exit.
struct DeviceBuffer {
  std::uint16_t* data{nullptr};
  explicit DeviceBuffer(std::size_t values) {
    if (hipMalloc(reinterpret_cast<void**>(&data), values * 2) != hipSuccess)
      data = nullptr;
  }
  ~DeviceBuffer() {
    if (data != nullptr)
      static_cast<void>(hipFree(data));
  }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

bool WriteTrace(const std::string& path, std::span<const float> streams,
                std::span<const std::int32_t> prompt, std::size_t blocks,
                std::size_t hidden) {
  const std::size_t bytes = streams.size() * sizeof(float);
  const std::size_t id_bytes = prompt.size() * sizeof(std::int32_t);
  const std::string tokens = std::to_string(prompt.size());
  std::string header = "{\"streams\":{\"dtype\":\"F32\",\"shape\":[" + tokens +
                       "," + std::to_string(blocks) + ",3," +
                       std::to_string(hidden) + "],\"data_offsets\":[0," +
                       std::to_string(bytes) +
                       "]},\"prompt_ids\":{\"dtype\":\"I32\",\"shape\":[" +
                       tokens + "],\"data_offsets\":[" + std::to_string(bytes) +
                       "," + std::to_string(bytes + id_bytes) + "]}}";
  header.resize((header.size() + 7) / 8 * 8, ' ');
  std::ofstream out(path, std::ios::binary);
  const std::uint64_t length = header.size();
  out.write(reinterpret_cast<const char*>(&length), 8);
  out.write(header.data(), static_cast<std::streamsize>(header.size()));
  out.write(reinterpret_cast<const char*>(streams.data()),
            static_cast<std::streamsize>(bytes));
  out.write(reinterpret_cast<const char*>(prompt.data()),
            static_cast<std::streamsize>(id_bytes));
  return static_cast<bool>(out);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "usage: mistral5_forward_probe MODEL_DIR REFERENCE.safetensors"
                 " [--steps N] [--dump TRACE.safetensors]\n";
    return 2;
  }
  const std::string model_dir = argv[1];
  const std::string ref_path = argv[2];
  std::size_t steps = static_cast<std::size_t>(-1);
  std::string dump;
  std::vector<std::string> images;
  bool bf16_weights = false;
  bool decode_prompt = false;
  for (int i = 3; i + 1 < argc; i += 2) {
    const std::string flag = argv[i];
    if (flag == "--steps") {
      steps = std::stoul(argv[i + 1]);
    } else if (flag == "--dump") {
      dump = argv[i + 1];
    } else if (flag == "--image") {
      images.emplace_back(argv[i + 1]);
    } else if (flag == "--weights") {
      bf16_weights = std::string(argv[i + 1]) == "bf16";
      if (!bf16_weights && std::string(argv[i + 1]) != "mxint8") {
        std::cerr << "--weights takes mxint8 or bf16\n";
        return 2;
      }
    } else if (flag == "--prompt") {
      decode_prompt = std::string(argv[i + 1]) == "decode";
      if (!decode_prompt && std::string(argv[i + 1]) != "prefill") {
        std::cerr << "--prompt takes prefill or decode\n";
        return 2;
      }
    } else {
      std::cerr << "unknown option " << flag << "\n";
      return 2;
    }
  }

  std::string error;
  auto mapping = gufo::platform::ReadOnlyMappedFile::Open(ref_path, &error);
  if (!mapping.valid()) {
    std::cerr << "cannot open " << ref_path << ": " << error << "\n";
    return 2;
  }
  const auto* bytes = reinterpret_cast<const std::byte*>(mapping.data());
  std::map<std::string, RefTensor> ref;
  try {
    const auto header = gufo::safetensors::Parse({bytes, mapping.size()});
    for (const auto& t : header.tensors)
      ref[t.name] = {t.shape, bytes + header.payload_offset + t.begin};
  } catch (const std::exception& ex) {
    std::cerr << "bad reference file: " << ex.what() << "\n";
    return 2;
  }
  for (const char* name :
       {"prompt_ids", "generated_ids", "logits", "streams"}) {
    if (!ref.contains(name)) {
      std::cerr << "the reference lacks " << name << "\n";
      return 2;
    }
  }
  const auto prompt = Values<std::int32_t>(ref["prompt_ids"]);
  const auto generated = Values<std::int32_t>(ref["generated_ids"]);
  const auto ref_logits = Values<float>(ref["logits"]);
  const auto ref_streams = Values<float>(ref["streams"]);
  const std::size_t vocab = ref["logits"].shape[1];
  const std::size_t passes = ref["logits"].shape[0];

  const bool with_images = ref.contains("image_rows");
  if (!images.empty() && !with_images) {
    std::cerr << "--image needs a reference with image_rows\n";
    return 2;
  }
  const auto t0 = std::chrono::steady_clock::now();
  auto model = m5::Model::Load(model_dir,
                               {.max_context = 8192,
                                .vision = !images.empty(),
                                .bf16_weights = bf16_weights},
                               &error);
  if (!model) {
    std::cerr << "load failed: " << error << "\n";
    return 1;
  }
  const double load_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count();
  std::cout << "loaded in " << load_s << " s, "
            << model->ResidentBytes() / (1024.0 * 1024 * 1024)
            << " GiB on the device\n";
  const auto context = static_cast<std::uint32_t>(
      std::max<std::size_t>(4096, prompt.size() + generated.size() + 8));
  auto session = model->CreateSession(context, &error);
  if (!session) {
    std::cerr << "session failed: " << error << "\n";
    return 1;
  }

  // The image rows: the reference's, or the GPU encoder's (compared with the
  // reference's), at the prompt's [IMG] tokens in order.
  std::vector<m5::InputRows> inputs;
  std::unique_ptr<DeviceBuffer> rows;
  if (with_images) {
    const m5::Config& c = model->config();
    const std::size_t hidden = c.hidden_size;
    const auto& want_shape = ref["image_rows"].shape;
    const auto want = Values<std::uint16_t>(ref["image_rows"]);
    const std::size_t count = want_shape[0];
    if (want_shape.size() != 2 || want_shape[1] != hidden) {
      std::cerr << "image_rows must be [rows][" << hidden << "]\n";
      return 2;
    }
    rows = std::make_unique<DeviceBuffer>(count * hidden);
    if (rows->data == nullptr) {
      std::cerr << "cannot allocate the image rows\n";
      return 1;
    }
    if (images.empty()) {
      if (hipMemcpy(rows->data, want.data(), want.size() * 2,
                    hipMemcpyHostToDevice) != hipSuccess) {
        std::cerr << "cannot upload the image rows\n";
        return 1;
      }
      std::cout << "image rows: the reference's (" << count << ")\n";
    } else {
      const m5::VisionConfig& vc = *c.vision;
      const m5::ImageTokenConfig tokens = m5::ImageTokensOf(vc);
      const int side = static_cast<int>(vc.image_size / vc.patch_size);
      auto encoder =
          m5::VisionEncoder::Create(*model->vision(), side * side, &error);
      if (!encoder) {
        std::cerr << "encoder: " << error << "\n";
        return 1;
      }
      std::size_t at = 0;
      for (const std::string& file : images) {
        const m5::PreparedImage prepared =
            m5::PrepareImage(m5::DecodeModelImage(ReadFile(file)), tokens);
        const std::uint32_t pr = prepared.PatchRows(vc.patch_size);
        const std::uint32_t pc = prepared.PatchColumns(vc.patch_size);
        std::vector<std::uint16_t> patches(std::size_t{pr} * pc *
                                           m5::kPatchRowPitch);
        m5::PackPatches(prepared, vc.patch_size, m5::kPatchRowPitch, patches);
        const std::size_t n =
            std::size_t{prepared.grid.rows} * prepared.grid.columns;
        if (at + n > count) {
          std::cerr << file << ": more image rows than the reference's\n";
          return 1;
        }
        if (!encoder->Encode(patches, static_cast<int>(pr),
                             static_cast<int>(pc), rows->data + at * hidden,
                             &error) ||
            hipStreamSynchronize(encoder->stream()) != hipSuccess) {
          std::cerr << file << ": " << error << "\n";
          return 1;
        }
        at += n;
      }
      if (at != count) {
        std::cerr << "the images give " << at << " rows, the reference "
                  << count << "\n";
        return 1;
      }
      std::vector<std::uint16_t> got(want.size());
      if (hipMemcpy(got.data(), rows->data, got.size() * 2,
                    hipMemcpyDeviceToHost) != hipSuccess) {
        std::cerr << "cannot read the image rows\n";
        return 1;
      }
      std::vector<float> a(got.size());
      std::vector<float> b(want.size());
      for (std::size_t i = 0; i < got.size(); ++i) {
        a[i] = Bf16ToFloat(got[i]);
        b[i] = Bf16ToFloat(want[i]);
      }
      const auto d = Compare(a, b);
      std::printf(
          "image rows: the GPU encoder's (%zu), rel %.2e  max %.3g "
          "against the reference's\n",
          count, d.rel, d.max_abs);
    }
    // Runs of [IMG] take consecutive rows.
    const auto img = static_cast<std::int32_t>(c.vision->image_token_id);
    std::size_t next = 0;
    for (std::size_t i = 0; i < prompt.size();) {
      if (prompt[i] != img) {
        ++i;
        continue;
      }
      std::size_t end = i;
      while (end < prompt.size() && prompt[end] == img)
        ++end;
      inputs.push_back({.position = static_cast<std::uint32_t>(i),
                        .count = static_cast<std::uint32_t>(end - i),
                        .rows = rows->data + next * hidden});
      next += end - i;
      i = end;
    }
    if (next != count) {
      std::cerr << "the prompt has " << next << " [IMG] tokens, the reference "
                << count << " rows\n";
      return 1;
    }
  }

  // The prompt in the prefill arithmetic, as the runner prefills it
  // (Session::Prefill), or with --prompt decode appended (Session::Append:
  // passes of up to 8 tokens run the decode kernels). Without --dump only
  // the last prompt token is traced; it then runs in a pass of its own, which
  // does not change a prefilled prompt's result. With --dump the traced
  // passes hold up to 8 tokens.
  std::vector<float> logits(vocab);
  const std::size_t traced = dump.empty() ? 1 : prompt.size();
  const std::span<const std::int32_t> head(prompt.data(),
                                           prompt.size() - traced);
  const auto run_prompt = [&](std::span<const std::int32_t> tokens,
                              std::span<float> out) {
    return decode_prompt ? session->Append(tokens, out, inputs, &error)
                         : session->Prefill(tokens, out, inputs, &error);
  };
  auto t1 = std::chrono::steady_clock::now();
  if (!run_prompt(head, {})) {
    std::cerr << "prompt failed: " << error << "\n";
    return 1;
  }
  session->SetTrace(true);
  if (!run_prompt(std::span(prompt).subspan(head.size()), logits)) {
    std::cerr << "prompt failed: " << error << "\n";
    return 1;
  }
  const double prompt_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t1)
          .count();
  std::cout << "prompt: " << prompt.size() << " tokens in " << prompt_s
            << " s\n";
  const std::vector<float> streams = session->ReadTrace();
  const std::size_t blocks = ref["streams"].shape[0];
  const std::size_t width = ref["streams"].shape[1] * ref["streams"].shape[2];
  if (streams.size() != traced * blocks * width) {
    std::cerr << "the trace holds " << streams.size() << " values, expected "
              << traced * blocks * width << "\n";
    return 1;
  }
  const std::size_t last = (traced - 1) * blocks * width;
  for (std::size_t b = 0; b < blocks; ++b) {
    const auto d = Compare(std::span(streams).subspan(last + b * width, width),
                           std::span(ref_streams).subspan(b * width, width));
    std::printf("block %2zu  streams rel %.2e  max %.3g\n", b, d.rel,
                d.max_abs);
  }
  if (!dump.empty() &&
      !WriteTrace(dump, streams, prompt, blocks, ref["streams"].shape[2])) {
    std::cerr << "cannot write " << dump << "\n";
    return 1;
  }
  session->SetTrace(false);

  int mismatches = 0;
  auto report = [&](std::size_t pass) {
    const std::span<const float> want(ref_logits.data() + pass * vocab, vocab);
    const auto d = Compare(logits, want);
    const std::size_t got = ArgMax(logits);
    const std::size_t exp = ArgMax(want);
    if (got != exp)
      ++mismatches;
    std::printf("pass %3zu  logits rel %.2e  max %.3g  argmax %zu%s%zu\n", pass,
                d.rel, d.max_abs, got, got == exp ? " == " : " != ", exp);
  };
  report(0);
  t1 = std::chrono::steady_clock::now();
  std::size_t decoded = 0;
  for (std::size_t i = 0; i < generated.size() && i + 1 < passes && i < steps;
       ++i) {
    const std::int32_t token = generated[i];
    if (!session->Append(std::span(&token, 1), logits, &error)) {
      std::cerr << "decode failed: " << error << "\n";
      return 1;
    }
    ++decoded;
    report(i + 1);
  }
  const double decode_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t1)
          .count();
  if (decoded > 0)
    std::cout << "decode: " << decoded / decode_s << " tokens/s\n";
  std::cout << (mismatches == 0
                    ? "all greedy tokens match\n"
                    : std::to_string(mismatches) + " greedy tokens differ\n");
  return mismatches == 0 ? 0 : 1;
}
