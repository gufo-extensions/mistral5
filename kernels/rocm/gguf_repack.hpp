#ifndef GUFO_MODELS_MISTRAL5_KERNELS_ROCM_GGUF_REPACK_HPP_
#define GUFO_MODELS_MISTRAL5_KERNELS_ROCM_GGUF_REPACK_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

/// GGML blocks of a GGUF into the products' formats on the device (spec
/// gguf.md 4): the upload reads a tensor's rows as stored into a device
/// buffer, and these kernels write them where the kernels read them.
namespace gufo::models::mistral5::rocm {

/// Update-major rows (gguf.md 3.3): stored row (u, h, i) is the model's row
/// (h, u, i). `heads` 0: rows in order.
struct RowOrder {
  int heads{0};
  int updates{0};
  int per_update{0};
};

/// `rows` Q8_0 rows of `cols` values (34 bytes per 32), stored rows first ..
/// first + rows - 1, into kQ8_0 (DenseMatrix): codes biased by 128 at
/// codes + (row0 + r) * pitch and F16 scales at scales + (row0 + r) *
/// cols / 32, r the model's row of each stored row.
hipError_t RepackQ8_0(const std::uint8_t* blocks, std::int64_t first,
                      std::int64_t rows, int cols, RowOrder order,
                      std::int64_t row0, std::uint8_t* codes, std::size_t pitch,
                      std::uint16_t* scales, hipStream_t stream);

/// `rows` MXFP4 rows of `cols` values (17 bytes per 32) into Mxfp4Experts'
/// layout: E2M1 pairs (element 2k in the low nibble of byte k) at codes +
/// r * pitch, E8M0 scales at scales + r * cols / 32.
hipError_t RepackMxfp4(const std::uint8_t* blocks, std::int64_t rows, int cols,
                       std::uint8_t* codes, std::size_t pitch,
                       std::uint8_t* scales, hipStream_t stream);

/// Rows first .. first + rows - 1 of one expert's matrix of `plane_rows`
/// rows and `cols` values into Mxfp4Experts' kMxfp4Planes layout at `codes`
/// (the expert's first byte): from MXFP4 GGML blocks (as RepackMxfp4 reads
/// them) with `ggml`, whose scales go to `scales` (the expert's scales),
/// else from kMxfp4 codes (cols / 2 bytes a row).
hipError_t RepackMxfp4Planes(const std::uint8_t* src, bool ggml,
                             std::int64_t first, std::int64_t rows, int cols,
                             std::int64_t plane_rows, std::uint8_t* codes,
                             std::uint8_t* scales, hipStream_t stream);
/// E8M0 scales `[rows][cols / 32]` of rows first .. first + rows - 1 into
/// the kMxfp4Planes scales of an expert of `plane_rows` rows.
hipError_t PlaneScales(const std::uint8_t* src, std::int64_t first,
                       std::int64_t rows, int cols, std::int64_t plane_rows,
                       std::uint8_t* scales, hipStream_t stream);

/// values[i] = -exp(values[i]) with the kernels' expf: the GDP decay rate
/// from A_log, as the recurrence computed it before.
hipError_t NegExp(float* values, int count, hipStream_t stream);

}  // namespace gufo::models::mistral5::rocm

#endif  // GUFO_MODELS_MISTRAL5_KERNELS_ROCM_GGUF_REPACK_HPP_
