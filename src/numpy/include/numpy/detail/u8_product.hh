// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <climits>
#include <cstddef>

namespace numpy::detail {
inline constexpr int gram_rows = 32;
inline constexpr int gram_tile = 512;

// Can the current device combine a byte product and a weighted FFT2 for this shape?
bool supports_weighted_fft2_product(std::size_t batches, std::size_t inner, std::size_t rows,
                                    std::size_t height, std::size_t width);

// Keep a shared input as bytes only if both products can read it directly.
// The Gram pass writes and reads a panel of partial sums per column tile.
inline bool prefer_byte_products(std::size_t rows, std::size_t columns) {
  if (!rows || rows > gram_rows || !columns || columns > INT_MAX)
    return false;
  auto parts = 1 + (columns - 1) / gram_tile;
  return 2 * parts * gram_rows * gram_rows * sizeof(int) < 3 * rows * columns * sizeof(float);
}
} // namespace numpy::detail
