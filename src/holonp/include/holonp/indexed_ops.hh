// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "holoflow/core/tasks.hh"

namespace holonp {

enum class ArrayOperation {
  Literal,
  Take,
  TakeAlongAxis,
  Roll,
  AddAt,
  Greater,
  Solve,
  SortFlattened,
  RoundToU8,
  Cast
};

class ArrayOperationFactory final : public holoflow::core::ISyncTaskFactory {
public:
  explicit ArrayOperationFactory(ArrayOperation operation) : operation_(operation) {}

  holoflow::core::InferResult infer(std::span<const holoflow::core::TDesc> inputs,
                                    const nlohmann::json                  &settings) const override;
  std::unique_ptr<holoflow::core::ISyncTask>
  create(std::span<const holoflow::core::TDesc> inputs, const nlohmann::json &settings,
         const holoflow::core::SyncCreateCtx &ctx) const override;

private:
  ArrayOperation operation_;
};

} // namespace holonp
