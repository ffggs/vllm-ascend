// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../../aclnn_torch_adapter/op_api_common.h"
#include <acl/acl_rt.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <cstdint>
#include <tuple>

namespace vllm_ascend {
using at::Tensor;

inline std::tuple<Tensor, Tensor, Tensor> addRmsNormBf16DynamicQuant(
    const Tensor& x1, const Tensor& x2, const Tensor& gamma, double eps) {
    TORCH_CHECK(x1.dim() == 2 && x2.dim() == 2 && x1.sizes() == x2.sizes() &&
                    x1.scalar_type() == at::kBFloat16 && x2.scalar_type() == at::kBFloat16 &&
                    gamma.dim() == 1 && gamma.size(0) == x1.size(1) && gamma.scalar_type() == at::kBFloat16,
                "add_rms_norm_bf16_dynamic_quant expects 2D bf16 x1, x2 [M, D] and 1D bf16 gamma [D]");
    const int64_t numRows = x1.size(0);
    const int64_t numCols = x1.size(1);
    TORCH_CHECK(numCols > 0 && (numCols % 64) == 0 && numCols <= 8192,
                "add_rms_norm_bf16_dynamic_quant unsupported hidden dim: ", numCols);

    c10_npu::NPUGuard guard(x1.device());
    Tensor x1Contig = x1.contiguous();
    Tensor x2Contig = x2.contiguous();
    Tensor gContig = gamma.contiguous();
    Tensor y = at::empty({numRows, numCols}, x1.options().dtype(at::kChar));
    Tensor scale = at::empty({numRows}, x1.options().dtype(at::kFloat));
    Tensor xOut = at::empty({numRows, numCols}, x1.options().dtype(at::kBFloat16));
    if (numRows == 0) {
        return std::make_tuple(y, scale, xOut);
    }

    uint32_t vectorCores = 0;
    const auto status = aclrtGetResInCurrentThread(ACL_RT_DEV_RES_VECTOR_CORE, &vectorCores);
    TORCH_CHECK(status == ACL_SUCCESS && vectorCores > 0, "Could not query available AIV cores: ", status);
    const int64_t availableAiv = vectorCores;
    EXEC_NPU_CMD(aclnnAddRmsNormBf16DynamicQuant, x1Contig, x2Contig, gContig, eps, availableAiv, y, scale, xOut);
    return std::make_tuple(y, scale, xOut);
}

inline std::tuple<Tensor, Tensor, Tensor> addRmsNormBf16DynamicQuantMeta(
    const Tensor& x1, const Tensor&, const Tensor&, double) {
    const int64_t numRows = x1.size(0);
    const int64_t numCols = x1.size(1);
    return std::make_tuple(
        at::empty({numRows, numCols}, x1.options().dtype(at::kChar)),
        at::empty({numRows}, x1.options().dtype(at::kFloat)),
        at::empty({numRows, numCols}, x1.options().dtype(at::kBFloat16)));
}
}  // namespace vllm_ascend
