// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../../aclnn_torch_adapter/op_api_common.h"
#include <acl/acl_rt.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <cstdint>
#include <tuple>

namespace vllm_ascend {
using at::Tensor;

inline std::tuple<Tensor, Tensor> swigluBf16DynamicQuant(const Tensor& x) {
    TORCH_CHECK(x.dim() == 2 && x.scalar_type() == at::kBFloat16,
                "swiglu_bf16_dynamic_quant expects 2D bfloat16 tensor [M, 2N]");
    const int64_t numRows = x.size(0);
    const int64_t totalCols = x.size(1);
    TORCH_CHECK(totalCols > 0 && (totalCols % 128) == 0 && (totalCols / 2) <= 16384,
                "swiglu_bf16_dynamic_quant expects even last dim multiple of 128 and <= 32768, got ", totalCols);
    const int64_t halfCols = totalCols / 2;

    c10_npu::NPUGuard guard(x.device());
    Tensor xContig = x.contiguous();
    Tensor y = at::empty({numRows, halfCols}, x.options().dtype(at::kChar));
    Tensor scale = at::empty({numRows}, x.options().dtype(at::kFloat));
    if (numRows == 0) {
        return std::make_tuple(y, scale);
    }

    uint32_t vectorCores = 0;
    const auto status = aclrtGetResInCurrentThread(ACL_RT_DEV_RES_VECTOR_CORE, &vectorCores);
    TORCH_CHECK(status == ACL_SUCCESS && vectorCores > 0, "Could not query available AIV cores: ", status);
    const int64_t availableAiv = vectorCores;
    EXEC_NPU_CMD(aclnnSwigluBf16DynamicQuant, xContig, availableAiv, y, scale);
    return std::make_tuple(y, scale);
}

inline std::tuple<Tensor, Tensor> swigluBf16DynamicQuantMeta(const Tensor& x) {
    const int64_t numRows = x.size(0);
    const int64_t halfCols = x.size(1) / 2;
    return std::make_tuple(
        at::empty({numRows, halfCols}, x.options().dtype(at::kChar)),
        at::empty({numRows}, x.options().dtype(at::kFloat)));
}
}  // namespace vllm_ascend
