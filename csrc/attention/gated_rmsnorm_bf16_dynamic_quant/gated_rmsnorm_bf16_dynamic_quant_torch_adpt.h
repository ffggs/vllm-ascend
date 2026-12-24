// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../../aclnn_torch_adapter/op_api_common.h"
#include <acl/acl_rt.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <cstdint>
#include <tuple>

namespace vllm_ascend {
using at::Tensor;

inline std::tuple<Tensor, Tensor> gatedRmsnormBf16DynamicQuant(
    const Tensor& x, const Tensor& z, const Tensor& weight, double eps) {
    TORCH_CHECK(x.dim() == 3 && z.dim() == 3 && x.sizes() == z.sizes() &&
                    x.scalar_type() == at::kBFloat16 && z.scalar_type() == at::kBFloat16,
                "gated_rmsnorm_bf16_dynamic_quant expects 3D bfloat16 x, z [M, H, 128]");
    const int64_t numRows = x.size(0);
    const int64_t numHeads = x.size(1);
    const int64_t headDim = x.size(2);
    TORCH_CHECK(headDim == 128 && numHeads > 0 && numHeads <= 64,
                "gated_rmsnorm_bf16_dynamic_quant unsupported shape");
    TORCH_CHECK(weight.dim() == 1 && weight.size(0) == 128 &&
                    (weight.scalar_type() == at::kFloat || weight.scalar_type() == at::kBFloat16),
                "gated_rmsnorm_bf16_dynamic_quant expects [128] fp32 or bf16 weight");

    c10_npu::NPUGuard guard(x.device());
    Tensor xContig = x.contiguous();
    Tensor zContig = z.contiguous();
    Tensor wContig = weight.contiguous();
    Tensor y = at::empty({numRows, numHeads * headDim}, x.options().dtype(at::kChar));
    Tensor scale = at::empty({numRows}, x.options().dtype(at::kFloat));
    if (numRows == 0) {
        return std::make_tuple(y, scale);
    }

    uint32_t vectorCores = 0;
    const auto status = aclrtGetResInCurrentThread(ACL_RT_DEV_RES_VECTOR_CORE, &vectorCores);
    TORCH_CHECK(status == ACL_SUCCESS && vectorCores > 0, "Could not query available AIV cores: ", status);
    const int64_t availableAiv = vectorCores;
    EXEC_NPU_CMD(aclnnGatedRmsnormBf16DynamicQuant, xContig, zContig, wContig, eps, availableAiv, y, scale);
    return std::make_tuple(y, scale);
}

inline std::tuple<Tensor, Tensor> gatedRmsnormBf16DynamicQuantMeta(
    const Tensor& x, const Tensor&, const Tensor&, double) {
    const int64_t numRows = x.size(0);
    const int64_t width = x.size(1) * x.size(2);
    return std::make_tuple(
        at::empty({numRows, width}, x.options().dtype(at::kChar)),
        at::empty({numRows}, x.options().dtype(at::kFloat)));
}
}  // namespace vllm_ascend
