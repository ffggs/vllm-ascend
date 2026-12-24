// SPDX-License-Identifier: Apache-2.0
#include "register/op_impl_registry.h"
#include "swiglu_bf16_dynamic_quant_tiling.h"
#include "tiling/platform/platform_ascendc.h"
#include <algorithm>
#include <cstdint>

namespace optiling {
namespace {
ge::graphStatus tileSwigluBf16DynamicQuant(gert::TilingContext* context) {
    auto* xShape = context->GetInputShape(0);
    auto* attrs = context->GetAttrs();
    auto* platformInfo = context->GetPlatformInfo();
    if (xShape == nullptr || attrs == nullptr || platformInfo == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* aivLimit = attrs->GetInt(0);
    if (aivLimit == nullptr || *aivLimit <= 0) {
        return ge::GRAPH_FAILED;
    }
    const auto& storage = xShape->GetStorageShape();
    if (storage.GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    const int64_t numRows = storage.GetDim(0);
    const int64_t totalCols = storage.GetDim(1);
    if (numRows <= 0 || totalCols <= 0 || (totalCols % 128) != 0) {
        return ge::GRAPH_FAILED;
    }
    const int64_t halfCols = totalCols / 2;
    // Single-pass UB budget: 2 * halfCols * 4B + halfCols * 1B + ~2KB <= 188KB => halfCols <= 20480
    if (halfCols > 16384 || (halfCols % 64) != 0) {
        return ge::GRAPH_FAILED;
    }

    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    const int64_t maxAiv = std::min<int64_t>(platform.GetCoreNumAiv(), *aivLimit);
    if (maxAiv <= 0) {
        return ge::GRAPH_FAILED;
    }
    const int64_t coreNum = std::min<int64_t>(numRows, maxAiv);
    const int64_t rowPerTailCore = numRows / coreNum;
    const int64_t headCoreNum = numRows % coreNum;
    const int64_t rowPerHeadCore = (headCoreNum > 0) ? (rowPerTailCore + 1) : rowPerTailCore;

    SwigluBf16DynamicQuantTilingData data;
    data.set_numRows(static_cast<int32_t>(numRows));
    data.set_halfCols(static_cast<int32_t>(halfCols));
    data.set_coreNum(static_cast<int32_t>(coreNum));
    data.set_headCoreNum(static_cast<int32_t>(headCoreNum));
    data.set_rowPerHeadCore(static_cast<int32_t>(rowPerHeadCore));
    data.set_rowPerTailCore(static_cast<int32_t>(rowPerTailCore));

    auto* raw = context->GetRawTilingData();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (raw == nullptr || raw->GetCapacity() < data.GetDataSize() || workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(data.GetDataSize());
    workspace[0] = 0;
    context->SetBlockDim(static_cast<uint32_t>(coreNum));
    context->SetTilingKey(0);
    return ge::GRAPH_SUCCESS;
}
}  // namespace

IMPL_OP_OPTILING(SwigluBf16DynamicQuant).Tiling(tileSwigluBf16DynamicQuant);
}  // namespace optiling
