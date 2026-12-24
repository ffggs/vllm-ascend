// SPDX-License-Identifier: Apache-2.0
#include "register/op_impl_registry.h"

namespace {
ge::graphStatus inferShape(gert::InferShapeContext* context) {
    const auto* xShape = context->GetInputShape(0);
    auto* yShape = context->GetOutputShape(0);
    auto* sShape = context->GetOutputShape(1);
    if (xShape == nullptr || yShape == nullptr || sShape == nullptr || xShape->GetDimNum() != 3) {
        return ge::GRAPH_FAILED;
    }
    const int64_t numRows = xShape->GetDim(0);
    const int64_t width = xShape->GetDim(1) * xShape->GetDim(2);
    *yShape = gert::Shape({numRows, width});
    *sShape = gert::Shape({numRows});
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus inferDataType(gert::InferDataTypeContext* context) {
    context->SetOutputDataType(0, ge::DT_INT8);
    context->SetOutputDataType(1, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}
}  // namespace

IMPL_OP_INFERSHAPE(GatedRmsnormBf16DynamicQuant).InferShape(inferShape).InferDataType(inferDataType);
