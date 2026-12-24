// SPDX-License-Identifier: Apache-2.0
#include "register/op_impl_registry.h"

namespace {
ge::graphStatus inferShape(gert::InferShapeContext* context) {
    const auto* x1Shape = context->GetInputShape(0);
    auto* yShape = context->GetOutputShape(0);
    auto* sShape = context->GetOutputShape(1);
    auto* xOutShape = context->GetOutputShape(2);
    if (x1Shape == nullptr || yShape == nullptr || sShape == nullptr || xOutShape == nullptr ||
        x1Shape->GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    const int64_t numRows = x1Shape->GetDim(0);
    const int64_t numCols = x1Shape->GetDim(1);
    *yShape = gert::Shape({numRows, numCols});
    *sShape = gert::Shape({numRows});
    *xOutShape = gert::Shape({numRows, numCols});
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus inferDataType(gert::InferDataTypeContext* context) {
    context->SetOutputDataType(0, ge::DT_INT8);
    context->SetOutputDataType(1, ge::DT_FLOAT);
    context->SetOutputDataType(2, ge::DT_BF16);
    return ge::GRAPH_SUCCESS;
}
}  // namespace

IMPL_OP_INFERSHAPE(AddRmsNormBf16DynamicQuant).InferShape(inferShape).InferDataType(inferDataType);
