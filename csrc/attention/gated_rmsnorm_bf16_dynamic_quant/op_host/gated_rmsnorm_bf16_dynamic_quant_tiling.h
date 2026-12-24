// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(GatedRmsnormBf16DynamicQuantTilingData)
TILING_DATA_FIELD_DEF(int32_t, numRows);
TILING_DATA_FIELD_DEF(int32_t, numHeads);
TILING_DATA_FIELD_DEF(int32_t, coreNum);
TILING_DATA_FIELD_DEF(int32_t, headCoreNum);
TILING_DATA_FIELD_DEF(int32_t, rowPerHeadCore);
TILING_DATA_FIELD_DEF(int32_t, rowPerTailCore);
TILING_DATA_FIELD_DEF(float, eps);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(GatedRmsnormBf16DynamicQuant, GatedRmsnormBf16DynamicQuantTilingData)
}  // namespace optiling
