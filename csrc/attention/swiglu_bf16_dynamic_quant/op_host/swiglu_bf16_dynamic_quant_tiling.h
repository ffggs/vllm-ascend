// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(SwigluBf16DynamicQuantTilingData)
TILING_DATA_FIELD_DEF(int32_t, numRows);
TILING_DATA_FIELD_DEF(int32_t, halfCols);
TILING_DATA_FIELD_DEF(int32_t, coreNum);
TILING_DATA_FIELD_DEF(int32_t, headCoreNum);
TILING_DATA_FIELD_DEF(int32_t, rowPerHeadCore);
TILING_DATA_FIELD_DEF(int32_t, rowPerTailCore);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(SwigluBf16DynamicQuant, SwigluBf16DynamicQuantTilingData)
}  // namespace optiling
