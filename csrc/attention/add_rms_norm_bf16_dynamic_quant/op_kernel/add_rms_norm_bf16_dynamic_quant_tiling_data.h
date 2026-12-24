// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

struct AddRmsNormBf16DynamicQuantTilingData {
    int32_t numRows;
    int32_t numCols;
    int32_t coreNum;
    int32_t headCoreNum;
    int32_t rowPerHeadCore;
    int32_t rowPerTailCore;
    float eps;
};
