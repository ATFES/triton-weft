// Copyright Naoki Shibata and contributors 2010 - 2024.
// SPDX-License-Identifier: BSL-1.0
// Adapted from SLEEF 3.6.1, src/libm/sleefsimdsp.c (xexpf).
// See third_party/weft/licenses/SLEEF.txt.
#pragma once
#include <array>

namespace weft::expf_u10 {
constexpr float invLn2 = 1.4426950408889634f;
constexpr float negLn2Hi = -0.693145751953125f;
constexpr float negLn2Lo = -1.428606765330187045e-6f;
constexpr std::array<float, 6> coefficients{
    0.00019852761761285365f, 0.0013930435525253415f, 0.008333360776305199f,
    0.041666485369205475f, 0.1666666716337204f, 0.5f};
} // namespace weft::expf_u10
