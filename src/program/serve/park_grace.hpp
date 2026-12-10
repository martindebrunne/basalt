// src/program/serve/park_grace.hpp - the adaptive park's grace: how long an idle conversation keeps its KV in
// VRAM before it leaves, from the decode pressure.  A pure function of the pressure, so its thresholds are
// unit-tested (tests/program/park_grace_test.cpp).
#pragma once

namespace basalt::program::serve {

/// The busy seconds an idle conversation keeps its KV before it leaves VRAM when the pressure is calm.
inline constexpr double kParkAfterBusy = 15.0;
/// The pressure (CPU experts per layer-window, all slots together, over the last windows) below which the grace
/// re-arms at the constant: a pressure that fell back is not worth parking for yet (the hysteresis band).
inline constexpr double kPressureRearm = 1.0;
/// At or above it the coldest idle conversation goes at once.
inline constexpr double kPressureStarve = 2.0;
/// The busy seconds between two adaptive parks: at zero grace a park would otherwise start every window.
inline constexpr double kAdaptiveParkMinS = 30.0;

/// The grace: kParkAfterBusy below kPressureRearm (calm, or the pressure fell back), 0 at or above
/// kPressureStarve (starving), and linearly between the two.
inline double park_grace(double pressure) {
    if (pressure < kPressureRearm) return kParkAfterBusy;
    if (pressure >= kPressureStarve) return 0.0;
    return kParkAfterBusy * (kPressureStarve - pressure) / (kPressureStarve - kPressureRearm);
}

}  // namespace basalt::program::serve
