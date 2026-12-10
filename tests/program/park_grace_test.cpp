// tests/program/park_grace_test.cpp - the adaptive park's grace (park_grace.hpp): the constant below the
// re-arm band, the ramp between it and the starving pressure, zero at or above it.
#include "park_grace.hpp"

#include <cstdio>

using namespace basalt::program::serve;

static int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

namespace {

void thresholds() {
    CHECK(park_grace(0.0) == kParkAfterBusy);                 // calm: the constant
    CHECK(park_grace(0.99) == kParkAfterBusy);                // below the re-arm band
    CHECK(park_grace(-1.0) == kParkAfterBusy);
    CHECK(park_grace(kPressureRearm) == kParkAfterBusy);      // at the band: the constant
    CHECK(park_grace(kPressureStarve) == 0.0);                // starving: at once
    CHECK(park_grace(5.0) == 0.0);
}

void ramp() {
    // linear between the band and the starving pressure, never above the constant, never rising with the pressure
    double prev = kParkAfterBusy + 1;
    for (double p = kPressureRearm; p <= kPressureStarve; p += 0.05) {
        const double g = park_grace(p);
        CHECK(g <= kParkAfterBusy + 1e-9);
        CHECK(g <= prev + 1e-9);
        prev = g;
    }
    const double mid = park_grace((kPressureRearm + kPressureStarve) / 2);
    CHECK(mid > 0 && mid < kParkAfterBusy);                   // the midpoint is between the two
}

}  // namespace

int main() {
    thresholds();
    ramp();
    if (g_fail) return 1;
    std::printf("park_grace_test: ok\n");
    return 0;
}
