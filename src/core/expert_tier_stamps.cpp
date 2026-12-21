// src/core/expert_tier_stamps.cpp - the recency stamps Mistral 5's prompt passes read and write. v0.9.0 carries them in
// its lookup file beside machinery this base does not have (the bulk restore, the pinned blobs); the stamps stand alone.
#include "basalt/core/expert_tier.hpp"

namespace basalt::core {

void ExpertTier::stamps_of(int layer, const int32_t* experts, int n, uint64_t* out) const {
    for (int i = 0; i < n; ++i) out[i] = stamp_[(size_t) layer * n_expert_ + (size_t) experts[i]];
}

void ExpertTier::stamp_rows(int layer, const int32_t* ids, int rows, int k, const uint8_t* keep, const int32_t* seen, int n_seen,
                            const uint64_t* before) {
    const size_t base = (size_t) layer * n_expert_;
    for (int i = 0; i < n_seen; ++i) stamp_[base + (size_t) seen[i]] = before[i];
    uint64_t at = tick_;
    for (int r = 0; r < rows; ++r) {
        if (!keep[r]) continue;
        ++at;
        for (int j = 0; j < k; ++j)
            if (const int e = ids[r * k + j]; e >= 0 && e < n_expert_) stamp_[base + (size_t) e] = at;
    }
    tick_ = at;   // a stamp is never ahead of the tick
}

}  // namespace basalt::core