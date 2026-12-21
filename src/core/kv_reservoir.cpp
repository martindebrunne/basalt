// src/core/kv_reservoir.cpp - the driver as a reservoir's page source (kv_reservoir.hpp).
#include "basalt/core/kv_reservoir.hpp"
#include "basalt/core/vmm.hpp"

namespace basalt::core {

PageSource vmm_page_source() {
    PageSource s;
    s.create = [](uint64_t bytes, bool* oom) {
        unsigned long long r = vmm::create(bytes);
        if (oom) *oom = (r == 0);
        return r;
    };
    s.release = [](unsigned long long h) { vmm::release(h); };
    return s;
}

}  // namespace basalt::core
