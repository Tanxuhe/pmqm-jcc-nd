#pragma once

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>

#include <string>

namespace jcc {

struct AffinityInfo {
    DWORD_PTR requested_mask = 0;
    DWORD_PTR previous_mask = 0;
    DWORD_PTR process_mask = 0;
    DWORD_PTR system_mask = 0;
    DWORD_PTR highest_efficiency_mask = 0;
    unsigned char highest_efficiency_class = 0;
    unsigned int selected_physical_cores = 0;
};

DWORD_PTR affinity_mask_for_threads(int threads);
AffinityInfo inspect_affinity(int threads);
AffinityInfo bind_process_to_pcores(int threads);
void restore_process_affinity(const AffinityInfo& info);

}  // namespace jcc
