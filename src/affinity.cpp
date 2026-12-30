#include "jcc/affinity.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace jcc {
namespace {

unsigned int popcount(DWORD_PTR value) {
    unsigned int count = 0;
    while (value != 0) { value &= value - 1; ++count; }
    return count;
}

DWORD_PTR highest_efficiency_mask(BYTE& efficiency_class, unsigned int& physical_cores) {
    DWORD bytes = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &bytes);
    if (GetLastError() != ERROR_INSUFFICIENT_BUFFER || bytes == 0) {
        throw std::runtime_error("Could not query processor topology (size probe).");
    }
    std::vector<unsigned char> storage(bytes);
    auto* first = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(storage.data());
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, first, &bytes)) {
        throw std::runtime_error("Could not query processor topology: Win32 error " +
                                 std::to_string(GetLastError()));
    }
    BYTE highest = 0;
    auto* end = storage.data() + bytes;
    for (auto* record = first; reinterpret_cast<unsigned char*>(record) < end;
         record = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(
             reinterpret_cast<unsigned char*>(record) + record->Size)) {
        if (record->Relationship == RelationProcessorCore) {
            highest = std::max(highest, record->Processor.EfficiencyClass);
        }
    }
    DWORD_PTR mask = 0;
    unsigned int cores = 0;
    for (auto* record = first; reinterpret_cast<unsigned char*>(record) < end;
         record = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(
             reinterpret_cast<unsigned char*>(record) + record->Size)) {
        if (record->Relationship != RelationProcessorCore ||
            record->Processor.EfficiencyClass != highest) continue;
        bool included = false;
        for (WORD i = 0; i < record->Processor.GroupCount; ++i) {
            const GROUP_AFFINITY& group = record->Processor.GroupMask[i];
            if (group.Group == 0) {
                const DWORD_PTR even_bits = group.Mask & DWORD_PTR{0x5555555555555555ULL};
                mask |= even_bits;
                included = even_bits != 0;
            }
        }
        if (included) ++cores;
    }
    efficiency_class = highest;
    physical_cores = cores;
    return mask;
}

}  // namespace

DWORD_PTR affinity_mask_for_threads(int threads) {
    switch (threads) {
        case 1: return DWORD_PTR{0x01};
        case 2: return DWORD_PTR{0x05};
        case 4: return DWORD_PTR{0x55};
        default: throw std::invalid_argument("--threads must be one of 1, 2, or 4");
    }
}

AffinityInfo inspect_affinity(int threads) {
    AffinityInfo info;
    info.requested_mask = affinity_mask_for_threads(threads);
    if (!GetProcessAffinityMask(GetCurrentProcess(), &info.process_mask, &info.system_mask)) {
        throw std::runtime_error("GetProcessAffinityMask failed: Win32 error " +
                                 std::to_string(GetLastError()));
    }
    info.highest_efficiency_mask = highest_efficiency_mask(info.highest_efficiency_class,
                                                           info.selected_physical_cores);
    if ((info.requested_mask & info.system_mask) != info.requested_mask ||
        (info.requested_mask & info.process_mask) != info.requested_mask) {
        throw std::runtime_error("Requested P-core affinity mask is outside the current process/system mask");
    }
    if ((info.requested_mask & info.highest_efficiency_mask) != info.requested_mask) {
        throw std::runtime_error("Requested affinity bits do not all belong to the highest-efficiency P-core mask");
    }
    if (popcount(info.requested_mask) != static_cast<unsigned int>(threads)) {
        throw std::runtime_error("Requested P-core mask does not contain the requested number of logical processors");
    }
    return info;
}

AffinityInfo bind_process_to_pcores(int threads) {
    AffinityInfo info = inspect_affinity(threads);
    info.previous_mask = info.process_mask;
    if (!SetProcessAffinityMask(GetCurrentProcess(), info.requested_mask)) {
        throw std::runtime_error("SetProcessAffinityMask failed: Win32 error " +
                                 std::to_string(GetLastError()));
    }
    return info;
}

void restore_process_affinity(const AffinityInfo& info) {
    if (info.previous_mask != 0 && !SetProcessAffinityMask(GetCurrentProcess(), info.previous_mask)) {
        throw std::runtime_error("Could not restore process affinity mask: Win32 error " +
                                 std::to_string(GetLastError()));
    }
}

}  // namespace jcc
