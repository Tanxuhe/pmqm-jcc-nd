#pragma once

#include "jcc/instance.hpp"
#include "jcc/types.hpp"

#include <atomic>
#include <cstdint>
#include <vector>

namespace jcc {

struct RayData {
    std::vector<double> beta;
    std::vector<double> gamma_all;
    std::vector<int> order;
    double gamma_q = 0.0;
    double norm_beta = 0.0;
    mutable std::atomic<std::uint64_t> hits{0};
    std::uint64_t serial = 0;

    RayData() = default;
    RayData(const RayData& other);
    RayData& operator=(const RayData& other);
};

struct SeparationStats {
    std::uint64_t quantile_cuts = 0;
    std::uint64_t mixing_cuts = 0;
    std::uint64_t compressed_cuts = 0;
};

RayData make_ray(const Instance& instance, const std::vector<double>& pi,
                 const std::vector<double>& gamma_all, int k_alpha,
                 std::uint64_t serial);

void separate_from_ray(const RayData& ray, const double* y, std::size_t y_count,
                       const double* z, std::size_t z_count, int k_alpha,
                       bool use_truncation, bool is_candidate,
                       std::vector<CutRow>& out, SeparationStats* stats = nullptr,
                       bool prefix_lifting = true, bool two_term = false);

double cut_violation(const CutRow& cut, const double* y, std::size_t y_count,
                     const double* z, std::size_t z_count);

}  // namespace jcc
