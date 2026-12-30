#pragma once

#include "jcc/mqm_separator.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <shared_mutex>
#include <vector>

namespace jcc {

class GlobalMetricRayPool final {
public:
    explicit GlobalMetricRayPool(std::size_t max_rays = 200,
                                 double cosine_threshold = 0.999);
    GlobalMetricRayPool(const GlobalMetricRayPool&) = delete;
    GlobalMetricRayPool& operator=(const GlobalMetricRayPool&) = delete;

    bool insert_ray(RayData ray);
    bool screen_and_separate(const double* y, std::size_t y_count,
                             const double* z, std::size_t z_count,
                             int k_alpha, bool use_truncation,
                             bool is_candidate, std::vector<CutRow>& out,
                             SeparationStats* stats = nullptr,
                             bool prefix_lifting = true) const;
    std::size_t size() const;
    std::uint64_t total_hits() const;

private:
    using RaySnapshot = std::vector<std::shared_ptr<const RayData>>;
    std::size_t max_rays_;
    double cosine_threshold_;
    mutable std::shared_mutex mutex_;
    std::shared_ptr<const RaySnapshot> rays_snapshot_;
    std::uint64_t next_serial_ = 0;
    double cosine_similarity(const RayData& lhs, const RayData& rhs) const;
};

}  // namespace jcc
