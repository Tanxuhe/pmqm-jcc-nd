#include "jcc/ray_pool.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>

namespace jcc {

GlobalMetricRayPool::GlobalMetricRayPool(std::size_t max_rays,double cosine_threshold)
    : max_rays_(std::max<std::size_t>(1,max_rays)),cosine_threshold_(cosine_threshold),
      rays_snapshot_(std::make_shared<const RaySnapshot>()) {}

double GlobalMetricRayPool::cosine_similarity(const RayData& lhs,const RayData& rhs) const {
    if(lhs.beta.size()!=rhs.beta.size()||lhs.norm_beta<=1e-18||rhs.norm_beta<=1e-18)return 0.0;
    double dot=0.0;for(std::size_t i=0;i<lhs.beta.size();++i)dot+=lhs.beta[i]*rhs.beta[i];
    return dot/(lhs.norm_beta*rhs.norm_beta);
}

bool GlobalMetricRayPool::insert_ray(RayData ray) {
    std::unique_lock<std::shared_mutex> lock(mutex_);
    ray.serial=next_serial_++;
    for(const auto& existing:*rays_snapshot_) {
        if(cosine_similarity(*existing,ray)>cosine_threshold_) {
            existing->hits.fetch_add(1,std::memory_order_relaxed);return false;
        }
    }
    auto next=std::make_shared<RaySnapshot>(*rays_snapshot_);
    if(next->size()>=max_rays_) {
        auto victim=std::min_element(next->begin(),next->end(),[](const auto& lhs,const auto& rhs){
            const auto lh=lhs->hits.load(std::memory_order_relaxed);
            const auto rh=rhs->hits.load(std::memory_order_relaxed);
            if(lh!=rh)return lh<rh;
            return lhs->serial<rhs->serial;
        });
        if(victim!=next->end())next->erase(victim);
    }
    next->push_back(std::make_shared<const RayData>(ray));
    rays_snapshot_=std::move(next);
    return true;
}

bool GlobalMetricRayPool::screen_and_separate(const double* y,std::size_t y_count,
                                               const double* z,std::size_t z_count,
                                               int k_alpha,bool use_truncation,bool is_candidate,
                                               std::vector<CutRow>& out,SeparationStats* stats,
                                               bool prefix_lifting) const {
    std::shared_ptr<const RaySnapshot> snapshot;
    {
        std::shared_lock<std::shared_mutex> lock(mutex_);
        snapshot=rays_snapshot_;
    }
    struct BestCut {
        bool found=false;
        double score=-std::numeric_limits<double>::infinity();
        CutRow cut;
        std::shared_ptr<const RayData> ray;
    } best_quantile,best_mixing;
    for(const auto& ray:*snapshot) {
        std::vector<CutRow> candidates;SeparationStats ignored;
        separate_from_ray(*ray,y,y_count,z,z_count,k_alpha,use_truncation,is_candidate,candidates,&ignored,
                          prefix_lifting);
        for(CutRow& cut:candidates) {
            BestCut* best=nullptr;
            if(cut.kind=="quantile")best=&best_quantile;
            else if(cut.kind=="mixing")best=&best_mixing;
            else continue;
            const double violation=cut_violation(cut,y,y_count,z,z_count);
            const double score=violation/(1.0+std::abs(cut.rhs));
            if(score>best->score) {
                best->found=true;best->score=score;best->cut=std::move(cut);best->ray=ray;
            }
        }
    }

    const std::size_t before=out.size();
    if(best_quantile.found) {
        out.push_back(std::move(best_quantile.cut));
        if(stats)++stats->quantile_cuts;
    }
    if(best_mixing.found) {
        out.push_back(std::move(best_mixing.cut));
        if(stats)++stats->mixing_cuts;
    }
    if(best_quantile.ray)best_quantile.ray->hits.fetch_add(1,std::memory_order_relaxed);
    if(best_mixing.ray&&best_mixing.ray!=best_quantile.ray)
        best_mixing.ray->hits.fetch_add(1,std::memory_order_relaxed);
    return out.size()>before;
}

std::size_t GlobalMetricRayPool::size() const {
    std::shared_ptr<const RaySnapshot> snapshot;
    {std::shared_lock<std::shared_mutex> lock(mutex_);snapshot=rays_snapshot_;}
    return snapshot->size();
}

std::uint64_t GlobalMetricRayPool::total_hits() const {
    std::shared_ptr<const RaySnapshot> snapshot;
    {std::shared_lock<std::shared_mutex> lock(mutex_);snapshot=rays_snapshot_;}
    std::uint64_t sum=0;
    for(const auto& ray:*snapshot)sum+=ray->hits.load(std::memory_order_relaxed);
    return sum;
}

}  // namespace jcc
