#include "jcc/mqm_separator.hpp"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace jcc {

RayData::RayData(const RayData& other)
    : beta(other.beta),gamma_all(other.gamma_all),order(other.order),gamma_q(other.gamma_q),
      norm_beta(other.norm_beta),hits(other.hits.load(std::memory_order_relaxed)),serial(other.serial) {}

RayData& RayData::operator=(const RayData& other) {
    if(this!=&other) {
        beta=other.beta;gamma_all=other.gamma_all;order=other.order;gamma_q=other.gamma_q;
        norm_beta=other.norm_beta;hits.store(other.hits.load(std::memory_order_relaxed),std::memory_order_relaxed);serial=other.serial;
    }
    return *this;
}

RayData make_ray(const Instance& instance,const std::vector<double>& pi,
                 const std::vector<double>& gamma_all,int k_alpha,std::uint64_t serial) {
    if(pi.size()!=instance.arcs.size()||gamma_all.size()!=static_cast<std::size_t>(instance.n_scenarios))
        throw std::invalid_argument("RayData dimensions do not match the instance");
    if(k_alpha<0||k_alpha>=instance.n_scenarios)throw std::invalid_argument("Ray quantile index is invalid");
    for(double g : gamma_all)
        if(!std::isfinite(g)||g<0.0)throw std::invalid_argument("Invalid projected demand");
    RayData ray;ray.beta.resize(pi.size());ray.gamma_all=gamma_all;ray.order.resize(gamma_all.size());ray.serial=serial;
    double norm2=0.0;
    for(std::size_t a=0;a<pi.size();++a) {
        if(!std::isfinite(pi[a])||pi[a]<-1e-12)throw std::invalid_argument("Ray weights must be nonnegative");
        ray.beta[a]=instance.arcs[a].capacity*std::max(0.0,pi[a]);norm2+=ray.beta[a]*ray.beta[a];
    }
    ray.norm_beta=std::sqrt(norm2);std::iota(ray.order.begin(),ray.order.end(),0);
    std::stable_sort(ray.order.begin(),ray.order.end(),[&](int lhs,int rhs){
        return ray.gamma_all[static_cast<std::size_t>(lhs)]>ray.gamma_all[static_cast<std::size_t>(rhs)];
    });
    ray.gamma_q=ray.gamma_all[static_cast<std::size_t>(ray.order[static_cast<std::size_t>(k_alpha)])];
    return ray;
}

namespace {
CutRow build_cut(const RayData& ray,const double* z,std::size_t z_count,int k_alpha,
                 bool truncation,const char* kind,double rhs,const std::vector<std::pair<int,double>>& z_terms) {
    CutRow cut;cut.rhs=rhs;cut.sense='G';cut.kind=kind;
    for(std::size_t a=0;a<ray.beta.size();++a) {
        const double coef=truncation?std::min(ray.beta[a],rhs):ray.beta[a];
        if(coef>0.0){cut.indices.push_back(static_cast<int>(a));cut.values.push_back(coef);}
    }
    const int n_arcs=static_cast<int>(ray.beta.size());
    (void)k_alpha;(void)z_count;
    for(const auto& [scenario,coefficient]:z_terms) {
        if(coefficient>0.0){cut.indices.push_back(n_arcs+scenario);cut.values.push_back(coefficient);}
    }
    (void)z;
    return cut;
}

double lhs_of(const CutRow& cut,const double* y,std::size_t y_count,const double* z,std::size_t z_count) {
    double lhs=0.0;
    for(std::size_t i=0;i<cut.indices.size();++i) {
        const int index=cut.indices[i];
        if(index<static_cast<int>(y_count))lhs+=cut.values[i]*y[static_cast<std::size_t>(index)];
        else {
            const std::size_t scenario=static_cast<std::size_t>(index)-y_count;
            if(scenario>=z_count)throw std::out_of_range("Cut row references a nonexistent z variable");
            lhs+=cut.values[i]*z[scenario];
        }
    }
    return lhs;
}

void keep_if_violated(CutRow cut,const double* y,std::size_t y_count,const double* z,
                      std::size_t z_count,double threshold,std::vector<CutRow>& out) {
    const double violation=cut.rhs-lhs_of(cut,y,y_count,z,z_count);
    if(violation>threshold*(1.0+std::abs(cut.rhs)))out.push_back(std::move(cut));
}
}  // namespace

void separate_from_ray(const RayData& ray,const double* y,std::size_t y_count,
                       const double* z,std::size_t z_count,int k_alpha,
                       bool use_truncation,bool is_candidate,std::vector<CutRow>& out,
                       SeparationStats* stats,bool prefix_lifting,bool two_term) {
    if(y_count!=ray.beta.size()||z_count!=ray.gamma_all.size()||k_alpha<0||k_alpha>=static_cast<int>(z_count))
        throw std::invalid_argument("MQM separation vector dimensions are invalid");
    const std::size_t cut_begin=out.size();
    double lhs_y=0.0;for(std::size_t a=0;a<y_count;++a)lhs_y+=ray.beta[a]*y[a];
    if(ray.gamma_q-lhs_y>1e-5*(1.0+std::abs(ray.gamma_q))) {
        CutRow cut=build_cut(ray,z,z_count,k_alpha,use_truncation,"quantile",ray.gamma_q,{});
        const std::size_t before=out.size();keep_if_violated(std::move(cut),y,y_count,z,z_count,1e-5,out);
        if(stats&&out.size()>before)++stats->quantile_cuts;
    }
    std::vector<int> chain;chain.reserve(static_cast<std::size_t>(k_alpha));
    double best_z=1.0;int position=0;
    while(position<k_alpha) {
        const int first=ray.order[static_cast<std::size_t>(position)];
        const double group_gamma=ray.gamma_all[static_cast<std::size_t>(first)];
        if(group_gamma<=ray.gamma_q+1e-7)break;
        int best_s=first;double minimum_z=z[static_cast<std::size_t>(first)];
        int next=position+1;
        while(next<k_alpha) {
            const int s=ray.order[static_cast<std::size_t>(next)];
            if(std::abs(ray.gamma_all[static_cast<std::size_t>(s)]-group_gamma)>1e-7)break;
            if(z[static_cast<std::size_t>(s)]<minimum_z){minimum_z=z[static_cast<std::size_t>(s)];best_s=s;}
            ++next;
        }
        if(minimum_z<best_z-1e-9){chain.push_back(best_s);best_z=minimum_z;}
        position=next;
    }
    if(!chain.empty()) {
        std::vector<int> lifted_chain;
        if(is_candidate&&prefix_lifting) {
            const int star=chain.front();
            const double gamma_star=ray.gamma_all[static_cast<std::size_t>(star)];
            const auto star_it=std::find(ray.order.begin(),ray.order.begin()+k_alpha,star);
            if(star_it==ray.order.begin()+k_alpha)throw std::logic_error("Mixing chain head is outside the top-K scenario prefix");
            const int pos_star=static_cast<int>(std::distance(ray.order.begin(),star_it));
            std::vector<int> prefix;prefix.reserve(static_cast<std::size_t>(pos_star));
            int pos=0;
            while(pos<pos_star) {
                const int first=ray.order[static_cast<std::size_t>(pos)];
                const double group_gamma=ray.gamma_all[static_cast<std::size_t>(first)];
                int representative=first;double minimum_z=z[static_cast<std::size_t>(first)];
                int next=pos+1;
                while(next<pos_star) {
                    const int s=ray.order[static_cast<std::size_t>(next)];
                    if(std::abs(ray.gamma_all[static_cast<std::size_t>(s)]-group_gamma)>1e-7)break;
                    if(z[static_cast<std::size_t>(s)]<minimum_z){minimum_z=z[static_cast<std::size_t>(s)];representative=s;}
                    ++next;
                }
                if(group_gamma>gamma_star+1e-7)prefix.push_back(representative);
                pos=next;
            }
            if(two_term && prefix.size()>1)prefix.resize(1);
            lifted_chain.reserve(prefix.size()+chain.size());
            lifted_chain.insert(lifted_chain.end(),prefix.begin(),prefix.end());
            lifted_chain.insert(lifted_chain.end(),chain.begin(),chain.end());
        } else {
            lifted_chain=chain;
        }
        std::vector<double> gt;gt.reserve(lifted_chain.size()+1);
        for(const int s:lifted_chain)gt.push_back(ray.gamma_all[static_cast<std::size_t>(s)]);
        gt.push_back(ray.gamma_q);
        std::vector<std::pair<int,double>> z_terms;z_terms.reserve(lifted_chain.size());
        for(std::size_t i=0;i<lifted_chain.size();++i)z_terms.emplace_back(lifted_chain[i],gt[i]-gt[i+1]);
        CutRow cut=build_cut(ray,z,z_count,k_alpha,use_truncation,"mixing",gt.front(),z_terms);
        const std::size_t before=out.size();keep_if_violated(std::move(cut),y,y_count,z,z_count,1e-5,out);
        if(stats&&out.size()>before)++stats->mixing_cuts;
    }
    if(is_candidate&&out.size()==cut_begin) {
        bool have_best=false;double best_score=-std::numeric_limits<double>::infinity();CutRow best_cut;
        for(int rank=0;rank<k_alpha;++rank) {
            const int s=ray.order[static_cast<std::size_t>(rank)];
            const double gamma=ray.gamma_all[static_cast<std::size_t>(s)];
            if(z[static_cast<std::size_t>(s)]<0.5&&gamma>ray.gamma_q+1e-7) {
                CutRow cut=build_cut(ray,z,z_count,k_alpha,use_truncation,"compressed",gamma,
                                     {{s,gamma-ray.gamma_q}});
                const double violation=cut_violation(cut,y,y_count,z,z_count);
                const double score=violation/(1.0+std::abs(gamma));
                if(score>1e-5&&score>best_score){best_score=score;best_cut=std::move(cut);have_best=true;}
            }
        }
        if(have_best) {
            out.push_back(std::move(best_cut));
            if(stats)++stats->compressed_cuts;
        }
    }
}

double cut_violation(const CutRow& cut,const double* y,std::size_t y_count,const double* z,std::size_t z_count) {
    return cut.rhs-lhs_of(cut,y,y_count,z,z_count);
}

}  // namespace jcc
