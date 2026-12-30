#include "jcc/flowmis_oracle.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace jcc {

FlowMISOracle::FlowMISOracle(const Instance& instance)
    : instance_(instance), env_(), problem_(env_,"primal_flowmis"), dijkstra_(instance),
      x_count_(static_cast<int>(instance.arcs.size()*instance.commodities.size())),
      slack_begin_(x_count_),tau_index_(x_count_+static_cast<int>(instance.commodities.size())),
      source_rows_(instance.commodities.size()),capacity_rows_(instance.arcs.size()),
      dual_buffer_(std::max(instance.arcs.size(),instance.commodities.size())),
      rhs_buffer_(instance.commodities.size()+instance.arcs.size()),
      rhs_index_buffer_(instance.commodities.size()+instance.arcs.size()) {
    build_model();
}

int FlowMISOracle::thread_count() const {
    CPXINT value=0;
    check_cpx(CPXXgetintparam(env_.get(),CPXPARAM_Threads,&value),env_.get(),"CPXXgetintparam(Threads)");
    return static_cast<int>(value);
}

void FlowMISOracle::build_model() {
    const int A=static_cast<int>(instance_.arcs.size());
    const int K=static_cast<int>(instance_.commodities.size());
    const int N=instance_.n_nodes;
    check_cpx(CPXXsetintparam(env_.get(),CPXPARAM_Threads,1),env_.get(),"FlowMIS Threads=1");
    check_cpx(CPXXsetintparam(env_.get(),CPXPARAM_LPMethod,CPX_ALG_DUAL),env_.get(),"FlowMIS dual simplex");
    check_cpx(CPXXsetintparam(env_.get(),CPXPARAM_ScreenOutput,CPX_OFF),env_.get(),"FlowMIS ScreenOutput");
    check_cpx(CPXXchgobjsen(env_.get(),problem_.get(),CPX_MIN),env_.get(),"FlowMIS objective sense");
    check_cpx(CPXXsetdblparam(env_.get(),CPXPARAM_Simplex_Tolerances_Feasibility,1e-9),
              env_.get(),"FlowMIS feasibility");
    const int ncols=x_count_+K+1;
    std::vector<double> obj(static_cast<std::size_t>(ncols),0.0);
    std::vector<double> lb(static_cast<std::size_t>(ncols),0.0);
    std::vector<double> ub(static_cast<std::size_t>(ncols),CPX_INFBOUND);
    std::vector<char> type(static_cast<std::size_t>(ncols),'C');
    obj[static_cast<std::size_t>(tau_index_)]=1.0;
    for(int a=0;a<A;++a)for(int k=0;k<K;++k) {
        if(!instance_.arc_allowed(a,k))ub[static_cast<std::size_t>(a*K+k)]=0.0;
    }
    check_cpx(CPXXnewcols(env_.get(),problem_.get(),ncols,obj.data(),lb.data(),ub.data(),type.data(),nullptr),env_.get(),"FlowMIS CPXXnewcols");
    std::vector<double> rhs;std::vector<char> sense;std::vector<CPXNNZ> rmatbeg;
    std::vector<CPXDIM> rmatind;std::vector<double> rmatval;
    const int n_internal=K*std::max(0,N-2);
    const int nrows=K+n_internal+A+K;
    rhs.reserve(static_cast<std::size_t>(nrows));sense.reserve(static_cast<std::size_t>(nrows));
    rmatbeg.reserve(static_cast<std::size_t>(nrows));rmatind.reserve(static_cast<std::size_t>(A*K*2+K*3));
    rmatval.reserve(static_cast<std::size_t>(A*K*2+K*3));
    auto push_row=[&](const std::vector<CPXDIM>& indices,const std::vector<double>& values,char row_sense,double row_rhs) {
        rmatbeg.push_back(static_cast<CPXNNZ>(rmatind.size()));
        rmatind.insert(rmatind.end(),indices.begin(),indices.end());
        rmatval.insert(rmatval.end(),values.begin(),values.end());
        sense.push_back(row_sense);rhs.push_back(row_rhs);
    };
    // Required layout: source rows are the first K rows; these duals yield gamma_raw.
    for(int k=0;k<K;++k) {
        source_rows_[static_cast<std::size_t>(k)]=k;
        const int origin=instance_.commodities[static_cast<std::size_t>(k)].origin;
        std::vector<CPXDIM> ix;std::vector<double> val;
        for(int a=0;a<A;++a)if(instance_.arc_allowed(a,k)) {
            const Arc& arc=instance_.arcs[static_cast<std::size_t>(a)];
            if(arc.from==origin){ix.push_back(a*K+k);val.push_back(1.0);}
            if(arc.to==origin){ix.push_back(a*K+k);val.push_back(-1.0);}
        }
        ix.push_back(slack_begin_+k);val.push_back(1.0);push_row(ix,val,'E',0.0);
    }
    for(int k=0;k<K;++k) {
        const Commodity& commodity=instance_.commodities[static_cast<std::size_t>(k)];
        for(int node=0;node<N;++node) {
            if(node==commodity.origin||node==commodity.destination)continue;
            std::vector<CPXDIM> ix;std::vector<double> val;
            for(int a=0;a<A;++a)if(instance_.arc_allowed(a,k)) {
                const Arc& arc=instance_.arcs[static_cast<std::size_t>(a)];
                if(arc.from==node){ix.push_back(a*K+k);val.push_back(1.0);}
                if(arc.to==node){ix.push_back(a*K+k);val.push_back(-1.0);}
            }
            push_row(ix,val,'E',0.0);
        }
    }
    const int cap_begin=K+n_internal;
    for(int a=0;a<A;++a) {
        capacity_rows_[static_cast<std::size_t>(a)]=cap_begin+a;
        std::vector<CPXDIM> ix;std::vector<double> val;
        for(int k=0;k<K;++k)if(instance_.arc_allowed(a,k)){ix.push_back(a*K+k);val.push_back(1.0);}
        push_row(ix,val,'L',0.0);
    }
    for(int k=0;k<K;++k) {
        std::vector<CPXDIM> ix{slack_begin_+k,tau_index_};
        std::vector<double> val{1.0,-1.0};push_row(ix,val,'L',0.0);
    }
    check_cpx(CPXXaddrows(env_.get(),problem_.get(),0,nrows,static_cast<CPXNNZ>(rmatind.size()),rhs.data(),sense.data(),
                          rmatbeg.data(),rmatind.data(),rmatval.data(),nullptr,nullptr),env_.get(),"FlowMIS CPXXaddrows");
    check_cpx(CPXXchgprobtype(env_.get(),problem_.get(),CPXPROB_LP),env_.get(),"FlowMIS LP problem type");
}

FlowMisResult FlowMISOracle::solve(const double* y,std::size_t y_count,int scenario,double time_limit_s,bool single_scenario) {
    if(y_count!=instance_.arcs.size()||scenario<0||scenario>=instance_.n_scenarios)
        throw std::invalid_argument("FlowMIS input dimensions are invalid");
    const int K=static_cast<int>(instance_.commodities.size());
    const int A=static_cast<int>(instance_.arcs.size());
    int count=0;
    for(int k=0;k<K;++k) {
        rhs_index_buffer_[static_cast<std::size_t>(count)]=source_rows_[static_cast<std::size_t>(k)];
        rhs_buffer_[static_cast<std::size_t>(count)]=instance_.d(scenario,k);++count;
    }
    for(int a=0;a<A;++a) {
        rhs_index_buffer_[static_cast<std::size_t>(count)]=capacity_rows_[static_cast<std::size_t>(a)];
        if(y[a]<-1e-6||y[a]>1.0+1e-6)throw std::invalid_argument("FlowMIS first-stage value is outside [0,1]");
        const double y_value=std::clamp(y[a],0.0,1.0);
        rhs_buffer_[static_cast<std::size_t>(count)]=instance_.arcs[static_cast<std::size_t>(a)].capacity*y_value;++count;
    }
    check_cpx(CPXXchgrhs(env_.get(),problem_.get(),count,rhs_index_buffer_.data(),rhs_buffer_.data()),env_.get(),"FlowMIS CPXXchgrhs");
    check_cpx(CPXXsetdblparam(env_.get(),CPXPARAM_TimeLimit,std::max(0.01,std::min(5.0,time_limit_s))),env_.get(),"FlowMIS LP time limit");
    check_cpx(CPXXdualopt(env_.get(),problem_.get()),env_.get(),"FlowMIS CPXXdualopt");
    const int status=CPXXgetstat(env_.get(),problem_.get());
    if(status!=CPX_STAT_OPTIMAL) {
        return FlowMisResult{false,false,0.0,{},{},{},{}};
    }
    // Read only tau. Check the unscaled primal residual before declaring feasible.
    double tau=0.0;
    check_cpx(CPXXgetx(env_.get(),problem_.get(),&tau,tau_index_,tau_index_),env_.get(),"FlowMIS tau");
    FlowMisResult result;result.tau=tau;
    if(!std::isfinite(tau)||tau < -1e-8)return result;
    if(tau<=1e-9) {
        double residual=0.0;
        check_cpx(CPXXgetdblquality(env_.get(),problem_.get(),&residual,CPX_MAX_PRIMAL_INFEAS),
                  env_.get(),"FlowMIS primal residual");
        if(std::isfinite(residual)&&residual>=0.0&&residual<=1e-7)
            result.feasible=result.resolved=true;
        return result;
    }
    if(tau<=1e-6)return result;
    result.feasible=false;result.pi.resize(static_cast<std::size_t>(A));result.beta.resize(static_cast<std::size_t>(A));
    result.gamma_raw.resize(static_cast<std::size_t>(instance_.n_scenarios));
    result.gamma_metric.resize(static_cast<std::size_t>(instance_.n_scenarios));
    check_cpx(CPXXgetpi(env_.get(),problem_.get(),dual_buffer_.data(),0,K-1),env_.get(),"FlowMIS source CPXXgetpi");
    const std::vector<double> source_dual(dual_buffer_.begin(),dual_buffer_.begin()+K);
    check_cpx(CPXXgetpi(env_.get(),problem_.get(),dual_buffer_.data(),capacity_rows_.front(),capacity_rows_.back()),env_.get(),"FlowMIS capacity CPXXgetpi");
    for(int a=0;a<A;++a) {
        if(!std::isfinite(dual_buffer_[a]))throw std::runtime_error("Nonfinite dual");
        const double pi=std::max(0.0,-dual_buffer_[static_cast<std::size_t>(a)]);
        result.pi[static_cast<std::size_t>(a)]=pi;
        result.beta[static_cast<std::size_t>(a)]=instance_.arcs[static_cast<std::size_t>(a)].capacity*pi;
    }
    const auto& shortest=dijkstra_.run(result.pi);
    for(int s=single_scenario?scenario:0;s<(single_scenario?scenario+1:instance_.n_scenarios);++s) {
        double raw=0.0;double metric=0.0;
        for(int k=0;k<K;++k) {
            raw+=instance_.d(s,k)*source_dual[static_cast<std::size_t>(k)];
            metric+=instance_.d(s,k)*shortest[static_cast<std::size_t>(k)];
        }
        if(!std::isfinite(raw)||!std::isfinite(metric))throw std::runtime_error("Nonfinite projection");
        result.gamma_raw[static_cast<std::size_t>(s)]=raw;
        result.gamma_metric[static_cast<std::size_t>(s)]=metric;
    }
    const int dot_scenario=scenario;
    double beta_y=0.0;
    for(int a=0;a<A;++a)beta_y+=result.beta[static_cast<std::size_t>(a)]*y[a];
    const double dual_gap=result.gamma_raw[static_cast<std::size_t>(dot_scenario)]-beta_y;
    if(std::abs(dual_gap-tau)>1e-4*(1.0+tau))
        throw std::runtime_error("FlowMIS raw-dual strong-duality assertion failed");
    for(int s=single_scenario?scenario:0;s<(single_scenario?scenario+1:instance_.n_scenarios);++s) {
        const double raw=result.gamma_raw[static_cast<std::size_t>(s)];
        const double metric=result.gamma_metric[static_cast<std::size_t>(s)];
        if(metric<raw-1e-6*(1.0+std::abs(raw)))
            throw std::runtime_error("Metric projection failed to dominate raw gamma");
        // Zero is also a valid lower bound. Never exceed the checked metric RHS.
        result.gamma_raw[static_cast<std::size_t>(s)]=std::clamp(raw,0.0,metric);
    }
    // A large primal slack alone must never justify a combinatorial exclusion.
    const double g=result.gamma_metric[static_cast<std::size_t>(scenario)];
    const double guard=64*std::numeric_limits<double>::epsilon()*(A+K+instance_.n_nodes)*
                       (1+std::abs(g)+std::abs(beta_y));
    result.resolved=std::isfinite(beta_y) && g-beta_y>std::max(1e-7,guard);
    return result;
}

}  // namespace jcc
