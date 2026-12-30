#include "jcc/master_solver.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

namespace jcc {
namespace {
using Clock=std::chrono::steady_clock;

void trace_callback(int thread_id,const char* stage,int item=-1) {
    static const bool enabled=[] {
        const char* value=std::getenv("JCC_TRACE_CALLBACKS");
        return value!=nullptr&&value[0]!='\0'&&value[0]!='0';
    }();
    if(!enabled)return;
    static std::atomic<unsigned int> emitted{0};
    const unsigned int sequence=emitted.fetch_add(1,std::memory_order_relaxed);
    const bool lifecycle=std::strcmp(stage,"thread.up")==0||std::strcmp(stage,"thread.down")==0||
                         std::strcmp(stage,"deadline.abort")==0;
    if(sequence>=300&&!lifecycle)return;
    static std::mutex output_mutex;
    std::lock_guard<std::mutex> lock(output_mutex);
    const auto since_epoch=std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now().time_since_epoch()).count();
    std::cerr<<"[JCC_TRACE] ms="<<since_epoch<<" tid="<<thread_id<<" stage="<<stage;
    if(item>=0)std::cerr<<" item="<<item;
    std::cerr<<" os_tid="<<std::this_thread::get_id()<<'\n';
}

void filter_weak_relaxation_cuts(std::vector<CutRow>& cuts,const double* y,std::size_t y_count,
                                 const double* z,std::size_t z_count,double tolerance) {
    cuts.erase(std::remove_if(cuts.begin(),cuts.end(),[&](const CutRow& cut) {
        return cut_violation(cut,y,y_count,z,z_count)<=tolerance*(1.0+std::abs(cut.rhs));
    }),cuts.end());
}

struct RowMatrix {
    std::vector<CPXNNZ> begin;
    std::vector<CPXDIM> index;
    std::vector<double> value;
    std::vector<double> rhs;
    std::vector<char> sense;
    void add(const CutRow& row){
        begin.push_back(static_cast<CPXNNZ>(index.size()));
        for(std::size_t i=0;i<row.indices.size();++i){index.push_back(row.indices[i]);value.push_back(row.values[i]);}
        rhs.push_back(row.rhs);sense.push_back(row.sense);
    }
    void flush(CplexEnv& env,CplexProblem& problem)const{
        if(rhs.empty())return;
        check_cpx(CPXXaddrows(env.get(),problem.get(),0,static_cast<CPXDIM>(rhs.size()),
            static_cast<CPXNNZ>(index.size()),rhs.data(),sense.data(),begin.data(),index.data(),value.data(),nullptr,nullptr),
            env.get(),"CPXXaddrows row matrix");
    }
    void reject(CPXCENVptr env,CPXCALLBACKCONTEXTptr context)const{
        if(rhs.empty())throw std::logic_error("Cannot reject a candidate without a separating row");
        check_cpx(CPXXcallbackrejectcandidate(context,static_cast<CPXDIM>(rhs.size()),static_cast<CPXNNZ>(index.size()),
            rhs.data(),sense.data(),begin.data(),index.data(),value.data()),env,"CPXXcallbackrejectcandidate");
    }
    void user_cuts(CPXCENVptr env,CPXCALLBACKCONTEXTptr context)const{
        if(rhs.empty())return;std::vector<int> purge(rhs.size(),CPX_USECUT_PURGE),local(rhs.size(),0);
        check_cpx(CPXXcallbackaddusercuts(context,static_cast<CPXDIM>(rhs.size()),static_cast<CPXNNZ>(index.size()),
            rhs.data(),sense.data(),begin.data(),index.data(),value.data(),purge.data(),local.data()),env,"CPXXcallbackaddusercuts");
    }
};

std::string status_label(CPXCENVptr env,CPXCLPptr lp) {
    const int stat=CPXXgetstat(env,lp);char buffer[CPXMESSAGEBUFSIZE]{};
    CPXCHARptr text=CPXXgetstatstring(env,stat,buffer);
    if(text!=nullptr&&text[0]!='\0')return text;
    if(buffer[0]!='\0')return buffer;
    return "status_"+std::to_string(stat);
}

bool has_mip_incumbent_status(int stat) {
    return stat==CPXMIP_OPTIMAL||stat==CPXMIP_OPTIMAL_TOL||stat==CPXMIP_TIME_LIM_FEAS||
           stat==CPXMIP_ABORT_FEAS||stat==CPXMIP_SOL_LIM||stat==CPXMIP_MEM_LIM_FEAS;
}

bool is_full_method(Method method){return method==Method::luedtke_raw||method==Method::mqm_full||method==Method::par_mqm_full;}

std::vector<double> bar_demands(const Instance& instance,bool conditional){
    const int S=instance.n_scenarios;const int K=static_cast<int>(instance.commodities.size());const int M=S-instance.k_alpha;
    std::vector<double> out(static_cast<std::size_t>(K)),work(static_cast<std::size_t>(S));
    for(int k=0;k<K;++k){for(int s=0;s<S;++s)work[static_cast<std::size_t>(s)]=instance.d(s,k);std::sort(work.begin(),work.end());double sum=0.0;
        for(int s=0;s<M;++s)sum+=work[static_cast<std::size_t>(s)];out[static_cast<std::size_t>(k)]=sum/(conditional?static_cast<double>(M):static_cast<double>(S));}
    return out;
}

std::vector<CutRow> node_quantile_cuts(const Instance& instance,const std::vector<double>& unused){
    (void)unused;const int S=instance.n_scenarios,N=instance.n_nodes;std::vector<double> vals(static_cast<std::size_t>(S));std::vector<CutRow> cuts;
    for(int node=0;node<N;++node){
        for(int s=0;s<S;++s){double total=0.0;for(std::size_t k=0;k<instance.commodities.size();++k)if(instance.commodities[k].origin==node)total+=instance.d(s,static_cast<int>(k));vals[static_cast<std::size_t>(s)]=total;}
        std::sort(vals.begin(),vals.end(),std::greater<double>());const double qout=vals[static_cast<std::size_t>(instance.k_alpha)];
        if(qout>1e-6){CutRow cut;cut.kind="node_out";cut.sense='G';cut.rhs=qout;
            for(std::size_t a=0;a<instance.arcs.size();++a)if(instance.arcs[a].from==node){cut.indices.push_back(static_cast<int>(a));cut.values.push_back(std::min(instance.arcs[a].capacity,qout));}cuts.push_back(std::move(cut));}
        for(int s=0;s<S;++s){double total=0.0;for(std::size_t k=0;k<instance.commodities.size();++k)if(instance.commodities[k].destination==node)total+=instance.d(s,static_cast<int>(k));vals[static_cast<std::size_t>(s)]=total;}
        std::sort(vals.begin(),vals.end(),std::greater<double>());const double qin=vals[static_cast<std::size_t>(instance.k_alpha)];
        if(qin>1e-6){CutRow cut;cut.kind="node_in";cut.sense='G';cut.rhs=qin;
            for(std::size_t a=0;a<instance.arcs.size();++a)if(instance.arcs[a].to==node){cut.indices.push_back(static_cast<int>(a));cut.values.push_back(std::min(instance.arcs[a].capacity,qin));}cuts.push_back(std::move(cut));}
    }
    return cuts;
}

double get_objective(CPXCENVptr env,CPXCLPptr lp,bool& feasible){double value=0.0;const int rc=CPXXgetobjval(env,lp,&value);
    if(rc==0){feasible=true;return value;}if(rc==CPXERR_NO_SOLN){feasible=false;return 0.0;}check_cpx(rc,env,"CPXXgetobjval");feasible=false;return 0.0;}
double get_best_bound(CPXCENVptr env,CPXCLPptr lp){double value=0.0;const int rc=CPXXgetbestobjval(env,lp,&value);
    if(rc==CPXERR_NO_SOLN)return 0.0;check_cpx(rc,env,"CPXXgetbestobjval");return value;}

void measure_open_arcs(SolveResult& result,CPXCENVptr env,CPXCLPptr lp,int n_arcs) {
    if(!result.has_incumbent||n_arcs<=0)return;
    std::vector<double> y(static_cast<std::size_t>(n_arcs));
    check_cpx(CPXXgetx(env,lp,y.data(),0,n_arcs-1),env,"read incumbent arc decisions");
    for(double value:y)if(value>0.5)++result.open_arcs;
    result.open_arcs_ratio=static_cast<double>(result.open_arcs)/static_cast<double>(n_arcs);
}

}  // namespace

MasterSolver::MasterSolver(Instance instance,Config config)
    : instance_(std::move(instance)),config_(std::move(config)),ray_pool_(200,0.999),
      dinic_(instance_) {}

void MasterSolver::build_master(CplexEnv& env,CplexProblem& problem,bool binary,
                                bool include_eq17,VariableLayout& layout) {
    const int A=static_cast<int>(instance_.arcs.size());const int K=static_cast<int>(instance_.commodities.size());
    const int S=instance_.n_scenarios;const int ncols=A+S+A*K;
    layout={0,A,A+S,ncols};
    check_cpx(CPXXchgobjsen(env.get(),problem.get(),CPX_MIN),env.get(),"master objective sense");
    std::vector<double> obj(static_cast<std::size_t>(ncols),0.0),lb(static_cast<std::size_t>(ncols),0.0),ub(static_cast<std::size_t>(ncols),CPX_INFBOUND);
    std::vector<char> ctype(static_cast<std::size_t>(ncols),'C');
    for(int a=0;a<A;++a){obj[static_cast<std::size_t>(a)]=instance_.arcs[static_cast<std::size_t>(a)].fixed_cost;
        ub[static_cast<std::size_t>(a)]=1.0;if(binary)ctype[static_cast<std::size_t>(a)]='B';}
    for(int s=0;s<S;++s){ub[static_cast<std::size_t>(A+s)]=1.0;if(binary)ctype[static_cast<std::size_t>(A+s)]='B';}
    for(int a=0;a<A;++a)for(int k=0;k<K;++k)
        if(!instance_.arc_allowed(a,k))ub[static_cast<std::size_t>(A+S+a*K+k)]=0.0;
    check_cpx(CPXXnewcols(env.get(),problem.get(),ncols,obj.data(),lb.data(),ub.data(),ctype.data(),nullptr),env.get(),"master CPXXnewcols");
    if(!binary)check_cpx(CPXXchgprobtype(env.get(),problem.get(),CPXPROB_LP),env.get(),"master root LP problem type");
    RowMatrix rows;std::vector<int> risk;std::vector<double> ones;
    for(int s=0;s<S;++s){risk.push_back(A+s);ones.push_back(1.0);}rows.add(CutRow{risk,ones,static_cast<double>(instance_.k_alpha),'L',"risk"});
    if(include_eq17){
        const bool conditional=config_.conditional_mean&&
            (config_.method==Method::luedtke_raw||config_.method==Method::mqm_full||config_.method==Method::par_mqm_full);
        std::vector<double> dbar(static_cast<std::size_t>(K));std::vector<double> sorted(static_cast<std::size_t>(S));
        const int M=S-instance_.k_alpha;
        for(int k=0;k<K;++k){for(int s=0;s<S;++s)sorted[static_cast<std::size_t>(s)]=instance_.d(s,k);
            std::sort(sorted.begin(),sorted.end());double sum=0.0;for(int i=0;i<M;++i)sum+=sorted[static_cast<std::size_t>(i)];
            dbar[static_cast<std::size_t>(k)]=conditional?sum/static_cast<double>(M):sum/static_cast<double>(S);
        }
        for(int k=0;k<K;++k){const Commodity& commodity=instance_.commodities[static_cast<std::size_t>(k)];
            for(int node=0;node<instance_.n_nodes;++node){if(node==commodity.origin||node==commodity.destination)continue;
                CutRow row;row.sense='E';row.rhs=0.0;row.kind="eq17_balance";
                for(int a=0;a<A;++a)if(instance_.arc_allowed(a,k)){
                    const Arc& arc=instance_.arcs[static_cast<std::size_t>(a)];
                    if(arc.from==node){row.indices.push_back(A+S+a*K+k);row.values.push_back(1.0);}
                    if(arc.to==node){row.indices.push_back(A+S+a*K+k);row.values.push_back(-1.0);}
                }
                rows.add(row);
            }
            CutRow demand;demand.sense='G';demand.rhs=dbar[static_cast<std::size_t>(k)];demand.kind="eq17_demand";
            for(int a=0;a<A;++a)if(instance_.arcs[static_cast<std::size_t>(a)].to==commodity.destination&&instance_.arc_allowed(a,k)){
                demand.indices.push_back(A+S+a*K+k);demand.values.push_back(1.0);
            }
            rows.add(demand);
        }
        for(int a=0;a<A;++a){CutRow cap;cap.sense='L';cap.rhs=0.0;cap.kind="eq17_capacity";
            for(int k=0;k<K;++k)if(instance_.arc_allowed(a,k)){cap.indices.push_back(A+S+a*K+k);cap.values.push_back(1.0);}
            cap.indices.push_back(a);cap.values.push_back(-instance_.arcs[static_cast<std::size_t>(a)].capacity);rows.add(cap);
        }
    }
    if(config_.node_cuts&&is_full_method(config_.method)){
        for(const CutRow& cut:node_quantile_cuts(instance_,{}))rows.add(cut);
    }
    rows.flush(env,problem);
}

void MasterSolver::build_deterministic_equivalent(CplexEnv& env,CplexProblem& problem,VariableLayout& layout) {
    const int A=static_cast<int>(instance_.arcs.size()),K=static_cast<int>(instance_.commodities.size()),S=instance_.n_scenarios;
    const std::int64_t x64=static_cast<std::int64_t>(A)*K*S;
    if(x64>=static_cast<std::int64_t>(CPX_BIGLONG/4))throw std::runtime_error("DEQ is too large for CPLEX column indexing");
    const int xcount=static_cast<int>(x64);const int ncols=A+S+xcount;layout={0,A,A+S,ncols};
    check_cpx(CPXXchgobjsen(env.get(),problem.get(),CPX_MIN),env.get(),"DEQ objective sense");
    std::vector<double> obj(static_cast<std::size_t>(ncols),0.0),lb(static_cast<std::size_t>(ncols),0.0),ub(static_cast<std::size_t>(A+S),1.0);
    std::vector<char> ctype(static_cast<std::size_t>(ncols),'C');
    for(int a=0;a<A;++a){obj[static_cast<std::size_t>(a)]=instance_.arcs[static_cast<std::size_t>(a)].fixed_cost;ctype[static_cast<std::size_t>(a)]='B';}
    for(int s=0;s<S;++s)ctype[static_cast<std::size_t>(A+s)]='B';
    ub.reserve(static_cast<std::size_t>(ncols));
    for(int s=0;s<S;++s)for(int a=0;a<A;++a)for(int k=0;k<K;++k)
        ub.push_back(instance_.arc_allowed(a,k)?(config_.plain_def?CPX_INFBOUND:instance_.d(s,k)):0.0);
    check_cpx(CPXXnewcols(env.get(),problem.get(),ncols,obj.data(),lb.data(),ub.data(),ctype.data(),nullptr),env.get(),"DEQ CPXXnewcols");
    auto xidx=[&](int s,int a,int k){return A+S+(s*A+a)*K+k;};
    auto zidx=[&](int s){return A+s;};
    RowMatrix rows;CutRow risk;risk.sense='L';risk.rhs=instance_.k_alpha;risk.kind="risk";
    for(int s=0;s<S;++s){risk.indices.push_back(A+s);risk.values.push_back(1.0);}rows.add(risk);
    for(int s=0;s<S;++s){
        for(int k=0;k<K;++k){const Commodity& c=instance_.commodities[static_cast<std::size_t>(k)];
            for(int node=0;node<instance_.n_nodes;++node){if(node==c.origin||node==c.destination)continue;
                CutRow flow;flow.sense='E';flow.rhs=0.0;flow.kind="flow";
                for(int a=0;a<A;++a)if(instance_.arc_allowed(a,k)){
                    const Arc& arc=instance_.arcs[static_cast<std::size_t>(a)];
                    if(arc.from==node){flow.indices.push_back(xidx(s,a,k));flow.values.push_back(1.0);}
                    if(arc.to==node){flow.indices.push_back(xidx(s,a,k));flow.values.push_back(-1.0);}
                }
                rows.add(flow);
            }
            CutRow demand;demand.sense='G';demand.rhs=instance_.d(s,k);demand.kind="demand";
            for(int a=0;a<A;++a)if(instance_.arcs[static_cast<std::size_t>(a)].to==c.destination&&instance_.arc_allowed(a,k)){
                demand.indices.push_back(xidx(s,a,k));demand.values.push_back(1.0);
            }
            demand.indices.push_back(zidx(s));demand.values.push_back(instance_.d(s,k));rows.add(demand);
        }
        for(int a=0;a<A;++a){CutRow cap;cap.sense='L';cap.rhs=0.0;cap.kind="capacity";
            for(int k=0;k<K;++k)if(instance_.arc_allowed(a,k)){cap.indices.push_back(xidx(s,a,k));cap.values.push_back(1.0);}
            cap.indices.push_back(a);cap.values.push_back(-instance_.arcs[static_cast<std::size_t>(a)].capacity);rows.add(cap);
            if(!config_.plain_def)for(int k=0;k<K;++k)if(instance_.arc_allowed(a,k)){
                const double d=instance_.d(s,k);rows.add(CutRow{{xidx(s,a,k),zidx(s)},{1.0,d},d,'L',"strong"});
            }
        }
    }
    rows.flush(env,problem);
}

double MasterSolver::solve_root_lp(CplexEnv& env,const std::vector<CutRow>& extra_cuts,double time_limit_s) {
    CplexProblem lp(env,"root_lp");VariableLayout layout;build_master(env,lp,false,true,layout);
    if(!extra_cuts.empty()){RowMatrix rows;for(const CutRow& cut:extra_cuts)rows.add(cut);rows.flush(env,lp);}
    check_cpx(CPXXsetintparam(env.get(),CPXPARAM_Threads,1),env.get(),"root LP threads");
    check_cpx(CPXXsetdblparam(env.get(),CPXPARAM_TimeLimit,time_limit_s),env.get(),"root LP timelimit");
    check_cpx(CPXXlpopt(env.get(),lp.get()),env.get(),"root LP optimization");
    if(CPXXgetstat(env.get(),lp.get())!=CPX_STAT_OPTIMAL)
        throw std::runtime_error("Initial LP did not reach optimality");
    double objective=0.0;check_cpx(CPXXgetobjval(env.get(),lp.get(),&objective),env.get(),"root LP objective");return objective;
}

void MasterSolver::add_cuts(CPXCENVptr env,CPXLPptr lp,const std::vector<CutRow>& cuts,
                            bool user_cut,CPXCALLBACKCONTEXTptr context) {
    if(cuts.empty())return;RowMatrix rows;for(const CutRow& cut:cuts)rows.add(cut);
    if(!user_cut){check_cpx(CPXXaddrows(env,lp,0,static_cast<CPXDIM>(rows.rhs.size()),static_cast<CPXNNZ>(rows.index.size()),
            rows.rhs.data(),rows.sense.data(),rows.begin.data(),rows.index.data(),rows.value.data(),nullptr,nullptr),env,"add cuts to master");}
    else {
        if(context==nullptr)throw std::invalid_argument("User cut context is null");
        std::vector<int> purge(rows.rhs.size(),CPX_USECUT_PURGE),local(rows.rhs.size(),0);
        check_cpx(CPXXcallbackaddusercuts(context,static_cast<CPXDIM>(rows.rhs.size()),static_cast<CPXNNZ>(rows.index.size()),
            rows.rhs.data(),rows.sense.data(),rows.begin.data(),rows.index.data(),rows.value.data(),purge.data(),local.data()),env,"callback add user cuts");
    }
}

std::vector<double> MasterSolver::conditional_demands() const {return bar_demands(instance_,true);}

void MasterSolver::root_mqm_warmup() {
    const auto start=Clock::now();const int A=static_cast<int>(instance_.arcs.size()),S=instance_.n_scenarios,K=static_cast<int>(instance_.commodities.size());
    CplexEnv env;CplexProblem lp(env,"root_mqm");build_master(env,lp,false,true,layout_);
    const CPXDIM root_cut_start=CPXXgetnumrows(env.get(),lp.get());
    check_cpx(CPXXsetintparam(env.get(),CPXPARAM_Threads,1),env.get(),"root MQM threads");
    check_cpx(CPXXsetdblparam(env.get(),CPXPARAM_TimeLimit,8.0),env.get(),"root MQM limit");
    FlowMISOracle oracle(instance_);const auto dbar=conditional_demands();std::vector<double> point(static_cast<std::size_t>(layout_.n_columns));
    const std::size_t forcing_cap=std::min<std::size_t>(250,2U*instance_.arcs.size());std::size_t dynamic_added=0,mincut_added=0;
    // Single round, matching the observed historical behavior. Each root LP has
    // a per-call limit. Never publish a nonoptimal LP objective as a bound.
    {
        check_cpx(CPXXlpopt(env.get(),lp.get()),env.get(),"root MQM CPXXlpopt");
        if(CPXXgetstat(env.get(),lp.get())!=CPX_STAT_OPTIMAL)throw std::runtime_error("Root LP not optimal");
        double before=0.0;check_cpx(CPXXgetobjval(env.get(),lp.get(),&before),env.get(),"root MQM obj");
        root_lp_base_=before;
        check_cpx(CPXXgetx(env.get(),lp.get(),point.data(),0,layout_.n_columns-1),env.get(),"root MQM point");
        const double* yptr=point.data()+layout_.y_begin;const double* zptr=point.data()+layout_.z_begin;
        std::vector<double> y(yptr,yptr+A),z(zptr,zptr+S);std::vector<CutRow> added;
        if(config_.forcing==ForcingMode::dynamic&&dynamic_added<forcing_cap){
            std::vector<std::pair<double,CutRow>> candidates;
            for(int a=0;a<A;++a)for(int k=0;k<K;++k){const double x=point[static_cast<std::size_t>(layout_.xbar_begin+a*K+k)];
                const double violation=x-dbar[static_cast<std::size_t>(k)]*y[static_cast<std::size_t>(a)];
                if(violation>0.05*dbar[static_cast<std::size_t>(k)])
                    candidates.emplace_back(violation,CutRow{{layout_.xbar_begin+a*K+k,a},{1.0,-dbar[static_cast<std::size_t>(k)]},0.0,'L',"forcing_dynamic"});
            }
            std::sort(candidates.begin(),candidates.end(),[](const auto& l,const auto& r){return l.first>r.first;});
            const std::size_t take=std::min(forcing_cap-dynamic_added,candidates.size());
            for(std::size_t i=0;i<take;++i)added.push_back(candidates[i].second);
            dynamic_added+=take;
        }else if(config_.forcing==ForcingMode::mincut&&mincut_added<200){
            for(int k=0;k<K&&mincut_added+added.size()<200;++k){
                const auto& flow=dinic_.solve(instance_.commodities[static_cast<std::size_t>(k)].origin,
                    instance_.commodities[static_cast<std::size_t>(k)].destination,y.data(),y.size());
                if(flow.max_flow<1.0-1e-4&&!flow.cut_arcs.empty()){
                    CutRow cut;cut.kind="forcing_mincut";cut.sense='G';cut.rhs=1.0;
                    for(int a:flow.cut_arcs){cut.indices.push_back(a);cut.values.push_back(1.0);}added.push_back(std::move(cut));
                }
            }
            mincut_added+=added.size();
        }
        if(!added.empty()){add_cuts(env.get(),lp.get(),added,false,nullptr);root_cuts_.insert(root_cuts_.end(),added.begin(),added.end());
            check_cpx(CPXXlpopt(env.get(),lp.get()),env.get(),"root forcing reopt");
            if(CPXXgetstat(env.get(),lp.get())!=CPX_STAT_OPTIMAL)throw std::runtime_error("Root LP not optimal");
            check_cpx(CPXXgetobjval(env.get(),lp.get(),&before),env.get(),"root forcing reopt obj");
            check_cpx(CPXXgetx(env.get(),lp.get(),point.data(),0,layout_.n_columns-1),env.get(),"root forcing reopt point");
        }
        const double* y2=point.data()+layout_.y_begin;const double* z2=point.data()+layout_.z_begin;
        std::vector<double> ynow(y2,y2+A),znow(z2,z2+S);std::vector<int> order(static_cast<std::size_t>(S));std::iota(order.begin(),order.end(),0);
        std::stable_sort(order.begin(),order.end(),[&](int l,int r){
            double pl=0.0,pr=0.0;for(int k=0;k<K;++k){pl+=instance_.d(l,k)*(1.0-znow[static_cast<std::size_t>(l)]);pr+=instance_.d(r,k)*(1.0-znow[static_cast<std::size_t>(r)]);}return pl>pr;
        });
        std::vector<CutRow> mqm;const int ncheck=std::min(3,S);
        for(int pos=0;pos<ncheck;++pos){const int s=order[static_cast<std::size_t>(pos)];const auto t=Clock::now();const FlowMisResult r=oracle.solve(ynow.data(),ynow.size(),s);
            counters_.flowmis_calls.fetch_add(1,std::memory_order_relaxed);counters_.total_flowmis_nanoseconds.fetch_add(static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-t).count()),std::memory_order_relaxed);
            if(!r.resolved){++counters_.unresolved;continue;}
            if(r.feasible)continue;
            const bool raw=config_.method==Method::luedtke_raw;const auto& gamma=raw?r.gamma_raw:r.gamma_metric;
            RayData ray=make_ray(instance_,r.pi,gamma,instance_.k_alpha,0);if(config_.ray_pool)ray_pool_.insert_ray(ray);
            std::vector<CutRow> cuts;separate_from_ray(ray,ynow.data(),ynow.size(),znow.data(),znow.size(),instance_.k_alpha,
                raw?false:config_.truncation,false,cuts);mqm.insert(mqm.end(),cuts.begin(),cuts.end());
        }
        if(!mqm.empty()){add_cuts(env.get(),lp.get(),mqm,false,nullptr);root_cuts_.insert(root_cuts_.end(),mqm.begin(),mqm.end());}
        check_cpx(CPXXlpopt(env.get(),lp.get()),env.get(),"root MQM reopt");
        if(CPXXgetstat(env.get(),lp.get())!=CPX_STAT_OPTIMAL)throw std::runtime_error("Root LP not optimal");
        double after=0.0;check_cpx(CPXXgetobjval(env.get(),lp.get(),&after),env.get(),"root MQM final obj");root_lp_final_=after;
    }
    if(!root_cuts_.empty()) {
        const CPXDIM first=root_cut_start;
        const CPXDIM last=first+static_cast<CPXDIM>(root_cuts_.size())-1;
        if(first<0||last>=CPXXgetnumrows(env.get(),lp.get()))
            throw std::runtime_error("Root MQM cut rows do not match the root LP row range");
        std::vector<double> slack(root_cuts_.size());
        check_cpx(CPXXgetslack(env.get(),lp.get(),slack.data(),first,last),env.get(),"root MQM cut slack selection");
        std::vector<CutRow> active;active.reserve(root_cuts_.size());
        for(std::size_t i=0;i<root_cuts_.size();++i)
            if(std::abs(slack[i])<=1e-2)active.push_back(std::move(root_cuts_[i]));
        root_cuts_.swap(active);
    }
    root_warm_s_=std::chrono::duration<double>(Clock::now()-start).count();
    counters_.forcing_rows_added.fetch_add(dynamic_added+mincut_added,std::memory_order_relaxed);
    counters_.mincut_cuts.fetch_add(mincut_added,std::memory_order_relaxed);
}

MasterSolver::CallbackWorker* MasterSolver::worker_for_thread(CallbackState& state,int thread_id) {
    if(thread_id<0||static_cast<std::size_t>(thread_id)>=kMaxCallbackThreads)
        throw std::runtime_error("CPLEX callback thread id is outside the fixed 64-slot worker table");
    const std::size_t index=static_cast<std::size_t>(thread_id);
    if(CallbackWorker* ready=state.worker_fast[index].load(std::memory_order_acquire))return ready;
    std::lock_guard<std::mutex> lock(state.worker_mutex);
    auto& worker=state.workers[index];
    if(!worker)worker=std::make_unique<CallbackWorker>(instance_);
    state.worker_fast[index].store(worker.get(),std::memory_order_release);
    return worker.get();
}

bool MasterSolver::abort_if_deadline(CPXCALLBACKCONTEXTptr context,CallbackState& state,
                                     int thread_id,const char* stage) {
    if(Clock::now()<state.deadline)return false;
    bool expected=false;
    if(state.deadline_abort_requested.compare_exchange_strong(expected,true,std::memory_order_acq_rel)) {
        {
            std::lock_guard<std::mutex> lock(error_mutex_);
            error_=std::string("wall-clock callback deadline reached at ")+stage;
        }
        trace_callback(thread_id,"deadline.abort");
        CPXXcallbackabort(context);
    }
    return true;
}

int CPXPUBLIC MasterSolver::generic_callback(CPXCALLBACKCONTEXTptr context,CPXLONG context_id,void* userhandle) {
    auto* state=static_cast<CallbackState*>(userhandle);
    if(state==nullptr||state->owner==nullptr){CPXXcallbackabort(context);return 0;}
    try{return state->owner->handle_callback(context,context_id,*state);}
    catch(const std::exception& ex){
        {std::lock_guard<std::mutex> lock(state->owner->error_mutex_);state->owner->error_=ex.what();}
        CPXXcallbackabort(context);return 0;
    }catch(...){
        {std::lock_guard<std::mutex> lock(state->owner->error_mutex_);state->owner->error_="unknown exception in generic callback";}
        CPXXcallbackabort(context);return 0;
    }
}

int MasterSolver::handle_callback(CPXCALLBACKCONTEXTptr context,CPXLONG context_id,CallbackState& state) {
    if((context_id&CPX_CALLBACKCONTEXT_THREAD_UP)!=0){
        CPXINT tid=0;check_cpx(CPXXcallbackgetinfoint(context,CPXCALLBACKINFO_THREADID,&tid),state.env,"THREAD_UP id");
        (void)worker_for_thread(state,static_cast<int>(tid));trace_callback(static_cast<int>(tid),"thread.up");return 0;
    }
    if((context_id&CPX_CALLBACKCONTEXT_THREAD_DOWN)!=0){
        CPXINT tid=0;check_cpx(CPXXcallbackgetinfoint(context,CPXCALLBACKINFO_THREADID,&tid),state.env,"THREAD_DOWN id");
        if(tid<0||static_cast<std::size_t>(tid)>=kMaxCallbackThreads)
            throw std::runtime_error("CPLEX THREAD_DOWN id is outside the fixed 64-slot worker table");
        const std::size_t index=static_cast<std::size_t>(tid);
        state.worker_fast[index].store(nullptr,std::memory_order_release);
        {std::lock_guard<std::mutex> lock(state.worker_mutex);state.workers[index].reset();}
        trace_callback(static_cast<int>(tid),"thread.down");return 0;
    }
    const auto started=Clock::now();CPXINT tid=0;
    check_cpx(CPXXcallbackgetinfoint(context,CPXCALLBACKINFO_THREADID,&tid),state.env,"callback thread id");
    if(abort_if_deadline(context,state,static_cast<int>(tid),"callback entry"))return 0;
    CallbackWorker* worker=worker_for_thread(state,static_cast<int>(tid));
    if((context_id&CPX_CALLBACKCONTEXT_CANDIDATE)!=0){
        trace_callback(static_cast<int>(tid),"candidate.begin");
        (void)candidate_separation(context,state,worker->oracle,static_cast<int>(tid));
        trace_callback(static_cast<int>(tid),"candidate.end");
    } else if((context_id&CPX_CALLBACKCONTEXT_RELAXATION)!=0&&state.use_relaxation){
        trace_callback(static_cast<int>(tid),"relaxation.begin");
        (void)relaxation_separation(context,state,worker->oracle,static_cast<int>(tid));
        trace_callback(static_cast<int>(tid),"relaxation.end");
    }
    counters_.callback_nanoseconds.fetch_add(static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-started).count()),std::memory_order_relaxed);
    return 0;
}

bool MasterSolver::check_graph_connectivity(CPXCALLBACKCONTEXTptr context,CallbackState& state,
                                            const double* y,bool reject_candidate,int thread_id) {
    const std::size_t n_nodes=static_cast<std::size_t>(instance_.n_nodes);
    std::vector<unsigned char> reachable(n_nodes,0);
    std::vector<int> stack;stack.reserve(n_nodes);
    trace_callback(thread_id,"integer_bfs.begin");
    for(std::size_t source_slot=0;source_slot<instance_.unique_sources.size();++source_slot) {
        if(abort_if_deadline(context,state,thread_id,"integer connectivity BFS"))return true;
        std::fill(reachable.begin(),reachable.end(),0);stack.clear();
        const int source=instance_.unique_sources[source_slot];
        reachable[static_cast<std::size_t>(source)]=1;stack.push_back(source);
        while(!stack.empty()) {
            const int node=stack.back();stack.pop_back();
            const int begin=instance_.out_offsets[static_cast<std::size_t>(node)];
            const int end=instance_.out_offsets[static_cast<std::size_t>(node+1)];
            for(int position=begin;position<end;++position) {
                const int arc_id=instance_.out_arcs[static_cast<std::size_t>(position)];
                if(y[static_cast<std::size_t>(arc_id)]<=0.5)continue;
                const int next=instance_.arcs[static_cast<std::size_t>(arc_id)].to;
                if(reachable[static_cast<std::size_t>(next)]==0) {
                    reachable[static_cast<std::size_t>(next)]=1;stack.push_back(next);
                }
            }
        }
        bool has_unreachable_destination=false;
        for(std::size_t k=0;k<instance_.commodities.size();++k) {
            if(static_cast<std::size_t>(instance_.commodity_source_slot[k])==source_slot&&
               reachable[static_cast<std::size_t>(instance_.commodities[k].destination)]==0) {
                has_unreachable_destination=true;break;
            }
        }
        if(!has_unreachable_destination)continue;
        CutRow cut;cut.kind="connectivity_bfs";cut.sense='G';cut.rhs=1.0;
        for(std::size_t a=0;a<instance_.arcs.size();++a) {
            const Arc& arc=instance_.arcs[a];
            if(reachable[static_cast<std::size_t>(arc.from)]!=0&&reachable[static_cast<std::size_t>(arc.to)]==0) {
                cut.indices.push_back(static_cast<int>(a));cut.values.push_back(1.0);
            }
        }
        if(cut.indices.empty())throw std::runtime_error("Disconnected commodity has no outgoing graph boundary");
        trace_callback(thread_id,"integer_bfs.cut",static_cast<int>(cut.indices.size()));
        counters_.mincut_cuts.fetch_add(1,std::memory_order_relaxed);
        RowMatrix matrix;matrix.add(cut);
        if(reject_candidate)matrix.reject(state.env,context);else matrix.user_cuts(state.env,context);
        return true;
    }
    trace_callback(thread_id,"integer_bfs.end");
    return false;
}

bool MasterSolver::process_ray(CPXCALLBACKCONTEXTptr context,CallbackState& state,const RayData& ray,
    int scenario,const double* y,const double* z,bool candidate,const double* original) {
    std::vector<CutRow> cuts;separate_from_ray(ray,y,instance_.arcs.size(),z,instance_.n_scenarios,instance_.k_alpha,
                                               state.use_truncation,candidate,cuts,nullptr,state.use_prefix_lifting,config_.two_term);
    if(cuts.empty()){
        const double gamma=ray.gamma_all[static_cast<std::size_t>(scenario)];CutRow cut;cut.kind="metric_single_fallback";cut.sense='G';cut.rhs=gamma;
        for(std::size_t a=0;a<ray.beta.size();++a){const double coef=state.use_truncation?std::min(ray.beta[a],gamma):ray.beta[a];
            if(coef>0.0){cut.indices.push_back(static_cast<int>(a));cut.values.push_back(coef);}}
        cut.indices.push_back(static_cast<int>(ray.beta.size()+static_cast<std::size_t>(scenario)));cut.values.push_back(gamma);
        const double tolerance=candidate?1e-5:config_.relax_violation_tolerance;
        if(cut_violation(cut,y,ray.beta.size(),z,ray.gamma_all.size())>
           tolerance*(1.0+std::abs(cut.rhs)))cuts.push_back(std::move(cut));
    }
    if(candidate)filter_weak_relaxation_cuts(cuts,original,ray.beta.size(),
        original+state.z_begin,ray.gamma_all.size(),1e-5);
    if(!candidate)filter_weak_relaxation_cuts(cuts,y,ray.beta.size(),z,ray.gamma_all.size(),
                                               config_.relax_violation_tolerance);
    if(cuts.empty())return false;
    for(const CutRow& cut:cuts){if(cut.kind=="quantile")counters_.mqm_q_cuts.fetch_add(1,std::memory_order_relaxed);
        else if(cut.kind=="mixing")counters_.mqm_mix_cuts.fetch_add(1,std::memory_order_relaxed);else if(cut.kind=="compressed")counters_.compressed_cuts.fetch_add(1,std::memory_order_relaxed);}
    RowMatrix matrix;for(const auto& cut:cuts)matrix.add(cut);
    if(candidate)matrix.reject(state.env,context);else matrix.user_cuts(state.env,context);
    return true;
}

bool MasterSolver::candidate_separation(CPXCALLBACKCONTEXTptr context,CallbackState& state,
                                       FlowMISOracle& oracle,int thread_id) {
    std::vector<double> point(static_cast<std::size_t>(state.n_columns));double obj=0.0;
    check_cpx(CPXXcallbackgetcandidatepoint(context,point.data(),0,state.n_columns-1,&obj),state.env,"get candidate point");
    const int A=static_cast<int>(instance_.arcs.size()),S=instance_.n_scenarios;
    std::vector<double> y_fixed(static_cast<std::size_t>(A)),z_fixed(static_cast<std::size_t>(S));
    for(int a=0;a<A;++a)y_fixed[static_cast<std::size_t>(a)]=std::clamp(std::round(point[static_cast<std::size_t>(state.y_begin+a)]),0.0,1.0);
    for(int s=0;s<S;++s)z_fixed[static_cast<std::size_t>(s)]=std::clamp(std::round(point[static_cast<std::size_t>(state.z_begin+s)]),0.0,1.0);
    const double* y=y_fixed.data();const double* z=z_fixed.data();
    if(std::accumulate(z_fixed.begin(),z_fixed.end(),0.0)>instance_.k_alpha)
        throw std::runtime_error("Rounded candidate violates scenario budget");
    for(int j=0;j<A+S;++j) {
        const double v=point[static_cast<std::size_t>(j)];
        if(!std::isfinite(v)||std::abs(v-(j<A?y[j]:z[j-A]))>1e-6)
            throw std::runtime_error("Nonintegral callback point");
    }
    if(abort_if_deadline(context,state,thread_id,"candidate point preparation"))return true;
    if(state.use_ray_pool){std::vector<CutRow> cuts;SeparationStats stat;
        trace_callback(thread_id,"candidate.ray_pool.begin");
        if(ray_pool_.screen_and_separate(y,static_cast<std::size_t>(A),z,static_cast<std::size_t>(S),instance_.k_alpha,
                                         state.use_truncation,true,cuts,&stat,state.use_prefix_lifting)){
            filter_weak_relaxation_cuts(cuts,point.data(),A,point.data()+A,S,1e-5);
            if(!cuts.empty()){
                trace_callback(thread_id,"candidate.ray_pool.cut",static_cast<int>(cuts.size()));
                ++counters_.ray_pool_hits;
                RowMatrix rows;
                for(const auto& cut:cuts) {
                    rows.add(cut);
                    if(cut.kind=="quantile")++counters_.mqm_q_cuts;
                    if(cut.kind=="mixing")++counters_.mqm_mix_cuts;
                }
                rows.reject(state.env,context);return true;
            }
        }
        trace_callback(thread_id,"candidate.ray_pool.done");
    }
    if(abort_if_deadline(context,state,thread_id,"candidate ray-pool scan"))return true;
    if(state.use_node_cuts&&check_graph_connectivity(context,state,y,true,thread_id))return true;
    std::vector<int> active;
    for(int s=0;s<S;++s)if(z[s]<0.5)active.push_back(s);
    std::stable_sort(active.begin(),active.end(),[&](int lhs,int rhs){return instance_.scenario_total_demand[static_cast<std::size_t>(lhs)]>instance_.scenario_total_demand[static_cast<std::size_t>(rhs)];});
    trace_callback(thread_id,"candidate.scenarios.begin",static_cast<int>(active.size()));
    RowMatrix pending;
    // Once infeasibility is certified, a quality filter may change the cut,
    // but must never allow this candidate through.
    const auto exclude_design=[&](int s) {
        CutRow row;row.rhs=1.0;row.kind="capacity_monotonicity";
        for(int a=0;a<A;++a)if(y[a]==0.0) {
            row.indices.push_back(a);row.values.push_back(1.0);
        }
        row.indices.push_back(A+s);row.values.push_back(1.0);
        if(!(cut_violation(row,point.data(),A,point.data()+A,S)>0.5))
            throw std::runtime_error("Fallback does not separate original point");
        pending.add(row);++counters_.fallback_cuts;
    };
    for(const int s:active){
        if(abort_if_deadline(context,state,thread_id,"candidate scenario scan"))return true;
        const auto now=Clock::now();
        const double remain=std::max(0.01,std::chrono::duration<double>(state.deadline-now).count());
        trace_callback(thread_id,"candidate.flowmis.begin",s);
        const auto t=Clock::now();const FlowMisResult r=oracle.solve(y,static_cast<std::size_t>(A),s,remain,config_.method==Method::wouda24);
        trace_callback(thread_id,"candidate.flowmis.end",s);
        counters_.flowmis_calls.fetch_add(1,std::memory_order_relaxed);counters_.total_flowmis_nanoseconds.fetch_add(static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-t).count()),std::memory_order_relaxed);
        if(!r.resolved) {
            ++counters_.unresolved;
            if(!pending.rhs.empty()){pending.reject(state.env,context);return true;}
            throw std::runtime_error("FlowMIS unresolved at candidate, scenario "+std::to_string(s)+
                                     ", tau="+std::to_string(r.tau));
        }
        if(r.feasible)continue;
        if(config_.method==Method::wouda24) {
            const double gamma=r.gamma_metric[s];
            CutRow cut;cut.kind="wouda_metric";cut.rhs=gamma;
            for(int a=0;a<A;++a)if(r.beta[a]>0.0) {
                cut.indices.push_back(a);cut.values.push_back(r.beta[a]);
            }
            cut.indices.push_back(A+s);cut.values.push_back(gamma);
            const double tol=1e-5*(1.0+gamma);
            if(cut_violation(cut,y,A,z,S)>tol &&
               cut_violation(cut,point.data(),A,point.data()+A,S)>tol) {
                pending.add(cut);++counters_.scenario_cuts;
            } else exclude_design(s);
            if(config_.batch_cuts)continue;
        } else {
            ++counters_.rays;
            for(int j=0;j<S;++j)if(r.gamma_metric[j]-r.gamma_raw[j]>1e-8*(1+r.gamma_metric[j])) {
                ++counters_.metric_stronger;break;
            }
            const bool raw=config_.method==Method::luedtke_raw;
            const auto& gamma=raw?r.gamma_raw:r.gamma_metric;
            RayData ray=make_ray(instance_,r.pi,gamma,instance_.k_alpha,0);
            if(state.use_ray_pool)ray_pool_.insert_ray(ray);
            if(process_ray(context,state,ray,s,y,z,true,point.data()))return true;
            exclude_design(s);
        }
        pending.reject(state.env,context);return true;
    }
    if(!pending.rhs.empty()){pending.reject(state.env,context);return true;}
    return false;
}

bool MasterSolver::relaxation_separation(CPXCALLBACKCONTEXTptr context,CallbackState& state,
                                         FlowMISOracle& oracle,int thread_id) {
    CPXINT depth=0;check_cpx(CPXXcallbackgetinfoint(context,CPXCALLBACKINFO_NODEDEPTH,&depth),state.env,"get relaxation depth");
    if(depth>state.relax_depth)return false;
    if(abort_if_deadline(context,state,thread_id,"relaxation entry"))return true;
    CPXLONG uid=0;check_cpx(CPXXcallbackgetinfolong(context,CPXCALLBACKINFO_NODEUID,&uid),state.env,"get relaxation node uid");
    {std::lock_guard<std::mutex> lock(state.seen_node_mutex);if(!state.separated_nodes.insert(uid).second)return false;}
    std::vector<double> point(static_cast<std::size_t>(state.n_columns));double obj=0.0;
    check_cpx(CPXXcallbackgetrelaxationpoint(context,point.data(),0,state.n_columns-1,&obj),state.env,"get relaxation point");
    const int A=static_cast<int>(instance_.arcs.size()),S=instance_.n_scenarios;
    std::vector<double> y_clamped(static_cast<std::size_t>(A)),z_clamped(static_cast<std::size_t>(S));
    for(int a=0;a<A;++a)y_clamped[static_cast<std::size_t>(a)]=std::clamp(point[static_cast<std::size_t>(state.y_begin+a)],0.0,1.0);
    for(int s=0;s<S;++s)z_clamped[static_cast<std::size_t>(s)]=std::clamp(point[static_cast<std::size_t>(state.z_begin+s)],0.0,1.0);
    const double* y=y_clamped.data();const double* z=z_clamped.data();
    if(abort_if_deadline(context,state,thread_id,"relaxation point preparation"))return true;
    if(state.use_ray_pool){std::vector<CutRow> cuts;SeparationStats stat;
        trace_callback(thread_id,"relaxation.ray_pool.begin");
        (void)ray_pool_.screen_and_separate(y,static_cast<std::size_t>(A),z,static_cast<std::size_t>(S),instance_.k_alpha,
                                            state.use_truncation,false,cuts,&stat);
        trace_callback(thread_id,"relaxation.ray_pool.done",static_cast<int>(cuts.size()));
        if(abort_if_deadline(context,state,thread_id,"relaxation ray-pool scan"))return true;
        filter_weak_relaxation_cuts(cuts,y,static_cast<std::size_t>(A),z,static_cast<std::size_t>(S),
                                    config_.relax_violation_tolerance);
        if(!cuts.empty()){
            stat=SeparationStats{};
            for(const CutRow& cut:cuts){
                if(cut.kind=="quantile")++stat.quantile_cuts;
                else if(cut.kind=="mixing")++stat.mixing_cuts;
                else if(cut.kind=="compressed")++stat.compressed_cuts;
            }
            counters_.ray_pool_hits.fetch_add(1,std::memory_order_relaxed);counters_.mqm_q_cuts.fetch_add(stat.quantile_cuts,std::memory_order_relaxed);
            counters_.mqm_mix_cuts.fetch_add(stat.mixing_cuts,std::memory_order_relaxed);counters_.compressed_cuts.fetch_add(stat.compressed_cuts,std::memory_order_relaxed);
            add_cuts(state.env,state.lp,cuts,true,context);return true;
        }
    }
    int scenario=0;double pressure=-1.0;
    for(int s=0;s<S;++s){
        if((s&15)==0&&abort_if_deadline(context,state,thread_id,"relaxation scenario scan"))return true;
        double p=0.0;for(std::size_t k=0;k<instance_.commodities.size();++k)p+=instance_.d(s,static_cast<int>(k))*(1.0-z[s]);
        if(p>pressure){pressure=p;scenario=s;}}
    if(abort_if_deadline(context,state,thread_id,"relaxation FlowMIS"))return true;
    const auto now=Clock::now();
    const double remain=std::chrono::duration<double>(state.deadline-now).count();
    trace_callback(thread_id,"relaxation.flowmis.begin",scenario);
    const auto t=Clock::now();const FlowMisResult r=oracle.solve(y,static_cast<std::size_t>(A),scenario,remain);
    trace_callback(thread_id,"relaxation.flowmis.end",scenario);
    counters_.flowmis_calls.fetch_add(1,std::memory_order_relaxed);counters_.total_flowmis_nanoseconds.fetch_add(static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-t).count()),std::memory_order_relaxed);
    if(!r.resolved){++counters_.unresolved;return false;}
    if(r.feasible)return false;
    const bool raw=config_.method==Method::luedtke_raw;const auto& gamma=raw?r.gamma_raw:r.gamma_metric;
    RayData ray=make_ray(instance_,r.pi,gamma,instance_.k_alpha,0);if(state.use_ray_pool)ray_pool_.insert_ray(ray);
    return process_ray(context,state,ray,scenario,y,z,false);
}

SolveResult MasterSolver::solve() {
    const auto start=Clock::now();root_cuts_.clear();error_.clear();
    counters_.flowmis_calls.store(0);counters_.ray_pool_hits.store(0);counters_.mincut_cuts.store(0);
    counters_.forcing_rows_added.store(0);counters_.mqm_q_cuts.store(0);counters_.mqm_mix_cuts.store(0);
    counters_.compressed_cuts.store(0);counters_.callback_nanoseconds.store(0);counters_.total_flowmis_nanoseconds.store(0);
    counters_.fallback_cuts=0;counters_.unresolved=0;counters_.scenario_cuts=0;
    counters_.rays=0;counters_.metric_stronger=0;
    const auto tolerances=[&](CplexEnv& env){
        check_cpx(CPXXsetdblparam(env.get(),CPXPARAM_MIP_Tolerances_Integrality,1e-9),
                  env.get(),"integrality tolerance");
        if(config_.strict_gap) {
            check_cpx(CPXXsetdblparam(env.get(),CPXPARAM_MIP_Tolerances_MIPGap,0.0),env.get(),"relative gap");
            check_cpx(CPXXsetdblparam(env.get(),CPXPARAM_MIP_Tolerances_AbsMIPGap,0.0),env.get(),"absolute gap");
        }
    };
    const auto capture_final_solution=[&](SolveResult& result,CplexEnv& env,CplexProblem& problem){
        result.cplex_version=CPXXversion(env.get());
        result.status_code=CPXXgetstat(env.get(),problem.get());
        check_cpx(CPXXgetintparam(env.get(),CPXPARAM_Preprocessing_Reduce,&result.reduce),env.get(),"read Reduce");
        result.fallback_cuts=counters_.fallback_cuts.load();
        result.unresolved=counters_.unresolved.load();
        result.scenario_cuts=counters_.scenario_cuts.load();
        result.rays=counters_.rays.load();result.metric_stronger=counters_.metric_stronger.load();
        result.warm_rounds=(is_full_method(config_.method)&&config_.root_mqm_warmup)?1:0;
        result.warm_retained=static_cast<int>(root_cuts_.size());
        if(result.status_code==CPXMIP_OPTIMAL_INFEAS)result.error="Unscaled MIP infeasibility";
        if(!result.has_incumbent)return;
        const int n_arcs=static_cast<int>(instance_.arcs.size());
        const int n_scenarios=instance_.n_scenarios;
        result.solution_y.resize(static_cast<std::size_t>(n_arcs));
        result.solution_z.resize(static_cast<std::size_t>(n_scenarios));
        check_cpx(CPXXgetx(env.get(),problem.get(),result.solution_y.data(),layout_.y_begin,
                           layout_.y_begin+n_arcs-1),env.get(),"read post-solve y solution");
        check_cpx(CPXXgetx(env.get(),problem.get(),result.solution_z.data(),layout_.z_begin,
                           layout_.z_begin+n_scenarios-1),env.get(),"read post-solve z solution");
        int used=0;
        double cost=0;
        const auto rounded=[](double v){
            if(!std::isfinite(v)||v < -1e-6||v > 1+1e-6||std::abs(v-std::round(v))>1e-6)
                throw std::runtime_error("Invalid final binary decision");
            return static_cast<int>(std::round(v));
        };
        for(int a=0;a<n_arcs;++a)cost+=instance_.arcs[a].fixed_cost*rounded(result.solution_y[a]);
        for(double z:result.solution_z)used+=rounded(z);
        if(used>instance_.k_alpha || std::abs(cost-result.incumbent)>1e-5+1e-9*std::abs(cost))
            result.error="Invalid rounded design cost or budget";
    };
    if(config_.method==Method::def_benders||config_.method==Method::def){
        CplexEnv env;CplexProblem problem(env,"jcc_def_benders");
        build_deterministic_equivalent(env,problem,layout_);
        check_cpx(CPXXsetintparam(env.get(),CPXPARAM_Threads,config_.threads),env.get(),
                  "CPXXsetintparam(def_benders Threads)");
        check_cpx(CPXXsetintparam(env.get(),CPXPARAM_Parallel,CPX_PARALLEL_DETERMINISTIC),env.get(),
                  "CPXXsetintparam(def_benders Parallel)");
        check_cpx(CPXXsetdblparam(env.get(),CPXPARAM_WorkMem,4096.0),env.get(),
                  "CPXXsetdblparam(def_benders WorkMem)");
        check_cpx(CPXXsetdblparam(env.get(),CPXPARAM_MIP_Limits_TreeMemory,12000.0),env.get(),
                  "CPXXsetdblparam(def_benders TreeMemory)");
        check_cpx(CPXXsetdblparam(env.get(),CPXPARAM_MIP_Tolerances_MIPGap,1e-4),env.get(),
                  "CPXXsetdblparam(def_benders MIPGap)");
        check_cpx(CPXXsetdblparam(env.get(),CPXPARAM_MIP_Tolerances_AbsMIPGap,1e-6),env.get(),
                  "CPXXsetdblparam(def_benders AbsMIPGap)");
        tolerances(env);
        if(config_.method==Method::def_benders)check_cpx(CPXXsetintparam(env.get(),CPXPARAM_Benders_Strategy,CPX_BENDERSSTRATEGY_FULL),env.get(),
                  "CPXXsetintparam(def_benders BendersStrategy)");
        if(config_.numerical_emphasis)
            check_cpx(CPXXsetintparam(env.get(),CPXPARAM_Emphasis_Numerical,1),env.get(),
                      "CPXXsetintparam(def_benders NumericalEmphasis)");
        const double build_elapsed=std::chrono::duration<double>(Clock::now()-start).count();
        check_cpx(CPXXsetdblparam(env.get(),CPXPARAM_TimeLimit,
                  std::max(0.05,config_.time_limit_s-build_elapsed-1.0)),env.get(),
                  "CPXXsetdblparam(def_benders TimeLimit)");
        const auto bc=Clock::now();
        check_cpx(CPXXmipopt(env.get(),problem.get()),env.get(),"def_benders CPXXmipopt");
        const int stat=CPXXgetstat(env.get(),problem.get());
        SolveResult result;result.instance=instance_.name;result.method=to_string(config_.method);
        result.forcing_mode=to_string(config_.forcing);
        result.bc_time_s=std::chrono::duration<double>(Clock::now()-bc).count();
        result.total_time_s=std::chrono::duration<double>(Clock::now()-start).count();
        result.status=status_label(env.get(),problem.get());
        result.best_bound=get_best_bound(env.get(),problem.get());
        result.bc_nodes=static_cast<std::uint64_t>(std::max<CPXLONG>(0,CPXXgetnodecnt(env.get(),problem.get())));
        result.has_incumbent=has_mip_incumbent_status(stat);
        if(result.has_incumbent){bool has=false;result.incumbent=get_objective(env.get(),problem.get(),has);result.has_incumbent=has;}
        measure_open_arcs(result,env.get(),problem.get(),static_cast<int>(instance_.arcs.size()));
        if(result.has_incumbent)
            result.gap_pct=100.0*std::max(0.0,result.incumbent-result.best_bound)/
                           std::max(1.0,std::abs(result.incumbent));
        capture_final_solution(result,env,problem);
        if(!result.error.empty())result.status="uncertified";
        return result;
    }
    const bool full=is_full_method(config_.method);
    if(full&&config_.root_mqm_warmup)root_mqm_warmup();
    else {
        CplexEnv root_env;root_lp_base_=solve_root_lp(root_env,{},std::min(20.0,config_.time_limit_s));root_lp_final_=root_lp_base_;root_warm_s_=0.0;
    }
    if(config_.root_only){
        SolveResult result;result.instance=instance_.name;result.method=to_string(config_.method);
        CplexEnv info;
        result.cplex_version=CPXXversion(info.get());
        result.status="root_lp_only";result.root_lp_base=root_lp_base_;result.root_lp_final=root_lp_final_;
        result.total_time_s=std::chrono::duration<double>(Clock::now()-start).count();
        return result;
    }
    CplexEnv env;CplexProblem problem(env,"jcc_master");build_master(env,problem,true,true,layout_);
    if(!root_cuts_.empty()){RowMatrix rows;for(const auto& cut:root_cuts_)rows.add(cut);rows.flush(env,problem);}
    set_cplex_common_mip(env,config_.time_limit_s,config_.threads,config_.threads>1);
    tolerances(env);
    CallbackState callback;callback.owner=this;callback.env=env.get();callback.lp=problem.get();
    callback.y_begin=layout_.y_begin;callback.z_begin=layout_.z_begin;callback.xbar_begin=layout_.xbar_begin;callback.n_columns=layout_.n_columns;
    callback.use_truncation=config_.method==Method::luedtke_raw?false:config_.truncation;
    callback.use_ray_pool=config_.ray_pool&&full;
    callback.use_node_cuts=config_.node_cuts&&full;
    callback.use_relaxation=full&&config_.relax_depth>=0;callback.relax_depth=config_.relax_depth;
    callback.use_prefix_lifting=config_.prefix_lifting;
    callback.deadline=start+std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(config_.time_limit_s));
    CPXLONG mask=CPX_CALLBACKCONTEXT_CANDIDATE|CPX_CALLBACKCONTEXT_THREAD_UP|CPX_CALLBACKCONTEXT_THREAD_DOWN;
    if(callback.use_relaxation)mask|=CPX_CALLBACKCONTEXT_RELAXATION;
    check_cpx(CPXXcallbacksetfunc(env.get(),problem.get(),mask,&MasterSolver::generic_callback,&callback),env.get(),"register CPLEX generic callback");
    const double elapsed=std::chrono::duration<double>(Clock::now()-start).count();
    check_cpx(CPXXsetdblparam(env.get(),CPXPARAM_TimeLimit,std::max(0.05,config_.time_limit_s-elapsed-1.0)),env.get(),"master MIP timelimit");
    const auto bc=Clock::now();check_cpx(CPXXmipopt(env.get(),problem.get()),env.get(),"master CPXXmipopt");
    const int stat=CPXXgetstat(env.get(),problem.get());SolveResult result;
    result.instance=instance_.name;result.method=to_string(config_.method);result.forcing_mode=to_string(config_.forcing);
    result.root_lp_base=root_lp_base_;result.root_lp_final=root_lp_final_;result.root_warm_s=root_warm_s_;
    result.bc_time_s=std::chrono::duration<double>(Clock::now()-bc).count();result.total_time_s=std::chrono::duration<double>(Clock::now()-start).count();
    result.status=status_label(env.get(),problem.get());result.best_bound=get_best_bound(env.get(),problem.get());
    result.bc_nodes=static_cast<std::uint64_t>(std::max<CPXLONG>(0,CPXXgetnodecnt(env.get(),problem.get())));
    result.has_incumbent=has_mip_incumbent_status(stat);
    if(result.has_incumbent){bool has=false;result.incumbent=get_objective(env.get(),problem.get(),has);result.has_incumbent=has;}
    measure_open_arcs(result,env.get(),problem.get(),static_cast<int>(instance_.arcs.size()));
    capture_final_solution(result,env,problem);
    if(result.has_incumbent)result.gap_pct=100.0*std::max(0.0,result.incumbent-result.best_bound)/std::max(1.0,std::abs(result.incumbent));
    result.flowmis_lp_calls=counters_.flowmis_calls.load();result.ray_pool_hits=counters_.ray_pool_hits.load();result.mincut_cuts=counters_.mincut_cuts.load();
    result.forcing_rows_added=counters_.forcing_rows_added.load();result.mqm_q_cuts=counters_.mqm_q_cuts.load();result.mqm_mix_cuts=counters_.mqm_mix_cuts.load();
    result.avg_flowmis_lp_ms=result.flowmis_lp_calls>0?static_cast<double>(counters_.total_flowmis_nanoseconds.load())/1e6/static_cast<double>(result.flowmis_lp_calls):0.0;
    {std::lock_guard<std::mutex> lock(error_mutex_);
        if(!error_.empty()){result.error=error_;result.status="callback_aborted";}}
    if(!result.error.empty())result.status="uncertified";
    return result;
}

}  // namespace jcc

