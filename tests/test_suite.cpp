#include "jcc/affinity.hpp"
#include "jcc/master_solver.hpp"
#include "jcc/flowmis_oracle.hpp"
#include "jcc/graph_algs.hpp"
#include "jcc/instance.hpp"
#include "jcc/mqm_separator.hpp"
#include "jcc/ray_pool.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

// Keep the suite source revision in sync with the time-limited FlowMIS oracle signature.

#ifndef JCC_DATA_DIR
#define JCC_DATA_DIR "data_jcc"
#endif

namespace {
using namespace jcc;

void require(bool condition,const std::string& message){if(!condition)throw std::runtime_error(message);}

Instance make_graph(int n,const std::vector<std::pair<int,int>>& endpoints,
                    const std::vector<Commodity>& commodities) {
    Instance x;x.name="unit";x.n_nodes=n;x.alpha=.1;x.seed=42;x.n_scenarios=1;
    for(const auto& [a,b]:endpoints)x.arcs.push_back({a,b,1.0,1.0});
    x.commodities=commodities;x.probabilities={1.0};x.demand.resize(commodities.size());
    for(std::size_t k=0;k<commodities.size();++k)x.demand[k]=commodities[k].base_demand;
    x.validate_and_build_indices();return x;
}

void test_dijkstra_exact(){
    std::mt19937_64 rng(9123);std::uniform_real_distribution<double> weight(0.0,10.0);
    std::vector<std::pair<int,int>> endpoints;
    constexpr int n=8;
    for(int i=0;i<n;++i)endpoints.emplace_back(i,(i+1)%n);
    for(int i=0;i<n;++i)for(int j=0;j<n;++j)if(i!=j&&((i*17+j*13)%5==0))endpoints.emplace_back(i,j);
    std::vector<Commodity> commodities{{0,5,1.0},{0,7,1.0},{2,6,1.0},{4,1,1.0},{4,7,1.0}};
    Instance instance=make_graph(n,endpoints,commodities);
    std::vector<double> w(instance.arcs.size());for(double& value:w)value=weight(rng);
    MultiOriginDijkstra dijkstra(instance);const auto& got=dijkstra.run(w);
    std::vector<double> dist(static_cast<std::size_t>(n*n),std::numeric_limits<double>::infinity());
    for(int i=0;i<n;++i)dist[static_cast<std::size_t>(i*n+i)]=0.0;
    for(std::size_t a=0;a<instance.arcs.size();++a){const auto& arc=instance.arcs[a];
        double& cell=dist[static_cast<std::size_t>(arc.from*n+arc.to)];cell=std::min(cell,w[a]);}
    for(int k=0;k<n;++k)for(int i=0;i<n;++i)for(int j=0;j<n;++j){
        const double via=dist[static_cast<std::size_t>(i*n+k)]+dist[static_cast<std::size_t>(k*n+j)];
        auto& current=dist[static_cast<std::size_t>(i*n+j)];if(via<current)current=via;
    }
    for(std::size_t k=0;k<commodities.size();++k){
        const double exact=dist[static_cast<std::size_t>(commodities[k].origin*n+commodities[k].destination)];
        require(std::abs(got[k]-exact)<1e-12,"multi-origin Dijkstra disagrees with Floyd-Warshall");
    }
}

void test_dinic_mincut(){
    Instance instance=make_graph(4,{{0,1},{0,2},{1,3},{2,3},{1,2}},{{0,3,1.0}});
    std::vector<double> caps{1.0,1.0,1.0,1.0,.5};DinicMaxFlow dinic(instance);
    const auto& result=dinic.solve(0,3,caps.data(),caps.size());
    require(std::abs(result.max_flow-2.0)<1e-12,"Dinic max flow is not 2");
    double cut_capacity=0.0;bool separates=false;
    for(int a:result.cut_arcs){const jcc::Arc& e=instance.arcs[static_cast<std::size_t>(a)];
        cut_capacity+=caps[static_cast<std::size_t>(a)];
        if(result.reachable[static_cast<std::size_t>(e.from)]!=0&&result.reachable[static_cast<std::size_t>(e.to)]==0)separates=true;
    }
    require(separates,"Dinic returned no source-sink separating cut");
    require(std::abs(cut_capacity-result.max_flow)<1e-12,"Dinic min-cut capacity differs from max-flow");
}

void test_dinic_tiny_capacity_4thread_guard(){
    Instance instance=make_graph(4,{{0,1},{0,2},{1,3},{2,3},{1,2},{0,3}},{{0,3,1.0}});
    Instance tiny_instance=make_graph(2,{{0,1}},{{0,1,1.0}});
    std::atomic<std::uint64_t> errors{0};std::vector<std::thread> workers;workers.reserve(4);
    for(int tid=0;tid<4;++tid)workers.emplace_back([&,tid]{
        (void)tid;
        DinicMaxFlow dinic(instance);DinicMaxFlow tiny_dinic(tiny_instance);
        const std::vector<double> capacities{1.0,1.0,1.0,1.0,.5,1e-13};
        const std::vector<double> tiny_capacity{1e-13};
        for(int iteration=0;iteration<1000;++iteration){
            const MinCutResult& result=dinic.solve(0,3,capacities.data(),capacities.size());
            const MinCutResult& tiny=tiny_dinic.solve(0,1,tiny_capacity.data(),tiny_capacity.size());
            double cut_capacity=0.0,tiny_cut_capacity=0.0;
            for(int arc_id:result.cut_arcs)cut_capacity+=capacities[static_cast<std::size_t>(arc_id)];
            for(int arc_id:tiny.cut_arcs)tiny_cut_capacity+=tiny_capacity[static_cast<std::size_t>(arc_id)];
            if(std::abs(result.max_flow-2.0)>1e-9||std::abs(cut_capacity-result.max_flow)>1e-9||
               tiny.cut_arcs.size()!=1U||tiny_cut_capacity>1e-12||std::abs(tiny.max_flow)>1e-12)
                errors.fetch_add(1,std::memory_order_relaxed);
        }
    });
    for(auto& worker:workers)worker.join();
    require(errors.load()==0,"Dinic tiny-capacity or 4-thread repetition guard failed");
}

void test_flowmis_duality_and_metric_dominance(){
    Instance instance=Instance::load_from_file(std::filesystem::path(JCC_DATA_DIR)/"r04_7_S32.jcc");
    FlowMISOracle oracle(instance);std::vector<double> y(instance.arcs.size(),0.0);
    const FlowMisResult result=oracle.solve(y.data(),y.size(),0);
    require(result.resolved&&!result.feasible&&result.tau>1e-6,"closed network should be FlowMIS-infeasible");
    double beta_y=0.0;for(std::size_t a=0;a<y.size();++a)beta_y+=result.beta[a]*y[a];
    require(std::abs(result.gamma_raw[0]-beta_y-result.tau)<=1e-4*(1.0+result.tau),"FlowMIS raw strong-duality check failed");
    for(std::size_t s=0;s<result.gamma_raw.size();++s)
        require(result.gamma_metric[s]>=result.gamma_raw[s]-1e-6*(1.0+std::abs(result.gamma_raw[s])),"metric gamma is below raw gamma");
}

double brute_mixing_violation(const RayData& ray,const std::vector<double>& y,const std::vector<double>& z,int k_alpha){
    const int q=k_alpha;double best=0.0;const std::uint64_t count=std::uint64_t{1}<<q;
    double beta_y=0.0;for(std::size_t a=0;a<ray.beta.size();++a)beta_y+=ray.beta[a]*y[a];
    for(std::uint64_t mask=1;mask<count;++mask){
        std::vector<int> selected;double previous_z=1.0;bool strict=true;
        for(int pos=0;pos<q;++pos)if((mask&(std::uint64_t{1}<<pos))!=0){
            const int s=ray.order[static_cast<std::size_t>(pos)];const double value=z[static_cast<std::size_t>(s)];
            if(value>=previous_z-1e-9){strict=false;break;}previous_z=value;selected.push_back(s);
        }
        if(!strict||selected.empty())continue;
        const double rhs=ray.gamma_all[static_cast<std::size_t>(selected.front())];double lhs=beta_y;
        for(std::size_t i=0;i<selected.size();++i){
            const double next=(i+1<selected.size())?ray.gamma_all[static_cast<std::size_t>(selected[i+1])]:ray.gamma_q;
            lhs+=(ray.gamma_all[static_cast<std::size_t>(selected[i])]-next)*z[static_cast<std::size_t>(selected[i])];
        }
        best=std::max(best,rhs-lhs);
    }
    return std::max(0.0,best);
}

void test_mixing_exact_vs_bruteforce(){
    std::mt19937_64 rng(43002);std::uniform_real_distribution<double> gamma_dist(1.0,40.0),z_dist(0.0,1.0),y_dist(0.0,1.0);
    constexpr int S=12;constexpr int Kalpha=5;constexpr int A=7;
    for(int trial=0;trial<100;++trial){
        RayData ray;ray.beta.resize(A);ray.gamma_all.resize(S);ray.order.resize(S);
        for(double& beta:ray.beta)beta=gamma_dist(rng)/10.0;
        for(double& gamma:ray.gamma_all)gamma=gamma_dist(rng);
        for(int i=0;i<S;++i)ray.order[static_cast<std::size_t>(i)]=i;
        std::stable_sort(ray.order.begin(),ray.order.end(),[&](int l,int r){return ray.gamma_all[static_cast<std::size_t>(l)]>ray.gamma_all[static_cast<std::size_t>(r)];});
        ray.gamma_q=ray.gamma_all[static_cast<std::size_t>(ray.order[Kalpha])];
        std::vector<double> y(A),z(S);for(double& value:y)value=y_dist(rng);for(double& value:z)value=z_dist(rng);
        std::vector<CutRow> cuts;separate_from_ray(ray,y.data(),y.size(),z.data(),z.size(),Kalpha,false,false,cuts);
        double exact=0.0;for(const CutRow& cut:cuts)if(cut.kind=="mixing")exact=std::max(exact,std::max(0.0,cut_violation(cut,y.data(),y.size(),z.data(),z.size())));
        const double brute=brute_mixing_violation(ray,y,z,Kalpha);
        require(std::abs(exact-brute)<1e-12*(1.0+brute),"O(q) mixing separator differs from brute-force subset enumeration");
    }
}

void test_prefix_lifted_mixing_validity_and_dominance(){
    constexpr int S=12,Kalpha=5,A=4;
    std::mt19937_64 rng(723419);std::uniform_real_distribution<double> beta_dist(25.0,55.0),frac_dist(0.0,1.0);
    std::uint64_t checked_feasible=0,strictly_dominant=0;
    for(int trial=0;trial<24;++trial){
        RayData ray;ray.beta.resize(A);ray.gamma_all.resize(S);ray.order.resize(S);
        for(double& beta:ray.beta)beta=beta_dist(rng);
        const int group_width=(trial%2==0)?1:2;
        for(int s=0;s<S;++s){
            const int group=(S-1-s)/group_width;
            ray.gamma_all[static_cast<std::size_t>(s)]=10.0+4.0*group+0.001*trial;
            ray.order[static_cast<std::size_t>(s)]=s;
        }
        std::stable_sort(ray.order.begin(),ray.order.end(),[&](int lhs,int rhs){
            return ray.gamma_all[static_cast<std::size_t>(lhs)]>ray.gamma_all[static_cast<std::size_t>(rhs)];
        });
        ray.gamma_q=ray.gamma_all[static_cast<std::size_t>(ray.order[Kalpha])];
        const int star=ray.order[3];const double gamma_star=ray.gamma_all[static_cast<std::size_t>(star)];
        std::vector<std::uint64_t> anchor_masks;
        for(std::uint64_t mask=0;mask<(std::uint64_t{1}<<A);++mask){
            double beta_y=0.0;for(int a=0;a<A;++a)if((mask&(std::uint64_t{1}<<a))!=0)beta_y+=ray.beta[static_cast<std::size_t>(a)];
            if(beta_y<gamma_star-1e-9)anchor_masks.push_back(mask);
        }
        require(!anchor_masks.empty(),"test ray has no violated integer anchor");
        const std::uint64_t anchor_mask=anchor_masks[static_cast<std::size_t>(rng()%anchor_masks.size())];
        std::vector<double> y_anchor(static_cast<std::size_t>(A),0.0),z_anchor(static_cast<std::size_t>(S),0.0);
        for(int a=0;a<A;++a)if((anchor_mask&(std::uint64_t{1}<<a))!=0)y_anchor[static_cast<std::size_t>(a)]=1.0;
        for(int rank=0;rank<3;++rank)z_anchor[static_cast<std::size_t>(ray.order[static_cast<std::size_t>(rank)])]=1.0;

        std::vector<CutRow> cuts;separate_from_ray(ray,y_anchor.data(),y_anchor.size(),z_anchor.data(),z_anchor.size(),
                                                   Kalpha,true,true,cuts);
        const CutRow* mixing=nullptr;int compressed=0;
        for(const CutRow& cut:cuts){
            if(cut.kind=="mixing")mixing=&cut;
            if(cut.kind=="compressed")++compressed;
        }
        require(mixing!=nullptr,"integer infeasible anchor produced no Mixing cut");
        require(compressed==0,"candidate emitted redundant compressed cuts beside an active Mixing cut");
        require(mixing->indices.size()>static_cast<std::size_t>(A+1),
                "candidate Mixing cut was not prefix-lifted to multiple z terms");

        std::vector<CutRow> unlifted_cuts;
        separate_from_ray(ray,y_anchor.data(),y_anchor.size(),z_anchor.data(),z_anchor.size(),
                          Kalpha,true,true,unlifted_cuts,nullptr,false);
        const auto unlifted=std::find_if(unlifted_cuts.begin(),unlifted_cuts.end(),
                                         [](const CutRow& cut){return cut.kind=="mixing";});
        require(unlifted!=unlifted_cuts.end(),"prefix-lifting off produced no original chain Mixing cut");
        require(unlifted->indices.size()==static_cast<std::size_t>(A+1),
                "--prefix-lifting 0 did not preserve the one-term candidate Mixing chain");

        CutRow old_single;old_single.kind="single_scenario_ray";old_single.sense='G';old_single.rhs=gamma_star;
        for(int a=0;a<A;++a)if(ray.beta[static_cast<std::size_t>(a)]>1e-12){
            old_single.indices.push_back(a);old_single.values.push_back(ray.beta[static_cast<std::size_t>(a)]);
        }
        old_single.indices.push_back(A+star);old_single.values.push_back(gamma_star);
        const double anchor_new=cut_violation(*mixing,y_anchor.data(),y_anchor.size(),z_anchor.data(),z_anchor.size());
        const double anchor_old=cut_violation(old_single,y_anchor.data(),y_anchor.size(),z_anchor.data(),z_anchor.size());
        require(std::abs(anchor_new-anchor_old)<=1e-12,"prefix lift changed the anchor violation");
        require(anchor_new>1e-8,"test anchor is not violated by its original single Mixing cut");

        for(std::uint64_t ymask=0;ymask<(std::uint64_t{1}<<A);++ymask){
            std::vector<double> y(static_cast<std::size_t>(A),0.0);double beta_y=0.0;
            for(int a=0;a<A;++a)if((ymask&(std::uint64_t{1}<<a))!=0){
                y[static_cast<std::size_t>(a)]=1.0;beta_y+=ray.beta[static_cast<std::size_t>(a)];
            }
            for(std::uint64_t zmask=0;zmask<(std::uint64_t{1}<<S);++zmask){
                int selected=0;std::vector<double> z(static_cast<std::size_t>(S),0.0);
                for(int s=0;s<S;++s)if((zmask&(std::uint64_t{1}<<s))!=0){z[static_cast<std::size_t>(s)]=1.0;++selected;}
                if(selected>Kalpha)continue;
                bool ray_feasible=true;
                for(int s=0;s<S;++s)if(beta_y+ray.gamma_all[static_cast<std::size_t>(s)]*z[static_cast<std::size_t>(s)]<
                                          ray.gamma_all[static_cast<std::size_t>(s)]-1e-12){ray_feasible=false;break;}
                if(!ray_feasible)continue;
                ++checked_feasible;
                const double lifted_violation=cut_violation(*mixing,y.data(),y.size(),z.data(),z.size());
                const double old_violation=cut_violation(old_single,y.data(),y.size(),z.data(),z.size());
                require(lifted_violation<=1e-12,"prefix-lifted Mixing cut is invalid on a feasible binary point");
                if(lifted_violation+1e-12<old_violation)
                    throw std::runtime_error("prefix dominance failure trial="+std::to_string(trial)+
                        " ymask="+std::to_string(ymask)+" zmask="+std::to_string(zmask)+
                        " lifted_violation="+std::to_string(lifted_violation)+
                        " old_violation="+std::to_string(old_violation));
                if(lifted_violation>old_violation+1e-10)++strictly_dominant;
            }
        }

        for(int sample=0;sample<64;++sample){
            std::vector<double> y(static_cast<std::size_t>(A)),z(static_cast<std::size_t>(S));
            for(double& value:y)value=frac_dist(rng);
            double zsum=0.0;for(double& value:z){value=frac_dist(rng);zsum+=value;}
            if(zsum>static_cast<double>(Kalpha))for(double& value:z)value*=static_cast<double>(Kalpha)/zsum;
            const double lifted_violation=cut_violation(*mixing,y.data(),y.size(),z.data(),z.size());
            const double old_violation=cut_violation(old_single,y.data(),y.size(),z.data(),z.size());
            require(lifted_violation+1e-12>=old_violation,"prefix lift lost dominance at a non-anchor fractional point");
        }
    }
    require(checked_feasible>0,"prefix validity enumeration found no feasible binary points");
    require(strictly_dominant>0,"prefix-lifted cut never strictly dominated the single Mixing cut");
}

void test_ray_pool_4thread_concurrency(){
    GlobalMetricRayPool pool(200,.999);std::atomic<std::uint64_t> errors{0};std::vector<std::thread> workers;workers.reserve(4);
    for(int tid=0;tid<4;++tid)workers.emplace_back([&,tid]{
        std::vector<double> y{.2,.5,.8,.3},z(12,0.25);std::vector<CutRow> cuts;
        for(int iter=0;iter<2500;++iter){
            RayData ray;ray.beta={1.0+tid*.01,2.0+iter*.0001,3.0+tid*.02,4.0+iter*.0002};
            ray.gamma_all.resize(12);ray.order.resize(12);
            for(int s=0;s<12;++s){ray.gamma_all[static_cast<std::size_t>(s)]=12.0-s+tid*.001+iter*.00001;ray.order[static_cast<std::size_t>(s)]=s;}
            ray.gamma_q=ray.gamma_all[5];ray.norm_beta=std::sqrt(std::inner_product(ray.beta.begin(),ray.beta.end(),ray.beta.begin(),0.0));
            pool.insert_ray(std::move(ray));cuts.clear();pool.screen_and_separate(y.data(),y.size(),z.data(),z.size(),5,true,false,cuts);
            if(pool.size()>200)errors.fetch_add(1,std::memory_order_relaxed);
        }
    });
    for(auto& worker:workers)worker.join();
    require(errors.load()==0,"ray pool size exceeded 200 during concurrency test");
    require(pool.size()>0&&pool.size()<=200,"ray pool final size is invalid");
}

void test_pcore_affinity_1_2_4(){
    for(int threads:{1,2,4}){
        const AffinityInfo info=bind_process_to_pcores(threads);
        require(info.requested_mask==affinity_mask_for_threads(threads),"affinity mask mapping mismatch");
        require((info.requested_mask&info.system_mask)==info.requested_mask,"affinity exceeds system mask");
        require((info.requested_mask&info.highest_efficiency_mask)==info.requested_mask,"affinity is not all P cores");
        restore_process_affinity(info);
    }
    bool rejected=false;try{(void)affinity_mask_for_threads(6);}catch(const std::invalid_argument&){rejected=true;}
    require(rejected,"--threads 6 was not rejected");
}

void test_checked_candidate_rejection(){
    for(const auto file:{"threshold.jcc","integer_units.jcc"}) {
        const auto instance=Instance::load_from_file(std::filesystem::path(JCC_DATA_DIR)/file);
        for(int mode=0;mode<6;++mode){
            Config c;c.threads=mode==0?4:1;c.time_limit_s=15;
            c.method=mode<2?Method::par_mqm_full:mode==2?Method::luedtke_raw:
                     mode==5?Method::def:Method::wouda24;
            c.plain_def=mode==5;
            c.conditional_mean=c.node_cuts=c.root_mqm_warmup=mode<2;
            c.batch_cuts=mode==4;
            c.two_term=mode==1;
            const auto result=MasterSolver(instance,c).solve();
            const auto tag=std::string(file)+" mode "+std::to_string(mode);
            require(result.error.empty()&&result.has_incumbent&&std::abs(result.incumbent-13)<1e-6,
                    tag+" wrong solution "+result.error);
            require(result.open_arcs==5,tag+" wrong design");
            if(mode!=5)require(result.fallback_cuts>0,tag+" fallback path not exercised");
            else require(result.reduce==3,tag+" DEF must use default reductions");
        }
    }
}

void test_invalid_distribution(){
    const auto base=Instance::load_from_file(std::filesystem::path(JCC_DATA_DIR)/"threshold.jcc");
    for(int mode=0;mode<3;++mode){
        auto inst=base;
        if(mode==0)inst.alpha=1.0;
        else if(mode==1)inst.alpha=std::numeric_limits<double>::quiet_NaN();
        else {inst.probabilities[0]+=.01;inst.probabilities[1]-=.01;}
        bool rejected=false;
        try {inst.validate_and_build_indices();}catch(const std::runtime_error&){rejected=true;}
        require(rejected,"invalid scenario distribution accepted");
    }
}

void test_unresolved_is_not_a_cut(){
    auto inst=Instance::load_from_file(std::filesystem::path(JCC_DATA_DIR)/"threshold.jcc");
    inst.demand[0]=inst.demand[1]=100.0000005;
    inst.validate_and_build_indices();
    const std::vector<double> y={1,1,1,0,0};
    const auto r=FlowMISOracle(inst).solve(y.data(),y.size(),0);
    require(!r.resolved&&!r.feasible,"ambiguous tau must be unresolved");
    Config c;c.threads=1;c.method=Method::par_mqm_full;
    const auto result=MasterSolver(inst,c).solve();
    require(!result.error.empty()&&result.unresolved>0&&result.fallback_cuts==0,
            "unresolved candidate should abort without logical cut");
}

void test_chain_selection(){
    RayData r;r.beta={1};r.gamma_all={10,8,6,2};r.order={0,1,2,3};r.gamma_q=2;
    const double y[]={0},z[]={1,1,0,0};
    for(int n=1;n<=3;++n){
        std::vector<CutRow> rows;
        separate_from_ray(r,y,1,z,4,3,true,true,rows,nullptr,n!=1,n==2);
        const auto it=std::find_if(rows.begin(),rows.end(),[](const CutRow& row){return row.kind=="mixing";});
        require(it!=rows.end()&&static_cast<int>(it->indices.size())==n+1,"unexpected chain length");
        require(cut_violation(*it,y,1,z,4)==6,"chain changed anchor violation");
    }
    r.gamma_all={10,10-5e-8,6,2};
    std::vector<CutRow> rows;
    separate_from_ray(r,y,1,z,4,3,true,true,rows);
    require(rows.size()==2&&rows.back().indices.size()==3,"near-tied prefix");
    r.gamma_q=10;rows.clear();
    separate_from_ray(r,y,1,z,4,0,true,true,rows);
    require(rows.size()==1&&rows[0].kind=="quantile","zero risk should give quantile only");
}

// Independent enumeration using the combined capacity of the two parallel arcs.
void test_enumerated_designs(){
    std::mt19937 gen(5951);
    for(int trial=0;trial<10;++trial) {
        // Both commodities share a bottleneck with two parallel capacity modules.
        auto inst=make_graph(5,{{0,2},{1,2},{2,3},{2,3},{3,4}},{{0,4,1},{1,4,1}});
        inst.alpha=.25;inst.n_scenarios=8;inst.probabilities.assign(8,.125);
        inst.demand.clear();
        std::vector<int> loads;
        for(int s=0;s<8;++s){
            const int u=1+gen()%5,v=1+gen()%5;
            inst.demand.push_back(u);inst.demand.push_back(v);loads.push_back(u+v);
        }
        for(auto& a:inst.arcs){a.capacity=12;a.fixed_cost=1+gen()%10;}
        inst.arcs[2].capacity=3+gen()%6;inst.arcs[3].capacity=7+gen()%4;
        inst.validate_and_build_indices();
        double opt=1e10;
        for(int mask=0;mask<32;++mask){
            if((mask&19)!=19)continue;
            double cap=0,cost=0;
            for(int a=0;a<5;++a)if(mask&(1<<a)){
                cost+=inst.arcs[a].fixed_cost;
                if(a==2||a==3)cap+=inst.arcs[a].capacity;
            }
            if(std::count_if(loads.begin(),loads.end(),[&](int d){return d>cap;})<=2)
                opt=std::min(opt,cost);
        }
        for(int mode=0;mode<5;++mode){
            Config c;c.threads=1;c.time_limit_s=10;c.strict_gap=true;
            c.method=mode<2?Method::par_mqm_full:mode==2?Method::luedtke_raw:Method::wouda24;
            c.conditional_mean=c.node_cuts=c.root_mqm_warmup=mode<2;
            c.batch_cuts=mode==4;c.two_term=mode==1;c.prefix_lifting=mode!=2;
            auto r=MasterSolver(inst,c).solve();
            require(r.status_code==CPXMIP_OPTIMAL&&r.error.empty()&&std::abs(r.incumbent-opt)<1e-7,
                    "Mismatch against 32-design enumeration");
        }
    }
}

}  // namespace

int main(){
    struct Test{const char* name;void(*run)();};
    const std::array<Test,13> tests{{
        {"test_enumerated_designs",test_enumerated_designs},
        {"test_checked_candidate_rejection",test_checked_candidate_rejection},
        {"test_invalid_distribution",test_invalid_distribution},
        {"test_unresolved_is_not_a_cut",test_unresolved_is_not_a_cut},
        {"test_chain_selection",test_chain_selection},
        {"test_dijkstra_exact",test_dijkstra_exact},
        {"test_dinic_mincut",test_dinic_mincut},
        {"test_dinic_tiny_capacity_4thread_guard",test_dinic_tiny_capacity_4thread_guard},
        {"test_flowmis_duality_and_metric_dominance",test_flowmis_duality_and_metric_dominance},
        {"test_mixing_exact_vs_bruteforce",test_mixing_exact_vs_bruteforce},
        {"test_prefix_lifted_mixing_validity_and_dominance",test_prefix_lifted_mixing_validity_and_dominance},
        {"test_ray_pool_4thread_concurrency",test_ray_pool_4thread_concurrency},
        {"test_pcore_affinity_1_2_4",test_pcore_affinity_1_2_4}
    }};
    int passed=0;
    for(const auto& test:tests){
        try{test.run();++passed;std::cout<<"[PASS] "<<test.name<<'\n';}
        catch(const std::exception& ex){std::cerr<<"[FAIL] "<<test.name<<": "<<ex.what()<<'\n';}
    }
    std::cout<<passed<<"/"<<tests.size()<<" tests passed\n";
    return passed==static_cast<int>(tests.size())?0:1;
}
