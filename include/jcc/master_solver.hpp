#pragma once

#include "jcc/affinity.hpp"
#include "jcc/cplex_raii.hpp"
#include "jcc/flowmis_oracle.hpp"
#include "jcc/graph_algs.hpp"
#include "jcc/instance.hpp"
#include "jcc/mqm_separator.hpp"
#include "jcc/ray_pool.hpp"
#include "jcc/types.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_set>
#include <vector>

namespace jcc {

struct SolverCounters {
    std::atomic<std::uint64_t> fallback_cuts{0}, unresolved{0}, scenario_cuts{0};
    std::atomic<std::uint64_t> rays{0}, metric_stronger{0};
    std::atomic<std::uint64_t> flowmis_calls{0};
    std::atomic<std::uint64_t> ray_pool_hits{0};
    std::atomic<std::uint64_t> mincut_cuts{0};
    std::atomic<std::uint64_t> forcing_rows_added{0};
    std::atomic<std::uint64_t> mqm_q_cuts{0};
    std::atomic<std::uint64_t> mqm_mix_cuts{0};
    std::atomic<std::uint64_t> compressed_cuts{0};
    std::atomic<std::uint64_t> callback_nanoseconds{0};
    std::atomic<std::uint64_t> total_flowmis_nanoseconds{0};
};

class MasterSolver final {
public:
    MasterSolver(Instance instance, Config config);
    SolveResult solve();

private:
    static constexpr std::size_t kMaxCallbackThreads = 64;

    struct CallbackWorker {
        explicit CallbackWorker(const Instance& instance) : oracle(instance) {}
        FlowMISOracle oracle;
    };

    struct CallbackState {
        CallbackState() {
            for(auto& worker:worker_fast)worker.store(nullptr,std::memory_order_relaxed);
        }
        MasterSolver* owner = nullptr;
        CPXENVptr env = nullptr;
        CPXLPptr lp = nullptr;
        int y_begin = 0;
        int z_begin = 0;
        int xbar_begin = 0;
        int n_columns = 0;
        bool use_truncation = true;
        bool use_ray_pool = false;
        bool use_node_cuts = false;
        bool use_relaxation = false;
        bool use_prefix_lifting = true;
        int relax_depth = -1;
        std::chrono::steady_clock::time_point deadline{};
        std::atomic<bool> deadline_abort_requested{false};
        std::mutex worker_mutex;
        std::array<std::unique_ptr<CallbackWorker>,kMaxCallbackThreads> workers{};
        std::array<std::atomic<CallbackWorker*>,kMaxCallbackThreads> worker_fast{};
        std::mutex seen_node_mutex;
        std::unordered_set<CPXLONG> separated_nodes;
    };

    struct VariableLayout {
        int y_begin = 0;
        int z_begin = 0;
        int xbar_begin = 0;
        int n_columns = 0;
    };

    Instance instance_;
    Config config_;
    SolverCounters counters_;
    GlobalMetricRayPool ray_pool_;
    DinicMaxFlow dinic_;
    std::vector<CutRow> root_cuts_;
    VariableLayout layout_;
    double root_lp_base_ = 0.0;
    double root_lp_final_ = 0.0;
    double root_warm_s_ = 0.0;
    std::string error_;
    mutable std::mutex error_mutex_;

    static int CPXPUBLIC generic_callback(CPXCALLBACKCONTEXTptr context,
                                          CPXLONG context_id, void* userhandle);
    int handle_callback(CPXCALLBACKCONTEXTptr context, CPXLONG context_id,
                        CallbackState& state);
    CallbackWorker* worker_for_thread(CallbackState& state, int thread_id);
    bool abort_if_deadline(CPXCALLBACKCONTEXTptr context,CallbackState& state,
                           int thread_id,const char* stage);
    bool candidate_separation(CPXCALLBACKCONTEXTptr context, CallbackState& state,
                              FlowMISOracle& oracle,int thread_id);
    bool relaxation_separation(CPXCALLBACKCONTEXTptr context, CallbackState& state,
                               FlowMISOracle& oracle,int thread_id);
    bool process_ray(CPXCALLBACKCONTEXTptr context, CallbackState& state,
                     const RayData& ray, int scenario, const double* y, const double* z,
                     bool candidate, const double* original = nullptr);
    bool check_graph_connectivity(CPXCALLBACKCONTEXTptr context,CallbackState& state,
                                  const double* y,bool reject_candidate,int thread_id);
    void build_master(CplexEnv& env, CplexProblem& problem, bool binary,
                      bool include_eq17, VariableLayout& layout);
    void build_deterministic_equivalent(CplexEnv& env, CplexProblem& problem,
                                        VariableLayout& layout);
    double solve_root_lp(CplexEnv& env, const std::vector<CutRow>& extra_cuts,
                         double time_limit_s);
    void root_mqm_warmup();
    void add_cuts(CPXCENVptr env, CPXLPptr lp, const std::vector<CutRow>& cuts,
                  bool user_cut, CPXCALLBACKCONTEXTptr context = nullptr);
    std::vector<double> conditional_demands() const;
};

}  // namespace jcc
