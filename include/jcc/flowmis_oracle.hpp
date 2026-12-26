#pragma once

#include "jcc/cplex_raii.hpp"
#include "jcc/graph_algs.hpp"
#include "jcc/instance.hpp"

#include <cstdint>
#include <chrono>
#include <vector>

namespace jcc {

struct FlowMisResult {
    bool resolved = false;
    bool feasible = false;
    double tau = 0.0;
    std::vector<double> pi;
    std::vector<double> beta;
    std::vector<double> gamma_raw;
    std::vector<double> gamma_metric;
};

class FlowMISOracle final {
public:
    explicit FlowMISOracle(const Instance& instance);
    FlowMISOracle(const FlowMISOracle&) = delete;
    FlowMISOracle& operator=(const FlowMISOracle&) = delete;

    FlowMisResult solve(const double* y, std::size_t y_count, int scenario, double time_limit_s = 5.0);
    int thread_count() const;
    const Instance& instance() const noexcept { return instance_; }

private:
    const Instance& instance_;
    CplexEnv env_;
    CplexProblem problem_;
    MultiOriginDijkstra dijkstra_;
    int x_count_ = 0;
    int slack_begin_ = 0;
    int tau_index_ = 0;
    std::vector<int> source_rows_;
    std::vector<int> internal_rows_;
    std::vector<int> capacity_rows_;
    std::vector<int> link_rows_;
    std::vector<double> dual_buffer_;
    std::vector<double> primal_buffer_;
    std::vector<double> rhs_buffer_;
    std::vector<int> rhs_index_buffer_;
    void build_model();
};

}  // namespace jcc
