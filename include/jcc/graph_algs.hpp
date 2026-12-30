#pragma once

#include "jcc/instance.hpp"

#include <cstddef>
#include <vector>

namespace jcc {

class MultiOriginDijkstra final {
public:
    explicit MultiOriginDijkstra(const Instance& instance);
    const std::vector<double>& run(const double* arc_weights, std::size_t count);
    const std::vector<double>& run(const std::vector<double>& arc_weights) {
        return run(arc_weights.data(), arc_weights.size());
    }
    std::size_t unique_source_count() const noexcept { return instance_.unique_sources.size(); }
private:
    const Instance& instance_;
    std::vector<double> distance_;
    std::vector<int> heap_;
    std::vector<int> position_;
    std::vector<double> result_;
    int heap_size_ = 0;
    void push_or_decrease(int node);
    int pop_min();
    void sift_up(int index);
    void sift_down(int index);
};

struct MinCutResult {
    double max_flow = 0.0;
    std::vector<int> cut_arcs;
    std::vector<unsigned char> reachable;
};

class DinicMaxFlow final {
public:
    explicit DinicMaxFlow(const Instance& instance);
    const MinCutResult& solve(int source, int sink, const double* arc_capacity, std::size_t count,
                              double stop_at = 1.0 - 1e-4);
private:
    const Instance& instance_;
    std::vector<int> head_;
    std::vector<int> to_;
    std::vector<int> next_;
    std::vector<int> original_arc_;
    std::vector<double> residual_;
    std::vector<int> level_;
    std::vector<int> current_;
    std::vector<int> queue_;
    std::vector<unsigned char> reachable_;
    MinCutResult result_;
    int edge_count_ = 0;
    int source_ = -1;
    int sink_ = -1;
    bool build_levels();
    double send_flow(int node, double amount);
    void add_edge(int from, int to, double capacity, int arc_id);
};

}  // namespace jcc
