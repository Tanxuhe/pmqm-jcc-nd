#pragma once

#include <filesystem>
#include <string>
#include <vector>

namespace jcc {

struct Arc {
    int from = 0;
    int to = 0;
    double fixed_cost = 0.0;
    double capacity = 0.0;
};

struct Commodity {
    int origin = 0;
    int destination = 0;
    double base_demand = 0.0;
};

class Instance final {
public:
    static Instance load_from_file(const std::filesystem::path& path);

    std::string name;
    int n_nodes = 0;
    std::vector<Arc> arcs;
    std::vector<Commodity> commodities;
    int n_scenarios = 0;
    double alpha = 0.1;
    int seed = 42;
    std::vector<double> probabilities;
    std::vector<double> demand;  // row-major [scenario][commodity]
    int k_alpha = 0;

    // CSR adjacency arrays contain arc ids, never copied arc data.
    std::vector<int> out_offsets;
    std::vector<int> out_arcs;
    std::vector<int> in_offsets;
    std::vector<int> in_arcs;
    std::vector<int> unique_sources;
    std::vector<int> commodity_source_slot;
    std::vector<double> scenario_total_demand;
    std::vector<int> scenario_order_by_demand;

    double d(int scenario, int commodity) const;
    bool arc_allowed(int arc, int commodity) const;
    std::vector<int> outgoing_arcs(int node) const;
    std::vector<int> incoming_arcs(int node) const;
    void validate_and_build_indices();
};

}  // namespace jcc
