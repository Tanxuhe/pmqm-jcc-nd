#include "jcc/instance.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <numeric>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace jcc {

Instance Instance::load_from_file(const std::filesystem::path& path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("Cannot open JCC input file: " + path.string());
    Instance instance;
    std::string magic;
    if (!(input >> magic >> instance.name >> instance.n_nodes)) {
        throw std::runtime_error("Invalid JCC_V1 header: " + path.string());
    }
    int n_arcs = 0;
    int n_commodities = 0;
    if (magic != "JCC_V1" || !(input >> n_arcs >> n_commodities >> instance.n_scenarios >>
                                 instance.alpha >> instance.seed)) {
        throw std::runtime_error("Invalid JCC_V1 header fields: " + path.string());
    }
    if (instance.n_nodes <= 1 || n_arcs <= 0 || n_commodities <= 0 ||
        instance.n_scenarios <= 0 || instance.alpha < 0.0 || instance.alpha >= 1.0) {
        throw std::runtime_error("Invalid JCC_V1 dimensions or alpha: " + path.string());
    }
    auto expect_section = [&input](const char* expected) {
        std::string section;
        if (!(input >> section) || section != expected) {
            throw std::runtime_error(std::string("Expected section ") + expected);
        }
    };
    instance.arcs.resize(static_cast<std::size_t>(n_arcs));
    expect_section("ARCS");
    for (int a = 0; a < n_arcs; ++a) {
        Arc& arc = instance.arcs[static_cast<std::size_t>(a)];
        if (!(input >> arc.from >> arc.to >> arc.fixed_cost >> arc.capacity)) {
            throw std::runtime_error("Incomplete ARCS section in " + path.string());
        }
    }
    instance.commodities.resize(static_cast<std::size_t>(n_commodities));
    expect_section("COMMODITIES");
    for (int k = 0; k < n_commodities; ++k) {
        Commodity& commodity = instance.commodities[static_cast<std::size_t>(k)];
        if (!(input >> commodity.origin >> commodity.destination >> commodity.base_demand)) {
            throw std::runtime_error("Incomplete COMMODITIES section in " + path.string());
        }
    }
    expect_section("SCENARIOS");
    const std::size_t total = static_cast<std::size_t>(instance.n_scenarios) *
                              static_cast<std::size_t>(n_commodities);
    instance.probabilities.resize(static_cast<std::size_t>(instance.n_scenarios));
    instance.demand.resize(total);
    for (int s = 0; s < instance.n_scenarios; ++s) {
        if (!(input >> instance.probabilities[static_cast<std::size_t>(s)])) {
            throw std::runtime_error("Incomplete SCENARIOS probability in " + path.string());
        }
        for (int k = 0; k < n_commodities; ++k) {
            double value = 0.0;
            if (!(input >> value)) throw std::runtime_error("Incomplete scenario demand vector");
            instance.demand[static_cast<std::size_t>(s) * static_cast<std::size_t>(n_commodities) +
                            static_cast<std::size_t>(k)] = value;
        }
    }
    std::string extra;
    if (input >> extra) throw std::runtime_error("Trailing tokens after JCC_V1 scenario matrix");
    instance.validate_and_build_indices();
    return instance;
}

double Instance::d(int scenario, int commodity) const {
    return demand[static_cast<std::size_t>(scenario) * commodities.size() +
                  static_cast<std::size_t>(commodity)];
}

bool Instance::arc_allowed(int arc, int commodity) const {
    const Arc& a = arcs[static_cast<std::size_t>(arc)];
    const Commodity& k = commodities[static_cast<std::size_t>(commodity)];
    return a.to != k.origin && a.from != k.destination;
}

std::vector<int> Instance::outgoing_arcs(int node) const {
    const int begin = out_offsets.at(static_cast<std::size_t>(node));
    const int end = out_offsets.at(static_cast<std::size_t>(node + 1));
    return std::vector<int>(out_arcs.begin() + begin, out_arcs.begin() + end);
}

std::vector<int> Instance::incoming_arcs(int node) const {
    const int begin = in_offsets.at(static_cast<std::size_t>(node));
    const int end = in_offsets.at(static_cast<std::size_t>(node + 1));
    return std::vector<int>(in_arcs.begin() + begin, in_arcs.begin() + end);
}

void Instance::validate_and_build_indices() {
    const int A = static_cast<int>(arcs.size());
    const int K = static_cast<int>(commodities.size());
    if (probabilities.size() != static_cast<std::size_t>(n_scenarios) ||
        demand.size() != static_cast<std::size_t>(n_scenarios) * static_cast<std::size_t>(K)) {
        throw std::runtime_error("JCC_V1 scenario matrix dimensions are invalid");
    }
    if (!std::isfinite(alpha) || alpha<0 || alpha>=1 || n_scenarios<1)
        throw std::runtime_error("Require finite 0 <= alpha < 1 and positive scenario count");
    double probability_sum = 0.0;
    for (const double p : probabilities) {
        if (!std::isfinite(p) || p <= 0.0) throw std::runtime_error("Scenario probabilities must be positive");
        if (std::abs(p*n_scenarios-1.0)>1e-10)
            throw std::runtime_error("Cardinality budget requires equal scenario probabilities");
        probability_sum += p;
    }
    if (std::abs(probability_sum - 1.0) > 1e-9) {
        throw std::runtime_error("Scenario probabilities do not sum to one within 1e-9");
    }
    for (const Arc& arc : arcs) {
        if (arc.from < 0 || arc.from >= n_nodes || arc.to < 0 || arc.to >= n_nodes || arc.from == arc.to ||
            !std::isfinite(arc.capacity) || arc.capacity <= 0.0 ||
            !std::isfinite(arc.fixed_cost) || arc.fixed_cost < 0.0) {
            throw std::runtime_error("Invalid arc record in JCC_V1 file");
        }
    }
    for (const Commodity& commodity : commodities) {
        if (commodity.origin < 0 || commodity.origin >= n_nodes || commodity.destination < 0 ||
            commodity.destination >= n_nodes || commodity.origin == commodity.destination ||
            !std::isfinite(commodity.base_demand) || commodity.base_demand <= 0.0) {
            throw std::runtime_error("Invalid commodity record in JCC_V1 file");
        }
    }
    for (const double value : demand) {
        if (!std::isfinite(value) || value <= 0.0) throw std::runtime_error("Scenario demands must be positive");
    }
    k_alpha = static_cast<int>(std::floor(alpha * static_cast<double>(n_scenarios) + 1e-12));

    if(k_alpha<0||k_alpha>=n_scenarios)throw std::runtime_error("Invalid cardinality budget");
    out_offsets.assign(static_cast<std::size_t>(n_nodes + 1), 0);
    in_offsets.assign(static_cast<std::size_t>(n_nodes + 1), 0);
    for (const Arc& arc : arcs) {
        ++out_offsets[static_cast<std::size_t>(arc.from + 1)];
        ++in_offsets[static_cast<std::size_t>(arc.to + 1)];
    }
    std::partial_sum(out_offsets.begin(), out_offsets.end(), out_offsets.begin());
    std::partial_sum(in_offsets.begin(), in_offsets.end(), in_offsets.begin());
    out_arcs.resize(static_cast<std::size_t>(A));
    in_arcs.resize(static_cast<std::size_t>(A));
    std::vector<int> out_cursor(out_offsets.begin(), out_offsets.end() - 1);
    std::vector<int> in_cursor(in_offsets.begin(), in_offsets.end() - 1);
    for (int a = 0; a < A; ++a) {
        const Arc& arc = arcs[static_cast<std::size_t>(a)];
        out_arcs[static_cast<std::size_t>(out_cursor[static_cast<std::size_t>(arc.from)]++)] = a;
        in_arcs[static_cast<std::size_t>(in_cursor[static_cast<std::size_t>(arc.to)]++)] = a;
    }
    unique_sources.clear();
    commodity_source_slot.resize(static_cast<std::size_t>(K));
    std::unordered_map<int, int> source_slots;
    for (int k = 0; k < K; ++k) {
        const int source = commodities[static_cast<std::size_t>(k)].origin;
        const auto found = source_slots.find(source);
        if (found == source_slots.end()) {
            const int slot = static_cast<int>(unique_sources.size());
            source_slots.emplace(source, slot);unique_sources.push_back(source);
            commodity_source_slot[static_cast<std::size_t>(k)] = slot;
        } else commodity_source_slot[static_cast<std::size_t>(k)] = found->second;
        std::vector<unsigned char> seen(static_cast<std::size_t>(n_nodes), 0);
        std::queue<int> queue;queue.push(source);seen[static_cast<std::size_t>(source)] = 1;
        while (!queue.empty()) {
            const int node = queue.front();queue.pop();
            const int begin = out_offsets[static_cast<std::size_t>(node)];
            const int end = out_offsets[static_cast<std::size_t>(node + 1)];
            for (int p = begin; p < end; ++p) {
                const int next = arcs[static_cast<std::size_t>(out_arcs[static_cast<std::size_t>(p)])].to;
                if (seen[static_cast<std::size_t>(next)] == 0) {
                    seen[static_cast<std::size_t>(next)] = 1;queue.push(next);
                }
            }
        }
        if (seen[static_cast<std::size_t>(commodities[static_cast<std::size_t>(k)].destination)] == 0) {
            throw std::runtime_error("Commodity has no directed route in the full network");
        }
    }
    scenario_total_demand.resize(static_cast<std::size_t>(n_scenarios));
    scenario_order_by_demand.resize(static_cast<std::size_t>(n_scenarios));
    std::iota(scenario_order_by_demand.begin(), scenario_order_by_demand.end(), 0);
    for (int s = 0; s < n_scenarios; ++s) {
        double total = 0.0;
        for (int k = 0; k < K; ++k) total += d(s, k);
        scenario_total_demand[static_cast<std::size_t>(s)] = total;
    }
    std::stable_sort(scenario_order_by_demand.begin(), scenario_order_by_demand.end(),
        [this](int lhs, int rhs) {
            return scenario_total_demand[static_cast<std::size_t>(lhs)] >
                   scenario_total_demand[static_cast<std::size_t>(rhs)];
        });
}

}  // namespace jcc
