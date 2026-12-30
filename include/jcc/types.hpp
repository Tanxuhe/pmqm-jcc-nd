#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace jcc {

enum class Method { def, def_benders, wouda24, luedtke_raw, mqm_lazy, mqm_full, par_mqm_full };
enum class ForcingMode { none, dynamic, mincut };

struct Config {
    Method method = Method::mqm_full;
    ForcingMode forcing = ForcingMode::none;
    int threads = 4;
    int relax_depth = -1;
    double relax_violation_tolerance = 1e-3;
    bool conditional_mean = true;
    bool root_mqm_warmup = true;
    bool prefix_lifting = true;
    double time_limit_s = 120.0;
    bool ray_pool = false;
    bool batch_cuts = false;
    bool two_term = false;
    bool plain_def = false;
    bool strict_gap = false;
    bool root_only = false;
    bool truncation = true;
    bool node_cuts = true;
    bool numerical_emphasis = false;
    std::filesystem::path input;
    std::filesystem::path json_out;
    std::filesystem::path dump_sol;
};

struct CutRow {
    std::vector<int> indices;
    std::vector<double> values;
    double rhs = 0.0;
    char sense = 'G';
    std::string kind;
};

struct SolveResult {
    std::string instance;
    std::string method;
    std::string forcing_mode;
    std::string status;
    int status_code = 0;
    int reduce = -1;
    std::string cplex_version;
    std::uint64_t fallback_cuts = 0;
    std::uint64_t unresolved = 0;
    std::uint64_t scenario_cuts = 0;
    std::uint64_t metric_stronger = 0;
    std::uint64_t rays = 0;
    int warm_rounds = 0;
    int warm_retained = 0;
    double root_lp_base = 0.0;
    double root_lp_final = 0.0;
    double root_warm_s = 0.0;
    double bc_time_s = 0.0;
    double total_time_s = 0.0;
    std::uint64_t bc_nodes = 0;
    std::uint64_t flowmis_lp_calls = 0;
    double avg_flowmis_lp_ms = 0.0;
    std::uint64_t ray_pool_hits = 0;
    std::uint64_t mincut_cuts = 0;
    std::uint64_t forcing_rows_added = 0;
    std::uint64_t mqm_q_cuts = 0;
    std::uint64_t mqm_mix_cuts = 0;
    double best_bound = 0.0;
    double incumbent = 0.0;
    double gap_pct = 0.0;
    std::uint64_t open_arcs = 0;
    double open_arcs_ratio = 0.0;
    bool has_incumbent = false;
    std::string error;
    std::vector<double> solution_y;
    std::vector<double> solution_z;
};

class JsonWriter {
public:
    static void write_result(const std::filesystem::path& path,
                             const SolveResult& result,
                             int nodes, int arcs, int commodities, int scenarios);
    static void write_solution(const std::filesystem::path& path, const SolveResult& result);
    static std::string escape(const std::string& text);
};

std::string to_string(Method method);
std::string to_string(ForcingMode mode);
Method parse_method(const std::string& value);
ForcingMode parse_forcing(const std::string& value);

}  // namespace jcc
