#include "jcc/types.hpp"

#include <fstream>
#include <iomanip>
#include <stdexcept>

namespace jcc {

std::string to_string(Method method) {
    switch (method) {
        case Method::def: return "def";
        case Method::def_benders: return "def_benders";
        case Method::wouda24: return "wouda24";
        case Method::luedtke_raw: return "luedtke_raw";
        case Method::mqm_lazy: return "mqm_lazy";
        case Method::mqm_full: return "mqm_full";
        case Method::par_mqm_full: return "par_mqm_full";
    }
    return "unknown";
}

std::string to_string(ForcingMode mode) {
    switch (mode) {
        case ForcingMode::none: return "none";
        case ForcingMode::dynamic: return "dynamic";
        case ForcingMode::mincut: return "mincut";
    }
    return "unknown";
}

Method parse_method(const std::string& value) {
    if (value == "def") return Method::def;
    if (value == "def_benders") return Method::def_benders;
    if (value == "wouda24") return Method::wouda24;
    if (value == "luedtke_raw") return Method::luedtke_raw;
    if (value == "mqm_lazy") return Method::mqm_lazy;
    if (value == "mqm_full") return Method::mqm_full;
    if (value == "par_mqm_full") return Method::par_mqm_full;
    throw std::invalid_argument("Unsupported --method value: " + value);
}

ForcingMode parse_forcing(const std::string& value) {
    if (value == "none") return ForcingMode::none;
    if (value == "dynamic") return ForcingMode::dynamic;
    if (value == "mincut") return ForcingMode::mincut;
    throw std::invalid_argument("Unsupported --forcing value: " + value);
}

std::string JsonWriter::escape(const std::string& text) {
    std::string out; out.reserve(text.size()+2);
    for (const char ch : text) {
        switch (ch) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: out += ch; break;
        }
    }
    return out;
}

void JsonWriter::write_result(const std::filesystem::path& path,
                              const SolveResult& result,
                              int nodes, int arcs, int commodities, int scenarios) {
    std::ofstream stream(path, std::ios::binary);
    if (!stream) throw std::runtime_error("Cannot write JSON file: " + path.string());
    stream << std::setprecision(17)
           << "{\n"
           << "  \"instance\": \"" << escape(result.instance) << "\",\n"
           << "  \"n_nodes\": " << nodes << ",\n"
           << "  \"n_arcs\": " << arcs << ",\n"
           << "  \"n_commodities\": " << commodities << ",\n"
           << "  \"n_scenarios\": " << scenarios << ",\n"
           << "  \"method\": \"" << escape(result.method) << "\",\n"
           << "  \"forcing_mode\": \"" << escape(result.forcing_mode) << "\",\n"
           << "  \"status\": \"" << escape(result.status) << "\",\n"
           << "  \"cplex_version\": \"" << escape(result.cplex_version) << "\",\n"
           << "  \"status_code\": " << result.status_code << ",\n"
           << "  \"reduce\": " << result.reduce << ",\n"
           << "  \"fallback_cuts\": " << result.fallback_cuts << ",\n"
           << "  \"unresolved\": " << result.unresolved << ",\n"
           << "  \"scenario_cuts\": " << result.scenario_cuts << ",\n"
           << "  \"rays\": " << result.rays << ",\n"
           << "  \"metric_stronger\": " << result.metric_stronger << ",\n"
           << "  \"warm_rounds\": " << result.warm_rounds << ",\n"
           << "  \"warm_retained\": " << result.warm_retained << ",\n"
           << "  \"root_lp_base\": " << result.root_lp_base << ",\n"
           << "  \"root_lp_final\": " << result.root_lp_final << ",\n"
           << "  \"root_warm_s\": " << result.root_warm_s << ",\n"
           << "  \"bc_time_s\": " << result.bc_time_s << ",\n"
           << "  \"total_time_s\": " << result.total_time_s << ",\n"
           << "  \"bc_nodes\": " << result.bc_nodes << ",\n"
           << "  \"flowmis_lp_calls\": " << result.flowmis_lp_calls << ",\n"
           << "  \"avg_flowmis_lp_ms\": " << result.avg_flowmis_lp_ms << ",\n"
           << "  \"ray_pool_hits\": " << result.ray_pool_hits << ",\n"
           << "  \"mincut_cuts\": " << result.mincut_cuts << ",\n"
           << "  \"forcing_rows_added\": " << result.forcing_rows_added << ",\n"
           << "  \"mqm_q_cuts\": " << result.mqm_q_cuts << ",\n"
           << "  \"mqm_mix_cuts\": " << result.mqm_mix_cuts << ",\n"
           << "  \"best_bound\": " << result.best_bound << ",\n"
           << "  \"incumbent\": " << result.incumbent << ",\n"
           << "  \"gap_pct\": " << result.gap_pct << ",\n"
           << "  \"open_arcs\": " << result.open_arcs << ",\n"
           << "  \"open_arcs_ratio\": " << result.open_arcs_ratio << ",\n"
           << "  \"has_incumbent\": " << (result.has_incumbent ? "true" : "false") << ",\n"
           << "  \"error\": \"" << escape(result.error) << "\"\n"
           << "}\n";
    if (!stream) throw std::runtime_error("Failed while writing JSON file: " + path.string());
}

void JsonWriter::write_solution(const std::filesystem::path& path, const SolveResult& result) {
    std::ofstream stream(path, std::ios::binary);
    if (!stream) throw std::runtime_error("Cannot write solution JSON file: " + path.string());
    stream << std::setprecision(17)
           << "{\n"
           << "  \"instance\": \"" << escape(result.instance) << "\",\n"
           << "  \"method\": \"" << escape(result.method) << "\",\n"
           << "  \"status\": \"" << escape(result.status) << "\",\n"
           << "  \"objective\": " << result.incumbent << ",\n"
           << "  \"has_incumbent\": " << (result.has_incumbent ? "true" : "false") << ",\n"
           << "  \"y\": [";
    for (std::size_t index = 0; index < result.solution_y.size(); ++index) {
        if (index != 0) stream << ", ";
        stream << result.solution_y[index];
    }
    stream << "],\n  \"z\": [";
    for (std::size_t index = 0; index < result.solution_z.size(); ++index) {
        if (index != 0) stream << ", ";
        stream << result.solution_z[index];
    }
    stream << "]\n}\n";
    if (!stream) throw std::runtime_error("Failed while writing solution JSON file: " + path.string());
}

}  // namespace jcc
