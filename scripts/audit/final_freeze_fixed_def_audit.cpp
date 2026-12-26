#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "jcc/affinity.hpp"
#include "jcc/cplex_raii.hpp"
#include "jcc/flowmis_oracle.hpp"
#include "jcc/graph_algs.hpp"
#include "jcc/instance.hpp"
#include "jcc/mqm_separator.hpp"
#include "jcc/ray_pool.hpp"
#include "jcc/types.hpp"

#define private public
#include "jcc/master_solver.hpp"
#undef private

namespace {

std::vector<double> read_array(const std::string& text, const std::string& key) {
    const std::string needle = "\"" + key + "\"";
    const std::size_t key_pos = text.find(needle);
    if (key_pos == std::string::npos) throw std::runtime_error("missing solution key: " + key);
    const std::size_t open = text.find('[', key_pos + needle.size());
    const std::size_t close = text.find(']', open == std::string::npos ? key_pos : open + 1);
    if (open == std::string::npos || close == std::string::npos)
        throw std::runtime_error("malformed solution array: " + key);
    std::vector<double> values;
    std::stringstream stream(text.substr(open + 1, close - open - 1));
    std::string item;
    while (std::getline(stream, item, ',')) {
        const auto first = item.find_first_not_of(" \t\r\n");
        if (first == std::string::npos) continue;
        const auto last = item.find_last_not_of(" \t\r\n");
        values.push_back(std::stod(item.substr(first, last - first + 1)));
    }
    return values;
}

std::string json_escape(const std::string& input) {
    std::string output;
    for (const char c : input) {
        if (c == '\\' || c == '"') output.push_back('\\');
        if (c == '\n') { output += "\\n"; continue; }
        if (c == '\r') { output += "\\r"; continue; }
        output.push_back(c);
    }
    return output;
}

struct Trial {
    std::string benders;
    std::string status;
    int status_code = 0;
    bool has_objective = false;
    double objective = 0.0;
    bool has_primal_residual = false;
    double max_primal_infeas = 0.0;
    double seconds = 0.0;
    std::string error;
};

Trial solve_fixed(jcc::MasterSolver& solver, jcc::CplexEnv& env,
                  jcc::CplexProblem& problem, int benders_strategy,
                  const std::string& benders_name) {
    using Clock = std::chrono::steady_clock;
    Trial result;
    result.benders = benders_name;
    try {
        jcc::check_cpx(CPXXsetintparam(env.get(), CPXPARAM_Benders_Strategy, benders_strategy),
                       env.get(), "set fixed-solution Benders strategy");
        jcc::check_cpx(CPXXsetintparam(env.get(), CPXPARAM_Threads, 1), env.get(),
                       "set fixed-solution threads");
        jcc::check_cpx(CPXXsetintparam(env.get(), CPXPARAM_Parallel,
                                       CPX_PARALLEL_DETERMINISTIC), env.get(),
                       "set fixed-solution deterministic parallel mode");
        jcc::check_cpx(CPXXsetdblparam(env.get(), CPXPARAM_TimeLimit, 45.0), env.get(),
                       "set fixed-solution time limit");
        const auto started = Clock::now();
        jcc::check_cpx(CPXXmipopt(env.get(), problem.get()), env.get(),
                       "fixed-solution DEF CPXXmipopt");
        result.seconds = std::chrono::duration<double>(Clock::now() - started).count();
        result.status_code = CPXXgetstat(env.get(), problem.get());
        char status_buffer[CPXMESSAGEBUFSIZE]{};
        const char* status = CPXXgetstatstring(env.get(), result.status_code, status_buffer);
        result.status = status != nullptr ? status : status_buffer;
        if (result.status.empty()) result.status = "status_" + std::to_string(result.status_code);
        double value = 0.0;
        if (CPXXgetobjval(env.get(), problem.get(), &value) == 0) {
            result.has_objective = true;
            result.objective = value;
        }
        double infeas = 0.0;
        if (CPXXgetdblquality(env.get(), problem.get(), &infeas,
                              CPX_MAX_PRIMAL_INFEAS) == 0) {
            result.has_primal_residual = true;
            result.max_primal_infeas = infeas;
        }
    } catch (const std::exception& error) {
        result.error = error.what();
    }
    (void)solver;
    return result;
}

void write_trial(std::ostream& out, const Trial& t) {
    out << "      {\"benders\":\"" << json_escape(t.benders) << "\",\"status\":\""
        << json_escape(t.status) << "\",\"status_code\":" << t.status_code
        << ",\"objective\":";
    if (t.has_objective) out << std::setprecision(15) << t.objective; else out << "null";
    out << ",\"max_primal_infeas\":";
    if (t.has_primal_residual) out << std::setprecision(15) << t.max_primal_infeas; else out << "null";
    out << ",\"total_time_s\":" << std::setprecision(15) << t.seconds
        << ",\"error\":\"" << json_escape(t.error) << "\"}";
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 5) {
        std::cerr << "usage: fixed_def_audit <instance.jcc> <pmqm_solution.json> <expected_objective> <out.json>\n";
        return 2;
    }
    try {
        const std::string instance_path = argv[1];
        const std::string solution_path = argv[2];
        const double expected_objective = std::stod(argv[3]);
        const std::string output_path = argv[4];
        std::ifstream solution_file(solution_path);
        if (!solution_file) throw std::runtime_error("cannot open solution JSON");
        const std::string solution_json((std::istreambuf_iterator<char>(solution_file)),
                                        std::istreambuf_iterator<char>());
        const std::vector<double> y = read_array(solution_json, "y");
        const std::vector<double> z = read_array(solution_json, "z");
        const jcc::Instance instance = jcc::Instance::load_from_file(instance_path);
        if (y.size() != instance.arcs.size() || z.size() != static_cast<std::size_t>(instance.n_scenarios))
            throw std::runtime_error("fixed PMQM vector dimensions do not match instance");
        for (double value : y) if (std::abs(value - std::round(value)) > 1e-8)
            throw std::runtime_error("PMQM y is not binary within 1e-8");
        for (double value : z) if (std::abs(value - std::round(value)) > 1e-8)
            throw std::runtime_error("PMQM z is not binary within 1e-8");

        jcc::Config config;
        config.method = jcc::Method::def;
        config.forcing = jcc::ForcingMode::none;
        config.threads = 1;
        config.time_limit_s = 45.0;
        jcc::MasterSolver solver(instance, config);
        jcc::CplexEnv env;
        jcc::CplexProblem problem(env, "jcc_fixed_def_forensic_audit");
        jcc::MasterSolver::VariableLayout layout;
        solver.build_deterministic_equivalent(env, problem, layout);

        const int A = static_cast<int>(instance.arcs.size());
        const int S = instance.n_scenarios;
        std::vector<int> indices;
        std::vector<char> bound_sides;
        std::vector<double> bounds;
        indices.reserve(static_cast<std::size_t>(2 * (A + S)));
        bound_sides.reserve(static_cast<std::size_t>(2 * (A + S)));
        bounds.reserve(static_cast<std::size_t>(2 * (A + S)));
        auto fix = [&](int index, double value) {
            indices.push_back(index); bound_sides.push_back('L'); bounds.push_back(value);
            indices.push_back(index); bound_sides.push_back('U'); bounds.push_back(value);
        };
        double z_sum = 0.0;
        double max_binary_rounding = 0.0;
        for (int a = 0; a < A; ++a) {
            const double value = std::round(y[static_cast<std::size_t>(a)]);
            max_binary_rounding = std::max(max_binary_rounding, std::abs(y[static_cast<std::size_t>(a)] - value));
            fix(a, value);
        }
        for (int s = 0; s < S; ++s) {
            const double value = std::round(z[static_cast<std::size_t>(s)]);
            max_binary_rounding = std::max(max_binary_rounding, std::abs(z[static_cast<std::size_t>(s)] - value));
            z_sum += value;
            fix(A + s, value);
        }
        jcc::check_cpx(CPXXchgbds(env.get(), problem.get(), static_cast<CPXDIM>(indices.size()),
                                   indices.data(), bound_sides.data(), bounds.data()), env.get(),
                       "fix DEF y,z bounds to PMQM solution");

        const Trial off = solve_fixed(solver, env, problem, CPX_BENDERSSTRATEGY_OFF, "off");
        const Trial full = solve_fixed(solver, env, problem, CPX_BENDERSSTRATEGY_FULL, "full");
        const double design_cost = [&]() {
            double value = 0.0;
            for (int a = 0; a < A; ++a) value += instance.arcs[static_cast<std::size_t>(a)].fixed_cost *
                                                 std::round(y[static_cast<std::size_t>(a)]);
            return value;
        }();

        std::ofstream out(output_path, std::ios::trunc);
        if (!out) throw std::runtime_error("cannot write output JSON");
        out << "{\n  \"instance\":\"" << json_escape(instance.name) << "\",\n"
            << "  \"instance_file\":\"" << json_escape(instance_path) << "\",\n"
            << "  \"solution_file\":\"" << json_escape(solution_path) << "\",\n"
            << "  \"n_nodes\":" << instance.n_nodes << ",\"n_arcs\":" << A
            << ",\"n_commodities\":" << instance.commodities.size()
            << ",\"n_scenarios\":" << S << ",\"k_alpha\":" << instance.k_alpha << ",\n"
            << "  \"expected_objective\":" << std::setprecision(15) << expected_objective << ",\n"
            << "  \"fixed_design_cost\":" << design_cost << ",\n"
            << "  \"z_sum\":" << z_sum << ",\"max_binary_rounding\":" << max_binary_rounding << ",\n"
            << "  \"model_builder\":\"MasterSolver::build_deterministic_equivalent compiled unchanged from src/master_solver.cpp into a separate audit executable; jcc_solver.exe untouched\",\n"
            << "  \"trials\":[\n";
        write_trial(out, off);
        out << ",\n";
        write_trial(out, full);
        out << "\n  ]\n}\n";
        if (!out) throw std::runtime_error("failed while writing output JSON");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "fixed_def_audit error: " << error.what() << '\n';
        return 1;
    }
}
