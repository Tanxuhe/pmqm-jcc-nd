#include "jcc/affinity.hpp"
#include "jcc/instance.hpp"
#include "jcc/master_solver.hpp"
#include "jcc/types.hpp"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void print_usage() {
    std::cout << "Usage: jcc_solver.exe --input <file.jcc> --method <def|def_benders|wouda24|luedtke_raw|mqm_lazy|mqm_full|par_mqm_full>\n"
                 "       --threads <1|2|4> --timelimit <sec> [--forcing <none|dynamic|mincut>] (default: none)\n"
                 "       [--relax-depth <int>] (default: -1) [--relax-tol <positive>] (default: 1e-3)\n"
                 "       [--conditional-mean <0|1>] [--root-mqm-warmup <0|1>]\n"
                 "       [--prefix-lifting <0|1>] (default: 1)\n"
                 "       [--ray-pool <0|1>] [--truncation <0|1>] [--node-cuts <0|1>]\n"
                 "       [--batch-cuts 0|1] [--two-term 0|1] [--plain-def 0|1] [--strict-gap 0|1] [--root-only 0|1]\n"
                 "       [--numerical-emphasis <0|1>] [--json-out <file.json>] [--dump-sol <file.json>]\n";
}

bool parse_bool_flag(const std::string& text,const std::string& option) {
    if(text=="0")return false;if(text=="1")return true;
    throw std::invalid_argument(option+" must be 0 or 1");
}

}  // namespace

int main(int argc,char** argv) {
    try {
        jcc::Config config;bool have_input=false;bool have_method=false;bool have_threads=false;bool have_limit=false;
        for(int i=1;i<argc;++i){
            const std::string arg=argv[i];
            if(arg=="--help"||arg=="-h"){print_usage();return 0;}
            auto next_value=[&](const std::string& option)->std::string {
                if(i+1>=argc)throw std::invalid_argument("Missing value for "+option);
                return argv[++i];
            };
            if(arg=="--input"){config.input=next_value(arg);have_input=true;}
            else if(arg=="--method"){config.method=jcc::parse_method(next_value(arg));have_method=true;}
            else if(arg=="--threads"){config.threads=std::stoi(next_value(arg));have_threads=true;}
            else if(arg=="--timelimit"){config.time_limit_s=std::stod(next_value(arg));have_limit=true;}
            else if(arg=="--forcing")config.forcing=jcc::parse_forcing(next_value(arg));
            else if(arg=="--relax-depth")config.relax_depth=std::stoi(next_value(arg));
            else if(arg=="--relax-tol")config.relax_violation_tolerance=std::stod(next_value(arg));
            else if(arg=="--conditional-mean")config.conditional_mean=parse_bool_flag(next_value(arg),arg);
            else if(arg=="--root-mqm-warmup")config.root_mqm_warmup=parse_bool_flag(next_value(arg),arg);
            else if(arg=="--prefix-lifting")config.prefix_lifting=parse_bool_flag(next_value(arg),arg);
            else if(arg=="--ray-pool")config.ray_pool=parse_bool_flag(next_value(arg),arg);
            else if(arg=="--truncation")config.truncation=parse_bool_flag(next_value(arg),arg);
            else if(arg=="--node-cuts")config.node_cuts=parse_bool_flag(next_value(arg),arg);
            else if(arg=="--batch-cuts")config.batch_cuts=parse_bool_flag(next_value(arg),arg);
            else if(arg=="--two-term")config.two_term=parse_bool_flag(next_value(arg),arg);
            else if(arg=="--plain-def")config.plain_def=parse_bool_flag(next_value(arg),arg);
            else if(arg=="--strict-gap")config.strict_gap=parse_bool_flag(next_value(arg),arg);
            else if(arg=="--root-only")config.root_only=parse_bool_flag(next_value(arg),arg);
            else if(arg=="--numerical-emphasis")config.numerical_emphasis=parse_bool_flag(next_value(arg),arg);
            else if(arg=="--json-out")config.json_out=next_value(arg);
            else if(arg=="--dump-sol")config.dump_sol=next_value(arg);
            else throw std::invalid_argument("Unknown argument: "+arg);
        }
        if(!have_input||!have_method||!have_threads||!have_limit){print_usage();throw std::invalid_argument("--input, --method, --threads, and --timelimit are required");}
        if(config.root_only && (config.method==jcc::Method::def || config.method==jcc::Method::def_benders || config.root_mqm_warmup))
            throw std::invalid_argument("--root-only requires a decomposition and --root-mqm-warmup 0");
        if(config.batch_cuts && config.method!=jcc::Method::wouda24)
            throw std::invalid_argument("--batch-cuts requires wouda24");
        if(config.plain_def && config.method!=jcc::Method::def && config.method!=jcc::Method::def_benders)
            throw std::invalid_argument("--plain-def requires def or def_benders");
        if(config.two_term && (!config.prefix_lifting || config.ray_pool))
            throw std::invalid_argument("--two-term requires prefix lifting and no ray pool");
        if(config.threads!=1&&config.threads!=2&&config.threads!=4)throw std::invalid_argument("--threads only accepts 1, 2, or 4");
        if(config.relax_depth < -1||config.relax_depth>64)throw std::invalid_argument("--relax-depth must be -1 or in [0,64]");
        if(!std::isfinite(config.relax_violation_tolerance)||config.relax_violation_tolerance<=0.0||config.relax_violation_tolerance>1.0)
            throw std::invalid_argument("--relax-tol must be finite and in (0,1]");
        if(!std::isfinite(config.time_limit_s)||config.time_limit_s<=0.0)throw std::invalid_argument("--timelimit must be positive and finite");
        const jcc::AffinityInfo affinity=jcc::bind_process_to_pcores(config.threads);
        std::cout << "Affinity bound to P-core mask 0x" << std::hex << affinity.requested_mask << std::dec
                  << " (threads=" << config.threads << ", efficiency class="
                  << static_cast<unsigned>(affinity.highest_efficiency_class) << ")\n";
        jcc::Instance instance=jcc::Instance::load_from_file(config.input);
        const int n_nodes=instance.n_nodes;
        const int n_arcs=static_cast<int>(instance.arcs.size());
        const int n_commodities=static_cast<int>(instance.commodities.size());
        const int n_scenarios=instance.n_scenarios;
        const bool trace_lifetime=std::getenv("JCC_TRACE_LIFETIME")!=nullptr;
        if(trace_lifetime)std::cerr<<"[JCC_LIFETIME] solver.construct.begin\n";
        jcc::SolveResult result;
        {
            jcc::MasterSolver solver(std::move(instance),config);
            result=solver.solve();
            if(trace_lifetime)std::cerr<<"[JCC_LIFETIME] solver.solve.return\n";
        }
        if(trace_lifetime)std::cerr<<"[JCC_LIFETIME] solver.destructed\n";
        std::cout << std::fixed << std::setprecision(6)
                  << "instance=" << result.instance << " method=" << result.method
                  << " forcing=" << result.forcing_mode << " status=" << result.status << '\n'
                  << "root_lp_base=" << result.root_lp_base << " root_lp_final=" << result.root_lp_final
                  << " root_warm_s=" << result.root_warm_s << " bc_time_s=" << result.bc_time_s
                  << " total_time_s=" << result.total_time_s << " nodes=" << result.bc_nodes << '\n'
                  << "FlowMIS_calls=" << result.flowmis_lp_calls << " avg_FlowMIS_ms=" << result.avg_flowmis_lp_ms
                  << " ray_pool_hits=" << result.ray_pool_hits << " mincut_cuts=" << result.mincut_cuts
                  << " forcing_rows=" << result.forcing_rows_added << " MQM_q=" << result.mqm_q_cuts
                  << " MQM_mix=" << result.mqm_mix_cuts << " open_arcs=" << result.open_arcs
                  << " open_arcs_ratio=" << result.open_arcs_ratio << '\n';
        if(result.has_incumbent)std::cout << "best_bound=" << result.best_bound << " incumbent=" << result.incumbent
                                      << " gap_pct=" << result.gap_pct << '\n';
        if(!result.error.empty())std::cerr << "solver_error=" << result.error << '\n';
        if(!config.json_out.empty()){
            if(trace_lifetime)std::cerr<<"[JCC_LIFETIME] json.write.begin\n";
            jcc::JsonWriter::write_result(config.json_out,result,n_nodes,n_arcs,n_commodities,n_scenarios);
            std::cout << "json_out=" << config.json_out.string() << '\n';
            if(trace_lifetime)std::cerr<<"[JCC_LIFETIME] json.write.end\n";
        }
        if(!config.dump_sol.empty() && result.has_incumbent){
            if(result.solution_y.empty()||result.solution_z.empty())
                throw std::runtime_error("Cannot dump a final solution without an incumbent vector");
            jcc::JsonWriter::write_solution(config.dump_sol,result);
            std::cout << "solution_dump=" << config.dump_sol.string() << '\n';
        }
        if(trace_lifetime)std::cerr<<"[JCC_LIFETIME] main.return\n";
        return result.error.empty()?0:3;
    } catch(const std::exception& ex) {
        std::cerr << "ERROR: " << ex.what() << '\n';
        return 2;
    }
}
