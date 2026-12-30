#include "jcc/cplex_raii.hpp"

#include <array>
#include <exception>
#include <sstream>
#include <utility>

namespace jcc {

CplexError::CplexError(int code, const std::string& call_site, const std::string& detail)
    : std::runtime_error(call_site + " failed (" + std::to_string(code) + "): " + detail),
      code_(code), call_site_(call_site) {}

void check_cpx(int status, CPXCENVptr env, const char* call_site) {
    if (status == 0) return;
    std::array<char, CPXMESSAGEBUFSIZE> buffer{};
    std::string detail = "unknown CPLEX error";
    if (env != nullptr) {
        const char* message = CPXXgeterrorstring(env, status, buffer.data());
        if (message != nullptr && buffer[0] != '\0') detail = buffer.data();
    }
    throw CplexError(status, call_site == nullptr ? "CPLEX call" : call_site, detail);
}

CplexEnv::CplexEnv() {
    int status = 0;
    env_ = CPXXopenCPLEX(&status);
    if (env_ == nullptr) check_cpx(status == 0 ? CPXERR_NO_MEMORY : status, nullptr, "CPXXopenCPLEX");
}

CplexEnv::~CplexEnv() {
    if (env_ != nullptr) {
        const int status=CPXXcloseCPLEX(&env_);
        if(status!=0)std::terminate();
    }
}

CplexEnv::CplexEnv(CplexEnv&& other) noexcept : env_(std::exchange(other.env_, nullptr)) {}

CplexEnv& CplexEnv::operator=(CplexEnv&& other) noexcept {
    if (this != &other) {
        if (env_ != nullptr) {
            const int status=CPXXcloseCPLEX(&env_);
            if(status!=0)std::terminate();
        }
        env_ = std::exchange(other.env_, nullptr);
    }
    return *this;
}

CplexProblem::CplexProblem(CplexEnv& env, const std::string& name) : env_(env.get()) {
    int status = 0;
    lp_ = CPXXcreateprob(env_, &status, name.c_str());
    if (lp_ == nullptr) check_cpx(status == 0 ? CPXERR_NO_MEMORY : status, env_, "CPXXcreateprob");
}

CplexProblem::~CplexProblem() {
    if (lp_ != nullptr) {
        const int status=CPXXfreeprob(env_, &lp_);
        if(status!=0)std::terminate();
    }
}

CplexProblem::CplexProblem(CplexProblem&& other) noexcept
    : env_(std::exchange(other.env_, nullptr)), lp_(std::exchange(other.lp_, nullptr)) {}

CplexProblem& CplexProblem::operator=(CplexProblem&& other) noexcept {
    if (this != &other) {
        if (lp_ != nullptr && env_ != nullptr) {
            const int status=CPXXfreeprob(env_, &lp_);
            if(status!=0)std::terminate();
        }
        env_ = std::exchange(other.env_, nullptr);
        lp_ = std::exchange(other.lp_, nullptr);
    }
    return *this;
}

void set_cplex_threads(CplexEnv& env, int threads) {
    check_cpx(CPXXsetintparam(env.get(), CPXPARAM_Threads, threads), env.get(),
              "CPXXsetintparam(CPXPARAM_Threads)");
}

void set_cplex_common_mip(CplexEnv& env, double time_limit_s, int threads,
                          bool deterministic) {
    set_cplex_threads(env, threads);
    check_cpx(CPXXsetdblparam(env.get(), CPXPARAM_WorkMem, 4096.0), env.get(), "CPXXsetdblparam(WorkMem)");
    check_cpx(CPXXsetdblparam(env.get(), CPXPARAM_MIP_Limits_TreeMemory, 12000.0), env.get(), "CPXXsetdblparam(TreeMemory)");
    check_cpx(CPXXsetdblparam(env.get(), CPXPARAM_TimeLimit, time_limit_s), env.get(), "CPXXsetdblparam(TimeLimit)");
    check_cpx(CPXXsetintparam(env.get(), CPXPARAM_Preprocessing_Reduce, CPX_PREREDUCE_PRIMALONLY), env.get(), "CPXXsetintparam(Preprocessing_Reduce)");
    check_cpx(CPXXsetdblparam(env.get(), CPXPARAM_MIP_Tolerances_MIPGap, 1e-4), env.get(), "CPXXsetdblparam(MIPGap)");
    check_cpx(CPXXsetdblparam(env.get(), CPXPARAM_MIP_Tolerances_AbsMIPGap, 1e-6), env.get(), "CPXXsetdblparam(AbsMIPGap)");
    if (deterministic) {
        check_cpx(CPXXsetintparam(env.get(), CPXPARAM_Parallel, CPX_PARALLEL_DETERMINISTIC), env.get(), "CPXXsetintparam(Parallel)");
    }
}

}  // namespace jcc
