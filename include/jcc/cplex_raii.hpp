#pragma once

#include <ilcplex/cplex.h>
#include <ilcplex/cplexx.h>

#include <stdexcept>
#include <string>

namespace jcc {

class CplexError final : public std::runtime_error {
public:
    CplexError(int code, const std::string& call_site, const std::string& detail);
    int code() const noexcept { return code_; }
    const std::string& call_site() const noexcept { return call_site_; }
private:
    int code_;
    std::string call_site_;
};

void check_cpx(int status, CPXCENVptr env, const char* call_site);

class CplexEnv final {
public:
    CplexEnv();
    ~CplexEnv();
    CplexEnv(const CplexEnv&) = delete;
    CplexEnv& operator=(const CplexEnv&) = delete;
    CplexEnv(CplexEnv&& other) noexcept;
    CplexEnv& operator=(CplexEnv&& other) noexcept;
    CPXENVptr get() const noexcept { return env_; }
private:
    CPXENVptr env_ = nullptr;
};

class CplexProblem final {
public:
    CplexProblem(CplexEnv& env, const std::string& name);
    ~CplexProblem();
    CplexProblem(const CplexProblem&) = delete;
    CplexProblem& operator=(const CplexProblem&) = delete;
    CplexProblem(CplexProblem&& other) noexcept;
    CplexProblem& operator=(CplexProblem&& other) noexcept;
    CPXLPptr get() const noexcept { return lp_; }
    CPXENVptr env() const noexcept { return env_; }
private:
    CPXENVptr env_ = nullptr;
    CPXLPptr lp_ = nullptr;
};

void set_cplex_threads(CplexEnv& env, int threads);
void set_cplex_common_mip(CplexEnv& env, double time_limit_s, int threads,
                          bool deterministic);

}  // namespace jcc
