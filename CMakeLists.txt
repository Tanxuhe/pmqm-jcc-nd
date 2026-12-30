cmake_minimum_required(VERSION 3.20)
project(jcc_mqm_cpp LANGUAGES CXX)
enable_testing()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL")

set(CPLEX_STUDIO_DIR "$ENV{CPLEX_STUDIO_DIR}" CACHE PATH
    "Root of the IBM ILOG CPLEX Optimization Studio installation")
if(NOT CPLEX_STUDIO_DIR)
    message(FATAL_ERROR "Set CPLEX_STUDIO_DIR or pass -DCPLEX_STUDIO_DIR=<CPLEX Studio root>.")
endif()
set(CPLEX_INCLUDE_DIR "${CPLEX_STUDIO_DIR}/cplex/include")
set(CPLEX_HEADER "${CPLEX_INCLUDE_DIR}/ilcplex/cplex.h")
set(CPLEXX_HEADER "${CPLEX_INCLUDE_DIR}/ilcplex/cplexx.h")
set(CPLEX_DLL "${CPLEX_STUDIO_DIR}/cplex/bin/x64_win64/cplex2220.dll")
set(_cplex_lib_candidates
    "${CPLEX_STUDIO_DIR}/cplex/lib/x64_windows/stat_mda/cplex2220.lib"
    "${CPLEX_STUDIO_DIR}/cplex/lib/x64_windows_msvc14/stat_mda/cplex2220.lib")
if(NOT EXISTS "${CPLEX_HEADER}" OR NOT EXISTS "${CPLEXX_HEADER}" OR NOT EXISTS "${CPLEX_DLL}")
    message(FATAL_ERROR "CPLEX 22.2 headers or DLL are missing from ${CPLEX_STUDIO_DIR}.")
endif()
set(CPLEX_LIBRARY "")
foreach(_candidate IN LISTS _cplex_lib_candidates)
    if(EXISTS "${_candidate}")
        set(CPLEX_LIBRARY "${_candidate}")
        break()
    endif()
endforeach()
if(NOT CPLEX_LIBRARY)
    message(FATAL_ERROR "CPLEX 22.2 MSVC x64 import library was not found.")
endif()

add_library(CPLEX::CAPI UNKNOWN IMPORTED)
set_target_properties(CPLEX::CAPI PROPERTIES
    IMPORTED_LOCATION "${CPLEX_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${CPLEX_INCLUDE_DIR}")
find_package(Threads REQUIRED)

add_library(jcc_core STATIC
    src/types.cpp
    src/cplex_raii.cpp
    src/affinity.cpp
    src/instance.cpp
    src/graph_algs.cpp
    src/flowmis_oracle.cpp
    src/mqm_separator.cpp
    src/ray_pool.cpp
    src/master_solver.cpp)
target_include_directories(jcc_core PUBLIC "${PROJECT_SOURCE_DIR}/include")
target_link_libraries(jcc_core PUBLIC CPLEX::CAPI Threads::Threads)
target_compile_definitions(jcc_core PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)

add_executable(jcc_solver src/main.cpp)
target_link_libraries(jcc_solver PRIVATE jcc_core)
add_executable(jcc_tests tests/test_suite.cpp)
target_link_libraries(jcc_tests PRIVATE jcc_core)
add_test(NAME jcc_tests COMMAND jcc_tests)
target_compile_definitions(jcc_tests PRIVATE JCC_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/fixtures")

foreach(_target jcc_core jcc_solver jcc_tests)
    if(MSVC)
        target_compile_options(${_target} PRIVATE /arch:AVX2 /W4 /EHsc
            "$<$<CONFIG:Release>:/O2>")
    endif()
endforeach()

foreach(_target jcc_solver jcc_tests)
    add_custom_command(TARGET ${_target} POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different
            "${CPLEX_DLL}" "$<TARGET_FILE_DIR:${_target}>"
        COMMENT "Copying CPLEX 22.2 runtime next to ${_target}")
endforeach()

message(STATUS "CPLEX C API: ${CPLEX_HEADER}")
message(STATUS "CPLEX CPXX API: ${CPLEXX_HEADER}")
message(STATUS "CPLEX import library: ${CPLEX_LIBRARY}")
message(STATUS "CPLEX runtime DLL: ${CPLEX_DLL}")

