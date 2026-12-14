cmake_minimum_required(VERSION 3.22)

project(qubo_solvers VERSION 0.1.0 LANGUAGES C CXX)

# The C++ solvers: src/qubo_solvers/native holds the shared code (matrices, states, updates, PCG, the Python
# input code) and one folder per solver (annealer/, tabu/) with its core and bindings; it is the include root.
# The Python extension is one module, qubo_solvers/_native, with a function per solver. Tests are in tests/native,
# the annealer's native benchmark in benchmarks.
set(NATIVE "${CMAKE_CURRENT_SOURCE_DIR}/src/qubo_solvers/native")

# Every QS_* option can also be given as an environment variable of the same name, which is how
# the Python package build takes them (QS_PREFETCH_LOCALITY=LOW uv sync). A -D or cached value wins.
foreach(name OPENMP PYTHON SANITIZERS NATIVE_ARCH VECTOR_REPORT PREFETCH_LOCALITY
        TRIANGLE_PREFETCH_DISTANCE)
  if(DEFINED ENV{QS_${name}} AND NOT DEFINED QS_${name})
    set(QS_${name} "$ENV{QS_${name}}" CACHE STRING "from the environment")
  endif()
endforeach()

option(QS_OPENMP "Parallelize independent runs" ON)
option(QS_PYTHON "Build Python extension" ON)
option(QS_SANITIZERS "Enable address and undefined behavior sanitizers"
       OFF)
option(QS_NATIVE_ARCH "Use this host CPU instruction set (nonportable)"
       OFF)
option(QS_VECTOR_REPORT "Emit native experiment vectorization reports"
       OFF)
set(QS_PREFETCH_LOCALITY "HIGH" CACHE STRING
    "Software prefetch temporal locality: NONE, LOW, MODERATE or HIGH")
set_property(CACHE QS_PREFETCH_LOCALITY PROPERTY STRINGS
             NONE LOW MODERATE HIGH)
set(QS_TRIANGLE_PREFETCH_DISTANCE "32" CACHE STRING
    "Rows ahead prefetched in the triangle column walk (0 disables)")
if(NOT QS_PREFETCH_LOCALITY MATCHES "^(NONE|LOW|MODERATE|HIGH)$")
  message(FATAL_ERROR
          "QS_PREFETCH_LOCALITY must be NONE, LOW, MODERATE or HIGH")
endif()
if(NOT QS_TRIANGLE_PREFETCH_DISTANCE MATCHES "^[0-9]+$")
  message(FATAL_ERROR
          "QS_TRIANGLE_PREFETCH_DISTANCE must be a non-negative integer")
endif()

include(CTest)

add_library(pcg STATIC "${NATIVE}/vendor/pcg/pcg_basic.c")
set_target_properties(pcg PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(pcg PUBLIC "${NATIVE}/vendor/pcg")

add_library(qs_native STATIC "${NATIVE}/core.cpp")
set_target_properties(qs_native PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_features(qs_native PUBLIC cxx_std_20)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(qs_native PUBLIC -fno-exceptions -ffp-contract=off)
  if(QS_NATIVE_ARCH)
    target_compile_options(qs_native PUBLIC -march=native)
  endif()
  if(NOT QS_OPENMP)
    target_compile_options(qs_native PUBLIC -fopenmp-simd)
  endif()
elseif(MSVC)
  target_compile_options(qs_native PUBLIC /EHs-c-)
  target_compile_definitions(qs_native PUBLIC _HAS_EXCEPTIONS=0)
else()
  message(FATAL_ERROR
          "Configure the compiler flag that disables C++ exceptions")
endif()

target_compile_definitions(qs_native PUBLIC
                           "QS_BUILD_TYPE=\"${CMAKE_BUILD_TYPE}\""
                           "QS_PREFETCH_LOCALITY=QS_PREFETCH_LOCALITY_${QS_PREFETCH_LOCALITY}"
                           "QS_TRIANGLE_PREFETCH_DISTANCE=${QS_TRIANGLE_PREFETCH_DISTANCE}")
target_include_directories(qs_native PUBLIC "${NATIVE}")
target_link_libraries(qs_native PUBLIC pcg)

if(QS_OPENMP)
  find_package(OpenMP REQUIRED COMPONENTS CXX)
  target_link_libraries(qs_native PUBLIC OpenMP::OpenMP_CXX)
endif()

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(qs_native PRIVATE -Wall -Wextra -Wpedantic)
  if(QS_SANITIZERS)
    target_compile_options(qs_native PUBLIC -fsanitize=address,undefined
                           -fno-omit-frame-pointer)
    target_link_options(qs_native PUBLIC -fsanitize=address,undefined)
  endif()
endif()

if(QS_PYTHON)
  find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module)
  # One extension, qubo_solvers/_native: native/module.cpp and each solver's bindings.
  Python_add_library(_native MODULE WITH_SOABI "${NATIVE}/module.cpp"
                     "${NATIVE}/annealer/bindings.cpp" "${NATIVE}/tabu/bindings.cpp")
  target_link_libraries(_native PRIVATE qs_native)
  install(TARGETS _native LIBRARY DESTINATION qubo_solvers)
endif()

if(BUILD_TESTING)
  add_executable(test_native tests/native/test_native.cpp)
  target_link_libraries(test_native PRIVATE qs_native)
  add_test(NAME native COMMAND test_native)
  add_executable(test_variants tests/native/test_variants.cpp)
  target_link_libraries(test_variants PRIVATE qs_native)
  target_include_directories(test_variants PRIVATE
                             "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks")
  add_test(NAME variants COMMAND test_variants)
  add_executable(test_tabu tests/native/test_tabu.cpp)
  target_link_libraries(test_tabu PRIVATE qs_native)
  add_test(NAME tabu COMMAND test_tabu)
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_executable(benchmark_native benchmarks/benchmark.cpp)
    target_link_libraries(benchmark_native PRIVATE qs_native)
    target_include_directories(benchmark_native PRIVATE
                               "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks")
    target_compile_definitions(benchmark_native PRIVATE
                               "QS_EXPERIMENT_FLAGS=\"${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_RELEASE} | native_arch=${QS_NATIVE_ARCH} | ffp-contract=off | openmp=${QS_OPENMP}\"")
  endif()
  if(QS_VECTOR_REPORT)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
      target_compile_options(test_variants PRIVATE
                             "-fopt-info-vec-all=${CMAKE_BINARY_DIR}/vectorization_tests.txt")
      if(TARGET benchmark_native)
        target_compile_options(benchmark_native PRIVATE
                               "-fopt-info-vec-all=${CMAKE_BINARY_DIR}/vectorization_benchmark.txt")
      endif()
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
      target_compile_options(test_variants PRIVATE -Rpass=loop-vectorize
                             -Rpass-missed=loop-vectorize)
    endif()
  endif()
endif()
