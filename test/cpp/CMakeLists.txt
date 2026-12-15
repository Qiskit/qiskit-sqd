# This code is a Qiskit project.
#
# (C) Copyright IBM 2026.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

# Standalone tests for the extension's C++ helpers.  Independent of the
# top-level project, so they build without Python or nanobind; see the `cpp`
# tox environment.
cmake_minimum_required(VERSION 3.15...3.30)
project(qiskit_sqd_accel_tests LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

enable_testing()

add_executable(test_dynamic_bitset test_dynamic_bitset.cpp)
target_include_directories(test_dynamic_bitset PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../src")
# libstdc++'s assertions bounds-check the std::vector inside the bitset, so an
# out-of-range block index aborts instead of reading neighboring memory.
target_compile_options(test_dynamic_bitset PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/W4> $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wall -Wextra>)
target_compile_definitions(test_dynamic_bitset PRIVATE $<$<CXX_COMPILER_ID:GNU>:_GLIBCXX_ASSERTIONS>)

add_test(NAME dynamic_bitset COMMAND test_dynamic_bitset)
