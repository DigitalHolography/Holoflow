# Copyright 2026 Digital Holography Foundation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

add_executable(numpy_nodes_test nodes_test.cc)
target_link_libraries(numpy_nodes_test PRIVATE numpy)
add_test(NAME numpy::standalone COMMAND numpy_nodes_test)
set_tests_properties(numpy::standalone PROPERTIES LABELS gpu)

add_executable(numpy_optimizer_test optimizer_test.cc ../../src/numpy/algebra.cc ../../src/numpy/hermitian.cc)
target_include_directories(numpy_optimizer_test PRIVATE ../../src/numpy)
target_link_libraries(numpy_optimizer_test PRIVATE project_options GTest::gtest_main)
add_test(NAME numpy::optimizer COMMAND numpy_optimizer_test)
set_tests_properties(numpy::optimizer PROPERTIES LABELS fast)
