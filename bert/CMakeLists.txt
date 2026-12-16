cmake_minimum_required(VERSION 3.16)
project(BlockFormerBERT LANGUAGES C CXX)

option(USE_GPU "Build with the GPU version of HEaaN" OFF)

set(CMAKE_BUILD_TYPE Release)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED True)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O2")
set(EXECUTABLE_OUTPUT_PATH ${CMAKE_BINARY_DIR}/bin)

find_package(OpenMP REQUIRED)
find_package(HEaaN REQUIRED)
if(USE_GPU)
  add_compile_definitions(USE_GPU)
endif()

add_executable(bert_he bert_he.cpp)
target_link_libraries(bert_he PUBLIC HEaaN::HEaaN OpenMP::OpenMP_CXX)
