cmake_minimum_required(VERSION 3.16)
project(BlockFormer LANGUAGES C CXX)

option(USE_GPU "Build with the GPU version of HEaaN" OFF)

set(CMAKE_BUILD_TYPE Release)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED True)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O2")
set(EXECUTABLE_OUTPUT_PATH ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)   # clangd

find_package(OpenMP REQUIRED)
find_package(HEaaN REQUIRED)

foreach(app pcmm ccmm nonlinear)
  add_executable(${app} ${app}.cpp)
  target_link_libraries(${app} PUBLIC HEaaN::HEaaN OpenMP::OpenMP_CXX)
  if(USE_GPU)
    target_compile_definitions(${app} PRIVATE USE_GPU)
  endif()
endforeach()
