cmake_minimum_required(VERSION 3.20)
project(lpcore_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_cpp cpp/bindings.cpp cpp/simplex.cpp)
target_include_directories(_cpp PRIVATE cpp)
if(MSVC)
  target_compile_options(_cpp PRIVATE /O2 /W4 /permissive-)
else()
  target_compile_options(_cpp PRIVATE -O3 -Wall -Wextra)
endif()

install(TARGETS _cpp DESTINATION lpcore)
