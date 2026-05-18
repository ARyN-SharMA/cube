cmake_minimum_required(VERSION 3.14)
project(cube_core)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Optimize for performance
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native -DNDEBUG")

# Find pybind11
find_package(pybind11 REQUIRED)

# Create the Python module
pybind11_add_module(cube_core 
    cpp/bindings.cpp 
    cpp/cube.cpp
)

# Set output directory
set_target_properties(cube_core PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}"
)
