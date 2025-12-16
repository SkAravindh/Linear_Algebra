cmake_minimum_required(VERSION 3.28)
project(LinearAlgebra VERSION 1.0 LANGUAGES CXX)

# Specify the C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# add sub directory
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/src)

