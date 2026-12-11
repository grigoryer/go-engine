cmake_minimum_required(VERSION 4.1)
project(go_engine VERSION 0.0.1 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_program(CLANG_TIDY_EXE NAMES "clang-tidy")
set(CMAKE_CXX_CLANG_TIDY "${CLANG_TIDY_EXE}")

file(GLOB SOURCES "src/*")

add_executable(go_engine ${SOURCES})

target_compile_options(go_engine PRIVATE) 
