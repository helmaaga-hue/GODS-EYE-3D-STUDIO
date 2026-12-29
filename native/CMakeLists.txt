cmake_minimum_required(VERSION 3.20)
project(gods_eye_native LANGUAGES CXX)

option(GODS_EYE_BUILD_PYTHON "Build optional pybind11 Python module" OFF)

add_library(gods_eye_geometry STATIC src/geometry_kernel.cpp)
target_include_directories(gods_eye_geometry PUBLIC include)
target_compile_features(gods_eye_geometry PUBLIC cxx_std_17)
set_target_properties(gods_eye_geometry PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(GODS_EYE_BUILD_PYTHON)
    find_package(pybind11 CONFIG REQUIRED)
    pybind11_add_module(_gods_eye_native src/python_bindings.cpp)
    target_link_libraries(_gods_eye_native PRIVATE gods_eye_geometry)
endif()
