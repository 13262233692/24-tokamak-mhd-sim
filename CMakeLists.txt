cmake_minimum_required(VERSION 3.15)
project(tokamak-mhd-sim LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(MPI REQUIRED COMPONENTS CXX)

include(FetchContent)
FetchContent_Declare(
    Eigen3
    URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
)
FetchContent_MakeAvailable(Eigen3)

find_package(HDF5 COMPONENTS C CXX)

add_executable(mhd_sim
    src/main.cpp
    src/toroidal_grid.cpp
    src/mpi_domain.cpp
    src/mhd_equations.cpp
    src/sparse_solver.cpp
    src/hdf5_writer.cpp
    src/time_integrator.cpp
    src/divergence_cleaner.cpp
)

target_include_directories(mhd_sim PRIVATE include)

target_link_libraries(mhd_sim PRIVATE
    MPI::MPI_CXX
    Eigen3::Eigen
)

if(HDF5_FOUND)
    target_compile_definitions(mhd_sim PRIVATE HAS_HDF5)
    target_link_libraries(mhd_sim PRIVATE ${HDF5_LIBRARIES})
    target_include_directories(mhd_sim PRIVATE ${HDF5_INCLUDE_DIRS})
endif()

if(WIN32)
    target_compile_options(mhd_sim PRIVATE /W3 /bigobj)
else()
    target_compile_options(mhd_sim PRIVATE -Wall -Wextra -O2)
endif()
