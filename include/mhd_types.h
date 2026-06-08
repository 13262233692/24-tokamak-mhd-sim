#pragma once

#include <cmath>
#include <vector>
#include <string>

namespace mhd {

constexpr int NVAR = 6;

enum VarIndex { RHO = 0, P = 1, VR = 2, VT = 3, BR = 4, BT = 5 };

struct Config {
    int Nr = 128;
    int Ntheta = 256;
    double minor_radius = 2.0;
    double B0 = 5.3;
    double rho0 = 1.0;
    double p0 = 0.01;
    double gamma = 5.0 / 3.0;
    double dt = 1e-4;
    double dt_min = 1e-12;
    double dt_max = 1e-3;
    double cfl_number = 0.4;
    double t_final = 1.0;
    int output_interval = 100;
    double solver_tol = 1e-8;
    int solver_max_iter = 500;
    std::string output_prefix = "mhd_output";
};

inline int local_dof_index(int local_i, int j, int var, int ntheta) {
    return (local_i * ntheta + j) * NVAR + var;
}

inline int global_dof_index(int global_i, int j, int var, int ntheta) {
    return (global_i * ntheta + j) * NVAR + var;
}

}
