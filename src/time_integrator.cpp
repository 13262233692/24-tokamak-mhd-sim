#include "time_integrator.h"
#include "mhd_types.h"
#include <iostream>
#include <vector>
#include <cmath>
#include <mpi.h>
#include <Eigen/Sparse>

namespace mhd {

TimeIntegrator::TimeIntegrator(const ToroidalGrid& grid, const MPIDomain& domain,
                               MHDEquations& equations, DistributedSolver& solver,
                               HDF5Writer& writer, const Config& cfg)
    : grid_(grid), domain_(domain), equations_(equations),
      solver_(solver), writer_(writer), cfg_(cfg) {}

void TimeIntegrator::initializeState(std::vector<double>& U) {
    int ntheta = grid_.ntheta();
    int ghost_off = domain_.ghost_offset();
    int local_nr = domain_.local_nr();

    for (int li = ghost_off; li < ghost_off + local_nr; ++li) {
        int gi = domain_.localToGlobalI(li);
        double r_i = grid_.r(gi);
        double r_norm = r_i / grid_.r_max();
        double r_norm2 = r_norm * r_norm;

        double rho = cfg_.rho0 * (1.0 - 0.5 * r_norm2);
        double p = cfg_.p0 * (1.0 - 0.5 * r_norm2);
        double Bt = cfg_.B0 * r_norm;

        for (int j = 0; j < ntheta; ++j) {
            U[local_dof_index(li, j, RHO, ntheta)] = rho;
            U[local_dof_index(li, j, P, ntheta)] = p;
            U[local_dof_index(li, j, VR, ntheta)] = 0.0;
            U[local_dof_index(li, j, VT, ntheta)] = 0.0;
            U[local_dof_index(li, j, BR, ntheta)] = 0.0;
            U[local_dof_index(li, j, BT, ntheta)] = Bt;
        }
    }
}

void TimeIntegrator::applyBoundaryConditions(std::vector<double>& U) {
    int ntheta = grid_.ntheta();
    int ghost_off = domain_.ghost_offset();
    int local_nr = domain_.local_nr();
    int local_nr_ghost = domain_.local_nr_with_ghost();

    if (domain_.local_r_start() == 0) {
        int ghost_i = 0;
        int interior_i = ghost_off;
        for (int j = 0; j < ntheta; ++j) {
            U[local_dof_index(ghost_i, j, RHO, ntheta)] = U[local_dof_index(interior_i, j, RHO, ntheta)];
            U[local_dof_index(ghost_i, j, P, ntheta)] = U[local_dof_index(interior_i, j, P, ntheta)];
            U[local_dof_index(ghost_i, j, VR, ntheta)] = -U[local_dof_index(interior_i, j, VR, ntheta)];
            U[local_dof_index(ghost_i, j, VT, ntheta)] = -U[local_dof_index(interior_i, j, VT, ntheta)];
            U[local_dof_index(ghost_i, j, BR, ntheta)] = -U[local_dof_index(interior_i, j, BR, ntheta)];
            U[local_dof_index(ghost_i, j, BT, ntheta)] = U[local_dof_index(interior_i, j, BT, ntheta)];
        }
    }

    if (domain_.local_r_end() == domain_.global_nr()) {
        int ghost_i = local_nr_ghost - 1;
        int interior_i = ghost_off + local_nr - 1;
        for (int j = 0; j < ntheta; ++j) {
            U[local_dof_index(ghost_i, j, RHO, ntheta)] = U[local_dof_index(interior_i, j, RHO, ntheta)];
            U[local_dof_index(ghost_i, j, P, ntheta)] = U[local_dof_index(interior_i, j, P, ntheta)];
            U[local_dof_index(ghost_i, j, VR, ntheta)] = -U[local_dof_index(interior_i, j, VR, ntheta)];
            U[local_dof_index(ghost_i, j, VT, ntheta)] = -U[local_dof_index(interior_i, j, VT, ntheta)];
            U[local_dof_index(ghost_i, j, BR, ntheta)] = U[local_dof_index(interior_i, j, BR, ntheta)];
            U[local_dof_index(ghost_i, j, BT, ntheta)] = U[local_dof_index(interior_i, j, BT, ntheta)];
        }
    }
}

double TimeIntegrator::computeGlobalResidual(const std::vector<double>& U) {
    std::vector<double> R;
    equations_.computeResidual(U, R);
    double local_sum = 0.0;
    for (auto v : R) local_sum += v * v;
    double global_sum = 0.0;
    MPI_Allreduce(&local_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM, domain_.comm());
    return std::sqrt(global_sum);
}

void TimeIntegrator::implicitStep(std::vector<double>& U, double dt) {
    Eigen::SparseMatrix<double> A;
    std::vector<double> rhs;
    equations_.assembleImplicitMatrix(U, dt, A, rhs);

    int n = static_cast<int>(rhs.size());

    std::vector<double> x0(n, 0.0);
    std::vector<double> deltaU;

    solver_.solve(A, rhs, x0, deltaU);

    int ghost_dof = domain_.ghost_offset() * grid_.ntheta() * NVAR;
    for (int i = 0; i < n; ++i) {
        U[ghost_dof + i] += deltaU[i];
    }

    applyBoundaryConditions(U);
    domain_.exchangeGhostCellsMulti(U);
}

void TimeIntegrator::run() {
    int total_dof = domain_.local_nr_with_ghost() * grid_.ntheta() * NVAR;
    std::vector<double> U(total_dof, 0.0);

    initializeState(U);
    applyBoundaryConditions(U);
    domain_.exchangeGhostCellsMulti(U);
    writer_.writeSlice(0, 0.0, U);

    double r0_global = computeGlobalResidual(U);

    if (domain_.rank() == 0) {
        std::cout << "Initial |R|_global = " << r0_global << std::endl;
    }

    for (int step_num = 1; step_num <= cfg_.num_steps; ++step_num) {
        implicitStep(U, cfg_.dt);

        if (step_num % cfg_.output_interval == 0 || step_num == cfg_.num_steps) {
            double r_global = computeGlobalResidual(U);
            if (domain_.rank() == 0) {
                std::cout << "Step " << step_num << "/" << cfg_.num_steps
                          << " t=" << step_num * cfg_.dt
                          << " |R|=" << r_global
                          << " iters=" << solver_.iterations()
                          << " solver_res=" << solver_.residual_norm()
                          << std::endl;
            }
            writer_.writeSlice(step_num, step_num * cfg_.dt, U);
        }
    }
}

}
