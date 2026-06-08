#include "time_integrator.h"
#include "mhd_types.h"
#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <mpi.h>
#include <Eigen/Sparse>

namespace mhd {

TimeIntegrator::TimeIntegrator(const ToroidalGrid& grid, const MPIDomain& domain,
                               MHDEquations& equations, DistributedSolver& solver,
                               DivergenceCleaner& cleaner, HDF5Writer& writer,
                               const Config& cfg)
    : grid_(grid), domain_(domain), equations_(equations),
      solver_(solver), cleaner_(cleaner), writer_(writer), cfg_(cfg) {}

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

double TimeIntegrator::computeAdaptiveDt(const std::vector<double>& U) {
    double local_dt_cfl = equations_.computeLocalCFLDt(U);

    double global_dt_cfl = 0.0;
    MPI_Allreduce(&local_dt_cfl, &global_dt_cfl, 1, MPI_DOUBLE, MPI_MIN, domain_.comm());

    double dt_new = cfg_.cfl_number * global_dt_cfl;

    dt_new = std::min(dt_new, cfg_.dt_max);
    dt_new = std::max(dt_new, cfg_.dt_min);

    return dt_new;
}

bool TimeIntegrator::hasNaN(const std::vector<double>& U) const {
    int ghost_off = domain_.ghost_offset();
    int local_nr = domain_.local_nr();
    int ntheta = grid_.ntheta();
    int start = ghost_off * ntheta * NVAR;
    int end = (ghost_off + local_nr) * ntheta * NVAR;

    for (int i = start; i < end; ++i) {
        if (std::isnan(U[i]) || std::isinf(U[i])) return true;
    }
    return false;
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

    cleaner_.clean(U);

    applyBoundaryConditions(U);
    domain_.exchangeGhostCellsMulti(U);
}

void TimeIntegrator::run() {
    int total_dof = domain_.local_nr_with_ghost() * grid_.ntheta() * NVAR;
    std::vector<double> U(total_dof, 0.0);

    initializeState(U);
    applyBoundaryConditions(U);
    domain_.exchangeGhostCellsMulti(U);

    double dt = cfg_.dt;
    double t = 0.0;
    int step_num = 0;
    int next_output_step = 0;
    double next_output_time = 0.0;
    double output_dt = cfg_.t_final / cfg_.output_interval;

    writer_.writeSlice(step_num, t, U);

    double r0_global = computeGlobalResidual(U);
    double dt_cfl = computeAdaptiveDt(U);

    if (domain_.rank() == 0) {
        std::cout << "Initial |R|_global = " << r0_global
                  << "  dt_CFL = " << dt_cfl
                  << "  dt_init = " << dt << std::endl;
    }

    const int max_retries = 8;
    int total_rejected = 0;

    while (t < cfg_.t_final - 1e-15 * cfg_.t_final) {
        dt = std::min(dt, cfg_.t_final - t);

        std::vector<double> U_backup = U;
        double dt_step = dt;

        implicitStep(U, dt_step);
        step_num++;

        int local_nan_int = hasNaN(U) ? 1 : 0;
        int global_nan = 0;
        MPI_Allreduce(&local_nan_int, &global_nan, 1, MPI_INT, MPI_LOR, domain_.comm());

        bool solver_diverged = false;
        if (!global_nan && solver_.iterations() >= cfg_.solver_max_iter) {
            double max_delta = 0.0;
            int ghost_dof = domain_.ghost_offset() * grid_.ntheta() * NVAR;
            int n = domain_.local_nr() * grid_.ntheta() * NVAR;
            for (int i = ghost_dof; i < ghost_dof + n; ++i) {
                max_delta = std::max(max_delta, std::abs(U[i] - U_backup[i]));
            }
            double global_max_delta = 0.0;
            MPI_Allreduce(&max_delta, &global_max_delta, 1, MPI_DOUBLE, MPI_MAX, domain_.comm());

            double rho_scale = cfg_.rho0;
            if (global_max_delta > 0.1 * rho_scale) {
                solver_diverged = true;
            }
        }

        bool step_rejected = global_nan || solver_diverged;

        if (step_rejected) {
            int retry_count = 0;
            dt_step = dt;

            while (step_rejected && retry_count < max_retries) {
                retry_count++;
                dt_step *= 0.5;
                total_rejected++;

                U = U_backup;
                implicitStep(U, dt_step);

                local_nan_int = hasNaN(U) ? 1 : 0;
                MPI_Allreduce(&local_nan_int, &global_nan, 1, MPI_INT, MPI_LOR, domain_.comm());

                solver_diverged = false;
                if (!global_nan && solver_.iterations() >= cfg_.solver_max_iter) {
                    double max_delta = 0.0;
                    int ghost_dof = domain_.ghost_offset() * grid_.ntheta() * NVAR;
                    int n = domain_.local_nr() * grid_.ntheta() * NVAR;
                    for (int i = ghost_dof; i < ghost_dof + n; ++i) {
                        max_delta = std::max(max_delta, std::abs(U[i] - U_backup[i]));
                    }
                    double global_max_delta = 0.0;
                    MPI_Allreduce(&max_delta, &global_max_delta, 1, MPI_DOUBLE, MPI_MAX, domain_.comm());
                    if (global_max_delta > 0.1 * cfg_.rho0) {
                        solver_diverged = true;
                    }
                }

                step_rejected = global_nan || solver_diverged;
            }

            if (step_rejected) {
                if (domain_.rank() == 0) {
                    std::cerr << "FATAL: Step rejected after " << max_retries
                              << " retries at t=" << t
                              << "  dt_retry=" << dt_step << std::endl;
                }
                MPI_Abort(domain_.comm(), 1);
                return;
            }

            if (domain_.rank() == 0) {
                std::cout << "  Step rejected: retry=" << retry_count
                          << "  dt_reduced=" << dt_step << std::endl;
            }
        }

        t += dt_step;

        double dt_cfl_new = computeAdaptiveDt(U);
        dt = dt_cfl_new;

        if (!step_rejected) {
            dt = std::min(dt, 2.0 * dt_step);
        }
        dt = std::max(dt, cfg_.dt_min);
        dt = std::min(dt, cfg_.dt_max);

        if (t >= next_output_time - 1e-15 * cfg_.t_final) {
            next_output_step++;
            next_output_time = next_output_step * output_dt;

            double r_global = computeGlobalResidual(U);
            if (domain_.rank() == 0) {
                std::cout << "Step " << step_num
                          << " t=" << t
                          << " dt=" << dt_step
                          << " |R|=" << r_global
                          << " dt_next=" << dt
                          << " iters=" << solver_.iterations()
                          << " rejected=" << total_rejected
                          << std::endl;
            }
            writer_.writeSlice(step_num, t, U);
        }
    }

    if (domain_.rank() == 0) {
        std::cout << "Simulation complete: " << step_num
                  << " steps, t_final=" << t
                  << ", total_rejected=" << total_rejected << std::endl;
    }
}

}
