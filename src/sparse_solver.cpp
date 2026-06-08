#include "sparse_solver.h"
#include "mhd_types.h"
#include "mpi_domain.h"
#include <cmath>
#include <algorithm>
#include <Eigen/Sparse>
#include <mpi.h>

namespace mhd {

DistributedSolver::DistributedSolver(const MPIDomain& domain, const Config& cfg)
    : domain_(domain), cfg_(cfg), last_iterations_(0), last_residual_(0.0) {}

double DistributedSolver::distributedDot(const std::vector<double>& a,
                                          const std::vector<double>& b) const {
    double local_sum = 0.0;
    int n = static_cast<int>(a.size());
    for (int i = 0; i < n; ++i) {
        local_sum += a[i] * b[i];
    }
    double global_sum = 0.0;
    MPI_Allreduce(&local_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM, domain_.comm());
    return global_sum;
}

void DistributedSolver::applyMatVecBCs(std::vector<double>& v_ext) const {
    int ntheta = domain_.ntheta();
    int go = domain_.ghost_offset();
    int local_nr = domain_.local_nr();
    int local_nr_ghost = domain_.local_nr_with_ghost();

    if (domain_.local_r_start() == 0) {
        int ghost_i = 0;
        int interior_i = go;
        for (int j = 0; j < ntheta; ++j) {
            v_ext[local_dof_index(ghost_i, j, RHO, ntheta)] = v_ext[local_dof_index(interior_i, j, RHO, ntheta)];
            v_ext[local_dof_index(ghost_i, j, P, ntheta)] = v_ext[local_dof_index(interior_i, j, P, ntheta)];
            v_ext[local_dof_index(ghost_i, j, VR, ntheta)] = -v_ext[local_dof_index(interior_i, j, VR, ntheta)];
            v_ext[local_dof_index(ghost_i, j, VT, ntheta)] = -v_ext[local_dof_index(interior_i, j, VT, ntheta)];
            v_ext[local_dof_index(ghost_i, j, BR, ntheta)] = -v_ext[local_dof_index(interior_i, j, BR, ntheta)];
            v_ext[local_dof_index(ghost_i, j, BT, ntheta)] = v_ext[local_dof_index(interior_i, j, BT, ntheta)];
        }
    }

    if (domain_.local_r_end() == domain_.global_nr()) {
        int ghost_i = local_nr_ghost - 1;
        int interior_i = go + local_nr - 1;
        for (int j = 0; j < ntheta; ++j) {
            v_ext[local_dof_index(ghost_i, j, RHO, ntheta)] = v_ext[local_dof_index(interior_i, j, RHO, ntheta)];
            v_ext[local_dof_index(ghost_i, j, P, ntheta)] = v_ext[local_dof_index(interior_i, j, P, ntheta)];
            v_ext[local_dof_index(ghost_i, j, VR, ntheta)] = -v_ext[local_dof_index(interior_i, j, VR, ntheta)];
            v_ext[local_dof_index(ghost_i, j, VT, ntheta)] = -v_ext[local_dof_index(interior_i, j, VT, ntheta)];
            v_ext[local_dof_index(ghost_i, j, BR, ntheta)] = v_ext[local_dof_index(interior_i, j, BR, ntheta)];
            v_ext[local_dof_index(ghost_i, j, BT, ntheta)] = v_ext[local_dof_index(interior_i, j, BT, ntheta)];
        }
    }
}

void DistributedSolver::sparseMatVec(const Eigen::SparseMatrix<double>& A,
                                      const std::vector<double>& v_local,
                                      std::vector<double>& w_local) const {
    int ntheta = domain_.ntheta();
    int local_nr = domain_.local_nr();
    int local_nr_ghost = domain_.local_nr_with_ghost();
    int goffset = domain_.ghost_offset();
    int interior_dof = local_nr * ntheta * NVAR;
    int extended_dof = local_nr_ghost * ntheta * NVAR;
    int ghost_offset_dof = goffset * ntheta * NVAR;

    std::vector<double> v_ext(extended_dof, 0.0);
    std::copy(v_local.begin(), v_local.end(), v_ext.begin() + ghost_offset_dof);

    domain_.exchangeGhostCellsMulti(v_ext);

    applyMatVecBCs(v_ext);

    Eigen::Map<const Eigen::VectorXd> v_eigen(v_ext.data(), extended_dof);
    Eigen::VectorXd w_eigen = A * v_eigen;

    w_local.resize(interior_dof);
    std::copy(w_eigen.data(), w_eigen.data() + interior_dof, w_local.begin());
}

void DistributedSolver::solve(const Eigen::SparseMatrix<double>& A_local,
                               const std::vector<double>& rhs,
                               const std::vector<double>& x0,
                               std::vector<double>& x) {
    int n = static_cast<int>(rhs.size());

    x = x0;

    std::vector<double> r(n), w(n), r_hat(n);
    std::vector<double> v(n, 0.0), p(n, 0.0);
    std::vector<double> s(n), t(n);

    sparseMatVec(A_local, x, w);
    for (int i = 0; i < n; ++i) {
        r[i] = rhs[i] - w[i];
    }
    r_hat = r;

    double rho = 1.0, alpha = 1.0, omega = 1.0;

    for (int iter = 1; iter <= cfg_.solver_max_iter; ++iter) {
        double rho_new = distributedDot(r_hat, r);

        if (std::abs(rho_new) < 1e-300) {
            last_iterations_ = iter;
            last_residual_ = std::sqrt(distributedDot(r, r));
            return;
        }

        double beta = (rho_new / rho) * (alpha / omega);

        for (int i = 0; i < n; ++i) {
            p[i] = r[i] + beta * (p[i] - omega * v[i]);
        }

        sparseMatVec(A_local, p, v);

        double rhat_dot_v = distributedDot(r_hat, v);
        if (std::abs(rhat_dot_v) < 1e-300) {
            last_iterations_ = iter;
            last_residual_ = std::sqrt(distributedDot(r, r));
            return;
        }
        alpha = rho_new / rhat_dot_v;

        for (int i = 0; i < n; ++i) {
            s[i] = r[i] - alpha * v[i];
        }

        sparseMatVec(A_local, s, t);

        double t_dot_s = distributedDot(t, s);
        double t_dot_t = distributedDot(t, t);
        if (std::abs(t_dot_t) < 1e-300) {
            omega = 1.0;
        } else {
            omega = t_dot_s / t_dot_t;
        }

        for (int i = 0; i < n; ++i) {
            x[i] = x[i] + alpha * p[i] + omega * s[i];
            r[i] = s[i] - omega * t[i];
        }

        double r_norm_sq = distributedDot(r, r);
        double r_norm = std::sqrt(r_norm_sq);
        if (r_norm < cfg_.solver_tol) {
            last_iterations_ = iter;
            last_residual_ = r_norm;
            return;
        }

        rho = rho_new;
    }

    last_iterations_ = cfg_.solver_max_iter;
    last_residual_ = std::sqrt(distributedDot(r, r));
}

}
