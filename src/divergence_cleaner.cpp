#include "divergence_cleaner.h"
#include "mhd_types.h"
#include <cmath>
#include <algorithm>
#include <mpi.h>
#include <Eigen/Sparse>
#include <iostream>

namespace mhd {

DivergenceCleaner::DivergenceCleaner(const ToroidalGrid& grid,
                                     const MPIDomain& domain,
                                     const DistributedSolver& solver)
    : grid_(grid), domain_(domain), solver_(solver), ntheta_(grid.ntheta()) {}

int DivergenceCleaner::scalarIndex(int local_i, int j) const {
    return local_i * ntheta_ + ((j % ntheta_) + ntheta_) % ntheta_;
}

double DivergenceCleaner::computeLocalDivB(const std::vector<double>& U,
                                            std::vector<double>& divB) {
    int go = domain_.ghost_offset();
    int local_nr = domain_.local_nr();
    double dr = grid_.dr();
    double dth = grid_.dtheta();

    divB.assign(local_nr * ntheta_, 0.0);
    double local_max = 0.0;

    for (int li = 0; li < local_nr; ++li) {
        int local_i = go + li;
        int gi = domain_.localToGlobalI(local_i);
        double inv_ri = grid_.inv_r(gi);
        double rp_half = grid_.r_half(gi + 1);
        double rm_half = grid_.r_half(gi);

        for (int j = 0; j < ntheta_; ++j) {
            int jj = ((j % ntheta_) + ntheta_) % ntheta_;
            int jjp = ((j + 1) % ntheta_ + ntheta_) % ntheta_;
            int jjm = ((j - 1) % ntheta_ + ntheta_) % ntheta_;

            double Br_ip = U[local_dof_index(local_i + 1, jj, BR, ntheta_)];
            double Br_im = U[local_dof_index(local_i - 1, jj, BR, ntheta_)];
            double Bt_jp = U[local_dof_index(local_i, jjp, BT, ntheta_)];
            double Bt_jm = U[local_dof_index(local_i, jjm, BT, ntheta_)];

            double d_rBr_dr = (rp_half * Br_ip - rm_half * Br_im) / (2.0 * dr);
            double dBt_dtheta = (Bt_jp - Bt_jm) / (2.0 * dth);

            double div = inv_ri * d_rBr_dr + inv_ri * dBt_dtheta;

            divB[li * ntheta_ + j] = div;
            local_max = std::max(local_max, std::abs(div));
        }
    }

    return local_max;
}

double DivergenceCleaner::computeGlobalDivBNorm(const std::vector<double>& U) {
    std::vector<double> divB;
    double local_max = computeLocalDivB(U, divB);

    double local_sum = 0.0;
    for (auto v : divB) local_sum += v * v;

    double global_sum = 0.0;
    MPI_Allreduce(&local_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM, domain_.comm());

    double global_max = 0.0;
    MPI_Allreduce(&local_max, &global_max, 1, MPI_DOUBLE, MPI_MAX, domain_.comm());

    return std::sqrt(global_sum);
}

void DivergenceCleaner::computeBDivergence(const std::vector<double>& U,
                                            std::vector<double>& divB) {
    computeLocalDivB(U, divB);
}

void DivergenceCleaner::assemblePoissonMatrix(Eigen::SparseMatrix<double>& L) {
    int go = domain_.ghost_offset();
    int local_nr = domain_.local_nr();
    int local_nr_ghost = domain_.local_nr_with_ghost();
    int n_scalar = local_nr * ntheta_;
    int n_scalar_ext = local_nr_ghost * ntheta_;

    double dr = grid_.dr();
    double dth = grid_.dtheta();

    std::vector<Eigen::Triplet<double>> triplets;
    triplets.reserve(n_scalar * 7);

    for (int li = 0; li < local_nr; ++li) {
        int local_i = go + li;
        int gi = domain_.localToGlobalI(local_i);
        double ri = grid_.r(gi);
        double inv_ri = 1.0 / ri;
        double rp_half = grid_.r_half(gi + 1);
        double rm_half = grid_.r_half(gi);
        double inv_ri2 = inv_ri * inv_ri;
        double inv_dr2 = 1.0 / (dr * dr);
        double inv_dth2 = 1.0 / (dth * dth);

        double coeff_ip = inv_ri * rp_half * inv_dr2;
        double coeff_im = inv_ri * rm_half * inv_dr2;
        double coeff_diag_r = -inv_ri * (rp_half + rm_half) * inv_dr2;
        double coeff_jp = inv_ri2 * inv_dth2;
        double coeff_jm = inv_ri2 * inv_dth2;
        double coeff_diag_t = -2.0 * inv_ri2 * inv_dth2;

        double diag = coeff_diag_r + coeff_diag_t;

        for (int j = 0; j < ntheta_; ++j) {
            int row = li * ntheta_ + j;

            int col_c = local_i * ntheta_ + j;
            int col_ip = (local_i + 1) * ntheta_ + j;
            int col_im = (local_i - 1) * ntheta_ + j;
            int col_jp = local_i * ntheta_ + ((j + 1) % ntheta_);
            int col_jm = local_i * ntheta_ + ((j - 1 + ntheta_) % ntheta_);

            triplets.emplace_back(row, col_c, diag);
            triplets.emplace_back(row, col_ip, coeff_ip);
            triplets.emplace_back(row, col_im, coeff_im);
            triplets.emplace_back(row, col_jp, coeff_jp);
            triplets.emplace_back(row, col_jm, coeff_jm);
        }
    }

    L.resize(n_scalar, n_scalar_ext);
    L.setFromTriplets(triplets.begin(), triplets.end());
    L.makeCompressed();
}

void DivergenceCleaner::applyPoissonBCs(std::vector<double>& field) const {
    int go = domain_.ghost_offset();
    int local_nr = domain_.local_nr();
    int local_nr_ghost = domain_.local_nr_with_ghost();

    if (domain_.local_r_start() == 0) {
        for (int j = 0; j < ntheta_; ++j) {
            field[scalarIndex(0, j)] = field[scalarIndex(go, j)];
        }
    }

    if (domain_.local_r_end() == domain_.global_nr()) {
        int ghost_i = local_nr_ghost - 1;
        int interior_i = go + local_nr - 1;
        for (int j = 0; j < ntheta_; ++j) {
            field[scalarIndex(ghost_i, j)] = field[scalarIndex(interior_i, j)];
        }
    }
}

void DivergenceCleaner::applyGradientCorrection(std::vector<double>& U,
                                                  const std::vector<double>& phi) {
    int go = domain_.ghost_offset();
    int local_nr = domain_.local_nr();
    double dr = grid_.dr();
    double dth = grid_.dtheta();

    for (int li = 0; li < local_nr; ++li) {
        int local_i = go + li;
        int gi = domain_.localToGlobalI(local_i);
        double inv_ri = grid_.inv_r(gi);

        for (int j = 0; j < ntheta_; ++j) {
            int jj = ((j % ntheta_) + ntheta_) % ntheta_;
            int jjp = ((j + 1) % ntheta_ + ntheta_) % ntheta_;
            int jjm = ((j - 1) % ntheta_ + ntheta_) % ntheta_;

            double phi_ip = phi[scalarIndex(local_i + 1, jj)];
            double phi_im = phi[scalarIndex(local_i - 1, jj)];
            double phi_jp = phi[scalarIndex(local_i, jjp)];
            double phi_jm = phi[scalarIndex(local_i, jjm)];

            double dphi_dr = (phi_ip - phi_im) / (2.0 * dr);
            double dphi_dtheta = (phi_jp - phi_jm) / (2.0 * dth);

            int idx_br = local_dof_index(local_i, jj, BR, ntheta_);
            int idx_bt = local_dof_index(local_i, jj, BT, ntheta_);

            U[idx_br] -= dphi_dr;
            U[idx_bt] -= inv_ri * dphi_dtheta;
        }
    }
}

void DivergenceCleaner::clean(std::vector<double>& U) {
    std::vector<double> divB;
    double divB_norm = computeGlobalDivBNorm(U);

    if (divB_norm < 1e-14) return;

    if (domain_.rank() == 0) {
        std::cout << "  DivB cleaning: |divB|=" << divB_norm;
    }

    computeBDivergence(U, divB);

    int local_nr = domain_.local_nr();
    int n_scalar = local_nr * ntheta_;

    double local_sum = 0.0;
    for (auto v : divB) local_sum += v;
    double global_sum = 0.0;
    MPI_Allreduce(&local_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM, domain_.comm());
    double mean_divB = global_sum / (domain_.global_nr() * ntheta_);
    for (auto& v : divB) v -= mean_divB;

    Eigen::SparseMatrix<double> L;
    assemblePoissonMatrix(L);

    std::vector<double> phi(n_scalar, 0.0);

    const int max_iter = 500;
    double tol = 1e-8 * divB_norm;
    if (tol < 1e-30) tol = 1e-30;

    int n = n_scalar;
    int local_nr_ghost = domain_.local_nr_with_ghost();
    int n_scalar_ext = local_nr_ghost * ntheta_;
    int go = domain_.ghost_offset();
    int ghost_scalar_offset = go * ntheta_;

    auto scalarMatVec = [&](const std::vector<double>& phi_local,
                            std::vector<double>& w_local) {
        std::vector<double> phi_ext(n_scalar_ext, 0.0);
        std::copy(phi_local.begin(), phi_local.end(),
                  phi_ext.begin() + ghost_scalar_offset);
        domain_.exchangeGhostCells(phi_ext, 1);
        applyPoissonBCs(phi_ext);

        Eigen::Map<const Eigen::VectorXd> phi_eigen(phi_ext.data(), n_scalar_ext);
        Eigen::VectorXd w_eigen = L * phi_eigen;

        w_local.resize(n);
        std::copy(w_eigen.data(), w_eigen.data() + n, w_local.begin());
    };

    auto dotProduct = [&](const std::vector<double>& a,
                          const std::vector<double>& b) -> double {
        double lsum = 0.0;
        for (int i = 0; i < n; ++i) lsum += a[i] * b[i];
        double gsum = 0.0;
        MPI_Allreduce(&lsum, &gsum, 1, MPI_DOUBLE, MPI_SUM, domain_.comm());
        return gsum;
    };

    std::vector<double> r(n), r_hat(n), v(n, 0.0), p_vec(n, 0.0);
    std::vector<double> s(n), t_vec(n);

    {
        std::vector<double> w(n);
        scalarMatVec(phi, w);
        for (int i = 0; i < n; ++i) {
            r[i] = divB[i] - w[i];
        }
    }

    r_hat = r;
    double rho = 1.0, alpha = 1.0, omega = 1.0;
    int iter_count = 0;

    for (int iter = 1; iter <= max_iter; ++iter) {
        iter_count = iter;
        double rho_new = dotProduct(r_hat, r);

        if (std::abs(rho_new) < 1e-300) break;

        double beta = (rho_new / rho) * (alpha / omega);

        for (int i = 0; i < n; ++i) {
            p_vec[i] = r[i] + beta * (p_vec[i] - omega * v[i]);
        }

        scalarMatVec(p_vec, v);

        double rhat_dot_v = dotProduct(r_hat, v);
        if (std::abs(rhat_dot_v) < 1e-300) break;
        alpha = rho_new / rhat_dot_v;

        for (int i = 0; i < n; ++i) {
            s[i] = r[i] - alpha * v[i];
        }

        scalarMatVec(s, t_vec);

        double t_dot_s = dotProduct(t_vec, s);
        double t_dot_t = dotProduct(t_vec, t_vec);
        if (std::abs(t_dot_t) < 1e-300) {
            omega = 1.0;
        } else {
            omega = t_dot_s / t_dot_t;
        }

        for (int i = 0; i < n; ++i) {
            phi[i] = phi[i] + alpha * p_vec[i] + omega * s[i];
            r[i] = s[i] - omega * t_vec[i];
        }

        double r_norm = std::sqrt(dotProduct(r, r));
        if (r_norm < tol) break;

        rho = rho_new;
    }

    std::vector<double> phi_ext(n_scalar_ext, 0.0);
    std::copy(phi.begin(), phi.end(), phi_ext.begin() + ghost_scalar_offset);
    domain_.exchangeGhostCells(phi_ext, 1);
    applyPoissonBCs(phi_ext);

    applyGradientCorrection(U, phi_ext);

    double divB_after = computeGlobalDivBNorm(U);

    if (domain_.rank() == 0) {
        std::cout << " -> " << divB_after
                  << " (" << iter_count << " iters)"
                  << std::endl;
    }
}

}
