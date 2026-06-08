#include "mhd_equations.h"
#include <cmath>
#include <algorithm>

namespace mhd {

MHDEquations::MHDEquations(const ToroidalGrid& grid, const MPIDomain& domain, const Config& cfg)
    : grid_(grid), domain_(domain), cfg_(cfg), ntheta_(grid.ntheta()) {}

double MHDEquations::fetchVar(const std::vector<double>& U, int local_i, int j, int var) const {
    int jj = ((j % ntheta_) + ntheta_) % ntheta_;
    int idx = local_dof_index(local_i, jj, var, ntheta_);
    return U[idx];
}

double MHDEquations::ddr(const std::vector<double>& U, int local_i, int j, int var) const {
    double fp = fetchVar(U, local_i + 1, j, var);
    double fm = fetchVar(U, local_i - 1, j, var);
    return (fp - fm) / (2.0 * grid_.dr());
}

double MHDEquations::ddt(const std::vector<double>& U, int local_i, int j, int var) const {
    double fp = fetchVar(U, local_i, j + 1, var);
    double fm = fetchVar(U, local_i, j - 1, var);
    return (fp - fm) / (2.0 * grid_.dtheta());
}

double MHDEquations::div_r(const std::vector<double>& U, int local_i, int j) const {
    int gi = domain_.localToGlobalI(local_i);
    double inv_ri = grid_.inv_r(gi);
    double dr = grid_.dr();
    double rp_half = grid_.r_half(gi + 1);
    double rm_half = grid_.r_half(gi);
    double vr_p = fetchVar(U, local_i + 1, j, VR);
    double vr_m = fetchVar(U, local_i - 1, j, VR);
    double d_rvr_dr = (rp_half * vr_p - rm_half * vr_m) / (2.0 * dr);
    return inv_ri * d_rvr_dr;
}

double MHDEquations::curl_z(const std::vector<double>& U, int local_i, int j) const {
    int gi = domain_.localToGlobalI(local_i);
    double inv_ri = grid_.inv_r(gi);
    double dr = grid_.dr();
    double rp_half = grid_.r_half(gi + 1);
    double rm_half = grid_.r_half(gi);
    double bt_p = fetchVar(U, local_i + 1, j, BT);
    double bt_m = fetchVar(U, local_i - 1, j, BT);
    double br_p = fetchVar(U, local_i, j + 1, BR);
    double br_m = fetchVar(U, local_i, j - 1, BR);
    double d_rbt_dr = (rp_half * bt_p - rm_half * bt_m) / (2.0 * dr);
    double dbr_dtheta = (br_p - br_m) / (2.0 * grid_.dtheta());
    return inv_ri * d_rbt_dr - inv_ri * dbr_dtheta;
}

void MHDEquations::computeResidual(const std::vector<double>& U, std::vector<double>& R) {
    int go = domain_.ghost_offset();
    int local_nr = domain_.local_nr();

    R.assign(local_nr * ntheta_ * NVAR, 0.0);

    for (int li = 0; li < local_nr; ++li) {
        int local_i = go + li;
        int gi = domain_.localToGlobalI(local_i);
        double ri = grid_.r(gi);
        double inv_ri = grid_.inv_r(gi);
        double dr = grid_.dr();
        double dth = grid_.dtheta();
        double rp_half = grid_.r_half(gi + 1);
        double rm_half = grid_.r_half(gi);

        for (int j = 0; j < ntheta_; ++j) {
            double rho = fetchVar(U, local_i, j, RHO);
            double p = fetchVar(U, local_i, j, P);
            double vr = fetchVar(U, local_i, j, VR);
            double vt = fetchVar(U, local_i, j, VT);
            double Br = fetchVar(U, local_i, j, BR);
            double Bt = fetchVar(U, local_i, j, BT);

            double rho_safe = (std::abs(rho) > 1e-12) ? rho : 1e-12;

            double rho_p = fetchVar(U, local_i + 1, j, RHO);
            double rho_m = fetchVar(U, local_i - 1, j, RHO);
            double vr_p = fetchVar(U, local_i + 1, j, VR);
            double vr_m = fetchVar(U, local_i - 1, j, VR);
            double vt_jp = fetchVar(U, local_i, j + 1, VT);
            double vt_jm = fetchVar(U, local_i, j - 1, VT);

            double d_rrho_vr_dr = (rp_half * (rho_p * vr_p + rho * vr) / 2.0
                                  - rm_half * (rho * vr + rho_m * vr_m) / 2.0) / (2.0 * dr);
            double rho_jp = fetchVar(U, local_i, j + 1, RHO);
            double rho_jm = fetchVar(U, local_i, j - 1, RHO);
            double d_rho_vt_dtheta = (rho_jp * vt_jp - rho_jm * vt_jm) / (2.0 * dth);

            double Jz = curl_z(U, local_i, j);

            double dvr_dr = ddr(U, local_i, j, VR);
            double dvr_dt = ddt(U, local_i, j, VR);
            double dvt_dr = ddr(U, local_i, j, VT);
            double dvt_dt = ddt(U, local_i, j, VT);
            double dp_dr = ddr(U, local_i, j, P);
            double dp_dt = ddt(U, local_i, j, P);

            double d_rvr_dr_cons = (rp_half * vr_p - rm_half * vr_m) / (2.0 * dr);
            double dvt_dtheta = (fetchVar(U, local_i, j + 1, VT) - fetchVar(U, local_i, j - 1, VT)) / (2.0 * dth);

            double emf_jp = fetchVar(U, local_i, j + 1, VR) * fetchVar(U, local_i, j + 1, BT)
                          - fetchVar(U, local_i, j + 1, VT) * fetchVar(U, local_i, j + 1, BR);
            double emf_jm = fetchVar(U, local_i, j - 1, VR) * fetchVar(U, local_i, j - 1, BT)
                          - fetchVar(U, local_i, j - 1, VT) * fetchVar(U, local_i, j - 1, BR);
            double emf_ip = fetchVar(U, local_i + 1, j, VR) * fetchVar(U, local_i + 1, j, BT)
                          - fetchVar(U, local_i + 1, j, VT) * fetchVar(U, local_i + 1, j, BR);
            double emf_im = fetchVar(U, local_i - 1, j, VR) * fetchVar(U, local_i - 1, j, BT)
                          - fetchVar(U, local_i - 1, j, VT) * fetchVar(U, local_i - 1, j, BR);

            int base = (li * ntheta_ + j) * NVAR;

            R[base + RHO] = -inv_ri * d_rrho_vr_dr - inv_ri * d_rho_vt_dtheta;

            R[base + VR] = -vr * dvr_dr - (vt * inv_ri) * dvr_dt + vt * vt * inv_ri
                          - (1.0 / rho_safe) * dp_dr - (1.0 / rho_safe) * Jz * Bt;

            R[base + VT] = -vr * dvt_dr - (vt * inv_ri) * dvt_dt - vr * vt * inv_ri
                          - (1.0 / (rho_safe * ri)) * dp_dt + (1.0 / rho_safe) * Jz * Br;

            R[base + P] = -vr * dp_dr - (vt * inv_ri) * dp_dt
                          - cfg_.gamma * p * (inv_ri * d_rvr_dr_cons + inv_ri * dvt_dtheta);

            R[base + BR] = inv_ri * (emf_jp - emf_jm) / (2.0 * dth);

            R[base + BT] = -(emf_ip - emf_im) / (2.0 * dr);
        }
    }
}

void MHDEquations::applyBoundaryConditions(std::vector<double>& U) const {
    int ntheta = ntheta_;
    int go = domain_.ghost_offset();
    int local_nr = domain_.local_nr();
    int local_nr_ghost = domain_.local_nr_with_ghost();

    if (domain_.local_r_start() == 0) {
        int ghost_i = 0;
        int interior_i = go;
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
        int interior_i = go + local_nr - 1;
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

void MHDEquations::assembleImplicitMatrix(const std::vector<double>& U, double dt,
                                           Eigen::SparseMatrix<double>& A,
                                           std::vector<double>& rhs) {
    int local_nr = domain_.local_nr();
    int n_dof = local_nr * ntheta_ * NVAR;
    int n_dof_ext = domain_.local_nr_with_ghost() * ntheta_ * NVAR;
    int go = domain_.ghost_offset();
    int ghost_dof_offset = go * ntheta_ * NVAR;

    std::vector<double> R0;
    computeResidual(U, R0);

    rhs.resize(n_dof);
    for (int i = 0; i < n_dof; ++i) {
        rhs[i] = R0[i];
    }

    double eps_base = 1e-7;
    double eps_min = 1e-8;

    std::vector<Eigen::Triplet<double>> triplets;
    triplets.reserve(n_dof * 31);

    std::vector<double> U_pert = U;

    int bottom_ghost_start = 0;
    int bottom_ghost_end = ghost_dof_offset;
    int interior_start = ghost_dof_offset;
    int interior_end = ghost_dof_offset + n_dof;
    int top_ghost_start = interior_end;
    int top_ghost_end = n_dof_ext;

    bool has_bottom_bc = (domain_.local_r_start() == 0);
    bool has_top_bc = (domain_.local_r_end() == domain_.global_nr());

    for (int col_ext = interior_start; col_ext < interior_end; ++col_ext) {
        double u_val = U[col_ext];
        double eps = std::max(std::abs(u_val) * eps_base, eps_min);

        U_pert[col_ext] = u_val + eps;
        applyBoundaryConditions(U_pert);

        std::vector<double> R_pert;
        computeResidual(U_pert, R_pert);

        U_pert[col_ext] = u_val;

        int col_local = col_ext - ghost_dof_offset;

        for (int row = 0; row < n_dof; ++row) {
            double dRdu = (R_pert[row] - R0[row]) / eps;

            if (row == col_local) {
                triplets.emplace_back(row, col_ext, 1.0 / dt - dRdu);
            } else if (std::abs(dRdu) > 1e-16) {
                triplets.emplace_back(row, col_ext, -dRdu);
            }
        }
    }

    auto perturbGhostColumn = [&](int col_ext) {
        double u_val = U[col_ext];
        double eps = std::max(std::abs(u_val) * eps_base, eps_min);

        U_pert[col_ext] = u_val + eps;

        std::vector<double> R_pert;
        computeResidual(U_pert, R_pert);

        U_pert[col_ext] = u_val;

        for (int row = 0; row < n_dof; ++row) {
            double dRdu = (R_pert[row] - R0[row]) / eps;
            if (std::abs(dRdu) < 1e-16) continue;

            triplets.emplace_back(row, col_ext, -dRdu);
        }
    };

    if (!has_bottom_bc) {
        U_pert = U;
        for (int col_ext = bottom_ghost_start; col_ext < bottom_ghost_end; ++col_ext) {
            perturbGhostColumn(col_ext);
        }
    }

    if (!has_top_bc) {
        U_pert = U;
        for (int col_ext = top_ghost_start; col_ext < top_ghost_end; ++col_ext) {
            perturbGhostColumn(col_ext);
        }
    }

    A.resize(n_dof, n_dof_ext);
    A.setFromTriplets(triplets.begin(), triplets.end());
    A.makeCompressed();
}

void MHDEquations::extractState(const std::vector<double>& U,
                                 std::vector<double>& rho,
                                 std::vector<double>& p,
                                 std::vector<double>& vr,
                                 std::vector<double>& vt,
                                 std::vector<double>& Br,
                                 std::vector<double>& Bt) const {
    int total = domain_.local_nr_with_ghost() * ntheta_;
    rho.resize(total);
    p.resize(total);
    vr.resize(total);
    vt.resize(total);
    Br.resize(total);
    Bt.resize(total);

    for (int i = 0; i < domain_.local_nr_with_ghost(); ++i) {
        for (int j = 0; j < ntheta_; ++j) {
            int idx = i * ntheta_ + j;
            rho[idx] = fetchVar(U, i, j, RHO);
            p[idx] = fetchVar(U, i, j, P);
            vr[idx] = fetchVar(U, i, j, VR);
            vt[idx] = fetchVar(U, i, j, VT);
            Br[idx] = fetchVar(U, i, j, BR);
            Bt[idx] = fetchVar(U, i, j, BT);
        }
    }
}

double MHDEquations::computeLocalCFLDt(const std::vector<double>& U) const {
    int go = domain_.ghost_offset();
    int local_nr = domain_.local_nr();
    double dr = grid_.dr();
    double dth = grid_.dtheta();

    double local_dt_min = 1e30;

    for (int li = 0; li < local_nr; ++li) {
        int local_i = go + li;
        int gi = domain_.localToGlobalI(local_i);
        double ri = grid_.r(gi);

        for (int j = 0; j < ntheta_; ++j) {
            double rho = fetchVar(U, local_i, j, RHO);
            double p = fetchVar(U, local_i, j, P);
            double vr = fetchVar(U, local_i, j, VR);
            double vt = fetchVar(U, local_i, j, VT);
            double Br = fetchVar(U, local_i, j, BR);
            double Bt = fetchVar(U, local_i, j, BT);

            double rho_safe = (std::abs(rho) > 1e-12) ? rho : 1e-12;
            double p_safe = (std::abs(p) > 1e-20) ? p : 1e-20;

            double B2 = Br * Br + Bt * Bt;
            double v_fast = std::sqrt(B2 / rho_safe + cfg_.gamma * p_safe / rho_safe);

            double speed_r = std::abs(vr) + v_fast;
            double speed_t = std::abs(vt) + v_fast;

            double dt_r = (speed_r > 1e-30) ? dr / speed_r : 1e30;
            double dt_t = (ri > 1e-14 && speed_t > 1e-30) ? (ri * dth) / speed_t : 1e30;

            double dt_local = std::min(dt_r, dt_t);
            local_dt_min = std::min(local_dt_min, dt_local);
        }
    }

    return local_dt_min;
}

}
