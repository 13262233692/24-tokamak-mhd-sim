#pragma once

#include "mhd_types.h"
#include "toroidal_grid.h"
#include "mpi_domain.h"
#include <vector>
#include <Eigen/Sparse>

namespace mhd {

class MHDEquations {
public:
    MHDEquations(const ToroidalGrid& grid, const MPIDomain& domain, const Config& cfg);

    void computeResidual(const std::vector<double>& U, std::vector<double>& R);

    void applyBoundaryConditions(std::vector<double>& U) const;

    void assembleImplicitMatrix(const std::vector<double>& U, double dt,
                                Eigen::SparseMatrix<double>& A,
                                std::vector<double>& rhs);

    void extractState(const std::vector<double>& U,
                      std::vector<double>& rho,
                      std::vector<double>& p,
                      std::vector<double>& vr,
                      std::vector<double>& vt,
                      std::vector<double>& Br,
                      std::vector<double>& Bt) const;

    double computeLocalCFLDt(const std::vector<double>& U) const;

private:
    double fetchVar(const std::vector<double>& U, int local_i, int j, int var) const;

    double ddr(const std::vector<double>& U, int local_i, int j, int var) const;
    double ddt(const std::vector<double>& U, int local_i, int j, int var) const;
    double div_r(const std::vector<double>& vr_field, int local_i, int j) const;
    double curl_z(const std::vector<double>& U, int local_i, int j) const;

    const ToroidalGrid& grid_;
    const MPIDomain& domain_;
    Config cfg_;
    int ntheta_;
};

}
