#pragma once

#include "mpi_domain.h"
#include "mhd_types.h"
#include <Eigen/Sparse>
#include <vector>

namespace mhd {

class DistributedSolver {
public:
    DistributedSolver(const MPIDomain& domain, const Config& cfg);

    void solve(const Eigen::SparseMatrix<double>& A_local,
               const std::vector<double>& rhs,
               const std::vector<double>& x0,
               std::vector<double>& x);

    int iterations() const { return last_iterations_; }
    double residual_norm() const { return last_residual_; }

    void sparseMatVec(const Eigen::SparseMatrix<double>& A,
                      const std::vector<double>& v_local,
                      std::vector<double>& w_local) const;

private:
    double distributedDot(const std::vector<double>& a,
                          const std::vector<double>& b) const;

    void applyMatVecBCs(std::vector<double>& v_ext) const;

    const MPIDomain& domain_;
    Config cfg_;
    int last_iterations_;
    double last_residual_;
};

}
