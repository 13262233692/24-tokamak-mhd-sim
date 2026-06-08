#pragma once

#include "mhd_types.h"
#include "toroidal_grid.h"
#include "mpi_domain.h"
#include "sparse_solver.h"
#include <vector>
#include <Eigen/Sparse>

namespace mhd {

class DivergenceCleaner {
public:
    DivergenceCleaner(const ToroidalGrid& grid, const MPIDomain& domain,
                      const DistributedSolver& solver);

    void clean(std::vector<double>& U);

    double computeLocalDivB(const std::vector<double>& U,
                            std::vector<double>& divB);

    double computeGlobalDivBNorm(const std::vector<double>& U);

private:
    void assemblePoissonMatrix(Eigen::SparseMatrix<double>& L);

    void computeBDivergence(const std::vector<double>& U,
                            std::vector<double>& divB);

    void applyGradientCorrection(std::vector<double>& U,
                                 const std::vector<double>& phi);

    void applyPoissonBCs(std::vector<double>& field) const;

    int scalarIndex(int local_i, int j) const;

    const ToroidalGrid& grid_;
    const MPIDomain& domain_;
    const DistributedSolver& solver_;
    int ntheta_;
};

}
