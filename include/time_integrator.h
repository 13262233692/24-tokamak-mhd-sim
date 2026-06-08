#pragma once

#include "mhd_types.h"
#include "toroidal_grid.h"
#include "mpi_domain.h"
#include "mhd_equations.h"
#include "sparse_solver.h"
#include "divergence_cleaner.h"
#include "hdf5_writer.h"

namespace mhd {

class TimeIntegrator {
public:
    TimeIntegrator(const ToroidalGrid& grid,
                   const MPIDomain& domain,
                   MHDEquations& equations,
                   DistributedSolver& solver,
                   DivergenceCleaner& cleaner,
                   HDF5Writer& writer,
                   const Config& cfg);

    void run();

private:
    void initializeState(std::vector<double>& U);

    void applyBoundaryConditions(std::vector<double>& U);

    void implicitStep(std::vector<double>& U, double dt);

    double computeGlobalResidual(const std::vector<double>& U);

    double computeAdaptiveDt(const std::vector<double>& U);

    bool hasNaN(const std::vector<double>& U) const;

    const ToroidalGrid& grid_;
    const MPIDomain& domain_;
    MHDEquations& equations_;
    DistributedSolver& solver_;
    DivergenceCleaner& cleaner_;
    HDF5Writer& writer_;
    Config cfg_;
};

}
