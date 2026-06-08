#pragma once

#include "mhd_types.h"
#include "toroidal_grid.h"
#include "mpi_domain.h"
#include "mhd_equations.h"
#include "sparse_solver.h"
#include "hdf5_writer.h"

namespace mhd {

class TimeIntegrator {
public:
    TimeIntegrator(const ToroidalGrid& grid,
                   const MPIDomain& domain,
                   MHDEquations& equations,
                   DistributedSolver& solver,
                   HDF5Writer& writer,
                   const Config& cfg);

    void run();

private:
    void initializeState(std::vector<double>& U);

    void applyBoundaryConditions(std::vector<double>& U);

    void step(std::vector<double>& U, double dt);

    void explicitStep(std::vector<double>& U, double dt);

    void implicitStep(std::vector<double>& U, double dt);

    double computeGlobalResidual(const std::vector<double>& U);

    const ToroidalGrid& grid_;
    const MPIDomain& domain_;
    MHDEquations& equations_;
    DistributedSolver& solver_;
    HDF5Writer& writer_;
    Config cfg_;
};

}
