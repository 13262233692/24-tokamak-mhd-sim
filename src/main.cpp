#include "mhd_types.h"
#include "toroidal_grid.h"
#include "mpi_domain.h"
#include "mhd_equations.h"
#include "sparse_solver.h"
#include "divergence_cleaner.h"
#include "hdf5_writer.h"
#include "time_integrator.h"
#include <mpi.h>
#include <iostream>

using namespace mhd;

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    Config config;
    config.Nr = 128;
    config.Ntheta = 256;
    config.minor_radius = 2.0;
    config.B0 = 5.3;
    config.rho0 = 1.0;
    config.p0 = 0.01;
    config.gamma = 5.0 / 3.0;
    config.dt = 1e-5;
    config.dt_min = 1e-14;
    config.dt_max = 1e-4;
    config.cfl_number = 0.4;
    config.t_final = 1.0;
    config.output_interval = 100;
    config.solver_tol = 1e-8;
    config.solver_max_iter = 500;
    config.output_prefix = "mhd_output";

    if (rank == 0) {
        std::cout << "=== Tokamak MHD Simulation ===" << std::endl;
        std::cout << "Grid size: " << config.Nr << " x " << config.Ntheta << std::endl;
        std::cout << "Number of MPI processes: " << size << std::endl;
        std::cout << "CFL number: " << config.cfl_number << std::endl;
        std::cout << "t_final: " << config.t_final << std::endl;
        std::cout << "dt range: [" << config.dt_min << ", " << config.dt_max << "]" << std::endl;
    }

    ToroidalGrid grid(config.Nr, config.Ntheta, config.minor_radius);
    MPIDomain domain(MPI_COMM_WORLD, config.Nr, config.Ntheta);
    MHDEquations equations(grid, domain, config);
    DistributedSolver solver(domain, config);
    DivergenceCleaner cleaner(grid, domain, solver);
    HDF5Writer writer(config.output_prefix, grid, domain);
    TimeIntegrator time_integrator(grid, domain, equations, solver, cleaner, writer, config);

    time_integrator.run();

    if (rank == 0) {
        std::cout << "Simulation complete." << std::endl;
    }

    MPI_Finalize();
    return 0;
}
