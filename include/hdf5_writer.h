#pragma once

#include "toroidal_grid.h"
#include "mpi_domain.h"
#include "mhd_types.h"
#include <string>
#include <vector>

namespace mhd {

class HDF5Writer {
public:
    HDF5Writer(const std::string& prefix, const ToroidalGrid& grid, const MPIDomain& domain);
    ~HDF5Writer() = default;

    void writeSlice(int step, double time, const std::vector<double>& U);

private:
    void writeSliceHDF5(int step, double time, const std::vector<double>& U);
    void writeSliceFallback(int step, double time, const std::vector<double>& U);

    std::string prefix_;
    const ToroidalGrid& grid_;
    const MPIDomain& domain_;
};

}
