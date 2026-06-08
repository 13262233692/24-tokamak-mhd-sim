#include "hdf5_writer.h"
#include "mhd_types.h"
#include "toroidal_grid.h"
#include "mpi_domain.h"
#include <fstream>
#include <sstream>
#include <iomanip>
#include <vector>
#include <cstring>

#ifdef HAS_HDF5
#include <hdf5.h>
#endif

namespace mhd {

HDF5Writer::HDF5Writer(const std::string& prefix, const ToroidalGrid& grid, const MPIDomain& domain)
    : prefix_(prefix), grid_(grid), domain_(domain) {}

void HDF5Writer::writeSlice(int step, double time, const std::vector<double>& U) {
#ifdef HAS_HDF5
    writeSliceHDF5(step, time, U);
#else
    writeSliceFallback(step, time, U);
#endif
}

#ifdef HAS_HDF5

void HDF5Writer::writeSliceHDF5(int step, double time, const std::vector<double>& U) {
    std::ostringstream fname;
    fname << prefix_ << "_step" << std::setw(4) << std::setfill('0') << step << ".h5";

    hid_t file = H5Fcreate(fname.str().c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    if (file < 0) return;

    {
        hid_t scalar_space = H5Screate(H5S_SCALAR);

        hid_t attr_step = H5Acreate(file, "step", H5T_NATIVE_INT, scalar_space, H5P_DEFAULT, H5P_DEFAULT);
        int step_val = step;
        H5Awrite(attr_step, H5T_NATIVE_INT, &step_val);
        H5Aclose(attr_step);

        hid_t attr_time = H5Acreate(file, "time", H5T_NATIVE_DOUBLE, scalar_space, H5P_DEFAULT, H5P_DEFAULT);
        H5Awrite(attr_time, H5T_NATIVE_DOUBLE, &time);
        H5Aclose(attr_time);

        hid_t attr_nr = H5Acreate(file, "Nr", H5T_NATIVE_INT, scalar_space, H5P_DEFAULT, H5P_DEFAULT);
        int nr_val = grid_.nr();
        H5Awrite(attr_nr, H5T_NATIVE_INT, &nr_val);
        H5Aclose(attr_nr);

        hid_t attr_ntheta = H5Acreate(file, "Ntheta", H5T_NATIVE_INT, scalar_space, H5P_DEFAULT, H5P_DEFAULT);
        int ntheta_val = grid_.ntheta();
        H5Awrite(attr_ntheta, H5T_NATIVE_INT, &ntheta_val);
        H5Aclose(attr_ntheta);

        H5Sclose(scalar_space);
    }

    int local_nr = domain_.local_nr();
    int ntheta = domain_.ntheta();
    int ghost_off = domain_.ghost_offset();

    std::ostringstream group_name;
    group_name << "rank_" << domain_.rank();
    hid_t group = H5Gcreate(file, group_name.str().c_str(), H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);

    hsize_t dims[2] = {static_cast<hsize_t>(local_nr), static_cast<hsize_t>(ntheta)};
    hid_t dataspace = H5Screate_simple(2, dims, nullptr);

    std::vector<double> buffer(local_nr * ntheta);

    const char* dset_names[NVAR] = {"rho", "pressure", "vr", "vt", "Br", "Bt"};
    int var_indices[NVAR] = {RHO, P, VR, VT, BR, BT};

    for (int v = 0; v < NVAR; ++v) {
        for (int i = 0; i < local_nr; ++i) {
            int src_i = i + ghost_off;
            for (int j = 0; j < ntheta; ++j) {
                buffer[i * ntheta + j] = U[local_dof_index(src_i, j, var_indices[v], ntheta)];
            }
        }

        hid_t dataset = H5Dcreate(group, dset_names[v], H5T_NATIVE_DOUBLE, dataspace,
                                   H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        H5Dwrite(dataset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, buffer.data());
        H5Dclose(dataset);
    }

    H5Sclose(dataspace);
    H5Gclose(group);
    H5Fclose(file);
}

#else

void HDF5Writer::writeSliceFallback(int step, double time, const std::vector<double>& U) {
    std::ostringstream fname;
    fname << prefix_ << "_step" << std::setw(4) << std::setfill('0') << step
          << "_rank" << std::setw(2) << std::setfill('0') << domain_.rank() << ".bin";

    std::ofstream out(fname.str().c_str(), std::ios::binary);
    if (!out) return;

    int local_nr = domain_.local_nr();
    int ntheta = domain_.ntheta();
    int ghost_off = domain_.ghost_offset();

    out.write(reinterpret_cast<const char*>(&step), sizeof(int));
    out.write(reinterpret_cast<const char*>(&time), sizeof(double));
    out.write(reinterpret_cast<const char*>(&local_nr), sizeof(int));
    out.write(reinterpret_cast<const char*>(&ntheta), sizeof(int));

    std::vector<double> buffer(local_nr * ntheta);

    int var_indices[NVAR] = {RHO, P, VR, VT, BR, BT};

    for (int v = 0; v < NVAR; ++v) {
        for (int i = 0; i < local_nr; ++i) {
            int src_i = i + ghost_off;
            for (int j = 0; j < ntheta; ++j) {
                buffer[i * ntheta + j] = U[local_dof_index(src_i, j, var_indices[v], ntheta)];
            }
        }
        out.write(reinterpret_cast<const char*>(buffer.data()),
                  buffer.size() * sizeof(double));
    }
}

#endif

}
