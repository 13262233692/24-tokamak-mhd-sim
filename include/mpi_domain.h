#pragma once

#include <mpi.h>
#include <vector>

namespace mhd {

class MPIDomain {
public:
    MPIDomain(MPI_Comm comm, int global_nr, int ntheta);
    ~MPIDomain() = default;

    int rank() const { return rank_; }
    int size() const { return size_; }

    int local_r_start() const { return r_start_; }
    int local_r_end() const { return r_end_; }
    int local_nr() const { return local_nr_; }
    int local_nr_with_ghost() const { return local_nr_with_ghost_; }

    int global_nr() const { return global_nr_; }
    int ntheta() const { return ntheta_; }

    int ghost_offset() const { return has_bottom_ghost_ ? 1 : 0; }

    bool has_bottom_ghost() const { return has_bottom_ghost_; }
    bool has_top_ghost() const { return has_top_ghost_; }

    void exchangeGhostCells(std::vector<double>& field, int nvar) const;
    void exchangeGhostCellsMulti(std::vector<double>& field) const;

    MPI_Comm comm() const { return comm_; }

    int localToGlobalI(int local_i) const {
        return r_start_ + local_i - ghost_offset();
    }

private:
    MPI_Comm comm_;
    int rank_;
    int size_;
    int r_start_;
    int r_end_;
    int local_nr_;
    int local_nr_with_ghost_;
    int global_nr_;
    int ntheta_;
    bool has_bottom_ghost_;
    bool has_top_ghost_;
};

}
