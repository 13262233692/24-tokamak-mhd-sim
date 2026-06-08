#include "mpi_domain.h"
#include "mhd_types.h"

namespace mhd {

MPIDomain::MPIDomain(MPI_Comm comm, int global_nr, int ntheta)
    : comm_(comm), global_nr_(global_nr), ntheta_(ntheta) {
    MPI_Comm_rank(comm_, &rank_);
    MPI_Comm_size(comm_, &size_);

    int base = global_nr_ / size_;
    int remainder = global_nr_ % size_;

    if (rank_ < remainder) {
        local_nr_ = base + 1;
        r_start_ = rank_ * (base + 1);
    } else {
        local_nr_ = base;
        r_start_ = remainder * (base + 1) + (rank_ - remainder) * base;
    }
    r_end_ = r_start_ + local_nr_;

    has_bottom_ghost_ = true;
    has_top_ghost_ = true;

    local_nr_with_ghost_ = local_nr_ + 2;
}

void MPIDomain::exchangeGhostCells(std::vector<double>& field, int nvar) const {
    int row_size = ntheta_ * nvar;
    std::vector<MPI_Request> requests;

    int go = ghost_offset();

    if (rank_ > 0) {
        int neighbor = rank_ - 1;
        int recv_start = 0;
        int send_start = go * row_size;

        requests.push_back(MPI_Request());
        MPI_Irecv(field.data() + recv_start, row_size, MPI_DOUBLE,
                  neighbor, 0, comm_, &requests.back());

        requests.push_back(MPI_Request());
        MPI_Isend(field.data() + send_start, row_size, MPI_DOUBLE,
                  neighbor, 1, comm_, &requests.back());
    }

    if (rank_ < size_ - 1) {
        int neighbor = rank_ + 1;
        int send_start = (go + local_nr_ - 1) * row_size;
        int recv_start = (go + local_nr_) * row_size;

        requests.push_back(MPI_Request());
        MPI_Irecv(field.data() + recv_start, row_size, MPI_DOUBLE,
                  neighbor, 1, comm_, &requests.back());

        requests.push_back(MPI_Request());
        MPI_Isend(field.data() + send_start, row_size, MPI_DOUBLE,
                  neighbor, 0, comm_, &requests.back());
    }

    if (!requests.empty()) {
        MPI_Waitall(static_cast<int>(requests.size()), requests.data(), MPI_STATUSES_IGNORE);
    }
}

void MPIDomain::exchangeGhostCellsMulti(std::vector<double>& field) const {
    exchangeGhostCells(field, NVAR);
}

}
