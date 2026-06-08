#pragma once

#include <vector>

namespace mhd {

class ToroidalGrid {
public:
    ToroidalGrid(int nr, int ntheta, double r_max);

    double r(int i) const { return (i + 0.5) * dr_; }
    double theta(int j) const { return j * dtheta_; }
    double r_half(int i) const { return i * dr_; }

    double dr() const { return dr_; }
    double dtheta() const { return dtheta_; }
    int nr() const { return nr_; }
    int ntheta() const { return ntheta_; }
    double r_max() const { return r_max_; }

    double inv_r(int i) const {
        double ri = r(i);
        return (ri > 1e-14) ? 1.0 / ri : 1.0 / (0.5 * dr_);
    }

private:
    int nr_;
    int ntheta_;
    double dr_;
    double dtheta_;
    double r_max_;
};

}
