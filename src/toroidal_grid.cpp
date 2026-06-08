#include "toroidal_grid.h"
#include <cmath>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace mhd {

ToroidalGrid::ToroidalGrid(int nr, int ntheta, double r_max)
    : nr_(nr),
      ntheta_(ntheta),
      dr_(r_max / nr),
      dtheta_(2.0 * M_PI / ntheta),
      r_max_(r_max) {}

}
