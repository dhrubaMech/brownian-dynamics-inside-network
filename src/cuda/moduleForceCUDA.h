#ifndef MODULEFORCECUDA_H_INCLUDED
#define MODULEFORCECUDA_H_INCLUDED
#include "moduleCellGrid.h"

__global__ void setup_kernel(curandState *state, unsigned long seed, int Nparts);

__global__ void solveRigidDiffusion(CellGridView grid, double* partpos, double* orient, int Nparts, double critical_sq, double eps, double xi_t, double mobility, double dt, bool active, double xi_r, double drif_factor, double v0, double om0, double om1, double om2, curandState *states);

#endif
