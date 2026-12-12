#ifndef MODULEFORCE_H_INCLUDED
#define MODULEFORCE_H_INCLUDED

__global__ void setup_kernel(curandState *state, unsigned long seed, int Nparts);

__global__ void solveRigidDiffusion(const double* fibpos, double* partpos, double* partforce, int fibNp, int Nparts, float critical, double eps, double xi, double mobility, double dt, double W, double L, double H, curandState *states);

__global__ void solveRigidDiffusionV2(const double* fibpos, double* partpos, double* partforce, int fibNp, int Nparts, float critical_sq, double eps, double xi, double mobility, double dt, double W, double L, double H, curandState *states);

__global__ void solveRigidDiffusionV3(const double* fibpos, double* partpos, double* partforce, int fibNp, int Nparts, float critical_sq, double eps, double xi, double mobility, double dt, double W, double L, double H, curandState *states);

__global__ void solveRigidDiffusionV4(const double* fibpos, double* partpos, double* partforce, int fibNp, int Nparts, float critical_sq, double eps);

__global__ void LangevinEq(double* partpos, double* partforce, int Nparts, double xi, double mobility, double dt, double W, double L, double H, curandState *states);

#endif
