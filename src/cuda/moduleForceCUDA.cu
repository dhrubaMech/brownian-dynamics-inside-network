#include <cuda.h>
#include <curand_kernel.h>
#include <math.h>
#include <stdio.h>

#include "moduleForceCUDA.h"

__global__ void setup_kernel(curandState *state, unsigned long seed, int Nparts) {
    int j = threadIdx.x + blockIdx.x * blockDim.x;
    if (j < Nparts) {
        // same seed, one subsequence per particle -> independent streams
        curand_init(seed, j, 0, &state[j]);
    }
}

// One thread per particle: repulsion from the nodes in the neighbouring grid cells (see moduleCellGrid.h), then the update.
// Mirrors solvePassiveRigidNetwork: x += mobility*dt*F_rep + xi_t*N(0,1) [+ v0*u*dt if active], periodic box.
// Active mode also advances the orientation u (rotational noise xi_r, imposed rotation omega, -2*Dr*u*dt, renormalize).
__global__ void solveRigidDiffusion(CellGridView grid, double* partpos, double* orient, int Nparts, double critical_sq, double eps, double xi_t, double mobility, double dt, bool active, double xi_r, double drif_factor, double v0, double om0, double om1, double om2, curandState *states){
    const int j = threadIdx.x + blockIdx.x * blockDim.x;
    if (j >= Nparts) return;

    double x_j = partpos[3*j+0];
    double y_j = partpos[3*j+1];
    double z_j = partpos[3*j+2];

    double fx, fy, fz;
    gridRepulsion(grid, x_j, y_j, z_j, critical_sq, eps, fx, fy, fz);

    curandState localState = states[j];
    double temp = mobility * dt;
    double drx = 0.0, dry = 0.0, drz = 0.0;     // active drift displacement

    if (active) {
        const double ux = orient[3*j+0], uy = orient[3*j+1], uz = orient[3*j+2];
        double2 w2 = curand_normal2_double(&localState);
        double  w3 = curand_normal_double(&localState);
        const double wx = w2.x, wy = w2.y, wz = w3;

        double nx = ux + (om1*uz - om2*uy)*dt + xi_r*(wy*uz - wz*uy) - drif_factor*ux*dt;
        double ny = uy + (om2*ux - om0*uz)*dt + xi_r*(wz*ux - wx*uz) - drif_factor*uy*dt;
        double nz = uz + (om0*uy - om1*ux)*dt + xi_r*(wx*uy - wy*ux) - drif_factor*uz*dt;
        double norm = sqrt(nx*nx + ny*ny + nz*nz);
        nx /= norm; ny /= norm; nz /= norm;
        orient[3*j+0] = nx; orient[3*j+1] = ny; orient[3*j+2] = nz;

        drx = v0*nx*dt; dry = v0*ny*dt; drz = v0*nz*dt;
    }

    // independent Gaussian per axis, same as the CPU solver
    double2 n2 = curand_normal2_double(&localState);
    double  n3 = curand_normal_double(&localState);
    states[j] = localState;

    x_j += temp * fx + xi_t * n2.x + drx;
    y_j += temp * fy + xi_t * n2.y + dry;
    z_j += temp * fz + xi_t * n3   + drz;

    // periodic wrap
    x_j = fmod(fmod(x_j, grid.len[0]) + grid.len[0], grid.len[0]);
    y_j = fmod(fmod(y_j, grid.len[1]) + grid.len[1], grid.len[1]);
    z_j = fmod(fmod(z_j, grid.len[2]) + grid.len[2], grid.len[2]);

    partpos[3*j+0] = x_j;
    partpos[3*j+1] = y_j;
    partpos[3*j+2] = z_j;
}
