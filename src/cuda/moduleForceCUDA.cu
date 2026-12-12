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

// One block per particle; threads split the fiber nodes, then reduce the force in shared memory.
// Mirrors solvePassiveRigidNetwork: x += mobility*dt*F_rep + xi_t*N(0,1) [+ v0*u*dt if active], periodic box.
// Active mode also advances the orientation u (rotational noise xi_r, imposed rotation omega, -2*Dr*u*dt, renormalize).
// Requires blockDim.x to be a power of two (tree reduction) and 3*blockDim.x doubles of dynamic shared memory.
__global__ void solveRigidDiffusion(const double* fibpos, double* partpos, double* orient, int fibNp, int Nparts, double critical_sq, double eps, double xi_t, double mobility, double dt, double W, double L, double H, bool active, double xi_r, double drif_factor, double v0, double om0, double om1, double om2, curandState *states){
    extern __shared__ double s_sum[];
    const int tid = threadIdx.x;
    double* s_sumx = s_sum;
    double* s_sumy = s_sum + blockDim.x;
    double* s_sumz = s_sum + 2 * blockDim.x;

    const int j = blockIdx.x;
    if (j >= Nparts) return;   // uniform per block, so the __syncthreads below are safe

    double x_j = partpos[3*j+0];
    double y_j = partpos[3*j+1];
    double z_j = partpos[3*j+2];

    double sumx = 0.0, sumy = 0.0, sumz = 0.0;
    for (int i = tid; i < fibNp; i += blockDim.x) {
        double xhat = fibpos[3*i+0] - x_j;
        double yhat = fibpos[3*i+1] - y_j;
        double zhat = fibpos[3*i+2] - z_j;

        // minimum image: valid while cutoff < half the box
        xhat -= W * round(xhat / W);
        yhat -= L * round(yhat / L);
        zhat -= H * round(zhat / H);

        double dist_sq = xhat*xhat + yhat*yhat + zhat*zhat;
        if (dist_sq < critical_sq) {
            double decay = 1.0 / (dist_sq * dist_sq * dist_sq);
            sumx += -eps * xhat * decay;
            sumy += -eps * yhat * decay;
            sumz += -eps * zhat * decay;
        }
    }

    s_sumx[tid] = sumx;
    s_sumy[tid] = sumy;
    s_sumz[tid] = sumz;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_sumx[tid] += s_sumx[tid + s];
            s_sumy[tid] += s_sumy[tid + s];
            s_sumz[tid] += s_sumz[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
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

        x_j += temp * s_sumx[0] + xi_t * n2.x + drx;
        y_j += temp * s_sumy[0] + xi_t * n2.y + dry;
        z_j += temp * s_sumz[0] + xi_t * n3   + drz;

        // periodic wrap
        x_j = fmod(fmod(x_j, W) + W, W);
        y_j = fmod(fmod(y_j, L) + L, L);
        z_j = fmod(fmod(z_j, H) + H, H);

        partpos[3*j+0] = x_j;
        partpos[3*j+1] = y_j;
        partpos[3*j+2] = z_j;
    }
}
