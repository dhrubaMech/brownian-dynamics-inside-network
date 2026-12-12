#include <cuda.h>
#include <curand_kernel.h>
#include <math.h>
#include <stdio.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#include "moduleForceCUDA.h"

__global__ void setup_kernel(curandState *state, unsigned long seed, int Nparts) {
    int j = threadIdx.x + blockIdx.x * blockDim.x;
    if (j < Nparts) {
        curand_init(seed + j, 0, 0, &state[j]);
    }
}

__global__ void solveRigidDiffusion(const double* fibpos, double* partpos, double* partforce, int fibNp, int Nparts, float critical_sq, double eps, double xi, double mobility, double dt, double W, double L, double H, curandState *states){
    int j = blockIdx.x * blockDim.x + threadIdx.x; // index for particles
    if (j >= Nparts) return;
    
    // // Reset force // //
//	partforce[3*j] = 0.0;
//	partforce[3*j+1] = 0.0;
//	partforce[3*j+2] = 0.0;
    
    double x_j = partpos[3*j+0];
	double y_j = partpos[3*j+1];
	double z_j = partpos[3*j+2];
	
	double sumx = 0.0, sumy = 0.0, sumz = 0.0;
 	
 	for (int i = 0; i < fibNp; i++) {
	    double x_obs = fibpos[3*i+0];
	    double y_obs = fibpos[3*i+1];
	    double z_obs = fibpos[3*i+2];

	    double xhat = x_obs - x_j;
	    double yhat = y_obs - y_j;
	    double zhat = z_obs - z_j;

	    double dist_sq = xhat*xhat + yhat*yhat + zhat*zhat;
	    if (dist_sq < critical_sq) {
	        double decay = 1.0 / (dist_sq * dist_sq * dist_sq);
	        sumx += -eps * xhat * decay;
	        sumy += -eps * yhat * decay;
	        sumz += -eps * zhat * decay;
	    }
	}
	partforce[3*j+0] = sumx;
	partforce[3*j+1] = sumy;
	partforce[3*j+2] = sumz;
    
    // Generate noise
	curandState localState = states[j];
	double u1 = curand_uniform_double(&localState);
	double u2 = curand_uniform_double(&localState);
	states[j] = localState;
	
	double theta = 2 * M_PI * u1;
	double phi = acos(2 * u2 - 1);
	
	partforce[3*j+0] += xi * cos(theta) * sin(phi);
	partforce[3*j+1] += xi * sin(theta) * sin(phi);
	partforce[3*j+2] += xi * cos(phi);
	
	// Update position
	x_j += mobility * partforce[3*j+0] * dt;
	y_j += mobility * partforce[3*j+1] * dt;
	z_j += mobility * partforce[3*j+2] * dt;
	
	// Boundary conditions
	if (x_j < 0.0) x_j += W;
	else if (x_j > W) x_j -= W;
	
	if (y_j < 0.0) y_j += L;
	else if (y_j > L) y_j -= L;
	
	if (z_j < 0.0) z_j += H;
	else if (z_j > H) z_j -= H;
	
	// Write back new position
	partpos[3*j]   = x_j;
	partpos[3*j+1] = y_j;
	partpos[3*j+2] = z_j;
	
	if (j == 0){
		printf("n = %d | x_j = %f \n",j,partpos[3*j]);
	}
	// printf("idx %d\n",j);
}

#define TILE_SIZE 1024
__global__ void solveRigidDiffusionV2(const double* fibpos, double* partpos, double* partforce, int fibNp, int Nparts, float critical_sq, double eps, double xi, double mobility, double dt, double W, double L, double H, curandState *states){
    
    // Block handles one particle (j)
    const int j = blockIdx.x;
    if (j >= Nparts) return;
    // Thread handles subset of observations (i)
    const int tid = threadIdx.x;
	//printf("\nj = %d | tid = %d\n",j,tid);    
    
    // Shared memory for reduction
    __shared__ double s_sumx[TILE_SIZE];
    __shared__ double s_sumy[TILE_SIZE];
    __shared__ double s_sumz[TILE_SIZE];
    
    double x_j = partpos[3*j+0];
	double y_j = partpos[3*j+1];
	double z_j = partpos[3*j+2];
	
	double sumx = 0.0, sumy = 0.0, sumz = 0.0;
 	
 	for (int i = tid; i < fibNp; i += blockDim.x) {
//	    printf("\nj = %d | tid = %d | i = %d\n",j,tid,i);
//	    if (i >= fibNp) break;
	    
	    double x_obs = fibpos[3*i+0];
	    double y_obs = fibpos[3*i+1];
	    double z_obs = fibpos[3*i+2];

	    double xhat = x_obs - x_j;
	    double yhat = y_obs - y_j;
	    double zhat = z_obs - z_j;

	    double dist_sq = xhat*xhat + yhat*yhat + zhat*zhat;
	    if (dist_sq < critical_sq) {
	        double decay = 1.0 / (dist_sq * dist_sq * dist_sq);
	        sumx += -eps * xhat * decay;
	        sumy += -eps * yhat * decay;
	        sumz += -eps * zhat * decay;
	    }
	}
	
	// Store partial sums in shared memory
    s_sumx[tid] = sumx;
    s_sumy[tid] = sumy;
    s_sumz[tid] = sumz;
    __syncthreads();
    
    // Parallel reduction
    for(int s = blockDim.x/2; s > 0; s >>= 1) {
        if(tid < s) {
            s_sumx[tid] += s_sumx[tid + s];
            s_sumy[tid] += s_sumy[tid + s];
            s_sumz[tid] += s_sumz[tid + s];
        }
        __syncthreads();
    }
    
	// Final sum from thread 0
    if(tid == 0) {
        // Add force contributions
        partforce[3*j+0] = s_sumx[0];
        partforce[3*j+1] = s_sumy[0];
        partforce[3*j+2] = s_sumz[0];

        // Generate noise
        curandState localState = states[j];
        double u1 = curand_uniform_double(&localState);
        double u2 = curand_uniform_double(&localState);
        states[j] = localState;

        double theta = 2 * M_PI * u1;
        double phi = acos(2 * u2 - 1);
        
        // Add noise to force
        partforce[3*j+0] += xi * cos(theta) * sin(phi);
        partforce[3*j+1] += xi * sin(theta) * sin(phi);
        partforce[3*j+2] += xi * cos(phi);

        // Update position
        x_j += mobility * partforce[3*j+0] * dt;
        y_j += mobility * partforce[3*j+1] * dt;
        z_j += mobility * partforce[3*j+2] * dt;

        // Boundary conditions
        x_j = fmod(fmod(x_j, W) + W, W);
        y_j = fmod(fmod(y_j, L) + L, L);
        z_j = fmod(fmod(z_j, H) + H, H);

        // Store new position
        partpos[3*j+0] = x_j;
        partpos[3*j+1] = y_j;
        partpos[3*j+2] = z_j;

//        // Reset force
//        partforce[3*j+0] = 0.0;
//        partforce[3*j+1] = 0.0;
//        partforce[3*j+2] = 0.0;
    }
}

#define TILE_SIZE 1024
__global__ void solveRigidDiffusionV3(const double* fibpos, double* partpos, double* partforce, int fibNp, int Nparts, float critical_sq, double eps, double xi, double mobility, double dt, double W, double L, double H, curandState *states){
    
    // Dynamic shared memory allocation
    extern __shared__ double s_sum[];
    const int tid = threadIdx.x;
    
    // Shared memory pointers for reduction
    double* s_sumx = s_sum;
    double* s_sumy = s_sum + blockDim.x;
    double* s_sumz = s_sum + 2 * blockDim.x;
    
    // Block handles one particle (j)
    const int j = blockIdx.x;
    if (j >= Nparts) return;
    
    // Load particle position
    double x_j = partpos[3*j+0];
	double y_j = partpos[3*j+1];
	double z_j = partpos[3*j+2];
	
	double sumx = 0.0, sumy = 0.0, sumz = 0.0;
 	
 	for (int i = tid; i < fibNp; i += blockDim.x) {
//	    printf("\nj = %d | tid = %d | i = %d\n",j,tid,i);
//	    if (i >= fibNp) break;
	    
	    double x_obs = fibpos[3*i+0];
	    double y_obs = fibpos[3*i+1];
	    double z_obs = fibpos[3*i+2];

	    double xhat = x_obs - x_j;
	    double yhat = y_obs - y_j;
	    double zhat = z_obs - z_j;

	    double dist_sq = xhat*xhat + yhat*yhat + zhat*zhat;
	    if (dist_sq < critical_sq) {
	        double decay = 1.0 / (dist_sq * dist_sq * dist_sq);
	        sumx += -eps * xhat * decay;
	        sumy += -eps * yhat * decay;
	        sumz += -eps * zhat * decay;
	    }
	}
	
	// Store partial sums in shared memory
    s_sumx[tid] = sumx;
    s_sumy[tid] = sumy;
    s_sumz[tid] = sumz;
    __syncthreads();
    
    // Parallel reduction
    for(int s = blockDim.x/2; s > 0; s >>= 1) {
        if(tid < s) {
            s_sumx[tid] += s_sumx[tid + s];
            s_sumy[tid] += s_sumy[tid + s];
            s_sumz[tid] += s_sumz[tid + s];
        }
        __syncthreads();
    }
    
	// Final sum from thread 0
    if(tid == 0) {
        // Add force contributions
        partforce[3*j+0] = s_sumx[0];
        partforce[3*j+1] = s_sumy[0];
        partforce[3*j+2] = s_sumz[0];

        // Generate noise
        curandState localState = states[j];
        double u1 = curand_uniform_double(&localState);
        double u2 = curand_uniform_double(&localState);
        states[j] = localState;

        double theta = 2 * M_PI * u1;
        double phi = acos(2 * u2 - 1);
        
        // Add noise to force
        partforce[3*j+0] += xi * cos(theta) * sin(phi);
        partforce[3*j+1] += xi * sin(theta) * sin(phi);
        partforce[3*j+2] += xi * cos(phi);

        // Update position
        x_j += mobility * partforce[3*j+0] * dt;
        y_j += mobility * partforce[3*j+1] * dt;
        z_j += mobility * partforce[3*j+2] * dt;

        // Boundary conditions
        x_j = fmod(fmod(x_j, W) + W, W);
        y_j = fmod(fmod(y_j, L) + L, L);
        z_j = fmod(fmod(z_j, H) + H, H);

        // Store new position
        partpos[3*j+0] = x_j;
        partpos[3*j+1] = y_j;
        partpos[3*j+2] = z_j;

//        // Reset force
//        partforce[3*j+0] = 0.0;
//        partforce[3*j+1] = 0.0;
//        partforce[3*j+2] = 0.0;
    }
}


__global__ void solveRigidDiffusionV4(const double* fibpos, double* partpos, double* partforce, int fibNp, int Nparts, float critical_sq, double eps){
    int idx = blockIdx.x * blockDim.x + threadIdx.x; // index for particles
    int total = Nparts * fibNp;
    
    if (idx < total) {
    	int j = idx / fibNp;
        int i = idx % fibNp;
        
	    double xhat = fibpos[3*i+0] - partpos[3*j+0];
	    double yhat = fibpos[3*i+1] - partpos[3*j+1];
	    double zhat = fibpos[3*i+2] - partpos[3*j+2];
	    double dist_sq = xhat*xhat + yhat*yhat + zhat*zhat;
	    if (dist_sq < critical_sq) {
	        double decay = 1.0 / (dist_sq * dist_sq * dist_sq);
	        atomicAdd(&partforce[3*j+0], -eps * xhat * decay);
	        atomicAdd(&partforce[3*j+1], -eps * yhat * decay);
	        atomicAdd(&partforce[3*j+2], -eps * zhat * decay);
	    }
    }
}

__global__ void LangevinEq(double* partpos, double* partforce, int Nparts, double xi, double mobility, double dt, double W, double L, double H, curandState *states){
    int j = blockIdx.x * blockDim.x + threadIdx.x; // index for particles
    if (j < Nparts) {
    	// Load particle position
		double x_j = partpos[3*j+0];
		double y_j = partpos[3*j+1];
		double z_j = partpos[3*j+2];
		
		// Generate noise
		curandState localState = states[j];
		double u1 = curand_uniform_double(&localState);
		double u2 = curand_uniform_double(&localState);
		states[j] = localState;
		
		double theta = 2 * M_PI * u1;
		double phi = acos(2 * u2 - 1);
		
		partforce[3*j+0] += xi * cos(theta) * sin(phi);
		partforce[3*j+1] += xi * sin(theta) * sin(phi);
		partforce[3*j+2] += xi * cos(phi);
		
		// Update position
		x_j += mobility * partforce[3*j+0] * dt;
		y_j += mobility * partforce[3*j+1] * dt;
		z_j += mobility * partforce[3*j+2] * dt;
		
		// Boundary conditions
		if (x_j < 0.0) x_j += W;
		else if (x_j > W) x_j -= W;
		
		if (y_j < 0.0) y_j += L;
		else if (y_j > L) y_j -= L;
		
		if (z_j < 0.0) z_j += H;
		else if (z_j > H) z_j -= H;
		
		// Write back new position
		partpos[3*j]   = x_j;
		partpos[3*j+1] = y_j;
		partpos[3*j+2] = z_j;
	}
}




