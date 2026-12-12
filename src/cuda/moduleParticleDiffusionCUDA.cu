#include <cuda.h>
#include <curand_kernel.h>
#include <math.h>

#include <bits/stdc++.h>
using namespace std;
using namespace std::chrono;

#include "moduleStructs.h"
#include "moduleSupportFuncts.h"
#include "moduleParticleDiffusionCUDA.h"
#include "moduleForceCUDA.h"

#define CUDA_CHECK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(EXIT_FAILURE); } } while (0)

void savedata(ofstream& xfile, ofstream& yfile, ofstream& zfile, double arr[], int N){
	if (!xfile.is_open()) {
        std::cerr << "Error opening the xdata file!" << std::endl;
        exit(1);
    }
    if (!yfile.is_open()) {
        std::cerr << "Error opening the ydata file!" << std::endl;
        exit(1);
    }
    if (!zfile.is_open()) {
        std::cerr << "Error opening the zdata file!" << std::endl;
        exit(1);
    }
    for (int i = 0 ; i < N ; i++){
        xfile << setprecision(20) << arr[3*i+0] ;
        yfile << setprecision(20) << arr[3*i+1] ;
        zfile << setprecision(20) << arr[3*i+2] ;
        if (i != N-1){
        	xfile << ",";
			yfile << ",";
			zfile << ",";
        }
        else{
        	xfile << "\n";
			yfile << "\n";
			zfile << "\n";
        }
    }
}

void copyHostToDevice(std::vector<std::vector<double>>& arr_h, double *arr_d, int N){
	double *temp = (double*)malloc(3*N*sizeof(double));
	for (int n = 0 ; n < N ; n++){
		temp[3*n+0] = arr_h[n][0] ;
		temp[3*n+1] = arr_h[n][1] ;
		temp[3*n+2] = arr_h[n][2] ;
	}
	CUDA_CHECK(cudaMemcpy(arr_d,temp,3*N*sizeof(double),cudaMemcpyHostToDevice));
	free(temp);
}

// Shared memory needed by solveRigidDiffusion: 3 partial-sum arrays of blockSize doubles
size_t sharedMemCalculator(int blockSize) {
    return 3 * blockSize * sizeof(double);
}

// Diffusion (passive or active, per sim->activeparticle) through a rigid periodic network on the GPU; counterpart of solvePassiveRigidNetwork.
void solveRigidNetworkCUDA(std::vector<std::vector<double>>& fibpos, struct NetworkParams *DFN, struct SimParams *sim){
    cout << "\t\t" << "Initiating simulation [parallelization = CUDA] & [ " << to_string(sim->Nparticles) << " particle ]" << endl << endl;
    int iters = sim->TotIters ; double dt = sim->deltaT ; int saveFreq = sim->savefreq ;
	int fibNp = DFN->TotNodes ;
    const double xi_t = sqrt(2*sim->Dt*dt) ;      // same as CPU: per-axis Gaussian step sqrt(2*Dt*dt)
    const double xi_r = sqrt(2*sim->Dr*dt) ;
    const double drif_factor = 2*sim->Dr ;
    const bool active = sim->activeparticle ;
    double W = DFN->sampW, L = DFN->sampL, H = DFN->sampH;
	
    int Nparts = sim->Nparticles;
    std::vector<std::vector<double>> partpos(Nparts,std::vector<double> (3,0));
    
    // // Generating particles at random location // //
	if (sim->PartPos == "random"){
		float padd = 0.2;
		genParticlesWithinNetwork(padd,W,L,H,fibpos,fibNp,partpos,Nparts,DFN->fibrad,sim->radpart);
    }
    else{
		for (int h = 0 ; h < Nparts ; h++){
		    partpos[h][0] = W/2 ; partpos[h][1] = L/2 ; partpos[h][2] = H/2 ;
		}
    }
    
    // // Creating CSV files for trajectories and storing initial positions of particles // //
    string csvpath = sim->savePath;
    string xdata = "xps_"+sim->saveName+".csv"; string ydata = "yps_"+sim->saveName+".csv"; string zdata = "zps_"+sim->saveName+".csv";
    ofstream xfile(csvpath+xdata) ; ofstream yfile(csvpath+ydata) ; ofstream zfile(csvpath+zdata);
    vector2DToCSV(xfile,yfile,zfile,partpos);
    
    // // initial orientations: uniform on the sphere (normalized Gaussians), as in the CPU solver; files only written when active // //
    std::vector<std::vector<double>> u(Nparts,std::vector<double> (3,0));
    ofstream nxfile, nyfile, nzfile;
    if (active){
        std::mt19937 hrng(std::random_device{}());
        std::normal_distribution<double> hgauss(0.0,1.0);
        for (int i = 0 ; i < Nparts ; i++){
            u[i][0] = hgauss(hrng) ; u[i][1] = hgauss(hrng) ; u[i][2] = hgauss(hrng) ;
            double norm = sqrt(u[i][0]*u[i][0] + u[i][1]*u[i][1] + u[i][2]*u[i][2]);
            u[i][0] /= norm ; u[i][1] /= norm ; u[i][2] /= norm;
        }
        nxfile.open(csvpath+"nx_"+sim->saveName+".csv") ; nyfile.open(csvpath+"ny_"+sim->saveName+".csv") ; nzfile.open(csvpath+"nz_"+sim->saveName+".csv");
        vector2DToCSV(nxfile,nyfile,nzfile,u);
    }

    double *pos,*fiber,*orient;
  	CUDA_CHECK(cudaMalloc(&pos,   3*Nparts * sizeof(double))) ; copyHostToDevice(partpos,pos,Nparts) ;
    CUDA_CHECK(cudaMalloc(&orient,3*Nparts * sizeof(double))) ; copyHostToDevice(u,orient,Nparts) ;
    CUDA_CHECK(cudaMalloc(&fiber, 3*fibNp  * sizeof(double))) ; copyHostToDevice(fibpos,fiber,fibNp) ;
  	
    // same cutoff as the CPU solver: (radpart + fibrad)*1.1
    double critical = sim->radpart + DFN->fibrad ;
    double critical_sq = (critical * 1.1) * (critical * 1.1);
    
    // // for gaussian noise // // 
    curandState *device_states;
    CUDA_CHECK(cudaMalloc(&device_states, Nparts * sizeof(curandState)));
    
    // Calculate optimal block size
    int blockSize, minGridSize;
    CUDA_CHECK(cudaOccupancyMaxPotentialBlockSizeVariableSMem(&minGridSize, &blockSize, solveRigidDiffusion, sharedMemCalculator, 0));

    int maxBlockSize;
    CUDA_CHECK(cudaDeviceGetAttribute(&maxBlockSize, cudaDevAttrMaxThreadsPerBlock, 0));
    blockSize = std::min(blockSize, maxBlockSize);
    // the kernel's tree reduction needs a power-of-two block
    int pow2 = 1; while (pow2*2 <= blockSize) pow2 *= 2;
    blockSize = pow2;

    size_t sharedMemSize = sharedMemCalculator(blockSize);
    dim3 grid(Nparts);
    dim3 block(blockSize);

    unsigned long seed = time(NULL);
    int TBP = 1024;
    int blocks = (Nparts+TBP-1)/TBP;
    setup_kernel<<<blocks,TBP>>>(device_states,seed,Nparts);
    CUDA_CHECK(cudaGetLastError());
    
    double *host_partpos = (double*)malloc(3 * Nparts * sizeof(double));
    double *host_orient  = (double*)malloc(3 * Nparts * sizeof(double));
    
    for (int ni = 0; ni < iters; ni++) {
        solveRigidDiffusion<<<grid,block,sharedMemSize>>>(fiber,pos,orient,fibNp,Nparts,critical_sq,sim->epsilon,xi_t,sim->mobility,dt,W,L,H,active,xi_r,drif_factor,sim->Drift,sim->omega[0],sim->omega[1],sim->omega[2],device_states);
        CUDA_CHECK(cudaGetLastError());     // launch errors; execution errors surface at the next synchronizing call

        if ((ni + 1) % saveFreq == 0) {
            CUDA_CHECK(cudaMemcpy(host_partpos,pos,3*Nparts*sizeof(double), cudaMemcpyDeviceToHost));   // synchronizes
            savedata(xfile,yfile,zfile,host_partpos,Nparts);
            if (active){
                CUDA_CHECK(cudaMemcpy(host_orient,orient,3*Nparts*sizeof(double), cudaMemcpyDeviceToHost));
                savedata(nxfile,nyfile,nzfile,host_orient,Nparts);
            }
            
            if ((ni+1)%sim->printfreq==0){
            	cout << "Iteration " << (ni+1) << "/" << iters << "\n";
            }
        }
    }
    
    xfile.close() ; yfile.close() ; zfile.close() ; 
    if (active){ nxfile.close() ; nyfile.close() ; nzfile.close() ; }
    
    free(host_partpos);
    free(host_orient);
	cudaFree(pos);
	cudaFree(orient);
	cudaFree(fiber);
	cudaFree(device_states);
}
