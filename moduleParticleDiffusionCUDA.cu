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
	cudaMemcpy(arr_d,temp,3*N*sizeof(double),cudaMemcpyHostToDevice);
	free(temp);
}

#define TILE_SIZE 1024
size_t sharedMemCalculator(int blockSize);

void solveRigidNetworkCUDA(std::vector<std::vector<double>>& fibpos, struct NetworkParams *DFN, struct SimParams *sim){
    cout << "\t\t" << "Initiating simulation [parallelization = CUDA] & [ " << to_string(sim->Nparticles) << " particle ]" << endl << endl;
    int iters = sim->TotIters ; double dt = sim->deltaT ;int saveFreq = sim->savefreq ; //int intervalF = sim->loadFreq;
	int fibNp = DFN->TotNodes ;
    double mobility = sim->mobility;
    double xi = sqrt(2*sim->Dt/dt) ;
    double W = DFN->sampW, L = DFN->sampL, H = DFN->sampH;
	
    int Nparts = sim->Nparticles;
    std::vector<std::vector<double>> partpos(Nparts,std::vector<double> (3,0));
    std::vector<std::vector<double>> zeta(Nparts,std::vector<double> (3,0));
    std::vector<std::vector<double>> partforce(Nparts,std::vector<double> (3,0));
    
    // // Generating particles at random location // //
	if (sim->PartPos == "random"){
		float padd = 0.2;
		genParticlesWithinNetwork(padd*DFN->sampW,(1-padd)*DFN->sampW,fibpos,fibNp,partpos,Nparts,sim->radfib,sim->radpart);
    }
    else{
		for (int h = 0 ; h < Nparts ; h++){
		    partpos[h][0] = DFN->sampW/2 ; partpos[h][1] = DFN->sampL/2 ; partpos[h][2] = DFN->sampH/2 ;
		}
    }
    
    // // Creating CSV files for trajectories and storing initial positions of particles // //
    string csvpath = sim->savePath;
    string xdata = "xps_"+sim->saveName+".csv"; string ydata = "yps_"+sim->saveName+".csv"; string zdata = "zps_"+sim->saveName+".csv";
    ofstream xfile(csvpath+xdata) ; ofstream yfile(csvpath+ydata) ; ofstream zfile(csvpath+zdata);
    vector2DToCSV(xfile,yfile,zfile,partpos);
    
    double *pos,*force,*fiber;
    //cudaMallocManaged(&pos,   3*Nparts*sizeof(double)); copyHostToDevice(pos,partpos,Nparts) ;
    //cudaMallocManaged(&force, 3*Nparts*sizeof(double)); 
  	//cudaMallocManaged(&fiber, 3*fibNp*sizeof(double)) ; copyHostToDevice(fiber,fibpos,fibNp) ;
  	
  	cudaMalloc(&pos,   3*Nparts * sizeof(double)) ; copyHostToDevice(partpos,pos,Nparts) ;
    cudaMalloc(&force, 3*Nparts * sizeof(double)) ;
    cudaMalloc(&fiber, 3*fibNp  * sizeof(double)) ; copyHostToDevice(fibpos,fiber,fibNp) ;
  	
    //cout.precision(15); 
    double critical = sim->radpart + sim->radfib ;
    
    // // for gaussian noise // // 
    curandState *device_states;
    cudaMalloc(&device_states, Nparts * sizeof(curandState));
    
    
    // Calculate optimal block size
    int blockSize, minGridSize;
    cudaOccupancyMaxPotentialBlockSizeVariableSMem(
        &minGridSize,
        &blockSize,
        solveRigidDiffusionV3,  // Kernel function pointer
        sharedMemCalculator,  // Shared memory calculator
        0  // No dynamic SMem base
    );

    // Verify maximum block size constraints
    int maxBlockSize;
    cudaDeviceGetAttribute(&maxBlockSize, cudaDevAttrMaxThreadsPerBlock, 0);
    blockSize = std::min(blockSize, maxBlockSize);

    // Calculate shared memory requirement
    size_t sharedMemSize = 3 * blockSize * sizeof(double);

    // Launch configuration
    dim3 grid(Nparts);
    dim3 block(blockSize);
    
    
    //dim3 blocks(Nparts);         // One block per particle
    //dim3 threads(TILE_SIZE);

    unsigned long seed = time(NULL);
    int TBP = 1024;
    int blocks = (Nparts+TBP-1)/TBP;
    setup_kernel<<<blocks,TBP>>>(device_states,seed,Nparts);
    //setup_kernel<<<blocks,threads>>>(device_states,seed,Nparts);
    int B1 = ((Nparts*fibNp)+TBP-1)/TBP;
    
    double critical_sq = (critical * 1.1) * (critical * 1.1);
    
    for (int ni = 0; ni < iters; ni++) {
        //solveRigidDiffusion<<<blocks,TBP>>>(fiber,pos,force,fibNp,Nparts,critical_sq,sim->epsilon,xi,mobility,dt,W,L,H,device_states);
        //solveRigidDiffusionV2<<<blocks,threads>>>(fiber,pos,force,fibNp,Nparts,critical_sq,sim->epsilon,xi,mobility,dt,W,L,H,device_states);
        solveRigidDiffusionV3<<<grid,block,sharedMemSize>>>(fiber,pos,force,fibNp,Nparts,critical_sq,sim->epsilon,xi,mobility,dt,W,L,H,device_states);
        
        //solveRigidDiffusionV4<<<B1,TBP>>>(fiber,pos,force,fibNp,Nparts,critical_sq,sim->epsilon);
        
        // Check for kernel launch errors and synchronize
		cudaError_t err = cudaDeviceSynchronize();
		if (err != cudaSuccess) {
		    fprintf(stderr, "Kernel failed: %s\n", cudaGetErrorString(err));
		    exit(EXIT_FAILURE);
		}
		
		/*
		LangevinEq<<<blocks,TBP>>>(pos,force,Nparts,xi,mobility,dt,W,L,H,device_states);
		
		// Check for kernel launch errors and synchronize
		err = cudaDeviceSynchronize();
		if (err != cudaSuccess) {
		    fprintf(stderr, "Kernel failed: %s\n", cudaGetErrorString(err));
		    exit(EXIT_FAILURE);
		}
		*/

        if ((ni == 0) || (ni + 1) % saveFreq == 0) {
            double *host_partpos = (double*)malloc(3 * Nparts * sizeof(double));
            cudaMemcpy(host_partpos,pos,3*Nparts*sizeof(double), cudaMemcpyDeviceToHost);
            savedata(xfile,yfile,zfile,host_partpos,Nparts);
            free(host_partpos);
            
            if ((ni+1)%sim->printfreq==0){
            	cout << "Iteration " << (ni+1) << "/" << iters << "\n";
            }
        }
        if (ni+1==25000){
        	break;
        }
    }
    
    xfile.close() ; yfile.close() ; zfile.close() ; 
    
    // Free memory
	cudaFree(pos);
	cudaFree(force);
	cudaFree(fiber);
}

// Shared memory calculation function
size_t sharedMemCalculator(int blockSize) {
    return 3 * blockSize * sizeof(double);
}




