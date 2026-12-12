#pragma GCC target("avx2")
#pragma GCC optimize("O3,fast-math,unroll-loops")
// #pragma GCC option("arch=native","tune=native","no-zeroupper") //Enable AVX
// #pragma GCC optimize("O2")
// #pragma GCC optimize("O2,fast-math")
// #pragma GCC optimize("O3")
// #pragma GCC optimize("O3,fast-math")
// #pragma GCC optimize("unroll-loops")
// #pragma GCC optimize("Os")

// #include <x86intrin.h>
#include <immintrin.h>
#include <bits/stdc++.h>
using namespace std;

// #include <omp.h>
// #include <Eigen/Eigen>
// #include <Eigen/Dense>
// using Eigen::Vector3d;

#include "moduleStructs.h"
#include "moduleSupportFuncts.h"
#include "moduleODEsolver.h"
#include "moduleForce.h"

void Euler(double xcn[], double ycn[], double zcn[], double fx[], double fy[], double fz[],int Np, double dt){
    for (int i=0; i < Np; i++){
        xcn[i] += dt*fx[i];
        ycn[i] += dt*fy[i];
        zcn[i] += dt*fz[i];
    }
}

void Adambash(double xcn[], double ycn[], double zcn[], double fx[], double fy[], double fz[], double fx_[], double fy_[], double fz_[],int Np, double dt){
    for (int i = 0 ; i < Np ; i++){
        xcn[i] = xcn[i] + dt*(1.5*fx[i] - 0.5*fx_[i]);
        ycn[i] = ycn[i] + dt*(1.5*fy[i] - 0.5*fy_[i]);
        zcn[i] = zcn[i] + dt*(1.5*fz[i] - 0.5*fz_[i]);

        fx_[i] = fx[i];
        fy_[i] = fy[i];
        fz_[i] = fz[i];
    }
}

void Adambash3(double xcn[], double ycn[], double zcn[], double fx[], double fy[], double fz[], double fx_[], double fy_[], double fz_[], double fx__[], double fy__[], double fz__[], int Np, double dt){
    for (int i = 0 ; i < Np ; i++){
        xcn[i] = xcn[i] + (dt/12)*(23*fx[i] - 16*fx_[i] + 5*fx__[i]);
        ycn[i] = ycn[i] + (dt/12)*(23*fy[i] - 16*fy_[i] + 5*fy__[i]);
        zcn[i] = zcn[i] + (dt/12)*(23*fz[i] - 16*fz_[i] + 5*fz__[i]);

        fx__[i] = fx_[i];
        fy__[i] = fy_[i];
        fz__[i] = fz_[i];

        fx_[i] = fx[i];
        fy_[i] = fy[i];
        fz_[i] = fz[i];
    }
}


void updateParticle(std::vector<std::vector<double>>& partpos, std::vector<std::vector<double>>& partforce, int Nparts, double mobility, double dt, struct NetworkParams *DFN){
	double temp = mobility*dt;
	#pragma omp parallel for
    for (int v = 0 ; v < Nparts ; v++){
        partpos[v][0] += temp*partforce[v][0];
        partpos[v][1] += temp*partforce[v][1];
        partpos[v][2] += temp*partforce[v][2];
        
        // // x-axis correction // //
        if (partpos[v][0]  < 0.0){
            partpos[v][0] += DFN->sampW;
        }
        else if (partpos[v][0]  > DFN->sampW){
            partpos[v][0] -= DFN->sampW;
        }
        // // y-axis  correction // //
        if (partpos[v][1]  < 0.0){
            partpos[v][1] += DFN->sampL;
        }
        else if (partpos[v][1]  > DFN->sampL){
            partpos[v][1] -= DFN->sampL;
        }
        // // z-axis  correction // //
        if (partpos[v][2]  < 0.0){
            partpos[v][2] += DFN->sampH;
        }
        else if (partpos[v][2]  > DFN->sampH){
            partpos[v][2] -= DFN->sampH;
        }
        //partforce[v][0] = 0.0; partforce[v][1] = 0.0; partforce[v][2] = 0.0;
    }
}

void updateParticleActive(std::vector<std::vector<double>>& partpos, std::vector<std::vector<double>>& partforce, double V, double theta[], double phi[], int Nparts, double mobility, double dt, struct NetworkParams *DFN){
	double temp = mobility*dt;
	#pragma omp parallel for
    for (int v = 0 ; v < Nparts ; v++){
        partpos[v][0] += temp*partforce[v][0] +  V*cos(theta[v])*sin(phi[v]);
        partpos[v][1] += temp*partforce[v][1] +  V*sin(theta[v])*sin(phi[v]);
        partpos[v][2] += temp*partforce[v][2] +  V*cos(phi[v]);
        
        // // x-axis correction // //
		/*
        if (partpos[v][0]  < 0.0){
            partpos[v][0] += DFN->sampW;
        }
        else if (partpos[v][0]  > DFN->sampW){
            partpos[v][0] -= DFN->sampW;
        }
        // // y-axis  correction // //
        if (partpos[v][1]  < 0.0){
            partpos[v][1] += DFN->sampL;
        }
        else if (partpos[v][1]  > DFN->sampL){
            partpos[v][1] -= DFN->sampL;
        }
        // // z-axis  correction // //
        if (partpos[v][2]  < 0.0){
            partpos[v][2] += DFN->sampH;
        }
        else if (partpos[v][2]  > DFN->sampH){
            partpos[v][2] -= DFN->sampH;
        }
    	*/

    	partpos[v][0] = fmod(partpos[v][0], DFN->sampW);
    	if (partpos[v][0] < 0.0) partpos[v][0] += DFN->sampW;
    	partpos[v][1] = fmod(partpos[v][1], DFN->sampL);
    	if (partpos[v][1] < 0.0) partpos[v][1] += DFN->sampL;
    	partpos[v][2] = fmod(partpos[v][2], DFN->sampH);
    	if (partpos[v][2] < 0.0) partpos[v][2] += DFN->sampH;
    	
        partforce[v][0] = 0.0; partforce[v][1] = 0.0; partforce[v][2] = 0.0;
    }
}

void updateNetwork(std::vector<std::vector<double>>& fibpos, std::vector<std::vector<double>>& fibforce, std::vector<std::vector<double>>& fibforce_, std::vector<std::vector<int>>& fibBoundary, double dt, int fibNp){
	#pragma omp parallel for
	for (int i = 0 ; i < fibNp ; i++){
		// // updating fiber position // // 
		int boundary = fibBoundary[i][4]*fibBoundary[i][5];
		fibpos[i][0] = fibpos[i][0] + dt*fibforce[i][0] * boundary ;
		fibpos[i][1] = fibpos[i][1] + dt*fibforce[i][1] * boundary ;
		fibpos[i][2] = fibpos[i][2] + dt*fibforce[i][2] * boundary ;
		
		fibforce_[i][0] = fibforce[i][0] ; fibforce[i][0] = 0.0 ;
		fibforce_[i][1] = fibforce[i][1] ; fibforce[i][1] = 0.0 ;
		fibforce_[i][2] = fibforce[i][2] ; fibforce[i][2] = 0.0 ;
	}
}
