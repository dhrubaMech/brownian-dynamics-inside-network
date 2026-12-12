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
#include "moduleForce.h"

void calcInitialCurvature(std::vector<std::vector<double>>& position, std::vector<std::vector<int>>& fibers, std::vector<std::vector<double>>& kappa0){
	double dx1,dy1,dz1,dx2,dy2,dz2,dl1,dl2,dli,dotp,theta0,k0;
	//std::cout << fibers.size() << std::endl;
	int Nfibs = fibers.size();
	for (int fi = 0 ; fi < Nfibs ; fi++) {
		const auto& fib = fibers[fi]; int Npoints = fib.size();
		std::vector<double> fibWiseKappa;
		for (int node = 1 ; node < Npoints-1 ; node++) {
			int n = fibers[fi][node];
			
			dx1 = position[n][0] - position[n-1][0] ; dx2 = position[n+1][0] - position[n][0] ;
			dy1 = position[n][1] - position[n-1][1] ; dy2 = position[n+1][1] - position[n][1] ;
			dz1 = position[n][2] - position[n-1][2] ; dz2 = position[n+1][2] - position[n][2] ;
			dl1 = sqrt(dx1*dx1 + dy1*dy1 + dz1*dz1)	; dl2 = sqrt(dx2*dx2 + dy2*dy2 + dz2*dz2) ;
			dli = dl1 + dl2 ;
			
			dotp  = dx1*dx2 + dy1*dy2 + dz1*dz2 ;
            // // costh = dotp/(dl1*dl2) // //
			theta0 = SafeAcos(dotp/(dl1*dl2));
            k0	   = theta0/dli;
			fibWiseKappa.push_back(k0) ;
		}
		kappa0.push_back(fibWiseKappa);
	}
}

void calcCrossLinkForces(std::vector<std::vector<double>>& position, std::vector<std::vector<double>>& force, std::vector<std::vector<double>>& fusionPairsData, std::vector<std::vector<int>>& crosslinkHinges, std::vector<std::vector<double>>& fusionKappa0, std::vector<std::vector<double>>& fusionKsign, double ks, double kb){
	// // crosslinkHinges --> [p1,p1-1,endpoint?,p1+1,p2,p2-1,endpoint?,p2+1,endpoint?] // // 
    int Nc = fusionPairsData.size() ; float endpoint ;
    //#pragma omp parallel for 
    for (int pair = 0; pair < Nc; pair++){
    	// // stretching // //
		double dl,fs,xhat,yhat,zhat;
        int c1 = fusionPairsData[pair][0]; int c2 = fusionPairsData[pair][1];
        
        xhat = position[c1][0] - position[c2][0];
        yhat = position[c1][1] - position[c2][1];
        zhat = position[c1][2] - position[c2][2];
        dl = sqrt(xhat*xhat + yhat*yhat + zhat*zhat);

        fs = ks*((dl/fusionPairsData[pair][2]) - 1.0);
        
        force[c1][0] += -fs*xhat/dl ; force[c2][0] += fs*xhat/dl;
	    force[c1][1] += -fs*yhat/dl ; force[c2][1] += fs*yhat/dl;
	    force[c1][2] += -fs*zhat/dl ; force[c2][2] += fs*zhat/dl;
    }
}

void calcTotalForcesOpenMP(std::vector<std::vector<double>>& fibpos, std::vector<std::vector<int>>& fibers, std::vector<std::vector<double>>& fibforce, std::vector<std::vector<double>>& dl0, std::vector<std::vector<double>>& kappa0,  struct SimParams *sim, struct NetworkParams *DFN){
    #pragma omp parallel for 
    for (int fi = 0 ; fi < DFN->FibNums; fi++){
        double dx1,dy1,dz1,dl1,dx2,dy2,dz2,dl2,dli,dotp,costh,theta,sinth,penalty,eps,fs;
        
    	// // for last node [N] calculation ; since the next loops go from [1] to [N-1] ; so [N]th index is left out // //
    	int Npoints = fibers[fi].size(); 
    	int last = Npoints-1; 
    	dx1 = fibpos[fibers[fi][last]][0] - fibpos[fibers[fi][last]-1][0]; 
		dy1 = fibpos[fibers[fi][last]][1] - fibpos[fibers[fi][last]-1][1]; 
		dz1 = fibpos[fibers[fi][last]][2] - fibpos[fibers[fi][last]-1][2]; 
        dl1 = sqrt(dx1*dx1 + dy1*dy1 + dz1*dz1);
		
        eps = (dl1/dl0[fi][last-1]) - 1.0;
        fs = sim->Ks*eps; // /(1 - ((eps/sim->EPM)*(eps/sim->EPM)));
		
        fibforce[fibers[fi][last]][0]   += -fs*dx1/dl1;
        fibforce[fibers[fi][last]][1]   += -fs*dy1/dl1;
        fibforce[fibers[fi][last]][2]   += -fs*dz1/dl1; 
		
        fibforce[fibers[fi][last]-1][0] +=  fs*dx1/dl1;
        fibforce[fibers[fi][last]-1][1] +=  fs*dy1/dl1;
        fibforce[fibers[fi][last]-1][2] +=  fs*dz1/dl1;
        
		for (int node = 1 ; node < last ; node++){
			int n = fibers[fi][node];
			
            dx1 = fibpos[n][0] - fibpos[n-1][0];
			dy1 = fibpos[n][1] - fibpos[n-1][1];
			dz1 = fibpos[n][2] - fibpos[n-1][2];
            dl1 = sqrt(dx1*dx1 + dy1*dy1 + dz1*dz1);
			
            eps = (dl1/dl0[fi][node-1]) - 1.0;
            fs  = sim->Ks*eps; //  /(1 - ((eps/sim->EPM)*(eps/sim->EPM)));
			
            fibforce[n][0]   += -fs*dx1/dl1;
            fibforce[n][1]   += -fs*dy1/dl1;
            fibforce[n][2]   += -fs*dz1/dl1;
            
            fibforce[n-1][0] +=  fs*dx1/dl1;
            fibforce[n-1][1] +=  fs*dy1/dl1;
            fibforce[n-1][2] +=  fs*dz1/dl1;
            
        	dx2 = fibpos[n+1][0] - fibpos[n][0];
        	dy2 = fibpos[n+1][1] - fibpos[n][1];
        	dz2 = fibpos[n+1][2] - fibpos[n][2];
            dl2 = sqrt(dx2*dx2 + dy2*dy2 + dz2*dz2);
            
			dli  = dl1 + dl2;
            dotp = dx1*dx2 + dy1*dy2 + dz1*dz2;
            // // costh = dotp/(dl1*dl2) // //
			theta = SafeAcos(dotp/(dl1*dl2));
            sinth = safeSqrt(1.0 - ((dotp/(dl1*dl2))*(dotp/(dl1*dl2))) + 1e-16);   // epsilon = 1e-16 // // // speacial function so that [1.0 - costh*costh + epsilon] gives a very small negative number instead of zero
            // // kappaI  = theta/dli // //  | The discrete Frenet curvature ref: https://doi.org/10.1007/s10659-019-09744-w [page-187]// //
            penalty = -sim->Kb*(theta/dli - kappa0[fi][node-1]);

            fibforce[n-1][0] += (-((dx1*dotp)/(dl2*dl1*dl1*dl1)-(dx2/(dl1*dl2)))/(dli*sinth) + dx1*theta/(dl1*dli*dli)) * penalty ;
            fibforce[n-1][1] += (-((dy1*dotp)/(dl2*dl1*dl1*dl1)-(dy2/(dl1*dl2)))/(dli*sinth) + dy1*theta/(dl1*dli*dli)) * penalty ;
            fibforce[n-1][2] += (-((dz1*dotp)/(dl2*dl1*dl1*dl1)-(dz2/(dl1*dl2)))/(dli*sinth) + dz1*theta/(dl1*dli*dli)) * penalty ;

            fibforce[n][0]   += (-((dx1/dl1 - dx2/dl2)*theta)/(dli*dli) + ((dx1*dotp)/(dl2*dl1*dl1*dl1) - (dx2*dotp)/(dl1*dl2*dl2*dl2) + (dx1-dx2)/(dl1*dl2))/(dli*sinth)) * penalty ;
            fibforce[n][1]   += (-((dy1/dl1 - dy2/dl2)*theta)/(dli*dli) + ((dy1*dotp)/(dl2*dl1*dl1*dl1) - (dy2*dotp)/(dl1*dl2*dl2*dl2) + (dy1-dy2)/(dl1*dl2))/(dli*sinth)) * penalty ;
            fibforce[n][2]   += (-((dz1/dl1 - dz2/dl2)*theta)/(dli*dli) + ((dz1*dotp)/(dl2*dl1*dl1*dl1) - (dz2*dotp)/(dl1*dl2*dl2*dl2) + (dz1-dz2)/(dl1*dl2))/(dli*sinth)) * penalty ;

            fibforce[n+1][0] += (-((dx1/(dl1*dl2))-(dx2*dotp)/(dl1*dl2*dl2*dl2))/(dli*sinth) - dx2*theta/(dl2*dli*dli)) * penalty ;
            fibforce[n+1][1] += (-((dy1/(dl1*dl2))-(dy2*dotp)/(dl1*dl2*dl2*dl2))/(dli*sinth) - dy2*theta/(dl2*dli*dli)) * penalty ;
            fibforce[n+1][2] += (-((dz1/(dl1*dl2))-(dz2*dotp)/(dl1*dl2*dl2*dl2))/(dli*sinth) - dz2*theta/(dl2*dli*dli)) * penalty ;
        }
    }
}

void calcRigidFiberParticleRep(const std::vector<std::vector<double>>& fibpos, const std::vector<std::vector<double>>& partpos, std::vector<std::vector<double>>& partforce, int fibNp, int Npart, double critical_sq, double eps, double W, double L, double H){
    #pragma omp parallel for
    for (int j = 0 ; j < Npart ; j++){
    	double xhat,yhat,zhat,dist_sq,decay;
    	
    	double px = partpos[j][0];
    	double py = partpos[j][1];
    	double pz = partpos[j][2];
    	
    	double sumx=0.0,sumy=0.0,sumz=0.0;
        //#pragma omp parallel for reduction (+:sumx,sumy,sumz)
	    for (int i = 0 ; i < fibNp ; i++){
            xhat = fibpos[i][0] - px;
            yhat = fibpos[i][1] - py;
            zhat = fibpos[i][2] - pz;
            // minimum image: valid while cutoff < half the box
            xhat -= W*std::round(xhat/W);
            yhat -= L*std::round(yhat/L);
            zhat -= H*std::round(zhat/H);
            //double dist = sqrt(xhat*xhat + yhat*yhat + zhat*zhat);
            dist_sq = xhat*xhat + yhat*yhat + zhat*zhat;
            //if (dist < critical*1.1){
            if (dist_sq < critical_sq){
	            //double decay = 1/pow(dist,6);          // basically its 1/r^5 but we have dx/dist also below
	            decay = 1.0 / (dist_sq * dist_sq * dist_sq);
                sumx += - eps * xhat * decay ;
                sumy += - eps * yhat * decay ;
                sumz += - eps * zhat * decay ;
            }
        }
        partforce[j][0] = sumx;
        partforce[j][1] = sumy;
        partforce[j][2] = sumz;
    }
}

void calcDeformFiberParticleRep(std::vector<std::vector<double>>& fibpos, std::vector<std::vector<double>>& fibforce, std::vector<std::vector<double>>& partpos, std::vector<std::vector<double>>& partforce, int fibNp, int Npart, float radpart, float radfib, double eps){
    double critical = radpart + radfib;
    #pragma omp parallel for
    for (int j = 0 ; j < Npart ; j++){
    	double xhat,yhat,zhat,rij,decay;
	    for (int i = 0 ; i < fibNp ; i++){
            xhat = fibpos[i][0] - partpos[j][0];
            yhat = fibpos[i][1] - partpos[j][1];
            zhat = fibpos[i][2] - partpos[j][2];
            rij  = sqrt(xhat*xhat + yhat*yhat + zhat*zhat);
            if (rij < critical*1.1){
	            decay = 1/pow(rij,6);
                partforce[j][0] += -(eps*xhat)*decay;
                partforce[j][1] += -(eps*yhat)*decay;
                partforce[j][2] += -(eps*zhat)*decay;
            }
        }
    }
    
    #pragma omp parallel for
    for (int i = 0 ; i < fibNp ; i++){
    	double xhat,yhat,zhat,rij,decay;
	    for (int j = 0 ; j < Npart ; j++){
            xhat = fibpos[i][0] - partpos[j][0];
            yhat = fibpos[i][1] - partpos[j][1];
            zhat = fibpos[i][2] - partpos[j][2];
            rij  = sqrt(xhat*xhat + yhat*yhat + zhat*zhat);
            if (rij < critical*1.1){
	            decay = 1/pow(rij,6);
                fibforce[i][0] += (eps*xhat)*decay;
                fibforce[i][1] += (eps*yhat)*decay;
                fibforce[i][2] += (eps*zhat)*decay;
            }
        }
    }
}




