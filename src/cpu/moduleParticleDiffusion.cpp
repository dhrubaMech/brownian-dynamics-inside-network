// #pragma GCC target("avx2")
// #pragma GCC optimize("O3,fast-math,unroll-loops")
// #pragma GCC optimize("O2")
// #pragma GCC optimize("O2,fast-math")
// #pragma GCC optimize("O3")
// #pragma GCC optimize("O3,fast-math")
// #pragma GCC optimize("unroll-loops")
// #pragma GCC optimize("Os")

#include <bits/stdc++.h>
using namespace std;
using namespace std::chrono;

#include "moduleStructs.h"
#include "moduleSupportFuncts.h"
#include "moduleParticleDiffusion.h"
#include "moduleForce.h"
#include "moduleODEsolver.h"

// one RNG per OpenMP thread; thread id is mixed in because some random_device impls are deterministic
static thread_local std::mt19937 rng(std::random_device{}() ^ std::hash<std::thread::id>{}(std::this_thread::get_id()));
static thread_local std::normal_distribution<double> gauss(0.0,1.0);

void solveOnlyParticleDiff(struct NetworkParams *DFN, struct SimParams *sim){
    cout << "\t\t\t" << "Only particles | Initiating simulation [parallelization = True] & [ " << to_string(sim->Nparticles) << " particle ]" << endl << endl;
    int iters = sim->TotIters ; double dt = sim->deltaT ;int saveFreq = sim->savefreq ; int intervalF = sim->loadFreq;

    int Nparts = sim->Nparticles;
    std::vector<std::vector<double>> partpos(Nparts,std::vector<double> (3,0));
    // // Generating particles at random location // //
	if (sim->PartPos == "random"){
		float padd = 0.2;
		genParticlesRandom(padd,DFN->sampW,DFN->sampL,DFN->sampH,partpos,Nparts,0.0,0.0);
    }
    else{
		for (int h = 0 ; h < Nparts ; h++){
		    partpos[h][0] = DFN->sampW/2 ; partpos[h][1] = DFN->sampL/2 ; partpos[h][2] = DFN->sampH/2 ;
		}
    }
    
    // // Creating CSV files for trajectories and storing initial positions of particles // //
    string csvpath = sim->savePath;
    string xdata = "xps_"+sim->saveName+".csv"; string ydata = "yps_"+sim->saveName+".csv"; string zdata = "zps_"+sim->saveName+".csv";
    ofstream xpfile(csvpath+xdata) ; ofstream ypfile(csvpath+ydata) ; ofstream zpfile(csvpath+zdata);
    vector2DToCSV(xpfile,ypfile,zpfile,partpos);
    //ofstream nxfile(csvpath+"nx_"+sim->saveName+".csv") ; ofstream nyfile(csvpath+"ny_"+sim->saveName+".csv") ; ofstream nzfile(csvpath+"nz_"+sim->saveName+".csv");
    
    const double xi_t = sqrt(2*sim->Dt*dt);
    const double xi_r = sqrt(2*sim->Dr*dt);
    const double drif_factor = 2*sim->Dr;
    const double v0 = sim->Drift;
	
	// // stores the orientation of the particles // //
	std::vector<std::vector<double>> u(Nparts,std::vector<double> (3,0));
	for (int i = 0 ; i < Nparts ; i++){
		u[i][0] = gauss(rng) ; u[i][1] = gauss(rng) ; u[i][2] = gauss(rng) ;
		double norm = sqrt(u[i][0]*u[i][0] + u[i][1]*u[i][1] + u[i][2]*u[i][2]);
		u[i][0] /= norm ; u[i][1] /= norm ; u[i][2] /= norm;
	}
	//vector2DToCSV(nxfile,nyfile,nzfile,u);

    cout.precision(15); 
    for (int ni = 0; ni < iters ; ni++){
        if (sim->activeparticle){
        	#pragma omp parallel for
			for (int p = 0 ; p < Nparts ; p++){
				/*
				// Generate rotational noise vector
				wx = gauss(rng)*xi_r + sim->omega[0] ; 
				wy = gauss(rng)*xi_r + sim->omega[1] ; 
				wz = gauss(rng)*xi_r + sim->omega[2] ;
				// Update orientation (vector form)
				u[p][0] += (wy*u[p][2] - wz*u[p][1])*dt - drif_factor*u[p][0]*dt; 
				u[p][1] += (wz*u[p][0] - wx*u[p][2])*dt - drif_factor*u[p][1]*dt;
				u[p][2] += (wx*u[p][1] - wy*u[p][0])*dt - drif_factor*u[p][2]*dt;
				*/
				
				// Store old orientation for deterministic rotation
        		const double ux_old = u[p][0];
        		const double uy_old = u[p][1];
        		const double uz_old = u[p][2];
				// Generate rotational noise vector
				const double wx = gauss(rng); 
				const double wy = gauss(rng); 
				const double wz = gauss(rng);
				
				u[p][0] += (sim->omega[1]*uz_old - sim->omega[2]*uy_old)*dt + xi_r*(wy*uz_old - wz*uy_old) - drif_factor*ux_old*dt;
				u[p][1] += (sim->omega[2]*ux_old - sim->omega[0]*uz_old)*dt + xi_r*(wz*ux_old - wx*uz_old) - drif_factor*uy_old*dt;
				u[p][2] += (sim->omega[0]*uy_old - sim->omega[1]*ux_old)*dt + xi_r*(wx*uy_old - wy*ux_old) - drif_factor*uz_old*dt;
				// // when converted to Itô form (required for discrete-time simulation), we get an additional drift factor term - (d-1)*Dr*u*dt where d -> dimensionality
				// // Without this term, the magnitude ||u|| would drift away from 1 over time // can test if needed
				
				// Renormalize orientation [The orientation update in discrete form requires special consideration since n̂ must remain a unit vector] // 
				const double norm = sqrt(u[p][0]*u[p][0] + u[p][1]*u[p][1] + u[p][2]*u[p][2]);
				u[p][0] /= norm ; u[p][1] /= norm ; u[p][2] /= norm;
				
				partpos[p][0] += ( xi_t*gauss(rng) + sim->Drift*u[p][0]*dt ) ;
				partpos[p][1] += ( xi_t*gauss(rng) + sim->Drift*u[p][1]*dt ) ;
				partpos[p][2] += ( xi_t*gauss(rng) + sim->Drift*u[p][2]*dt ) ;
				
				partpos[p][0] = fmod(partpos[p][0], DFN->sampW);
		    	if (partpos[p][0] < 0.0) partpos[p][0] += DFN->sampW;
		    	partpos[p][1] = fmod(partpos[p][1], DFN->sampL);
		    	if (partpos[p][1] < 0.0) partpos[p][1] += DFN->sampL;
		    	partpos[p][2] = fmod(partpos[p][2], DFN->sampH);
		    	if (partpos[p][2] < 0.0) partpos[p][2] += DFN->sampH;
			}
        }
        else{
        	#pragma omp parallel for
			for (int p = 0 ; p < Nparts ; p++){
				partpos[p][0] += xi_t*gauss(rng) ;
				partpos[p][1] += xi_t*gauss(rng) ;
				partpos[p][2] += xi_t*gauss(rng) ;
				
				partpos[p][0] = fmod(partpos[p][0], DFN->sampW);
		    	if (partpos[p][0] < 0.0) partpos[p][0] += DFN->sampW;
		    	partpos[p][1] = fmod(partpos[p][1], DFN->sampL);
		    	if (partpos[p][1] < 0.0) partpos[p][1] += DFN->sampL;
		    	partpos[p][2] = fmod(partpos[p][2], DFN->sampH);
		    	if (partpos[p][2] < 0.0) partpos[p][2] += DFN->sampH;
			}
        }

        // // Saving data @ the interval of "saveFreq" // //
        if ( (ni+1)%saveFreq == 0 ){
            vector2DToCSV(xpfile,ypfile,zpfile,partpos);
            //vector2DToCSV(nxfile,nyfile,nzfile,u);
        	if ((ni+1)%sim->printfreq==0){
            	cout << "Iteration " << (ni+1) << "/" << iters << "\n";
            }
        }
    }
    xpfile.close() ; ypfile.close() ; zpfile.close() ; 
    //nxfile.close() ; nyfile.close() ; nzfile.close() ;
}








void solvePassiveRigidNetwork(const std::vector<std::vector<double>>& fibpos, struct NetworkParams *DFN, struct SimParams *sim){
    cout << "\t\t" << "Rigid Network | Initiating simulation [parallelization = True] & [ " << to_string(sim->Nparticles) << " particle ]" << endl << endl;
    int iters = sim->TotIters ; double dt = sim->deltaT ;int saveFreq = sim->savefreq ; int intervalF = sim->loadFreq;
	int fibNp = DFN->TotNodes;
    double threshold = sim->radpart+DFN->fibrad;
	
    int Nparts = sim->Nparticles;
    
    std::vector<std::vector<double>> partpos(Nparts,std::vector<double> (3,0));
    std::vector<std::vector<double>> partforce(Nparts,std::vector<double> (3,0));
    
    // // Generating particles at random location // //
	if (sim->PartPos == "random"){
		float padd = 0.2;
		genParticlesWithinNetwork(padd,DFN->sampW,DFN->sampL,DFN->sampH,fibpos,fibNp,partpos,Nparts,DFN->fibrad,sim->radpart);
    }
    else{
        for (int h = 0 ; h < Nparts ; h++){
            partpos[h][0] = DFN->sampW/2 ; partpos[h][1] = DFN->sampL/2 ; partpos[h][2] = DFN->sampH/2 ;
		}
    }
    
    // // Creating CSV files for trajectories and storing initial positions of particles // //
    string csvpath = sim->savePath;
    string xdata = "xps_"+sim->saveName+".csv"; string ydata = "yps_"+sim->saveName+".csv"; string zdata = "zps_"+sim->saveName+".csv";
    ofstream xpfile(csvpath+xdata) ; ofstream ypfile(csvpath+ydata) ; ofstream zpfile(csvpath+zdata);
    vector2DToCSV(xpfile,ypfile,zpfile,partpos);
    ofstream nxfile(csvpath+"nx_"+sim->saveName+".csv") ; ofstream nyfile(csvpath+"ny_"+sim->saveName+".csv") ; ofstream nzfile(csvpath+"nz_"+sim->saveName+".csv");

	// // some optimiztion // //    
    const double critical_sq = (threshold * 1.1) * (threshold * 1.1);
    const double xi_t = sqrt(2*sim->Dt*dt);
    const double xi_r = sqrt(2*sim->Dr*dt);
    const double drif_factor = 2*sim->Dr;
    const double temp = sim->mobility*dt;
    const double v0 = sim->Drift;
	
    std::vector<std::vector<double>> u(Nparts,std::vector<double> (3,0));
	for (int i = 0 ; i < Nparts ; i++){
		u[i][0] = gauss(rng) ; u[i][1] = gauss(rng) ; u[i][2] = gauss(rng) ;
		double norm = sqrt(u[i][0]*u[i][0] + u[i][1]*u[i][1] + u[i][2]*u[i][2]);
		u[i][0] /= norm ; u[i][1] /= norm ; u[i][2] /= norm;
	}
	vector2DToCSV(nxfile,nyfile,nzfile,u);

    // smoothcut: shifted force, eps*(r^-5 - rc^-5), so the repulsion reaches 0 at the cutoff rc instead of jumping from ~62% of its contact value
    const double shift = sim->smoothcut ? pow(critical_sq,-2.5) : 0.0;

    // fixed network -> bin the nodes into a cell grid once
    const CellGrid grid = buildCellGrid(fibpos,fibNp,DFN->sampW,DFN->sampL,DFN->sampH,sqrt(critical_sq));

    cout.precision(15); 
    for (int ni = 0; ni < iters ; ni++){
    	// // calculate fiber-particle rrepulsion // // 
        calcRigidFiberParticleRep(grid.view(),partpos,partforce,Nparts,critical_sq,sim->epsilon,shift);
        
        if (sim->activeparticle){
        	#pragma omp parallel for
			for (int p = 0 ; p < Nparts ; p++){

				/*
				// Generate rotational noise vector
				const double wx = gauss(rng)*xi_r + sim->omega[0] ; 
				const double wy = gauss(rng)*xi_r + sim->omega[1] ; 
				const double wz = gauss(rng)*xi_r + sim->omega[2] ;
				// Update orientation (vector form)
				u[p][0] += (wy*u[p][2] - wz*u[p][1])*dt - drif_factor*u[p][0]*dt; 
				u[p][1] += (wz*u[p][0] - wx*u[p][2])*dt - drif_factor*u[p][1]*dt;
				u[p][2] += (wx*u[p][1] - wy*u[p][0])*dt - drif_factor*u[p][2]*dt;
				*/
				
				// Store old orientation for deterministic rotation
        		const double ux_old = u[p][0];
        		const double uy_old = u[p][1];
        		const double uz_old = u[p][2];
				// Generate rotational noise vector
				const double wx = gauss(rng); 
				const double wy = gauss(rng); 
				const double wz = gauss(rng);
				
				u[p][0] += (sim->omega[1]*uz_old - sim->omega[2]*uy_old)*dt + xi_r*(wy*uz_old - wz*uy_old) - drif_factor*ux_old*dt;
				u[p][1] += (sim->omega[2]*ux_old - sim->omega[0]*uz_old)*dt + xi_r*(wz*ux_old - wx*uz_old) - drif_factor*uy_old*dt;
				u[p][2] += (sim->omega[0]*uy_old - sim->omega[1]*ux_old)*dt + xi_r*(wx*uy_old - wy*ux_old) - drif_factor*uz_old*dt;
				// // when converted to Itô form (required for discrete-time simulation), we get an additional "drift-factor" term - (d-1)*Dr*u*dt where d -> dimensionality
				// // Without this term, the magnitude ||u|| would drift away from 1 over time // can test if needed
				
				// Renormalize orientation
				const double norm = sqrt(u[p][0]*u[p][0] + u[p][1]*u[p][1] + u[p][2]*u[p][2]);
				u[p][0] /= norm ; u[p][1] /= norm ; u[p][2] /= norm;
				
				partpos[p][0] += ( temp*partforce[p][0] + xi_t*gauss(rng) + v0*u[p][0]*dt ) ;
				partpos[p][1] += ( temp*partforce[p][1] + xi_t*gauss(rng) + v0*u[p][1]*dt ) ;
				partpos[p][2] += ( temp*partforce[p][2] + xi_t*gauss(rng) + v0*u[p][2]*dt ) ;
				
		    	// Periodic boundaries (optimized)
				partpos[p][0] = fmod(partpos[p][0], DFN->sampW);
		    	if (partpos[p][0] < 0.0) partpos[p][0] += DFN->sampW;
		    	partpos[p][1] = fmod(partpos[p][1], DFN->sampL);
		    	if (partpos[p][1] < 0.0) partpos[p][1] += DFN->sampL;
		    	partpos[p][2] = fmod(partpos[p][2], DFN->sampH);
		    	if (partpos[p][2] < 0.0) partpos[p][2] += DFN->sampH;
				/*
				partpos[p][0] = (partpos[p][0] >= 0) ? std::fmod(partpos[p][0], DFN->sampW) : 
				            std::fmod(partpos[p][0], DFN->sampW) + DFN->sampW;
				partpos[p][1] = (partpos[p][1] >= 0) ? std::fmod(partpos[p][1], DFN->sampL) : 
				            std::fmod(partpos[p][1], DFN->sampL) + DFN->sampL;
				partpos[p][2] = (partpos[p][2] >= 0) ? std::fmod(partpos[p][2], DFN->sampH) : 
				            std::fmod(partpos[p][2], DFN->sampH) + DFN->sampH;
		    	*/
			}
        }
        else{
        	#pragma omp parallel for
			for (int p = 0 ; p < Nparts ; p++){
				partpos[p][0] += (temp*partforce[p][0] + xi_t*gauss(rng)) ;
				partpos[p][1] += (temp*partforce[p][1] + xi_t*gauss(rng)) ;
				partpos[p][2] += (temp*partforce[p][2] + xi_t*gauss(rng)) ;
				
				partpos[p][0] = fmod(partpos[p][0], DFN->sampW);
		    	if (partpos[p][0] < 0.0) partpos[p][0] += DFN->sampW;
		    	partpos[p][1] = fmod(partpos[p][1], DFN->sampL);
		    	if (partpos[p][1] < 0.0) partpos[p][1] += DFN->sampL;
		    	partpos[p][2] = fmod(partpos[p][2], DFN->sampH);
		    	if (partpos[p][2] < 0.0) partpos[p][2] += DFN->sampH;
			}
        }

        // // Saving data @ the interval of "saveFreq" // //
        if ( (ni+1)%saveFreq == 0 ){
            vector2DToCSV(xpfile,ypfile,zpfile,partpos);
            vector2DToCSV(nxfile,nyfile,nzfile,u);
            if ((ni+1)%sim->printfreq==0){
            	cout << "Iteration " << (ni+1) << "/" << iters << "\n";
            }
        }
    }
    xpfile.close() ; ypfile.close() ; zpfile.close() ; 
    nxfile.close() ; nyfile.close() ; nzfile.close() ;
}





void solvePassiveDefromableNetwork(std::vector<std::vector<double>>& fibpos, std::vector<std::vector<int>>& fibers, std::vector<std::vector<double>>& dl0, std::vector<std::vector<double>>& fusionPairsData, std::vector<std::vector<int>>& fibBoundary, std::vector<std::vector<int>>& crosslinkHinges, struct NetworkParams *DFN, struct SimParams *sim){
    cout << "\t\t" << "Deformable Network | Initiating simulation [parallelization = True] & [ " << to_string(sim->Nparticles) << " particle ]" << endl << endl;
    int iters = sim->TotIters ; double dt = sim->deltaT ;int saveFreq = sim->savefreq ; int intervalF = sim->loadFreq;
    int fibNp = DFN->TotNodes;
    double mobility = sim->mobility;

    int Nparts = sim->Nparticles;
    std::vector<std::vector<double>> partpos(Nparts,std::vector<double> (3,0));
    std::vector<std::vector<double>> zeta(Nparts,std::vector<double> (3,0));
    std::vector<std::vector<double>> partforce(Nparts,std::vector<double> (3,0));
    std::vector<std::vector<double>> fibforce(fibNp,std::vector<double> (3,0));
    std::vector<std::vector<double>> fibforce_(fibNp,std::vector<double> (3,0));
    
    // // Generating particles at random location // //
	if (sim->PartPos == "random"){
		float padd = 0.2;
		genParticlesWithinNetwork(padd,DFN->sampW,DFN->sampL,DFN->sampH,fibpos,fibNp,partpos,Nparts,DFN->fibrad,sim->radpart);
    }
    else{
		for (int h = 0 ; h < Nparts ; h++){
		    partpos[h][0] = DFN->sampW/2 ; partpos[h][1] = DFN->sampL/2 ; partpos[h][2] = DFN->sampH/2 ;
		}
    }
    
    // // Creating CSV files for trajectories and storing initial positions of particles // //
    string csvpath = sim->savePath;
    string xdata = "xps_"+sim->saveName+".csv"; string ydata = "yps_"+sim->saveName+".csv"; string zdata = "zps_"+sim->saveName+".csv";
    ofstream xpfile(csvpath+xdata) ; ofstream ypfile(csvpath+ydata) ; ofstream zpfile(csvpath+zdata);
    vector2DToCSV(xpfile,ypfile,zpfile,partpos);
    
    // // Creating CSV files for deformation and storing initial positions of fibers // //
    string xf = "xfs_"+sim->saveName+".csv"; string yf = "yfs_"+sim->saveName+".csv"; string zf = "zfs_"+sim->saveName+".csv"; 
    ofstream xfib(csvpath+xf) ; ofstream yfib(csvpath+yf) ; ofstream zfib(csvpath+zf);
    vector2DToCSV(xfib,yfib,zfib,fibpos);
    
    //-----//-----//-----// calculate intial curvature of the fibers [undefromed] //-----//-----//-----//
	std::vector<std::vector<double>> kappa0;
	calcInitialCurvature(fibpos,fibers,kappa0);
	//-----//-----//-----// calculate intial crosslink hinges [undefromed] //-----//-----//-----//
	std::vector<std::vector<double>> fusionKappa0;			// // shape is [Nfusion x 4] ; each column for p1,p1,p2,p2
	std::vector<std::vector<double>> fusionKsign;			// // shape is [Nfusion x 4] ; each column for p1,p1,p2,p2
	//calcCrosslinkCurvature(fibpos0,fusionPairsData,crosslinkHinges,fusionKappa0,fusionKsign);

    cout.precision(15); 
    for (int ni = 0; ni < iters ; ni++){
        // // Total force inside netowrk // //
        calcCrossLinkForces(fibpos,fibforce,fusionPairsData,crosslinkHinges,fusionKappa0,fusionKsign,sim->Ks,sim->Kb);
		calcTotalForcesOpenMP(fibpos,fibers,fibforce,dl0,kappa0,sim,DFN);

        // // Total steric interaction between particles and fibers // // 
        calcDeformFiberParticleRep(fibpos,fibforce,partpos,partforce,fibNp,Nparts,sim->radpart,DFN->fibrad,sim->epsilon);
        
        // // Generating white gaussian noise for translation // // 
        brownianNoise(zeta,Nparts,0.0,1.0); 
        for (int n = 0 ; n < Nparts ; n++){
            partforce[n][0] += sqrt(2*sim->Dt/dt)*zeta[n][0] ; 
            partforce[n][1] += sqrt(2*sim->Dt/dt)*zeta[n][1] ; 
            partforce[n][2] += sqrt(2*sim->Dt/dt)*zeta[n][2] ;
        }
        
        // // Updating particle postion according to the force //
        updateParticle(partpos,partforce,Nparts,mobility,dt,DFN);
        
        // // Updating fiber network according to the force //
        updateNetwork(fibpos,fibforce,fibforce_,fibBoundary,dt,fibNp);

        // // Saving data @ the interval of "saveFreq" // //
        if ( (ni+1)%saveFreq == 0 ){
            vector2DToCSV(xpfile,ypfile,zpfile,partpos);
            vector2DToCSV(xfib,yfib,zfib,fibpos);
            if ((ni+1)%sim->printfreq==0){
            	cout << "Iteration " << (ni+1) << "/" << iters << "\n";
            }
        }
    }
    xpfile.close() ; ypfile.close() ; zpfile.close() ; 
    xfib.close()  ; yfib.close()  ; zfib.close()    ; 
}









