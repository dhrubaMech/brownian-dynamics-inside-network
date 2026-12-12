// #pragma GCC target("avx2")
// #pragma GCC optimize("O3,fast-math,unroll-loops")
// #pragma GCC optimize("O2")
// #pragma GCC optimize("O2,fast-math")
// #pragma GCC optimize("O3")
// #pragma GCC optimize("Os")

#include <bits/stdc++.h>
using namespace std;
using namespace std::chrono;

#include "moduleStructs.h"
#include "moduleSupportFuncts.h"
#include "moduleParticleDiffusion.h"
//#include "moduleParticleDiffusionCUDA.h"

int main(void){
	istringstream os;
	
	string sigma = "100";
	string alpha = "0.002";
	
	string phi = "0.08" ; 
	string lc  = "1.5"  ;
	
	int samp = 0 ;
    string uid = "phi"+phi+"_lc"+lc+"_alpha"+alpha+"_sigma"+sigma;
    string path = "../Network Generation/Data/Geometry/csv/"+uid+"/";
	
	ifstream samples; LoadAndCheckError(samples,path,"ListOfSamples.csv");
	const int Nsample = 5;
	string sampleNames[Nsample];
	sampleCSV2Array(samples,sampleNames,Nsample);
	
	// // testing something different // //
	//std::vector<std::vector<std::string>> sampleNames = readCSV(path+"ListOfSamples.csv");
	
	// // Creating a struct to store all Network and simulation params 
	struct NetworkParams DFN;
	struct SimParams sim;
    
	DFN.sampleID = sampleNames[samp];
	path += DFN.sampleID;
	
	ifstream propsfile  ; LoadAndCheckError(propsfile  ,path,"/NetworkParams.csv");
	ifstream coordsfile ; LoadAndCheckError(coordsfile ,path,"/coordsNodes.csv");
	ifstream fibsfile	; LoadAndCheckError(fibsfile   ,path,"/fibers.csv");
	ifstream idl0file   ; LoadAndCheckError(idl0file   ,path,"/InitialDiscretizeLength.csv");
	ifstream fusionfile ; LoadAndCheckError(fusionfile ,path,"/crosslinkProp.csv");
	ifstream boundary   ; LoadAndCheckError(boundary   ,path,"/Boundaries.csv");
	ifstream fusionHinge; LoadAndCheckError(fusionHinge,path,"/crosslinkHinges.csv");
    
    int Nparams = 14 ;
	double DFNparams[Nparams];
	csv2Array(propsfile,DFNparams,Nparams);
	DFN.sampW    = DFNparams[0] ; DFN.sampL    = DFNparams[1] ; DFN.sampH     = DFNparams[2] ; 
	DFN.dr       = DFNparams[3] ; DFN.fibrad   = DFNparams[4] ;
	DFN.TotNodes = DFNparams[5] ; DFN.FibNums  = DFNparams[6] ; DFN.FuseNums  = DFNparams[7] ;
	DFN.leftNum  = DFNparams[8] ; DFN.rightNum = DFNparams[9] ; 
	DFN.frontNum = DFNparams[10] ; DFN.backNum  = DFNparams[11]; 
	DFN.botNum   = DFNparams[12]; DFN.topNum   = DFNparams[13]; 
	printNetworkParams(&DFN);
    
	std::vector<std::vector<double>> fibpos;
	CSVto2DVector(coordsfile,fibpos);
    
	std::vector<std::vector<int>> fibers;
	CSVto2DVector(fibsfile,fibers);
	
	std::vector<std::vector<double>> dl0;
	CSVto2DVector(idl0file,dl0);

	std::vector<std::vector<double>> fusionPairsData;
	CSVto2DVector(fusionfile,fusionPairsData);
	
	std::vector<std::vector<int>> boundaries;			// // boundaries index : left[-x] = 0 ; right[+x] = 1 ; front[-y] = 2 ; back[+y] = 3 ; bot[-z] = 4 ; top[+z] = 5
	CSVto2DVector(boundary,boundaries);
	
	std::vector<std::vector<int>> crosslinkHinges;
	CSVto2DVector(fusionHinge,crosslinkHinges);
	
	// // setting up simulation params // // 
	sim.TotIters  = 10e6 ;
	sim.savefreq  = 500 ;
	sim.printfreq = sim.savefreq*500;
	sim.deltaT    = 1e-06;
	
	const int NDr = 1 ;
	//double rotDiff[NDr] = {0.01 , 0.1 , 1 , 10} ;
	double rotDiff[NDr] = {10} ;
	for (int d = 0 ; d < NDr ; d++){
		sim.Nparticles= 100 ;
		sim.PartPos   = "random";  			            // "random" or "middle"
		sim.radpart   = DFN.sampW/50; //DFN.fibrad*scale[r];               //swimRad[r];
		sim.eta 	  = 1.0 ;
		sim.drag  	  = 6*M_PI*sim.eta*sim.radpart;
		sim.mobility  = 1/sim.drag;				// // 6*pi*mu*a is the damping factor or drag coeff
		sim.KbT		  = 1e-3 ;
		sim.epsilon   = 1e-2*sim.KbT; // sim.KbT; // previously -> 100*pow(DFN.dr,5);
		sim.Dt	      = 5e-3 ; //sim.KbT/sim.drag;						// \tau_t = rp^2/(2*Dt) must be >> dt
		//sim.Dr		  = 1 ; //3*sim.Dt/(sim.radpart*sim.radpart);			// \tau_r = 1/(2*Dr) must be >> dt		
		sim.Dr = rotDiff[d] ;
		//  relation between Dt and Dr -> https://doi.org/10.1146/annurev-conmatphys-040821-115500 // // 
		
		sim.Drift 	 = 5 ; 
		sim.omega[0] = 0.0 ; sim.omega[1] = 0.0 ; sim.omega[2] = 0.0 ;
		
		//sim.Ks = 1.0; 
		//sim.Kb = 0.25*sim.radfib*sim.radfib*sim.Ks;						// kb -> (ks*r^2)/4 [I = (pi/4)*r^4]
		
		sim.activeparticle     = true ;
		bool networkPresent    = false ;
		bool NetworkDeformable = false;
		
		cout << "\t\t [ newtwork : " << uid << " | sample : " << samp << " | particle radius : " << sim.radpart << " ]\n\n";
		
		// // Get starting time point // // 
		auto start = high_resolution_clock::now();
		if (networkPresent){
			if (NetworkDeformable){
				sim.savePath  = "Data/simResults/Deformable Network/"; makeDIR(sim.savePath);
				sim.savePath += uid ; makeDIR(sim.savePath);
				sim.savePath += DFN.sampleID+"/"; makeDIR(sim.savePath);
				sim.saveName  = to_string(sim.Nparticles)+"Particle_"+sim.PartPos+"_rp"+sciNot(sim.radpart)+"_D"+sciNot(sim.Dt)+"_eps"+sciNot(sim.epsilon)+"_T"+to_string(sim.TotIters)+"_dt"+sciNot(sim.deltaT)+"_saveFreq"+sciNot(sim.savefreq);
				//solveDefromableNetwork(fibpos,fibers,dl0,fusionPairsData,boundaries,crosslinkHinges,&DFN,&sim);
				exit(1);
			}
			else {
				sim.savePath  = "Data/simResults/Rigid Network/"; makeDIR(sim.savePath);
				sim.savePath += uid ; makeDIR(sim.savePath);
				sim.savePath += DFN.sampleID+"/"; makeDIR(sim.savePath);
				sim.saveName  = to_string(sim.Nparticles)+"Particle_"+sim.PartPos+"_rp"+sciNot(sim.radpart)+"_D"+sciNot(sim.Dt)+"_eps"+sciNot(sim.epsilon)+"_T"+to_string(sim.TotIters)+"_dt"+sciNot(sim.deltaT)+"_saveFreq"+sciNot(sim.savefreq);
				solvePassiveRigidNetwork(fibpos,&DFN,&sim);
			}
		}
		else {
			sim.savePath  = "Data/simResults/No Network/";
			makeDIR(sim.savePath);
			sim.saveName  = to_string(sim.Nparticles)+"Particle_v"+sciNot(sim.Drift)+"_"+sim.PartPos+"_rp"+sciNot(sim.radpart)+"_DT"+sciNot(sim.Dt)+"_DR"+sciNot(sim.Dr)+"_T"+sciNot(sim.TotIters)+"_dt"+sciNot(sim.deltaT)+"_saveFreq"+sciNot(sim.savefreq);
			solveOnlyParticleDiff(&DFN,&sim);
		}

		// // Get ending timepoint // // 
		auto stop = high_resolution_clock::now();
		// // Get duration. Substart timepoints to  get duration. To cast it to proper unit use duration cast method
		auto duration = duration_cast<microseconds>(stop - start);
		cout << "Time taken by function: " << duration.count()/(1e6*60) << " mins\n\n";
	}
		
    return 0;
}








