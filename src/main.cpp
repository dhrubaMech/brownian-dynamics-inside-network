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
#include "moduleDefaults.h"
#include "moduleSupportFuncts.h"
#include "moduleParticleDiffusion.h"
#ifdef USE_CUDA
#include "moduleParticleDiffusionCUDA.h"
#endif

// key=value command-line options (leading dashes optional, e.g. Dt=5e-3 or --Dt=5e-3).
// Anything not given keeps its default; unknown or malformed options abort before any file is read.
static const char* USAGE =
"usage: mainDiff [key=value ...]\n"
"  network : phi lc alpha sigma (strings, build the folder name) | samp (sample index 0-4)\n"
"  run     : TotIters deltaT savefreq printfreq Nparticles PartPos(random|middle)\n"
"  mode    : networkPresent NetworkDeformable activeparticle smoothcut (true|false)\n"
"  physics : radpart eta KbT epsilon Dt Dr(comma list loops) Drift omega(wx,wy,wz)\n"
"see README.md for defaults\n";

struct Args {
	map<string,string> kv; set<string> used;
	Args(int argc, char** argv){
		for (int i = 1 ; i < argc ; i++){
			string a = argv[i]; a.erase(0,a.find_first_not_of('-'));
			if (a == "help" || a == "h"){ cout << USAGE; exit(0); }
			size_t eq = a.find('=');
			if (eq == string::npos || eq == 0) fail("expected key=value, got '"+string(argv[i])+"'");
			kv[a.substr(0,eq)] = a.substr(eq+1);
		}
	}
	[[noreturn]] static void fail(const string& msg){ cerr << "Argument error: " << msg << "\n" << USAGE; exit(1); }
	void require(bool ok, const string& msg){ if (!ok) fail(msg); }
	const string* get(const string& k){ auto it = kv.find(k); if (it == kv.end()) return nullptr; used.insert(k); return &it->second; }
	static double toNum(const string& k, const string& v){
		size_t pos = 0; double d = 0;
		try { d = stod(v,&pos); } catch (...) { pos = 0; }
		if (pos == 0 || pos != v.size()) fail("'"+k+"' needs a number, got '"+v+"'");
		return d;
	}
	string str(const string& k, const string& def){ auto v = get(k); return v ? *v : def; }
	double num(const string& k, double def){ auto v = get(k); return v ? toNum(k,*v) : def; }
	bool flag(const string& k, bool def){
		auto v = get(k); if (!v) return def;
		if (*v == "true" || *v == "1") return true;
		if (*v == "false" || *v == "0") return false;
		fail("'"+k+"' needs true/false, got '"+*v+"'");
	}
	vector<double> list(const string& k, vector<double> def){
		auto v = get(k); if (!v) return def;
		vector<double> out; stringstream ss(*v); string tok;
		while (getline(ss,tok,',')) out.push_back(toNum(k,tok));
		require(!out.empty(), "'"+k+"' is empty");
		return out;
	}
	void finish(){ for (auto& p : kv) require(used.count(p.first), "unknown option '"+p.first+"'"); }
};

int main(int argc, char** argv){
	istringstream os;
	Args args(argc,argv);
	
	// // network selection // //
	string sigma = args.str("sigma",defaults::sigma);
	string alpha = args.str("alpha",defaults::alpha);
	
	string phi = args.str("phi",defaults::phi) ; 
	string lc  = args.str("lc",defaults::lc)   ;
	
	int samp = (int)args.num("samp",defaults::samp) ;
	
	// // run / mode / physics options; defaults live in moduleDefaults.h // //
	const double o_TotIters = args.num("TotIters",defaults::TotIters), o_deltaT = args.num("deltaT",defaults::deltaT);
	const int    o_savefreq = (int)args.num("savefreq",defaults::savefreq);
	const int    o_printfreq = (int)args.num("printfreq",o_savefreq*(double)defaults::printfreq_per_save);
	const int    o_Nparticles = (int)args.num("Nparticles",defaults::Nparticles);
	const string o_PartPos = args.str("PartPos",defaults::PartPos);
	const bool   o_networkPresent = args.flag("networkPresent",defaults::networkPresent), o_NetworkDeformable = args.flag("NetworkDeformable",defaults::NetworkDeformable), o_active = args.flag("activeparticle",defaults::activeparticle), o_smoothcut = args.flag("smoothcut",defaults::smoothcut);
	const vector<double> o_Dr = args.list("Dr",defaults::Dr);
	const double o_radpart = args.num("radpart",defaults::radpart);
	const double o_eta = args.num("eta",defaults::eta), o_KbT = args.num("KbT",defaults::KbT);
	const double o_epsilon = args.num("epsilon",defaults::epsilon_over_KbT*o_KbT);
	const double o_Dt = args.num("Dt",defaults::Dt), o_Drift = args.num("Drift",defaults::Drift);
	const vector<double> o_omega = args.list("omega",defaults::omega);
	args.finish();
	args.require(o_TotIters >= 1 && o_TotIters <= INT_MAX, "TotIters must be in [1, 2147483647]");
	args.require(o_deltaT > 0, "deltaT must be > 0");
	args.require(o_savefreq >= 1 && o_printfreq >= 1, "savefreq and printfreq must be >= 1");
	args.require(o_Nparticles >= 1, "Nparticles must be >= 1");
	args.require(o_PartPos == "random" || o_PartPos == "middle", "PartPos must be random or middle");
	args.require(o_eta > 0 && o_KbT > 0, "eta and KbT must be > 0");
	args.require(!args.kv.count("radpart") || o_radpart > 0, "radpart must be > 0");
	args.require(o_Dt >= 0 && o_epsilon >= 0, "Dt and epsilon must be >= 0");
	for (double d : o_Dr) args.require(d >= 0, "Dr must be >= 0");
	args.require(o_omega.size() == 3, "omega needs exactly 3 values: omega=wx,wy,wz");
	
    string uid = "phi"+phi+"_lc"+lc+"_alpha"+alpha+"_sigma"+sigma;
    string path = "../Network Generation/Data/Geometry/csv/"+uid+"/";
	
	ifstream samples; LoadAndCheckError(samples,path,"ListOfSamples.csv");
	const int Nsample = 5;
	args.require(samp >= 0 && samp < Nsample, "samp must be in [0, "+to_string(Nsample-1)+"]");
	string sampleNames[Nsample];
	sampleCSV2Array(samples,sampleNames,Nsample);
	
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
	sim.TotIters  = (int)o_TotIters ;
	sim.savefreq  = o_savefreq ;
	sim.printfreq = o_printfreq ;
	sim.deltaT    = o_deltaT ;
	
	const int NDr = o_Dr.size() ;
	const vector<double>& rotDiff = o_Dr ;
	for (int d = 0 ; d < NDr ; d++){
		sim.Nparticles= o_Nparticles ;
		sim.PartPos   = o_PartPos ;
		sim.radpart   = o_radpart == 0 ? DFN.sampW/50 : o_radpart ;
		sim.eta 	  = o_eta ;
		sim.drag  	  = 6*M_PI*sim.eta*sim.radpart;
		sim.mobility  = 1/sim.drag;				// // 6*pi*mu*a is the damping factor or drag coeff
		sim.KbT		  = o_KbT ;
		sim.epsilon   = o_epsilon ;
		sim.Dt	      = o_Dt ;					// \tau_t = rp^2/(2*Dt) must be >> dt
		sim.Dr        = rotDiff[d] ;			// \tau_r = 1/(2*Dr) must be >> dt
		//  relation between Dt and Dr -> https://doi.org/10.1146/annurev-conmatphys-040821-115500 // // 
		
		sim.Drift 	 = o_Drift ; 
		sim.omega[0] = o_omega[0] ; sim.omega[1] = o_omega[1] ; sim.omega[2] = o_omega[2] ;
		
		sim.activeparticle     = o_active ;
		sim.smoothcut          = o_smoothcut ;
		bool networkPresent    = o_networkPresent ;
		bool NetworkDeformable = o_NetworkDeformable ;
		
		cout << "\t\t [ newtwork : " << uid << " | sample : " << samp << " | particle radius : " << sim.radpart << " ]\n\n";
		
		// // Get starting time point // // 
		auto start = high_resolution_clock::now();
		if (networkPresent){
			if (NetworkDeformable){
				sim.savePath  = "Data/simResults/Deformable Network/"; makeDIR(sim.savePath);
				sim.savePath += uid+"/" ; makeDIR(sim.savePath);
				sim.savePath += DFN.sampleID+"/"; makeDIR(sim.savePath);
				sim.saveName  = to_string(sim.Nparticles)+"Particle_"+sim.PartPos+"_rp"+sciNot(sim.radpart)+"_D"+sciNot(sim.Dt)+"_eps"+sciNot(sim.epsilon)+"_T"+to_string(sim.TotIters)+"_dt"+sciNot(sim.deltaT)+"_saveFreq"+sciNot(sim.savefreq);
				//solveDefromableNetwork(fibpos,fibers,dl0,fusionPairsData,boundaries,crosslinkHinges,&DFN,&sim);
				exit(1);
			}
			else {
				sim.savePath  = "Data/simResults/Rigid Network/"; makeDIR(sim.savePath);
				sim.savePath += uid+"/" ; makeDIR(sim.savePath);
				sim.savePath += DFN.sampleID+"/"; makeDIR(sim.savePath);
				// active/passive + Drift/Dr in the name so runs with different options do not overwrite each other
				string mode = sim.activeparticle ? "_v"+sciNot(sim.Drift)+"_DR"+sciNot(sim.Dr) : "_passive";
				if (sim.smoothcut) mode += "_smooth";			// different force law -> different file name
				sim.saveName  = to_string(sim.Nparticles)+"Particle_"+sim.PartPos+"_rp"+sciNot(sim.radpart)+"_D"+sciNot(sim.Dt)+"_eps"+sciNot(sim.epsilon)+mode+"_T"+to_string(sim.TotIters)+"_dt"+sciNot(sim.deltaT)+"_saveFreq"+sciNot(sim.savefreq);
#ifdef USE_CUDA
				if (sim.smoothcut){ cerr << "smoothcut is not implemented in the CUDA solver; use bin/mainDiff_cpu\n"; exit(1); }
				solveRigidNetworkCUDA(fibpos,&DFN,&sim);
#else
				solvePassiveRigidNetwork(fibpos,&DFN,&sim);
#endif
			}
		}
		else {
			sim.savePath  = "Data/simResults/No Network/";
			makeDIR(sim.savePath);
			// passive runs say so (and drop Drift/Dr) so they never overwrite or get mistaken for an active run
			string mode = sim.activeparticle ? "_v"+sciNot(sim.Drift)+"_"+sim.PartPos+"_rp"+sciNot(sim.radpart)+"_DT"+sciNot(sim.Dt)+"_DR"+sciNot(sim.Dr)
			                                 : "_passive_"+sim.PartPos+"_rp"+sciNot(sim.radpart)+"_DT"+sciNot(sim.Dt);
			sim.saveName  = to_string(sim.Nparticles)+"Particle"+mode+"_T"+sciNot(sim.TotIters)+"_dt"+sciNot(sim.deltaT)+"_saveFreq"+sciNot(sim.savefreq);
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

