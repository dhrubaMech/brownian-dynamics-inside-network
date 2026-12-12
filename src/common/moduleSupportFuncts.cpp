#include <bits/stdc++.h>
#include <sys/stat.h> // For mkdir function
#include <sys/types.h>
using namespace std;

#include "moduleSupportFuncts.h"
#include "moduleStructs.h"

void randomArray(double low, double high, double arr[], int np ){
    random_device dev;
    mt19937_64 rng(dev());
    uniform_real_distribution<double> dist(low,high);
    for (int i = 0 ; i < np ; i++){
        arr[i] = dist(rng);
    }
}

void randomArray3D(double x[], double y[], double z[], int N){
    // Generate random azimuthal and polar angles
    double us[N],vs[N];
    double  theta,phi;
    randomArray(0,1,us,N);
    randomArray(0,1,vs,N);
	for (int i = 0 ; i < N ; i++){
		theta = 2*M_PI*us[i];
		phi   = acos(2*vs[i] - 1);
		
		x[i] = cos(theta)*sin(phi);
		y[i] = sin(theta)*sin(phi);
		z[i] = cos(phi);
	}    
}


void print1DArray(double A[], int Np){
    for (int i = 0; i < Np; i++){
        cout << A[i] << "\t";
    }
    cout << endl << endl;
}

void print1DArray(int A[], int Np){
    for (int i = 0; i < Np; i++){
        cout << A[i] << "\t";
    }
    cout << endl << endl;
}

void printLong1DArray(double A[], int Np){
    for (int i = 0; i < Np; i++){
        cout << A[i] << endl;
    }
    cout << endl << endl;
}

void printLong1DArray(int A[], int Np){
    for (int i = 0; i < Np; i++){
        cout << A[i] << endl;
    }
    cout << endl << endl;
}

void print2DArray(double** X, int Np){
    for (int i  = 0; i < Np; i++){
        for (int j = 0; j < Np; j++){
            cout << X[i][j] << "\t\t";
        }
        cout << endl;
    }
    cout << endl;
}

void print2DArray(int** X, int Np){
    for (int i  = 0; i < Np; i++){
        for (int j = 0; j < Np; j++){
            cout << X[i][j] << "\t\t";
        }
        cout << endl;
    }
    cout << endl;
}

void ArraySlicing(double A[], double subA[], int from, int to){
    int j = 0;
    for (int i = from; i < to +1 ; i++){
        subA[j] = A[i];
        j++;
    }
}

void ArraySlicing(int A[], int subA[], int from, int to){
    int j = 0;
    for (int i = from; i < to + 1; i++){
        subA[j] = A[i];
        j++;
    }
}

void csv2Array(ifstream& file, double array[], int N){
    double value;
    int l = 0;
    while (l < N && file >> value){
    	array[l] = value;
        l++; 
    }
    if (N > l){
        print1DArray(array,N);
    	cout << "[ Incomplete data in file | N_data : " << N << " but write : " << l-1 << " ] " << endl;
        exit(1);
    }
    file.close();
}

void csv2Array(ifstream& file, int array[], int N){
    int value;
    int l = 0;
    while (l < N && file >> value){
    	array[l] = value;
        l++; 
    }
    if (N > l){
        print1DArray(array,N);
    	cout << "[ Incomplete data in file | N_data : " << N << " but write : " << l-1 << " ] " << endl;
        exit(1);
    }
    file.close();
}

void sampleCSV2Array(ifstream& file, std::string array[], int N){
    string line;
    int i = 0;
    while (i < N && getline(file,line)){
        array[i] = line;
        i++;
    }
    file.close();
}

void multiColCSV2MultiArrays(ifstream& filename, double arr1[],  double arr2[],  double arr3[], int Nnodes){
    int l = 0;
    string dataLine;
    while (getline(filename,dataLine) && l < Nnodes){
        istringstream iss(dataLine);
        char comma;
        if (iss >> arr1[l] >> comma >> arr2[l] >> comma >> arr3[l]){
            l++;
        }
    }
    filename.close();
}

void CSVto2DVector(ifstream& file, std::vector<std::vector<double>>& wholeArray){
	std::string line;
	// Read the file line by line
	while (getline(file, line)) {
		std::stringstream ss(line);
		std::vector<double> eachRow;
		std::string eachValue;
		// Parse each item in the line
		while (getline(ss,eachValue, ',')) {
		    // Convert the item to integer and add to the line vector
		    try {
		        eachRow.push_back(stod(eachValue));
		    } catch (const invalid_argument&) {
		        std::cerr << "Warning: Invalid number in file: " << eachValue << std::endl;
		    }
		}
		// Add the line vector to the vector of vectors
		wholeArray.push_back(eachRow);
	}
	file.close();
}

void CSVto2DVector(ifstream& file, std::vector<std::vector<int>>& wholeArray){
	std::string line;
	// Read the file line by line
	while (getline(file, line)) {
		std::stringstream ss(line);
		std::vector<int> eachRow;
		std::string eachValue;
		// Parse each item in the line
		while (getline(ss,eachValue, ',')) {
		    // Convert the item to integer and add to the line vector
		    try {
		        eachRow.push_back(stoi(eachValue));
		    } catch (const invalid_argument&) {
		        std::cerr << "Warning: Invalid number in file: " << eachValue << std::endl;
		    }
		}
		// Add the line vector to the vector of vectors
		wholeArray.push_back(eachRow);
	}
	file.close();
}

void LoadAndCheckError(ifstream& file, const string& filepath, const string& filename){
    file.open(filepath+filename);
    if (file.fail()){
        cout << "Failed to open" << "\t" << "[" << filepath+filename << "]" << endl;
        exit(1);
    }
}

// Element wise addition (EWAdd)
void EWAdd(double X[], double Y[], int Np){
    for (int i = 0; i < Np; i++){
        X[i] += Y[i] ;
    }
}

void EWAdd(int X[], int Y[], int Np){
    for (int i = 0; i < Np; i++){
        X[i] += Y[i] ;
    }
}

void EWSub(double X[], double Y[], int Np){
    for (int i = 0; i < Np; i++){
        X[i] -= Y[i] ;
    }
}

void EWSub(int X[], int Y[], int Np){
    for (int i = 0; i < Np; i++){
        X[i] -= Y[i] ;
    }
}

double** EWMultiply2D(double** A, double** B, int Np){
	double** X = new double*[Np]; 
    for (int i  = 0; i < Np; i++){
        X[i] = new double[Np];
        for (int j = 0; j < Np; j++){	
            X[i][j] = A[i][j]*B[i][j];
        }
    }
	return X;
}

double** EWSub2D(double** A, double** B, int Np){
	double** X = new double*[Np]; 
    for (int i  = 0; i < Np; i++){
        X[i] = new double[Np];
        for (int j = 0; j < Np; j++){	
            X[i][j] = A[i][j]/B[i][j];
        }
	}
	return X;
}

int** EWSub2D(int** A, int** B, int Np){
	int** X = new int*[Np]; 
        for (int i  = 0; i < Np; i++){
            X[i] = new int[Np];
			for (int j = 0; j < Np; j++){	
				X[i][j] = A[i][j]/B[i][j];
			}
	}
	return X;
}

void sumAxis0(double sum[],double** A, int Np){
        for (int i  = 0; i < Np; i++){
            double add = 0.0;
			for (int j = 0; j < Np; j++){	
				add += A[i][j];
	        }
            sum[i] = add;
        }
}

double sumAllElements(double A[], int Np){
    double sum = 0.0;
    for (int i = 0; i < Np; i++){
        sum += A[i];
    }
    return sum;
}

int sumAllElements(int A[], int Np){
    int sum = 0.0;
    for (int i = 0; i < Np; i++){
        sum += A[i];
    }
    return sum;
}

void printNetworkParams(struct NetworkParams *ptr){
    cout << endl << "\t\t" << "[ Network data loaded . . . ]" << endl;
    cout<< "Sample name : " << ptr->sampleID << endl;
    cout << "Sample width : " << ptr->sampW << " | Sample length : " << ptr->sampL << " | Sample height : " << ptr->sampH << " | Discretized length : " << ptr->dr << endl;
    cout << "Total no. of nodes : " << ptr->TotNodes << " | Total no. of fibers : " << ptr->FibNums << " | Total fusion points : " << ptr->FuseNums << endl << endl;
    cout << "Nodes on top : " << ptr->botNum << " | Nodes on bottom : " << ptr->topNum << endl << endl ;
}

void fiberSlice(double xcn[],double ycn[],double zcn[],double xfi[],double yfi[],double zfi[], int fint, int fend){
    int j = 0 ;
    for (int i = fint; i < fend+1 ; i++){
        xfi[j] = xcn[i];
        yfi[j] = ycn[i];
        zfi[j] = zcn[i];
        j++;
    }
}

void printMultiArrays(double x[], double y[], double z[], int np){
    cout << "   x" << "\t" << "   y" << "\t" << "   z" << endl;
    for (int i = 0; i < np; i++){
        cout << x[i] << "\t" << y[i] << "\t" << z[i] << endl;
    }
    cout << endl;
}

void save2CSV(const string& filename, double x[], double y[], double z[], double fx[], double fy[], double fz[], int Np){
    ofstream file; file.open(filename);
    if (file.fail()){
        cout << "Failed to write" << "\t" << "[" << filename << "]" << endl;
        exit(1);
    }
    for (int i = 0 ; i < Np ; i++){
        file << setprecision(20) << x[i] << "," << y[i] << "," << z[i] << "," << fx[i] << "," << fy[i] << "," << fz[i] << endl;
    }
    file.close();
}

void vector2DToCSV(ofstream&  xfile, ofstream&  yfile, ofstream&  zfile, std::vector<std::vector<double>>& data){
    if (!xfile.is_open()) {
        std::cerr << "Error opening the xdata file!" << std::endl;
        exit(1);
    }
    if (!yfile.is_open()) {
        std::cerr << "Error opening the xdata file!" << std::endl;
        exit(1);
    }
    if (!zfile.is_open()) {
        std::cerr << "Error opening the xdata file!" << std::endl;
        exit(1);
    }
    int N = data.size();
    for (int i = 0 ; i < N-1 ; i++){
        xfile << setprecision(20) << data[i][0] << "," ;
        yfile << setprecision(20) << data[i][1] << "," ;
        zfile << setprecision(20) << data[i][2] << "," ;
    }
    xfile << setprecision(20) << data[N-1][0] << "\n";
    yfile << setprecision(20) << data[N-1][1] << "\n";
    zfile << setprecision(20) << data[N-1][2] << "\n";
}

void checkForce(double fx[], double fy[], double fz[], int Np){
    cout << sumAllElements(fx,Np) << "\t" << sumAllElements(fy,Np) << "\t" << sumAllElements(fz,Np) << endl;
}

void fixedEdge(double arrx[],double arry[],double arrz[], int Index[], int Np, double val){
    for (int i = 0 ; i < Np ; i++){
        int ind = Index[i];
        arrx[ind] = val; arry[ind] = val; arrz[ind] = val;
    }
}

void applyLoad(double arr[], int targetIndex[], int N, double val, double arr0[]){
    for (int i = 0 ; i < N ; i++){
        int ind = targetIndex[i];
        arr[ind] += val*arr0[i];
    }
}

double SafeAcos(double x){
    if (x < -1.00) {
        x = -1.00 ;
    }
    else if (x > 1.00) {
        x = 1.00 ;
    }
    return acos(x);
}

double safeSqrt(double value){
    if (value < 0.0){
        return 0.0;
    }
    else{
        return sqrt(value);
    }
}

double maxVal(double arr[], int n){
	return * max_element ( arr , arr + n ) ;   
}

void shiftAndInsert(double arr[], int n, double val){
	for (int i = 0 ; i < n-1 ; i++){
		arr[i] = arr[i+1];
	}
	arr[n-1] = val;
}

void setConvergenceCriteria(string convergence,struct SimParams *ptr){
    if (convergence == "abs"){
        ptr->ErrorMethod = 1;
        ptr->criticalError = 1e-10 ;
    }
    else if (convergence == "rel"){
        ptr->ErrorMethod = 2;
        ptr->criticalError = 1e-6 ;
    }
    else{
        cout << "[ convergence para not satisfied check again ]" << endl;
        exit(1);
    }
}

void checkError(int method, double fx[], double fy[], double fz[], int n, double Error[]){
    switch (method){
        case 1:{
            Error[0] = abs(fx[n-1] - fx[n-2]) ; Error[1] = abs(fy[n-1] - fy[n-2]) ; Error[2] = abs(fz[n-1] - fz[n-2]) ; 
            // cout << Error[0] << "\t" << Error[1] << "\t" << Error[2] << endl;
            break;
        }
        case 2:{
            double txr = 0.0 ; double tyr = 0.0 ; double tzr = 0.0 ; 
            double txl = 0.0 ; double tyl = 0.0 ; double tzl = 0.0 ; 
            for (int i = 0 ; i < n/2 ; i++){
                txl += fx[i]     ; tyl += fy[i]     ; tzl += fz[i]     ;  
                txr += fx[n/2+i] ; tyr += fy[n/2+i] ; tzr += fz[n/2+i] ;  
            }
            Error[0] = abs((txr-txl)/txl) ; Error[1] = abs((tyr-tyl)/tyl) ; Error[2] = abs((tzr-tzl)/tzl) ; 
            break;
        }
        default:
            cout << "Invalid method : choose between 1 [absoulte error] or 2 [relative error]" << endl;
            exit(1);
            break;
    }
}

void initiateArray2zero(double a1[], double a2[], double a3[], int N){
    for (int a = 0 ; a < N ; a++){
        a1[a] = 0.0 ; a2[a] = 0.0 ; a3[a] = 0.0 ;
    }
}

int checkThreadPerData(int threadNum, int dataNum, int dataPerThread){
    int lastdataNum = dataPerThread*threadNum;
    if (lastdataNum > (dataNum-(dataNum%dataPerThread)+dataPerThread)){
        threadNum = threadNum - 1;
        checkThreadPerData(threadNum,dataNum,dataPerThread);
    }
    return threadNum;
}

bool directoryExists(string& path){
    struct stat info;
    return stat(path.c_str(), &info) == 0 && S_ISDIR(info.st_mode);
}

void makeDIR(string dirName){
    if (!directoryExists(dirName)) {
        if (mkdir(dirName.c_str(), 0777) == 0) {
            cout << "[ Saved directory created successfully ]" << endl << endl;
        } else {
            cerr << "Failed to create directory : " << dirName << endl;
            exit(1);
        }
    } else {
        cout << "[ Saved directory already exists ]" << endl << endl;
    }
}

void saveParticleTrajectory(ofstream& xfile, double xpn[], ofstream& yfile, double ypn[], ofstream& zfile, double zpn[], int Nswim){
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
    for (int i = 0 ; i < Nswim-1 ; i++){
        xfile << setprecision(20) << xpn[i] << "," ;
        yfile << setprecision(20) << ypn[i] << "," ;
        zfile << setprecision(20) << zpn[i] << "," ;
    }
    xfile << setprecision(20) << xpn[Nswim-1] << "\n";
    yfile << setprecision(20) << ypn[Nswim-1] << "\n";
    zfile << setprecision(20) << zpn[Nswim-1] << "\n";
}

void whiteNoiseGaussian(double mean, double stddev, double array[], int N){
	// Use random_device to seed the random number generator
    std::random_device rd;

    // Use the Mersenne Twister engine for randomness
    std::mt19937 gen(rd());

    // Create a normal distribution with the specified mean and standard deviation
    //std::normal_distribution<double> distribution(mean, stddev);
    std::uniform_real_distribution<double> distribution(mean, stddev);
    
    // Generate a random sample from the normal distribution
    for (int i = 0; i < N; ++i) {
    	double temp = distribution(gen);
    		array[i] = distribution(gen);
    }
}

void brownianNoise(std::vector<std::vector<double>>& zeta, int N, double mean, double stddev){
	// Generate random azimuthal and polar angles
    double us[N],vs[N];
    whiteNoiseGaussian(mean,stddev,us,N);
    whiteNoiseGaussian(mean,stddev,vs,N);

    double theta,phi;
	for (int i = 0 ; i < N ; i++){
		theta = 2*M_PI*us[i];
		phi   = acos(2*vs[i] - 1);
		
		zeta[i][0] = cos(theta)*sin(phi);
		zeta[i][1] = sin(theta)*sin(phi);
		zeta[i][2] = cos(phi);
	}
}

double iterPower(double base, int exponent){
	double result = 1.0;
	//#pragma omp parallel
	while (exponent > 0){
		if (exponent % 2 == 1){
			//#pragma omp task
			result *= base ;
		}
		base *= base;
		exponent /= 2;
	}
	return result;
}

string sciNot(double num){
	ostringstream streamObj;
	streamObj << num;
	string strngObj = streamObj.str();
	return strngObj;
} 

void genParticlesRandom(double padd, double W, double L, double H, std::vector<std::vector<double>>& partpos, int Nparts , double fibrad, double partrad){
	random_device dev;
    mt19937_64 rng(dev());
    uniform_real_distribution<double> distX(padd*W,(1-padd)*W), distY(padd*L,(1-padd)*L), distZ(padd*H,(1-padd)*H);
	double x,y,z; int rand = 0;
    while (rand < Nparts){
    	x = distX(rng) ; y = distY(rng) ; z = distZ(rng) ;
		partpos[rand][0] = x ; partpos[rand][1] = y ; partpos[rand][2] = z ;
		rand ++ ;
    }
    cout << Nparts << " Particles generated inside network" << endl;
}

void genParticlesWithinNetwork(double padd, double W, double L, double H, const std::vector<std::vector<double>>& fibpos, int fibNp, std::vector<std::vector<double>>& partpos, int Nparts , double fibrad, double partrad){
	random_device dev;
    mt19937_64 rng(dev());
    uniform_real_distribution<double> distX(padd*W,(1-padd)*W), distY(padd*L,(1-padd)*L), distZ(padd*H,(1-padd)*H);
	double x,y,z; int rand = 0;
    while (rand < Nparts){
    	x = distX(rng) ; y = distY(rng) ; z = distZ(rng) ; float sum = 0;
    	for (int n = 0 ; n < fibNp ; n++){
    		double r = sqrt((x-fibpos[n][0])*(x-fibpos[n][0]) + (y-fibpos[n][1])*(y-fibpos[n][1]) + (z-fibpos[n][2])*(z-fibpos[n][2]));
    		if (r < (fibrad+partrad)){
    			sum += 1;
    			break;
    		}
    	}
    	if (sum == 0){
    		partpos[rand][0] = x ; partpos[rand][1] = y ; partpos[rand][2] = z ;
			//xp[rand] = x ; yp[rand] = y ; zp[rand] = z ; 
			rand ++ ;
    	}
    }
    cout << Nparts << " Particles generated inside network" << endl;
}

