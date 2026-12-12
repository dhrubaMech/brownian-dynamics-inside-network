#ifndef MODULESUPPORTFUNCTS_H_INCLUDED
#define MODULESUPPORTFUNCTS_H_INCLUDED
using namespace std;

void        randomArray(double low, double high, double arr[], int np );

void        randomArray3D(double x[], double y[], double z[], int N);

void        print1DArray(double A[], int Np);

void        print1DArray(int A[], int Np);

void        printLong1DArray(double A[], int Np);

void        printLong1DArray(int A[], int Np);

void        print2DArray(double** X, int Np);

void        print2DArray(int** X, int Np);

void        ArraySlicing(double A[], double subA[], int from, int to);

void        ArraySlicing(int A[], int subA[], int from, int to);

void        csv2Array(ifstream& file, double array[], int N);

void        csv2Array(ifstream& file, int array[], int N);

void        sampleCSV2Array(ifstream& file, string array[], int N);

void        multiColCSV2MultiArrays(ifstream& filename, double arr1[],  double arr2[],  double arr3[], int Nnodes);

void        CSVto2DVector(ifstream& file, std::vector<std::vector<double>>& wholeArray);

void        CSVto2DVector(ifstream& file, std::vector<std::vector<int>>& wholeArray);

void        LoadAndCheckError(ifstream& file, const string& filepath, const string& filename);

void        EWAdd(double X[], double Y[], int Np);

void        EWAdd(int X[], int Y[], int Np);

void        EWSub(double X[], double Y[], int Np);

void        EWSub(int X[], int Y[], int Np);

double**    EWMultiply2D(double** A, double** B, int Np);

double**    EWSub2D(double** A, double** B, int Np);

void        sumAxis0(double sum[],double** A, int Np);

double      sumAllElements(double A[], int Np);

int         sumAllElements(int A[], int Np);

void        printNetworkParams(struct NetworkParams *ptr);

void        fiberSlice(double xcn[],double ycn[],double zcn[],double xfi[],double yfi[],double zfi[], int fint, int fend);

void        printMultiArrays(double x[], double y[], double z[], int np);

void        save2CSV(const string& filename, double x[], double y[], double z[], double fx[], double fy[], double fz[], int Np);

void        saveFiberPos(ofstream&  xfile, double xs[], ofstream&  yfile,  double ys[], ofstream&  zfile,  double zs[], int n);

void        vector2DToCSV(ofstream&  xfile, ofstream&  yfile, ofstream&  zfile, std::vector<std::vector<double>>& data);

void        checkForce(double fx[], double fy[], double fz[], int Np);

void        fixedEdge(double arrx[],double arry[],double arrz[], int Index[], int Np, double val);

void        applyLoad(double arr[], int Index[], int Np, double val, double arr0[]);

double      SafeAcos(double x);

double      safeSqrt(double value);

double      maxVal(double arr[], int n);

void        shiftAndInsert(double arr[], int n, double val);

void        setConvergenceCriteria(string convergence,struct SimParams *ptr);

void        checkError(int method, double fx[], double fy[], double fz[], int n, double Error[]);

void        initiateArray2zero(double a1[], double a2[], double a3[], int N);

int         checkThreadPerData(int threadNum, int dataNum, int dataPerThread);

bool        directoryExists(string& path);

void        makeDIR(string dirName);

void        saveParticleTrajectory(ofstream& xfile, double xpn[], ofstream& yfile, double ypn[], ofstream& zfile, double zpn[], int Nswim);

void        saveParticleTrajectory(ofstream& xfile, double xpn[], ofstream& yfile, double ypn[], ofstream& zfile, double zpn[], int Nswim);

void        whiteNoiseGaussian(double mean, double stddev, double array[], int N);

void        brownianNoise(std::vector<std::vector<double>>& zeta, int N, double mean, double stddev);

double      iterPower(double base, int exponent);

string      sciNot(double num);

void        genParticlesRandom(double padd, double W, double L, double H, std::vector<std::vector<double>>& partpos, int Nparts , double fibrad, double partrad);

void        genParticlesWithinNetwork(double padd, double W, double L, double H, const std::vector<std::vector<double>>& fibpos, int fibNp, std::vector<std::vector<double>>& partpos, int Nparts , double fibrad, double partrad);

#endif
