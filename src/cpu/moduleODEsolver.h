#ifndef MODULEODESOLVER_H_INCLUDED
#define MODULEODESOLVER_H_INCLUDED

void Euler(double xcn[], double ycn[], double zcn[], double fx[], double fy[], double fz[],int Np, double dt);

void Adambash(double xcn[], double ycn[], double zcn[], double fx[], double fy[], double fz[], double fx_[], double fy_[], double fz_[],int Np, double dt);

void Adambash3(double xcn[], double ycn[], double zcn[], double fx[], double fy[], double fz[], double fx_[], double fy_[], double fz_[], double fx__[], double fy__[], double fz__[], int Np, double dt);

void updateParticle(std::vector<std::vector<double>>& partpos, std::vector<std::vector<double>>& partforce, int Nparts, double mobility, double dt, struct NetworkParams *DFN);

void updateParticleActive(std::vector<std::vector<double>>& partpos, std::vector<std::vector<double>>& partforce, double V, double theta[], double phi[], int Nparts, double mobility, double dt, struct NetworkParams *DFN);

void updateNetwork(std::vector<std::vector<double>>& fibpos, std::vector<std::vector<double>>& fibforce, std::vector<std::vector<double>>& fibforce_, std::vector<std::vector<int>>& fibBoundary, double dt, int fibNp);

#endif
