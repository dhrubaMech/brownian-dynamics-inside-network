#ifndef MODULEFORCE_H_INCLUDED
#define MODULEFORCE_H_INCLUDED
#include "moduleSupportFuncts.h"

void calcInitialCurvature(std::vector<std::vector<double>>& position, std::vector<std::vector<int>>& fibers, std::vector<std::vector<double>>& kappa0);

void calcCrossLinkForces(std::vector<std::vector<double>>& position, std::vector<std::vector<double>>& force, std::vector<std::vector<double>>& fusionPairsData, std::vector<std::vector<int>>& crosslinkHinges, std::vector<std::vector<double>>& fusionKappa0, std::vector<std::vector<double>>& fusionKsign, double ks, double kb);

void calcTotalForcesOpenMP(std::vector<std::vector<double>>& fibpos, std::vector<std::vector<int>>& fibers, std::vector<std::vector<double>>& fibforce, std::vector<std::vector<double>>& dl0, std::vector<std::vector<double>>& kappa0,  struct SimParams *sim, struct NetworkParams *DFN);

void calcRigidFiberParticleRep(const std::vector<std::vector<double>>& fibpos, const std::vector<std::vector<double>>& partpos, std::vector<std::vector<double>>& partforce, int fibNp, int Npart, double critical, double eps, double W, double L, double H);

void calcDeformFiberParticleRep(std::vector<std::vector<double>>& fibpos, std::vector<std::vector<double>>& fibforce, std::vector<std::vector<double>>& partpos, std::vector<std::vector<double>>& partforce, int fibNp, int Npart, float radpart, float radfib, double eps);
#endif
