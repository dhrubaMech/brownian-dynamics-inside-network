#ifndef MAINSOLVER_H
#define MAINSOLVER_H

void solveOnlyParticleDiff(struct NetworkParams *DFN, struct SimParams *sim);

void solvePassiveRigidNetwork(const std::vector<std::vector<double>>& fibpos, struct NetworkParams *DFN, struct SimParams *sim);

void solvePassiveDefromableNetwork(std::vector<std::vector<double>>& fibpos, std::vector<std::vector<int>>& fibers, std::vector<std::vector<double>>& dl0, std::vector<std::vector<double>>& fusionPairsData, std::vector<std::vector<int>>& fibBoundary, std::vector<std::vector<int>>& crosslinkHinges, struct NetworkParams *DFN, struct SimParams *sim);

//void solveActiveRigidNetwork(const std::vector<std::vector<double>>& fibpos, struct NetworkParams *DFN, struct SimParams *sim);

#endif

