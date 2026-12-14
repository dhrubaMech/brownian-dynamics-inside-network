#ifndef MODULESTRUCTS_H
#define MODULESTRUCTS_H

#include <string>
using namespace std;

struct components {
    double x,y,z;
};

struct arguments {
    int Nc, start, end, Ne;
    double KQ1Q2;
    double *x, *y, *z;
    double *Fx, *Fy, *Fz;
};

struct SimParams {
    double Ks,Kb,EPM;
    double ExtLoad,deltaT,MaxEps,EpsInc;
    int TotIters,savefreq,loadFreq,Nparticles,printfreq;
    int numThreadsfiber,fiberPad,dataPerThread,numThreadsNodes;
    string savePath,saveName,PartPos;
    double criticalError; int ErrorMethod,relative;
    double radpart,radfib,drag,mobility,eta,KbT,epsilon,Dt,Dr,Drift,omega[3];
    bool activeparticle,smoothcut;
};

struct NetworkParams {
    string sampleID;
    double sampW,sampL,sampH,dr,fibrad;
    int TotNodes,FibNums,FuseNums;
    int leftNum,rightNum,frontNum,backNum,botNum,topNum;
    int *leftIndx,*rightIndx,*frontIndx,*backIndx,*botIndx, *topIndx;
} ;

struct threadsWiseData{
    double Ks, Kb, EPM, collision, iteractStrength;
    int fiberStart,fiberEnd,nodeStart,nodeEnd,numParticle;
    int *fiberIndexes;
    double *delX, *delY, *delZ, *delDL, *delDL0 , *K0;
    double *xft,*yft,*zft,*xpt,*ypt,*zpt;
    double *fxt,*fyt,*fzt,*fpxt,*fpyt,*fpzt;
} ;


#endif
