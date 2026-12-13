// Self-check: cell-grid repulsion must equal the brute-force sum (also for tiny boxes where cells < 3 per axis).
//   g++ -std=c++11 -O2 -Isrc/common scripts/test_cellgrid.cpp -o test_cellgrid && ./test_cellgrid
#include <cstdio>
#include <cstdlib>
#include <random>
#include "moduleCellGrid.h"

static double brute(const std::vector<std::vector<double>>& f, double px, double py, double pz, double c2, double eps, const double len[3], double out[3]){
	out[0] = out[1] = out[2] = 0;
	for (auto& n : f){
		double x = n[0]-px, y = n[1]-py, z = n[2]-pz;
		x -= len[0]*round(x/len[0]) ; y -= len[1]*round(y/len[1]) ; z -= len[2]*round(z/len[2]);
		double d2 = x*x+y*y+z*z;
		if (d2 < c2){ double k = 1.0/(d2*d2*d2); out[0] += -eps*x*k ; out[1] += -eps*y*k ; out[2] += -eps*z*k ; }
	}
	return 0;
}

int main(){
	std::mt19937 rng(1); std::uniform_real_distribution<double> U(0,1);
	// {box, cutoff}: cutoff 0.1 -> many cells; 0.4 and 0.6 in box 1 -> 2 and 1 cells per axis
	const double cases[][2] = {{1.0,0.1},{1.0,0.4},{1.0,0.6},{3.0,0.25}};
	for (auto& cs : cases){
		const double box = cs[0], cut = cs[1], len[3] = {box,box*1.3,box*0.8};
		std::vector<std::vector<double>> nodes(2000, std::vector<double>(3));
		for (auto& n : nodes){ n[0] = (U(rng)*1.4-0.2)*len[0] ; n[1] = (U(rng)*1.4-0.2)*len[1] ; n[2] = (U(rng)*1.4-0.2)*len[2]; }	// some outside the box
		CellGrid g = buildCellGrid(nodes,(int)nodes.size(),len[0],len[1],len[2],cut);
		CellGridView v = g.view();
		for (int t = 0 ; t < 500 ; t++){
			double p[3] = {(U(rng)*1.2-0.1)*len[0], (U(rng)*1.2-0.1)*len[1], (U(rng)*1.2-0.1)*len[2]};
			double a[3], b[3];
			brute(nodes,p[0],p[1],p[2],cut*cut,1e-5,len,a);
			gridRepulsion(v,p[0],p[1],p[2],cut*cut,1e-5,b[0],b[1],b[2]);
			for (int d = 0 ; d < 3 ; d++){
				double tol = 1e-9*(fabs(a[d])+1e-300) + 1e-12;
				if (fabs(a[d]-b[d]) > tol){ printf("FAIL box=%g cut=%g particle %d axis %d: brute %.17g grid %.17g\n",box,cut,t,d,a[d],b[d]); return 1; }
			}
		}
	}
	printf("OK\n");
	return 0;
}
