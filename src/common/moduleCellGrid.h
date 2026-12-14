#ifndef MODULECELLGRID_H
#define MODULECELLGRID_H
#include <vector>
#include <algorithm>
#include <cmath>

#ifdef __CUDACC__
#define CG_HD __host__ __device__
#else
#define CG_HD
#endif

// Uniform cell grid over the periodic box for the (fixed) fiber nodes of the rigid network.
// Cell size >= cutoff, so every node within the cutoff of a particle sits in the particle's cell or an adjacent one.
// Cell c holds nodes sorted[3*start[c] .. 3*start[c+1]) (xyz interleaved, original unwrapped coords);
// cell index = (ix*ny + iy)*nz + iz.
struct CellGridView {
	int n[3];						// cells per axis
	double len[3];					// box lengths W,L,H
	const int* start;				// ncell+1 offsets
	const double* sorted;			// node coords grouped by cell
};

struct CellGrid {
	CellGridView v;
	std::vector<int> start;
	std::vector<double> sorted;
	CellGridView view() const { CellGridView r = v; r.start = start.data(); r.sorted = sorted.data(); return r; }
};

CG_HD inline int cellOf(double x, double L, int n){
	int c = (int)((x - L*floor(x/L)) / (L/n));
	return c < 0 ? 0 : (c >= n ? n-1 : c);		// clamp: rounding can put a wrapped coord on the upper edge
}

// Distinct cells to scan along one axis: c-1,c,c+1 (periodic); all n cells when n < 3 so none is visited twice.
CG_HD inline int neighborCells(int c, int n, int out[3]){
	if (n < 3){ for (int i = 0 ; i < n ; i++) out[i] = i; return n; }
	out[0] = (c+n-1)%n ; out[1] = c ; out[2] = (c+1)%n ;
	return 3;
}

// Same force as the brute-force loop: sum over nodes closer than rc = sqrt(critical_sq) (minimum-image distance) of a repulsion of
// magnitude eps/r^5 directed away from the node. shift = 0 keeps the plain force (jumps to 0 at rc); shift = rc^-5 gives the
// shifted force eps*(r^-5 - rc^-5), which goes smoothly to 0 at rc.
CG_HD inline void gridRepulsion(const CellGridView& g, double px, double py, double pz, double critical_sq, double eps, double shift, double& fx, double& fy, double& fz){
	int cx[3], cy[3], cz[3];
	const int na = neighborCells(cellOf(px,g.len[0],g.n[0]), g.n[0], cx);
	const int nb = neighborCells(cellOf(py,g.len[1],g.n[1]), g.n[1], cy);
	const int nc = neighborCells(cellOf(pz,g.len[2],g.n[2]), g.n[2], cz);
	double sx = 0.0, sy = 0.0, sz = 0.0;
	for (int a = 0 ; a < na ; a++) for (int b = 0 ; b < nb ; b++) for (int c = 0 ; c < nc ; c++){
		const int cell = (cx[a]*g.n[1] + cy[b])*g.n[2] + cz[c];
		for (int i = g.start[cell] ; i < g.start[cell+1] ; i++){
			double xhat = g.sorted[3*i+0] - px;
			double yhat = g.sorted[3*i+1] - py;
			double zhat = g.sorted[3*i+2] - pz;
			xhat -= g.len[0]*round(xhat/g.len[0]);		// minimum image: valid while cutoff < half the box
			yhat -= g.len[1]*round(yhat/g.len[1]);
			zhat -= g.len[2]*round(zhat/g.len[2]);
			const double d2 = xhat*xhat + yhat*yhat + zhat*zhat;
			if (d2 < critical_sq){
				double decay = 1.0 / (d2*d2*d2);			// force = -eps*r_vec*decay, magnitude eps/r^5
				if (shift != 0.0) decay -= shift / sqrt(d2);	// shifted force: eps*(1/r^5 - rc^-5) along r_hat
				sx += -eps*xhat*decay ; sy += -eps*yhat*decay ; sz += -eps*zhat*decay ;
			}
		}
	}
	fx = sx ; fy = sy ; fz = sz ;
}

// shortcut: at most 128 cells per axis (caps memory for tiny cutoffs; cells just get larger than needed).
inline CellGrid buildCellGrid(const std::vector<std::vector<double>>& fibpos, int fibNp, double W, double L, double H, double cutoff){
	CellGrid g;
	const double len[3] = {W,L,H};
	for (int d = 0 ; d < 3 ; d++){
		g.v.len[d] = len[d];
		g.v.n[d] = std::max(1, std::min(128, (int)std::floor(len[d]/cutoff)));
	}
	const int ncell = g.v.n[0]*g.v.n[1]*g.v.n[2];
	std::vector<int> cell(fibNp);
	g.start.assign(ncell+1, 0);
	for (int i = 0 ; i < fibNp ; i++){
		cell[i] = (cellOf(fibpos[i][0],W,g.v.n[0])*g.v.n[1] + cellOf(fibpos[i][1],L,g.v.n[1]))*g.v.n[2] + cellOf(fibpos[i][2],H,g.v.n[2]);
		g.start[cell[i]+1]++;
	}
	for (int c = 0 ; c < ncell ; c++) g.start[c+1] += g.start[c];
	std::vector<int> fill(g.start.begin(), g.start.end()-1);
	g.sorted.resize(3*(size_t)fibNp);
	for (int i = 0 ; i < fibNp ; i++){
		const int k = fill[cell[i]]++;
		for (int d = 0 ; d < 3 ; d++) g.sorted[3*k+d] = fibpos[i][d];
	}
	return g;
}
#endif
