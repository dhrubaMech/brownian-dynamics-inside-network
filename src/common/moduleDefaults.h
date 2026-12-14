#ifndef MODULE_DEFAULTS_H
#define MODULE_DEFAULTS_H
#include <string>
#include <vector>

// Default values for every command-line option (key=value overrides them at run time).
// Edit here and rebuild; keep the README defaults table in sync.
namespace defaults {
	// network selection (strings: they build the folder name)
	static const std::string sigma = "100", alpha = "0.002", phi = "0.08", lc = "1.5";
	constexpr int samp = 0;

	// run
	constexpr double TotIters = 10e6, deltaT = 1e-6;
	constexpr int    savefreq = 500, Nparticles = 1000;
	constexpr int    printfreq_per_save = 500;			// printfreq = savefreq * this
	static const std::string PartPos = "random";		// "random" or "middle"

	// mode
	constexpr bool networkPresent = true, NetworkDeformable = false, activeparticle = true;
	constexpr bool smoothcut = false;					// true: shifted-force repulsion that reaches 0 at the cutoff (rigid network, CPU only)

	// physics
	static const std::vector<double> Dr = {10};			// each entry is run in turn
	static const std::vector<double> omega = {0.0, 0.0, 0.0};
	constexpr double radpart = 0;						// 0 -> sampW/50 once the network is loaded (not NAN: -ffast-math makes isnan() always false)
	constexpr double eta = 1.0, KbT = 1e-3;
	constexpr double epsilon_over_KbT = 1e-2;			// epsilon = this * KbT
	constexpr double Dt = 5e-3, Drift = 5;
}
#endif
