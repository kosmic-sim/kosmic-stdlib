#include <cassert>
#include <cmath>
#include <complex>
#include <cstddef>
#include <iostream>
#include <numbers>

#include "Kosmic/Configuration/FieldConfiguration.h"
#include "Kosmic/Stage/Constraint.h"
#include "Kosmic/Stdlib/Background/FlrwBackgroundLaws.h"
#include "Kosmic/Stdlib/Diagnostics/EnergyBudgetMapping.h"
#include "Kosmic/Stdlib/Gauge/AbelianGaugePrimitives.h"
#include "Kosmic/Stdlib/Operators/CovariantAndVectorOperators.h"
#include "Kosmic/Strategy/Strategy.h"

namespace {

using namespace kosmic::core;
using namespace kosmic::core::configuration;
using namespace kosmic::core::lattice;
using namespace kosmic::stdlib::operators;
using namespace kosmic::stdlib::gauge;
using namespace kosmic::stdlib::background;
using namespace kosmic::stdlib::diagnostics;

struct GaugeSector {};
struct MatterSector {};

struct Ax { using value_type = double; static constexpr Placement placement = Placement::SITE; };
struct Ay { using value_type = double; static constexpr Placement placement = Placement::SITE; };
struct Az { using value_type = double; static constexpr Placement placement = Placement::SITE; };
struct Ex { using value_type = double; static constexpr Placement placement = Placement::SITE; };
struct Ey { using value_type = double; static constexpr Placement placement = Placement::SITE; };
struct Ez { using value_type = double; static constexpr Placement placement = Placement::SITE; };

struct PhiC {
  using value_type = std::complex<double>;
  static constexpr Placement placement = Placement::SITE;
};
struct PiC {
  using value_type = std::complex<double>;
  static constexpr Placement placement = Placement::SITE;
};
struct PhiR { using value_type = double; static constexpr Placement placement = Placement::SITE; };
struct PiR { using value_type = double; static constexpr Placement placement = Placement::SITE; };

using GaugeMatterConfig =
    FieldConfiguration<UniformLattice<3>, SerialBackend,
                       SectorFieldEntry<GaugeSector, Ax, UniformLattice<3>, SerialBackend>,
                       SectorFieldEntry<GaugeSector, Ay, UniformLattice<3>, SerialBackend>,
                       SectorFieldEntry<GaugeSector, Az, UniformLattice<3>, SerialBackend>,
                       SectorFieldEntry<GaugeSector, Ex, UniformLattice<3>, SerialBackend>,
                       SectorFieldEntry<GaugeSector, Ey, UniformLattice<3>, SerialBackend>,
                       SectorFieldEntry<GaugeSector, Ez, UniformLattice<3>, SerialBackend>,
                       SectorFieldEntry<MatterSector, PhiC, UniformLattice<3>, SerialBackend>,
                       SectorFieldEntry<MatterSector, PiC, UniformLattice<3>, SerialBackend>,
                       SectorFieldEntry<MatterSector, PhiR, UniformLattice<3>, SerialBackend>,
                       SectorFieldEntry<MatterSector, PiR, UniformLattice<3>, SerialBackend>>;

using DriftStrategy = AbelianElectricDrift<GaugeMatterConfig, GaugeSector, Ax, Ay, Az, Ex, Ey, Ez>;
using KickStrategy = AbelianPlaquetteKick<GaugeMatterConfig, GaugeSector, Ax, Ay, Az, Ex, Ey, Ez>;
using VacGauss = AbelianGaussLawConstraint<GaugeSector, Ex, Ey, Ez>;
using MatterGauss =
    AbelianGaussLawConstraint<GaugeSector, Ex, Ey, Ez, MatterSector, PhiC, PiC>;
using ScalarEnergy = EnergyBudgetMapping<GaugeMatterConfig, MatterSector, PhiR, MatterSector, PiR,
                                         QuadraticPotential>;
using FriedmannConstraint = FriedmannHamiltonianConstraint<ScalarEnergy>;

// Compile-time core concept checks.
static_assert(strategy::InPlace<DriftStrategy, SingleProcessContext>);
static_assert(strategy::InPlace<KickStrategy, SingleProcessContext>);
static_assert(stage::Constraint<VacGauss, GaugeMatterConfig, SingleProcessContext>);
static_assert(stage::Constraint<MatterGauss, GaugeMatterConfig, SingleProcessContext>);
static_assert(stage::Constraint<FriedmannConstraint, GaugeMatterConfig, SingleProcessContext>);

void testU1GaugeInvarianceAndLaplacian4() {
  constexpr std::size_t N = 16;
  constexpr double h = 0.25;
  GaugeMatterConfig cfg(UniformLattice<3>({N, N, N}, {h, h, h}));
  const auto& l = cfg.lattice();
  const double L = static_cast<double>(N) * h;
  const double k = 2.0 * std::numbers::pi / L;
  constexpr double g = 0.8;

  auto& ax = cfg.field<GaugeSector, Ax>();
  auto& ay = cfg.field<GaugeSector, Ay>();
  auto& az = cfg.field<GaugeSector, Az>();
  auto& phi = cfg.field<MatterSector, PhiC>();
  auto& phi_r = cfg.field<MatterSector, PhiR>();

  // Initialize non-trivial phi and A, then test U(1) gauge invariance of |D^2 phi| and J_mu
  // under phi -> e^{i g alpha} phi, A_mu -> A_mu + D^+_mu alpha.
  for (std::size_t i = 0; i < N; ++i) {
    const double x = static_cast<double>(i) * h;
    for (std::size_t j = 0; j < N; ++j) {
      const double y = static_cast<double>(j) * h;
      for (std::size_t m = 0; m < N; ++m) {
        const double z = static_cast<double>(m) * h;
        const std::size_t s = l.linearIndex({i, j, m});
        phi[s] = std::complex<double>(std::cos(k * x) + 0.3 * std::sin(k * y),
                                      std::sin(k * z) + 0.2 * std::cos(k * y));
        phi_r[s] = std::sin(k * x);
        ax[s] = 0.4 * std::sin(k * y);
        ay[s] = -0.3 * std::cos(k * z);
        az[s] = 0.2 * std::sin(k * x);
      }
    }
  }

  // Check 4th-order Laplacian accuracy on sin(kx) vs exact -k^2 sin(kx).
  const std::size_t probe = l.linearIndex({3, 5, 7});
  const double lap2 = Laplacian2::apply(l, phi_r, probe);
  const double lap4 = Laplacian4::apply(l, phi_r, probe);
  const double lap_exact = -k * k * phi_r[probe];
  assert(std::abs(lap4 - lap_exact) < std::abs(lap2 - lap_exact) * 0.05);

  const double mag_lap_before = std::abs(U1CovariantOperators::laplacian3D(l, phi, ax, ay, az, probe, g));
  const double jx_before = U1CovariantOperators::linkCurrent(l, phi, ax, probe, 0, g);

  // Apply local gauge transformation alpha(x, y, z) = 0.7 sin(kx) cos(ky) + 0.5 sin(kz).
  auto alphaAt = [&](std::size_t s) {
    const auto c = l.coords(s);
    const double x = static_cast<double>(c[0]) * h;
    const double y = static_cast<double>(c[1]) * h;
    const double z = static_cast<double>(c[2]) * h;
    return 0.7 * std::sin(k * x) * std::cos(k * y) + 0.5 * std::sin(k * z);
  };

  for (std::size_t s = 0; s < l.totalSites(); ++s) {
    const double a0 = alphaAt(s);
    phi[s] *= std::complex<double>(std::cos(g * a0), std::sin(g * a0));
    ax[s] += (alphaAt(l.neighbour(s, 0, Side::HIGH)) - a0) / h;
    ay[s] += (alphaAt(l.neighbour(s, 1, Side::HIGH)) - a0) / h;
    az[s] += (alphaAt(l.neighbour(s, 2, Side::HIGH)) - a0) / h;
  }

  const double mag_lap_after = std::abs(U1CovariantOperators::laplacian3D(l, phi, ax, ay, az, probe, g));
  const double jx_after = U1CovariantOperators::linkCurrent(l, phi, ax, probe, 0, g);

  std::cout << "[Test 1: U(1) Gauge Invariance] |D^2 phi| diff="
            << std::abs(mag_lap_after - mag_lap_before)
            << " J_x diff=" << std::abs(jx_after - jx_before) << "\n";
  assert(std::abs(mag_lap_after - mag_lap_before) < 1.0e-13);
  assert(std::abs(jx_after - jx_before) < 1.0e-13);
}

void testMaxwellLeapfrogGaussLawConservation() {
  SingleProcessContext ctx{};
  constexpr std::size_t N = 8;
  constexpr double h = 0.5;
  GaugeMatterConfig cfg(UniformLattice<3>({N, N, N}, {h, h, h}));
  const auto& l = cfg.lattice();
  const double L = static_cast<double>(N) * h;
  const double k = 2.0 * std::numbers::pi / L;

  // Initialize transverse wave A_y(x) = sin(k x), E = 0 => div^- E = 0 initially.
  auto& ay = cfg.field<GaugeSector, Ay>();
  for (std::size_t i = 0; i < N; ++i) {
    const double val = std::sin(k * static_cast<double>(i) * h);
    for (std::size_t j = 0; j < N; ++j) {
      for (std::size_t m = 0; m < N; ++m) {
        ay[l.linearIndex({i, j, m})] = val;
      }
    }
  }

  DriftStrategy drift(1.0);
  KickStrategy kick(1.0);
  VacGauss gauss;

  constexpr double dt = 0.05;
  for (int step = 0; step < 50; ++step) {
    kick.step(ctx, cfg, 0.5 * dt);
    drift.step(ctx, cfg, dt);
    kick.step(ctx, cfg, 0.5 * dt);
  }

  const double g_err = gauss.evaluate(ctx, cfg);
  std::cout << "[Test 2: Maxwell Gauss Law] div^- E rms after 50 steps = " << g_err << "\n";
  assert(g_err < 1.0e-14);
}

void testSelfConsistentFlrwRadiationAndMatter() {
  // Test conformal-time radiation-dominated universe: rho(a) = rho0 / a^4, p = rho / 3 => a'' = 0 => a(tau) linear!
  SelfConsistentFriedmannEvolver conf_evolver(1.0, FlrwTimeCoordinate::CONFORMAL);
  constexpr double a0 = 1.0;
  constexpr double rho0 = 3.0;  // H0 = 1.0
  FlrwState st = conf_evolver.initializeFromDensity(a0, rho0, rho0 / 3.0);

  constexpr double dtau = 0.01;
  constexpr int steps = 200;  // tau = 2.0
  for (int n = 0; n < steps; ++n) {
    const double rho_a = rho0 / std::pow(st.a, 4);
    conf_evolver.kick(st, rho_a, rho_a / 3.0, 0.5 * dtau);
    conf_evolver.drift(st, dtau, a0);
    const double rho_b = rho0 / std::pow(st.a, 4);
    conf_evolver.kick(st, rho_b, rho_b / 3.0, 0.5 * dtau);
  }

  const auto exact_rad =
      FixedFlrwBackground::radiation(a0, 1.0, 0.0, FlrwTimeCoordinate::CONFORMAL).evaluate(2.0);
  const double a_err = std::abs(st.a - exact_rad.a);
  const double ham_err = conf_evolver.hamiltonianConstraintResidual(st);

  std::cout << "[Test 3A: Conformal Radiation FLRW] a(2)=" << st.a << " exact=" << exact_rad.a
            << " err=" << a_err << " ham_constraint=" << ham_err << "\n";
  assert(a_err < 1.0e-12);
  assert(ham_err < 1.0e-12);

  // Test cosmic-time matter-dominated universe: rho(a) = rho0 / a^3, p = 0 => a(t) = (1 + 1.5 t)^(2/3).
  SelfConsistentFriedmannEvolver cosmic_evolver(1.0, FlrwTimeCoordinate::COSMIC);
  FlrwState mst = cosmic_evolver.initializeFromDensity(a0, rho0, 0.0);
  constexpr double dt = 0.005;
  for (int n = 0; n < 400; ++n) {  // t = 2.0
    const double rho_a = rho0 / std::pow(mst.a, 3);
    cosmic_evolver.kick(mst, rho_a, 0.0, 0.5 * dt);
    cosmic_evolver.drift(mst, dt, a0);
    const double rho_b = rho0 / std::pow(mst.a, 3);
    cosmic_evolver.kick(mst, rho_b, 0.0, 0.5 * dt);
  }
  const auto exact_mat =
      FixedFlrwBackground::matter(a0, 1.0, 0.0, FlrwTimeCoordinate::COSMIC).evaluate(2.0);
  const double mat_err = std::abs(mst.a - exact_mat.a);
  const double mat_ham = cosmic_evolver.hamiltonianConstraintResidual(mst);

  std::cout << "[Test 3B: Cosmic Matter FLRW] a(2)=" << mst.a << " exact=" << exact_mat.a
            << " err=" << mat_err << " ham_constraint=" << mat_ham << "\n";
  assert(mat_err < 1.0e-5);
  assert(mat_ham < 1.0e-5);
}

}  // namespace

int main() {
  testU1GaugeInvarianceAndLaplacian4();
  testMaxwellLeapfrogGaussLawConservation();
  testSelfConsistentFlrwRadiationAndMatter();
  std::cout << "All 3 Operators, Gauge & Background tests passed!\n";
  return 0;
}
