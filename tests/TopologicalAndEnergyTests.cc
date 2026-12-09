#include <cassert>
#include <cmath>
#include <complex>
#include <cstddef>
#include <iostream>
#include <numbers>

#include "Kosmic/Configuration/FieldConfiguration.h"
#include "Kosmic/Stdlib/Diagnostics/EnergyBudgetMapping.h"
#include "Kosmic/Stdlib/Diagnostics/TopologicalWindingMapping.h"
#include "Kosmic/Strategy/Strategy.h"

namespace {

using namespace kosmic::core;
using namespace kosmic::core::configuration;
using namespace kosmic::core::lattice;
using namespace kosmic::stdlib::diagnostics;

struct HiggsSector {};
struct PhiReField {
  using value_type = double;
  static constexpr Placement placement = Placement::SITE;
};
struct PhiImField {
  using value_type = double;
  static constexpr Placement placement = Placement::SITE;
};
struct PhiComplexField {
  using value_type = std::complex<double>;
  static constexpr Placement placement = Placement::SITE;
};
struct PiField {
  using value_type = double;
  static constexpr Placement placement = Placement::SITE;
};

using RealPairConfig =
    FieldConfiguration<UniformLattice<3>, SerialBackend,
                       SectorFieldEntry<HiggsSector, PhiReField, UniformLattice<3>, SerialBackend>,
                       SectorFieldEntry<HiggsSector, PhiImField, UniformLattice<3>, SerialBackend>,
                       SectorFieldEntry<HiggsSector, PiField, UniformLattice<3>, SerialBackend>>;

using ComplexConfig = FieldConfiguration<
    UniformLattice<3>, SerialBackend,
    SectorFieldEntry<HiggsSector, PhiComplexField, UniformLattice<3>, SerialBackend>>;

using RealWindingMap =
    TopologicalWindingMapping<RealPairConfig, HiggsSector, PhiReField, HiggsSector, PhiImField>;
using ComplexWindingMap = TopologicalWindingMapping<ComplexConfig, HiggsSector, PhiComplexField>;
using EnergyMap = EnergyBudgetMapping<RealPairConfig, HiggsSector, PhiReField, HiggsSector, PiField,
                                      QuadraticPotential>;

// Compile-time core concept checks.
static_assert(strategy::Mapping<RealWindingMap, SingleProcessContext>);
static_assert(strategy::Mapping<ComplexWindingMap, SingleProcessContext>);
static_assert(strategy::Mapping<EnergyMap, SingleProcessContext>);

void testVortexAntiVortexPairPeriodic() {
  SingleProcessContext ctx{};
  constexpr std::size_t N = 16;
  constexpr double h = 0.5;
  RealPairConfig cfg(UniformLattice<3>({N, N, N}, {h, h, h}));
  const auto& l = cfg.lattice();

  // Place a straight +1 vortex at (x1, y1) and -1 anti-vortex at (x2, y2) running along z.
  // Each z-slice must have exactly 2 pierced xy-plaquettes (+1 and -1), so total = 2 * N = 32
  // pierced xy-plaquettes, 0 in yz/zx, and net_signed_flux == {0, 0, 0}.
  const double x1 = 4.25;
  const double y1 = 8.25;
  const double x2 = 12.25;
  const double y2 = 8.25;

  auto& re = cfg.field<HiggsSector, PhiReField>();
  auto& im = cfg.field<HiggsSector, PhiImField>();
  for (std::size_t i = 0; i < N; ++i) {
    const double x = static_cast<double>(i);
    for (std::size_t j = 0; j < N; ++j) {
      const double y = static_cast<double>(j);
      const double theta = std::atan2(y - y1, x - x1) - std::atan2(y - y2, x - x2);
      const double c = std::cos(theta);
      const double s = std::sin(theta);
      for (std::size_t k = 0; k < N; ++k) {
        const std::size_t idx = l.linearIndex({i, j, k});
        re[idx] = c;
        im[idx] = s;
      }
    }
  }

  RealWindingMap wmap;
  const auto res = wmap.apply(ctx, cfg);

  std::cout << "[Test 1: Vortex-Antivortex Pair] pierced=" << res.pierced_plaquettes
            << " xy=" << res.pierced_by_normal[2]
            << " net_z=" << res.net_signed_flux[2]
            << " manhattan_L=" << res.manhattan_string_length << "\n";
  assert(res.pierced_plaquettes == 2 * N);
  assert(res.pierced_by_normal[0] == 0);
  assert(res.pierced_by_normal[1] == 0);
  assert(res.pierced_by_normal[2] == 2 * N);
  assert(res.net_signed_flux[0] == 0 && res.net_signed_flux[1] == 0 && res.net_signed_flux[2] == 0);
  assert(std::abs(res.manhattan_string_length - static_cast<double>(2 * N) * h) < 1.0e-12);
}

void testComplexSingleFieldSpecialization() {
  SingleProcessContext ctx{};
  constexpr std::size_t N = 8;
  ComplexConfig cfg(UniformLattice<3>({N, N, N}, {1.0, 1.0, 1.0}));
  const auto& l = cfg.lattice();

  auto& psi = cfg.field<HiggsSector, PhiComplexField>();
  for (std::size_t i = 0; i < N; ++i) {
    for (std::size_t j = 0; j < N; ++j) {
      const double theta =
          std::atan2(static_cast<double>(j) - 4.25, static_cast<double>(i) - 2.25) -
          std::atan2(static_cast<double>(j) - 4.25, static_cast<double>(i) - 6.25);
      const std::complex<double> z(std::cos(theta), std::sin(theta));
      for (std::size_t k = 0; k < N; ++k) {
        psi[l.linearIndex({i, j, k})] = z;
      }
    }
  }

  ComplexWindingMap cmap;
  const auto res = cmap.apply(ctx, cfg);
  std::cout << "[Test 2: Complex<double> Field] pierced=" << res.pierced_plaquettes
            << " net_z=" << res.net_signed_flux[2] << "\n";
  assert(res.pierced_plaquettes == 2 * N);
  assert(res.net_signed_flux[2] == 0);
}

void testEnergyBudgetAndEquationOfState() {
  SingleProcessContext ctx{};
  constexpr std::size_t N = 16;
  constexpr double h = 0.25;
  RealPairConfig cfg(UniformLattice<3>({N, N, N}, {h, h, h}));
  const auto& l = cfg.lattice();

  auto& phi = cfg.field<HiggsSector, PhiReField>();
  auto& pi = cfg.field<HiggsSector, PiField>();

  // Case A: Pure potential (slow-roll inflation limit) => w = -1.
  for (std::size_t s = 0; s < phi.size(); ++s) {
    phi[s] = 2.0;
    pi[s] = 0.0;
  }
  EnergyMap emap(QuadraticPotential{.mass = 1.5});
  const auto slow_roll = emap.apply(ctx, cfg);
  const double expected_v = 0.5 * 1.5 * 1.5 * 4.0;
  std::cout << "[Test 3A: Slow-Roll EOS] rho_V=" << slow_roll.potential_density
            << " w=" << slow_roll.equation_of_state << "\n";
  assert(std::abs(slow_roll.potential_density - expected_v) < 1.0e-12);
  assert(std::abs(slow_roll.equation_of_state - (-1.0)) < 1.0e-12);

  // Case B: Massless radiation wave phi = A cos(k x), pi = A omega sin(k x)
  // where omega_discrete = (2/h) sin(kh/2) => rho_K = rho_G => p = rho_K - (1/3) rho_G = (1/3) rho => w = +1/3!
  const double L = static_cast<double>(N) * h;
  const double k = 2.0 * std::numbers::pi / L;
  const double omega_disc = (2.0 / h) * std::sin(0.5 * k * h);
  constexpr double A = 1.2;
  for (std::size_t i = 0; i < N; ++i) {
    const double x = static_cast<double>(i) * h;
    const double pval = A * std::cos(k * x);
    const double dval = A * omega_disc * std::sin(k * x);
    for (std::size_t j = 0; j < N; ++j) {
      for (std::size_t m = 0; m < N; ++m) {
        const std::size_t idx = l.linearIndex({i, j, m});
        phi[idx] = pval;
        pi[idx] = dval;
      }
    }
  }
  EnergyBudgetMapping<RealPairConfig, HiggsSector, PhiReField, HiggsSector, PiField, ZeroPotential>
      rad_map;
  const auto rad = rad_map.apply(ctx, cfg);
  std::cout << "[Test 3B: Radiation EOS] rho_K=" << rad.kinetic_density
            << " rho_G=" << rad.gradient_density << " w=" << rad.equation_of_state << "\n";
  assert(std::abs(rad.kinetic_density - rad.gradient_density) < 1.0e-12);
  assert(std::abs(rad.equation_of_state - (1.0 / 3.0)) < 1.0e-12);
}

}  // namespace

int main() {
  testVortexAntiVortexPairPeriodic();
  testComplexSingleFieldSpecialization();
  testEnergyBudgetAndEquationOfState();
  std::cout << "All 3 Topological & Energy tests passed!\n";
  return 0;
}
