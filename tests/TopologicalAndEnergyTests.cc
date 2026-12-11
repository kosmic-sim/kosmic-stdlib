#include <cassert>
#include <cmath>
#include <complex>
#include <cstddef>
#include <iostream>
#include <numbers>

#include "Kosmic/Configuration/FieldConfiguration.h"
#include <Kosmic/Configuration/Traversal.h>
#include <Kosmic/Context/SingleProcessContext.h>
#include <Kosmic/Execution/Serial.h>
#include <Kosmic/Lattice/UniformLattice.h>
#include <Kosmic/Spacetime/Geometry.h>
#include <Kosmic/Spacetime/Spacetime.h>
#include <Kosmic/Theory/Field.h>
#include <Kosmic/Theory/Sector.h>

#include "Kosmic/Stdlib/Diagnostics/EnergyBudgetMapping.h"
#include "Kosmic/Stdlib/Diagnostics/TopologicalWindingMapping.h"
#include "Kosmic/Strategy/Strategy.h"

namespace {

using namespace kosmic::core;
using namespace kosmic::core::configuration;
using namespace kosmic::core::lattice;
using namespace kosmic::stdlib::diagnostics;


using TestSpacetime = kosmic::core::theory::Spacetime<3, kosmic::core::theory::MetricSignature::MOSTLY_PLUS>;
using TestGeometry = kosmic::core::spacetime::EuclideanGeometry<TestSpacetime>;
using Lattice3D = kosmic::core::lattice::UniformLattice<TestGeometry>;
using TestBackend = kosmic::core::execution::SerialBackend;
using TestContext = kosmic::core::context::SerialContext<3>;

inline Lattice3D makePeriodicLattice(std::array<std::size_t, 3> extents,
                                     std::array<double, 3> spacing) {
  kosmic::core::spacetime::CoordinateDomain<3> dom{};
  for (std::size_t a = 0; a < 3; ++a) {
    dom.lower[a] = 0.0;
    dom.upper[a] = static_cast<double>(extents[a]) * spacing[a];
    dom.periodic[a] = true;
  }
  return Lattice3D(TestGeometry(dom), extents);
}

using PhiReField = theory::Field<"phi_re", LatticePlacement::SITE, double>;
using PhiImField = theory::Field<"phi_im", LatticePlacement::SITE, double>;
using PhiComplexField = theory::Field<"phi_complex", LatticePlacement::SITE, std::complex<double>>;
using PiField = theory::Field<"pi", LatticePlacement::SITE, double>;

using HiggsRealSector = theory::Sector<"higgs_real", theory::FieldSet<PhiReField, PhiImField, PiField>>;
using HiggsComplexSector = theory::Sector<"higgs_complex", theory::FieldSet<PhiComplexField>>;

using RealPairConfig = FieldConfiguration<Lattice3D, TestBackend, HiggsRealSector>;
using ComplexConfig = FieldConfiguration<Lattice3D, TestBackend, HiggsComplexSector>;

using RealWindingMap =
    TopologicalWindingMapping<RealPairConfig, HiggsRealSector, PhiReField, HiggsRealSector, PhiImField>;
using ComplexWindingMap = TopologicalWindingMapping<ComplexConfig, HiggsComplexSector, PhiComplexField>;
using EnergyMap = EnergyBudgetMapping<RealPairConfig, HiggsRealSector, PhiReField, HiggsRealSector, PiField,
                                      QuadraticPotential>;

// Compile-time core concept checks.
static_assert(strategy::Mapping<RealWindingMap, TestContext>);
static_assert(strategy::Mapping<ComplexWindingMap, TestContext>);
static_assert(strategy::Mapping<EnergyMap, TestContext>);

void testVortexAntiVortexPairPeriodic() {
  TestContext ctx{TestBackend{}};
  constexpr std::size_t N = 16;
  constexpr double h = 0.5;
  RealPairConfig cfg(ctx.backend(), makePeriodicLattice({N, N, N}, {h, h, h}));
  const auto& l = cfg.lattice();

  // Place a straight +1 vortex at (x1, y1) and -1 anti-vortex at (x2, y2) running along z.
  // Each z-slice must have exactly 2 pierced xy-plaquettes (+1 and -1), so total = 2 * N = 32
  // pierced xy-plaquettes, 0 in yz/zx, and net_signed_flux == {0, 0, 0}.
  const double x1 = 4.25;
  const double y1 = 8.25;
  const double x2 = 12.25;
  const double y2 = 8.25;

  const auto& re = cfg.field<HiggsRealSector, PhiReField>();
  const auto& im = cfg.field<HiggsRealSector, PhiImField>();
  for (std::size_t i = 0; i < N; ++i) {
    const double x = static_cast<double>(i);
    for (std::size_t j = 0; j < N; ++j) {
      const double y = static_cast<double>(j);
      const double theta = std::atan2(y - y1, x - x1) - std::atan2(y - y2, x - x2);
      const double c = std::cos(theta);
      const double s = std::sin(theta);
      for (std::size_t k = 0; k < N; ++k) {
        const auto idx = l.linear(GlobalMultiIndex<3>{{i, j, k}});
        re(idx) = c;
        im(idx) = s;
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
  TestContext ctx{TestBackend{}};
  constexpr std::size_t N = 8;
  ComplexConfig cfg(ctx.backend(), makePeriodicLattice({N, N, N}, {1.0, 1.0, 1.0}));
  const auto& l = cfg.lattice();

  const auto& psi = cfg.field<HiggsComplexSector, PhiComplexField>();
  for (std::size_t i = 0; i < N; ++i) {
    for (std::size_t j = 0; j < N; ++j) {
      const double theta =
          std::atan2(static_cast<double>(j) - 4.25, static_cast<double>(i) - 2.25) -
          std::atan2(static_cast<double>(j) - 4.25, static_cast<double>(i) - 6.25);
      const std::complex<double> z(std::cos(theta), std::sin(theta));
      for (std::size_t k = 0; k < N; ++k) {
        psi(l.linear(GlobalMultiIndex<3>{{i, j, k}})) = z;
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
  TestContext ctx{TestBackend{}};
  constexpr std::size_t N = 16;
  constexpr double h = 0.25;
  RealPairConfig cfg(ctx.backend(), makePeriodicLattice({N, N, N}, {h, h, h}));
  const auto& l = cfg.lattice();

  const auto& phi = cfg.field<HiggsRealSector, PhiReField>();
  const auto& pi = cfg.field<HiggsRealSector, PiField>();

  // Case A: Pure potential (slow-roll inflation limit) => w = -1.
  for (std::size_t s = 0; s < phi.slots(); ++s) {
    phi(GlobalSite{s}) = 2.0;
    pi(GlobalSite{s}) = 0.0;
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
        const auto idx = l.linear(GlobalMultiIndex<3>{{i, j, m}});
        phi(idx) = pval;
        pi(idx) = dval;
      }
    }
  }
  EnergyBudgetMapping<RealPairConfig, HiggsRealSector, PhiReField, HiggsRealSector, PiField, ZeroPotential>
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
