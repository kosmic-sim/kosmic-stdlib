#include <array>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstddef>
#include <iostream>
#include <numbers>
#include <vector>

#include "Kosmic/Configuration/FieldConfiguration.h"
#include "Kosmic/Stage/Constraint.h"
#include "Kosmic/Stage/Recorder.h"
#include "Kosmic/Stage/StageLimit.h"
#include "Kosmic/Stage/TimeStepController.h"
#include "Kosmic/Stdlib/Amr/AdaptiveMeshStrategies.h"
#include "Kosmic/Stdlib/Diagnostics/HaloFinderMapping.h"
#include "Kosmic/Stdlib/Evolvers/ImplicitMidpointEvolver.h"
#include "Kosmic/Stdlib/Evolvers/LangevinStochasticStrategy.h"
#include "Kosmic/Stdlib/Evolvers/SplitStepFourierEvolver.h"
#include "Kosmic/Stdlib/Gauge/Su2GaugePrimitives.h"
#include "Kosmic/Stdlib/Gw/PassiveGwStrategy.h"
#include "Kosmic/Stdlib/Laws/CanonicalLaws.h"
#include "Kosmic/Stdlib/Laws/FiniteVolumeRateLaw.h"
#include "Kosmic/Stdlib/Math/DualNumber.h"
#include "Kosmic/Stdlib/Math/LieGroup.h"
#include "Kosmic/Stdlib/Relativity/Metric3Plus1Diagnostics.h"
#include "Kosmic/Stdlib/Stage/FieldConstraints.h"
#include "Kosmic/Stdlib/Stage/StageTimestepControllers.h"
#include "Kosmic/Stdlib/Stage/StrategyRecorder.h"
#include "Kosmic/Strategy/Strategy.h"

namespace {

using namespace kosmic::core;
using namespace kosmic::core::configuration;
using namespace kosmic::core::lattice;
using namespace kosmic::stdlib;

struct ScalarSector {};
struct Su2Sector {};
struct GwSector {};
struct WaveSector {};
struct MetricSector {};

struct Phi { using value_type = double; static constexpr Placement placement = Placement::SITE; };
struct Pi { using value_type = double; static constexpr Placement placement = Placement::SITE; };
struct Chi { using value_type = double; static constexpr Placement placement = Placement::SITE; };
struct PiChi { using value_type = double; static constexpr Placement placement = Placement::SITE; };
struct Rho { using value_type = double; static constexpr Placement placement = Placement::SITE; };

struct Ux { using value_type = math::SU2; static constexpr Placement placement = Placement::SITE; };
struct Uy { using value_type = math::SU2; static constexpr Placement placement = Placement::SITE; };
struct Uz { using value_type = math::SU2; static constexpr Placement placement = Placement::SITE; };
struct Ex3 { using value_type = std::array<double, 3>; static constexpr Placement placement = Placement::SITE; };
struct Ey3 { using value_type = std::array<double, 3>; static constexpr Placement placement = Placement::SITE; };
struct Ez3 { using value_type = std::array<double, 3>; static constexpr Placement placement = Placement::SITE; };

struct GwU { using value_type = gw::SymTensor3; static constexpr Placement placement = Placement::SITE; };
struct GwPi { using value_type = gw::SymTensor3; static constexpr Placement placement = Placement::SITE; };

struct Psi { using value_type = std::complex<double>; static constexpr Placement placement = Placement::SITE; };

struct Gamma { using value_type = relativity::MetricTensor3; static constexpr Placement placement = Placement::SITE; };
struct KExt { using value_type = relativity::MetricTensor3; static constexpr Placement placement = Placement::SITE; };
struct Ricci { using value_type = double; static constexpr Placement placement = Placement::SITE; };

using FullConfig = FieldConfiguration<
    UniformLattice<3>, SerialBackend,
    SectorFieldEntry<ScalarSector, Phi, UniformLattice<3>, SerialBackend>,
    SectorFieldEntry<ScalarSector, Pi, UniformLattice<3>, SerialBackend>,
    SectorFieldEntry<ScalarSector, Chi, UniformLattice<3>, SerialBackend>,
    SectorFieldEntry<ScalarSector, PiChi, UniformLattice<3>, SerialBackend>,
    SectorFieldEntry<ScalarSector, Rho, UniformLattice<3>, SerialBackend>,
    SectorFieldEntry<Su2Sector, Ux, UniformLattice<3>, SerialBackend>,
    SectorFieldEntry<Su2Sector, Uy, UniformLattice<3>, SerialBackend>,
    SectorFieldEntry<Su2Sector, Uz, UniformLattice<3>, SerialBackend>,
    SectorFieldEntry<Su2Sector, Ex3, UniformLattice<3>, SerialBackend>,
    SectorFieldEntry<Su2Sector, Ey3, UniformLattice<3>, SerialBackend>,
    SectorFieldEntry<Su2Sector, Ez3, UniformLattice<3>, SerialBackend>,
    SectorFieldEntry<GwSector, GwU, UniformLattice<3>, SerialBackend>,
    SectorFieldEntry<GwSector, GwPi, UniformLattice<3>, SerialBackend>,
    SectorFieldEntry<WaveSector, Psi, UniformLattice<3>, SerialBackend>,
    SectorFieldEntry<MetricSector, Gamma, UniformLattice<3>, SerialBackend>,
    SectorFieldEntry<MetricSector, KExt, UniformLattice<3>, SerialBackend>,
    SectorFieldEntry<MetricSector, Ricci, UniformLattice<3>, SerialBackend>>;

struct LinearAdvectionFlux {
  double vx = 1.0;
  [[nodiscard]] double flux(double u, std::size_t axis) const noexcept {
    return (axis == 0) ? (vx * u) : 0.0;
  }
  [[nodiscard]] double maxWaveSpeed(double /*u*/, std::size_t axis) const noexcept {
    return (axis == 0) ? std::abs(vx) : 0.0;
  }
};

struct QuarticDualPotential {
  double m2 = 1.0;
  double lam = 0.2;
  [[nodiscard]] math::Dual operator()(math::Dual x) const noexcept {
    return math::Dual(0.5 * m2) * x * x + math::Dual(0.25 * lam) * x * x * x * x;
  }
};

// Compile-time core concept checks across all modules.
static_assert(strategy::InPlace<gauge::Su2LinkDrift<FullConfig, Su2Sector, Ux, Uy, Uz, Ex3, Ey3, Ez3>, SingleProcessContext>);
static_assert(strategy::InPlace<gauge::Su2PlaquetteKick<FullConfig, Su2Sector, Ux, Uy, Uz, Ex3, Ey3, Ez3>, SingleProcessContext>);
static_assert(kosmic::core::stage::Constraint<gauge::Su2GaussLawConstraint<Su2Sector, Ux, Uy, Uz, Ex3, Ey3, Ez3>, FullConfig, SingleProcessContext>);
static_assert(strategy::InPlace<laws::CanonicalScalarDrift<FullConfig, ScalarSector, Phi, Pi>, SingleProcessContext>);
static_assert(strategy::InPlace<laws::SpatialWaveKick<FullConfig, ScalarSector, Phi, Pi>, SingleProcessContext>);
static_assert(strategy::InPlace<laws::AutoDiffPotentialKick<FullConfig, ScalarSector, Phi, Pi, QuarticDualPotential>, SingleProcessContext>);
static_assert(strategy::InPlace<laws::PortalCouplingKick<FullConfig, ScalarSector, Phi, Pi, ScalarSector, Chi, PiChi>, SingleProcessContext>);
static_assert(strategy::InPlace<evolvers::ImplicitMidpointEvolver<FullConfig, laws::FiniteVolumeRateLaw<ScalarSector, Phi, LinearAdvectionFlux>>, SingleProcessContext>);
static_assert(strategy::InPlace<evolvers::SplitStepFourierEvolver<FullConfig, WaveSector, Psi>, SingleProcessContext>);
static_assert(strategy::InPlace<evolvers::LangevinThermostatStrategy<FullConfig, ScalarSector, Pi>, SingleProcessContext>);
static_assert(strategy::InPlace<gw::PassiveGwEvolutionStrategy<FullConfig, GwSector, GwU, GwPi, ScalarSector, Phi>, SingleProcessContext>);
static_assert(strategy::Mapping<gw::GwSpectrumMapping<FullConfig, GwSector, GwPi>, SingleProcessContext>);
static_assert(strategy::Mapping<amr::GradientRefinementIndicatorMapping<FullConfig, ScalarSector, Phi>, SingleProcessContext>);
static_assert(strategy::Mapping<diagnostics::HaloFinderMapping<FullConfig, ScalarSector, Rho>, SingleProcessContext>);
static_assert(kosmic::core::stage::Constraint<relativity::AdmHamiltonianConstraint<MetricSector, Gamma, KExt, Ricci, ScalarSector, Rho>, FullConfig, SingleProcessContext>);
static_assert(kosmic::core::stage::TimestepController<kosmic::stdlib::stage::CflTimestepController, FullConfig, SingleProcessContext>);
static_assert(kosmic::core::stage::Constraint<kosmic::stdlib::stage::FiniteFieldConstraint<ScalarSector, Phi>, FullConfig, SingleProcessContext>);
static_assert(kosmic::core::stage::Constraint<kosmic::stdlib::stage::LinkUnitarityConstraint<Su2Sector, Ux>, FullConfig, SingleProcessContext>);

void testSu2GaussAndUnitarity() {
  SingleProcessContext ctx{};
  FullConfig cfg(UniformLattice<3>({8, 8, 8}, {0.5, 0.5, 0.5}));
  const auto& l = cfg.lattice();
  auto& ux = cfg.field<Su2Sector, Ux>();
  auto& uy = cfg.field<Su2Sector, Uy>();
  auto& uz = cfg.field<Su2Sector, Uz>();
  auto& ex = cfg.field<Su2Sector, Ex3>();
  auto& ey = cfg.field<Su2Sector, Ey3>();
  auto& ez = cfg.field<Su2Sector, Ez3>();

  // Initialize non-trivial SU(2) links with E = 0 => exact D^- . E = 0 initially.
  const double k = 2.0 * std::numbers::pi / (8.0 * 0.5);
  for (std::size_t s = 0; s < l.totalSites(); ++s) {
    const auto c = l.coords(s);
    const double x = static_cast<double>(c[0]) * 0.5;
    const double y = static_cast<double>(c[1]) * 0.5;
    ux[s] = math::SU2::expAlgebra({0.2 * std::sin(k * y), 0.1 * std::cos(k * x), 0.05});
    uy[s] = math::SU2::expAlgebra({0.0, 0.15 * std::sin(k * x), 0.1 * std::cos(k * y)});
    uz[s] = math::SU2::identity();
    ex[s] = {0.0, 0.0, 0.0};
    ey[s] = {0.0, 0.0, 0.0};
    ez[s] = {0.0, 0.0, 0.0};
  }

  gauge::Su2LinkDrift<FullConfig, Su2Sector, Ux, Uy, Uz, Ex3, Ey3, Ez3> drift(0.7, 1.0);
  gauge::Su2PlaquetteKick<FullConfig, Su2Sector, Ux, Uy, Uz, Ex3, Ey3, Ez3> kick(0.7, 1.0);
  gauge::Su2GaussLawConstraint<Su2Sector, Ux, Uy, Uz, Ex3, Ey3, Ez3> gauss;
  kosmic::stdlib::stage::LinkUnitarityConstraint<Su2Sector, Ux> unitarity;

  constexpr double dt = 0.04;
  for (int step = 0; step < 20; ++step) {
    kick.step(ctx, cfg, 0.5 * dt);
    drift.step(ctx, cfg, dt);
    kick.step(ctx, cfg, 0.5 * dt);
  }

  const double g_err = gauss.evaluate(ctx, cfg);
  const double u_err = unitarity.evaluate(ctx, cfg);
  std::cout << "[Test 1: SU(2) Leapfrog] gauss_err=" << g_err << " unitarity_err=" << u_err << "\n";
  assert(g_err < 1.0e-13);
  assert(u_err < 1.0e-14);
}

void testSplitStepAndPassiveGw() {
  SingleProcessContext ctx{};
  FullConfig cfg(UniformLattice<3>({8, 8, 8}, {0.5, 0.5, 0.5}));
  const auto& l = cfg.lattice();

  auto& psi = cfg.field<WaveSector, Psi>();
  auto& phi = cfg.field<ScalarSector, Phi>();
  const double k = 2.0 * std::numbers::pi / (8.0 * 0.5);
  double norm0 = 0.0;
  for (std::size_t s = 0; s < l.totalSites(); ++s) {
    const auto c = l.coords(s);
    const double x = static_cast<double>(c[0]) * 0.5;
    const double y = static_cast<double>(c[1]) * 0.5;
    psi[s] = std::complex<double>(std::cos(k * x), std::sin(k * y));
    norm0 += std::norm(psi[s]);
    phi[s] = std::sin(k * x) * std::cos(k * y);
  }

  evolvers::SplitStepFourierEvolver<FullConfig, WaveSector, Psi> ssf(1.0, 0.5);
  cfg.clock.setDt(0.05);
  for (int n = 0; n < 10; ++n) ssf.apply(ctx, cfg);

  double norm1 = 0.0;
  for (std::size_t s = 0; s < l.totalSites(); ++s) norm1 += std::norm(psi[s]);
  const double rel_norm = std::abs(norm1 - norm0) / norm0;

  gw::PassiveGwEvolutionStrategy<FullConfig, GwSector, GwU, GwPi, ScalarSector, Phi> gw_ev(2.0, 0.1);
  for (int n = 0; n < 5; ++n) gw_ev.apply(ctx, cfg);
  gw::GwSpectrumMapping<FullConfig, GwSector, GwPi> gw_spec(6, 1.0, 1.0, 1.0);
  const auto spec = gw_spec.apply(ctx, cfg);

  std::cout << "[Test 2: SplitStep + PassiveGW] norm_rel_err=" << rel_norm
            << " rho_gw=" << spec.total_gw_energy_density << " bins=" << spec.k_bin.size() << "\n";
  assert(rel_norm < 1.0e-13);
  assert(spec.total_gw_energy_density > 0.0);
  assert(!spec.k_bin.empty());
}

void testAdmHaloAmrAndStageTools() {
  SingleProcessContext ctx{};
  FullConfig cfg(UniformLattice<3>({8, 8, 8}, {0.5, 0.5, 0.5}));
  const auto& l = cfg.lattice();

  // Flat FLRW slice: gamma_ij = I, K_ij = -H * I => K = -3H, K_ij K^ij = 3H^2, R^(3) = 0,
  // H_ADM = 0 + 9H^2 - 3H^2 - 2 rho / M_Pl^2 = 6 H^2 - 2 (3 H^2) = 0!
  auto& gamma = cfg.field<MetricSector, Gamma>();
  auto& k_ext = cfg.field<MetricSector, KExt>();
  auto& ricci = cfg.field<MetricSector, Ricci>();
  auto& rho = cfg.field<ScalarSector, Rho>();
  auto& phi = cfg.field<ScalarSector, Phi>();

  constexpr double H = 1.2;
  const double rho_bg = 3.0 * H * H;
  for (std::size_t s = 0; s < l.totalSites(); ++s) {
    gamma[s] = relativity::MetricTensor3{{1.0, 1.0, 1.0, 0.0, 0.0, 0.0}};
    k_ext[s] = relativity::MetricTensor3{{-H, -H, -H, 0.0, 0.0, 0.0}};
    ricci[s] = 0.0;
    rho[s] = rho_bg;
    phi[s] = 0.0;
  }

  relativity::AdmHamiltonianConstraint<MetricSector, Gamma, KExt, Ricci, ScalarSector, Rho> adm(1.0);
  const double adm_err = adm.evaluate(ctx, cfg);

  // Place a compact 2x2x2 overdense clump (20x mean) + steep phi spike for HaloFinder & AMR.
  for (std::size_t i = 2; i <= 3; ++i) {
    for (std::size_t j = 2; j <= 3; ++j) {
      for (std::size_t m = 2; m <= 3; ++m) {
        const std::size_t s = l.linearIndex({i, j, m});
        rho[s] = 20.0 * rho_bg;
        phi[s] = 4.0;
      }
    }
  }

  diagnostics::HaloFinderMapping<FullConfig, ScalarSector, Rho> finder(5.0, 4);
  const auto halos = finder.apply(ctx, cfg);

  amr::GradientRefinementIndicatorMapping<FullConfig, ScalarSector, Phi> amr_ind(0.5, 1);
  const auto tags = amr_ind.apply(ctx, cfg);

  // Stage controller + PeriodicMappingRecorder + PredicateStageLimit.
  kosmic::stdlib::stage::CflTimestepController cfl(0.25, 1.0);
  cfl.update(ctx, cfg);
  std::vector<diagnostics::HaloCatalogResult> history;
  kosmic::stdlib::stage::PeriodicMappingRecorder rec(
      1, finder, [&](diagnostics::HaloCatalogResult r) { history.push_back(std::move(r)); });
  rec.record(ctx, cfg);

  kosmic::stdlib::stage::PredicateStageLimit limit([](const FullConfig& c) { return c.clock.dt() > 0.0; });
  assert(limit.reached(cfg));

  std::cout << "[Test 3: ADM + Halo + AMR + Stage] adm_err=" << adm_err
            << " halos=" << halos.clumps.size()
            << " tagged_cells=" << tags.tagged_cells
            << " dt_cfl=" << cfg.clock.dt() << "\n";
  assert(adm_err < 1.0e-14);
  assert(halos.clumps.size() == 1);
  assert(halos.clumps[0].cell_count == 8);
  assert(tags.tagged_cells > 0);
  assert(tags.proposed_patches.size() == 1);
  assert(history.size() == 1);
}

void testFvAndLangevin() {
  SingleProcessContext ctx{};
  FullConfig cfg(UniformLattice<3>({8, 8, 8}, {0.5, 0.5, 0.5}));
  const auto& l = cfg.lattice();
  auto& phi = cfg.field<ScalarSector, Phi>();
  auto& pi = cfg.field<ScalarSector, Pi>();
  const double k = 2.0 * std::numbers::pi / (8.0 * 0.5);
  double mass0 = 0.0;
  for (std::size_t s = 0; s < l.totalSites(); ++s) {
    const auto c = l.coords(s);
    phi[s] = 1.0 + 0.5 * std::sin(k * static_cast<double>(c[0]) * 0.5);
    mass0 += phi[s];
    pi[s] = 0.0;
  }

  laws::FiniteVolumeRateLaw<ScalarSector, Phi, LinearAdvectionFlux> fv_law(LinearAdvectionFlux{1.0});
  evolvers::ImplicitMidpointEvolver<FullConfig, decltype(fv_law)> imp(fv_law);
  cfg.clock.setDt(0.05);
  for (int n = 0; n < 5; ++n) imp.apply(ctx, cfg);

  double mass1 = 0.0;
  for (std::size_t s = 0; s < l.totalSites(); ++s) mass1 += phi[s];
  const double mass_err = std::abs(mass1 - mass0);

  evolvers::LangevinThermostatStrategy<FullConfig, ScalarSector, Pi> thermo(
      evolvers::LangevinThermostatConfig{.damping_gamma = 2.0, .temperature = 1.0, .seed = 99});
  for (int n = 0; n < 20; ++n) thermo.step(ctx, cfg, 0.2);

  double pi_var = 0.0;
  for (std::size_t s = 0; s < l.totalSites(); ++s) pi_var += pi[s] * pi[s];
  pi_var /= static_cast<double>(l.totalSites());
  // Expected variance = T / dV = 1.0 / (0.5^3) = 8.0.
  std::cout << "[Test 4: FV + Langevin] mass_err=" << mass_err << " pi_var=" << pi_var << "\n";
  assert(mass_err < 1.0e-12);
  assert(pi_var > 5.0 && pi_var < 12.0);
}

}  // namespace

int main() {
  testSu2GaussAndUnitarity();
  testSplitStepAndPassiveGw();
  testAdmHaloAmrAndStageTools();
  testFvAndLangevin();
  std::cout << "All 4 Full Stdlib Integration tests passed!\n";
  return 0;
}
