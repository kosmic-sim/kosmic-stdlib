#include <cassert>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <numbers>
#include <tuple>

#include "Kosmic/Configuration/FieldConfiguration.h"
#include <Kosmic/Configuration/Traversal.h>
#include <Kosmic/Context/SingleProcessContext.h>
#include <Kosmic/Execution/Serial.h>
#include <Kosmic/Lattice/UniformLattice.h>
#include <Kosmic/Spacetime/Geometry.h>
#include <Kosmic/Spacetime/Spacetime.h>
#include <Kosmic/Theory/Field.h>
#include <Kosmic/Theory/Sector.h>

#include "Kosmic/Law/DynamicalLaw.h"
#include "Kosmic/Stage/Constraint.h"
#include "Kosmic/Stdlib/Elliptic/MultigridEllipticStrategy.h"
#include "Kosmic/Stdlib/Evolvers/StrangImexEvolver.h"
#include "Kosmic/Strategy/Strategy.h"

namespace {

using namespace kosmic::core;
using namespace kosmic::core::configuration;
using namespace kosmic::core::lattice;
using namespace kosmic::stdlib::elliptic;
using namespace kosmic::stdlib::evolvers;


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

using PotentialField = theory::Field<"potential", LatticePlacement::SITE, double>;
using DensityField = theory::Field<"density", LatticePlacement::SITE, double>;
using GravitySector = theory::Sector<"gravity", theory::FieldSet<PotentialField, DensityField>>;

using EllipticConfig = FieldConfiguration<Lattice3D, TestBackend, GravitySector>;

struct ExplicitGrowthLaw {
  using reads = law::ReadSet<law::Reads<GravitySector, PotentialField, law::Point>>;
  using writes = law::WriteSet<law::AccumulatesRate<GravitySector, PotentialField>>;

  double rate = 0.5;

  template <typename Context, typename Config, typename RateTuple>
  void evaluateRates(const Context& ctx, const Config& config, double /*t*/, RateTuple& rates) const {
    const auto& l = config.lattice();
    const auto& u = config.template field<GravitySector, PotentialField>();
    const auto& du = std::get<0>(rates);
    const double r = rate;
    kosmic::stdlib::detail::forEachPhysicalElement<LatticePlacement::SITE>(
        ctx.backend(), l, KOSMIC_LAMBDA(GlobalSite s) { du(s) = r * u(s); });
  }
};

struct StiffDecayLaw {
  using reads = law::ReadSet<law::Reads<GravitySector, PotentialField, law::Point>>;
  using writes = law::WriteSet<law::AccumulatesRate<GravitySector, PotentialField>>;

  double lambda = 10.0;

  template <typename Context, typename Config, typename RateTuple>
  void evaluateRates(const Context& ctx, const Config& config, double /*t*/, RateTuple& rates) const {
    const auto& l = config.lattice();
    const auto& u = config.template field<GravitySector, PotentialField>();
    const auto& du = std::get<0>(rates);
    const double lam = lambda;
    kosmic::stdlib::detail::forEachPhysicalElement<LatticePlacement::SITE>(
        ctx.backend(), l, KOSMIC_LAMBDA(GlobalSite s) { du(s) = -lam * u(s); });
  }
};

struct NonlinearStiffLaw {
  using reads = law::ReadSet<law::Reads<GravitySector, PotentialField, law::Point>>;
  using writes = law::WriteSet<law::AccumulatesRate<GravitySector, PotentialField>>;

  double gamma = 50.0;

  template <typename Context, typename Config, typename RateTuple>
  void evaluateRates(const Context& ctx, const Config& config, double /*t*/, RateTuple& rates) const {
    const auto& l = config.lattice();
    const auto& u = config.template field<GravitySector, PotentialField>();
    const auto& du = std::get<0>(rates);
    const double g = gamma;
    kosmic::stdlib::detail::forEachPhysicalElement<LatticePlacement::SITE>(
        ctx.backend(), l, KOSMIC_LAMBDA(GlobalSite s) { du(s) = -g * u(s) * u(s) * u(s); });
  }

  template <typename Context, typename Config, typename JacTuple>
  void evaluateDiagonalJacobian(const Context& ctx, const Config& config, double /*t*/,
                                JacTuple& jac) const {
    const auto& l = config.lattice();
    const auto& u = config.template field<GravitySector, PotentialField>();
    const auto& j0 = std::get<0>(jac);
    const double g = gamma;
    kosmic::stdlib::detail::forEachPhysicalElement<LatticePlacement::SITE>(
        ctx.backend(), l, KOSMIC_LAMBDA(GlobalSite s) { j0(s) = -3.0 * g * u(s) * u(s); });
  }
};

struct ExplicitSubEvolver {
  double rate = 0.0;

  template <typename Context, typename Config>
  void step(const Context& ctx, Config& config, double dt) const {
    const auto& l = config.lattice();
    const auto& u = config.template field<GravitySector, PotentialField>();
    const double factor = std::exp(rate * dt);
    kosmic::stdlib::detail::forEachPhysicalElement<LatticePlacement::SITE>(
        ctx.backend(), l, KOSMIC_LAMBDA(GlobalSite s) { u(s) *= factor; });
  }
};

using MgStrategy = MultigridEllipticStrategy<EllipticConfig, GravitySector, PotentialField,
                                             GravitySector, DensityField>;
using MgConstraint = EllipticResidualConstraint<GravitySector, PotentialField,
                                                GravitySector, DensityField>;
using LinearImex = StrangImexEvolver<EllipticConfig, ExplicitGrowthLaw, StiffDecayLaw>;
using NonlinearImex = StrangImexEvolver<EllipticConfig, ExplicitSubEvolver, NonlinearStiffLaw>;

// Compile-time concept conformance checks against kosmic::core.
static_assert(strategy::InPlace<MgStrategy, TestContext>);
static_assert(stage::Constraint<MgConstraint, EllipticConfig, TestContext>);
static_assert(strategy::InPlace<LinearImex, TestContext>);
static_assert(strategy::InPlace<NonlinearImex, TestContext>);

void testPeriodicPoisson() {
  TestContext ctx{TestBackend{}};
  constexpr std::size_t N = 16;
  constexpr double h = 0.25;
  EllipticConfig cfg(ctx.backend(), makePeriodicLattice({N, N, N}, {h, h, h}));
  const auto& l = cfg.lattice();

  const double L = static_cast<double>(N) * h;
  const double k = 2.0 * std::numbers::pi / L;
  // Exact discrete eigenvalue of 7-point Laplacian for sin(kx)cos(ky)sin(kz).
  const double eig = 3.0 * (2.0 * std::cos(k * h) - 2.0) / (h * h);
  constexpr double rhs_scale = 2.0;

  const auto& rho = cfg.field<GravitySector, DensityField>();
  const auto& phi = cfg.field<GravitySector, PotentialField>();
  for (std::size_t i = 0; i < N; ++i) {
    for (std::size_t j = 0; j < N; ++j) {
      for (std::size_t m = 0; m < N; ++m) {
        const GlobalSite idx = l.linear(GlobalMultiIndex<3>{{i, j, m}});
        const double u_exact =
            std::sin(k * static_cast<double>(i) * h) * std::cos(k * static_cast<double>(j) * h) *
            std::sin(k * static_cast<double>(m) * h);
        // Add a nonzero constant background (+3.5) to test automatic zero-mean projection.
        rho(idx) = (eig * u_exact) / rhs_scale + 3.5;
        phi(idx) = 1.25;  // Nonzero initial guess.
      }
    }
  }

  MultigridEllipticConfig mg_cfg{};
  mg_cfg.screening_mass_sq = 0.0;
  mg_cfg.rhs_scale = rhs_scale;
  mg_cfg.tolerance = 1.0e-12;
  mg_cfg.max_cycles = 40;

  MgStrategy solver(mg_cfg);
  solver.apply(ctx, cfg);

  MgConstraint constraint(0.0, rhs_scale);
  const double constraint_res = constraint.evaluate(ctx, cfg);

  double max_err = 0.0;
  for (std::size_t i = 0; i < N; ++i) {
    for (std::size_t j = 0; j < N; ++j) {
      for (std::size_t m = 0; m < N; ++m) {
        const GlobalSite idx = l.linear(GlobalMultiIndex<3>{{i, j, m}});
        const double u_exact =
            std::sin(k * static_cast<double>(i) * h) * std::cos(k * static_cast<double>(j) * h) *
            std::sin(k * static_cast<double>(m) * h);
        max_err = std::max(max_err, std::abs(phi(idx) - u_exact));
      }
    }
  }

  std::cout << "[Test 1: Periodic Poisson] cycles=" << solver.lastStats().cycles
            << " res_l2=" << solver.lastStats().residual_l2
            << " constraint_res=" << constraint_res << " max_err=" << max_err << "\n";
  assert(solver.lastStats().converged);
  assert(solver.lastStats().residual_l2 < 1.0e-11);
  assert(std::abs(constraint_res - solver.lastStats().residual_l2) < 1.0e-12);
  assert(max_err < 1.0e-10);
}

void testScreenedHelmholtzAnisotropic() {
  TestContext ctx{TestBackend{}};
  constexpr std::size_t N = 16;
  constexpr double hx = 0.25;
  constexpr double hy = 0.5;
  constexpr double hz = 0.25;
  constexpr double mu_sq = 2.5;
  EllipticConfig cfg(ctx.backend(), makePeriodicLattice({N, N, N}, {hx, hy, hz}));
  const auto& l = cfg.lattice();

  const double kx = 2.0 * std::numbers::pi / (static_cast<double>(N) * hx);
  const double ky = 2.0 * std::numbers::pi / (static_cast<double>(N) * hy);
  const double kz = 2.0 * std::numbers::pi / (static_cast<double>(N) * hz);
  const double eig = (2.0 * std::cos(kx * hx) - 2.0) / (hx * hx) +
                     (2.0 * std::cos(ky * hy) - 2.0) / (hy * hy) +
                     (2.0 * std::cos(kz * hz) - 2.0) / (hz * hz) - mu_sq;

  const auto& rho = cfg.field<GravitySector, DensityField>();
  const auto& phi = cfg.field<GravitySector, PotentialField>();
  for (std::size_t i = 0; i < N; ++i) {
    for (std::size_t j = 0; j < N; ++j) {
      for (std::size_t m = 0; m < N; ++m) {
        const GlobalSite idx = l.linear(GlobalMultiIndex<3>{{i, j, m}});
        const double u_exact = 0.4 + std::cos(kx * static_cast<double>(i) * hx) *
                                         std::sin(ky * static_cast<double>(j) * hy) *
                                         std::cos(kz * static_cast<double>(m) * hz);
        rho(idx) = -mu_sq * 0.4 + eig * (u_exact - 0.4);
        phi(idx) = 0.0;
      }
    }
  }

  MultigridEllipticConfig mg_cfg{};
  mg_cfg.screening_mass_sq = mu_sq;
  mg_cfg.rhs_scale = 1.0;
  mg_cfg.tolerance = 1.0e-12;
  mg_cfg.max_cycles = 40;

  MgStrategy solver(mg_cfg);
  solver.apply(ctx, cfg);

  MgConstraint constraint(mu_sq, 1.0);
  const double constraint_res = constraint.evaluate(ctx, cfg);

  double max_err = 0.0;
  for (std::size_t i = 0; i < N; ++i) {
    for (std::size_t j = 0; j < N; ++j) {
      for (std::size_t m = 0; m < N; ++m) {
        const GlobalSite idx = l.linear(GlobalMultiIndex<3>{{i, j, m}});
        const double u_exact = 0.4 + std::cos(kx * static_cast<double>(i) * hx) *
                                         std::sin(ky * static_cast<double>(j) * hy) *
                                         std::cos(kz * static_cast<double>(m) * hz);
        max_err = std::max(max_err, std::abs(phi(idx) - u_exact));
      }
    }
  }

  std::cout << "[Test 2: Screened Helmholtz] cycles=" << solver.lastStats().cycles
            << " res_l2=" << solver.lastStats().residual_l2
            << " constraint_res=" << constraint_res << " max_err=" << max_err << "\n";
  assert(solver.lastStats().converged);
  assert(constraint_res < 1.0e-11);
  assert(max_err < 1.0e-10);
}

double runLinearImex(double dt) {
  TestContext ctx{TestBackend{}};
  EllipticConfig cfg(ctx.backend(), makePeriodicLattice({4, 4, 4}, {1.0, 1.0, 1.0}));
  const auto& u = cfg.field<GravitySector, PotentialField>();
  for (std::size_t s = 0; s < u.slots(); ++s) u(GlobalSite{s}) = 1.0;

  cfg.clock.dt = (dt);
  LinearImex evolver(ExplicitGrowthLaw{0.5}, StiffDecayLaw{10.0});
  const std::size_t steps = static_cast<std::size_t>(std::llround(1.0 / dt));
  for (std::size_t n = 0; n < steps; ++n) {
    evolver.apply(ctx, cfg);
    assert(evolver.lastStats().converged);
  }
  assert(cfg.clock.step == steps);
  const double exact = std::exp(-9.5);
  return std::abs(u(GlobalSite{0}) - exact);
}

void testStrangImexLinearConvergence() {
  const double err_coarse = runLinearImex(0.02);
  const double err_fine = runLinearImex(0.01);
  const double order = std::log2(err_coarse / err_fine);

  std::cout << "[Test 3: StrangImex Linear] err(0.02)=" << err_coarse
            << " err(0.01)=" << err_fine << " order=" << order << "\n";
  assert(err_coarse < 1.0e-4);
  assert(order > 1.95 && order < 2.05);
}

void testStrangImexNonlinearAnalyticJac() {
  TestContext ctx{TestBackend{}};
  EllipticConfig cfg(ctx.backend(), makePeriodicLattice({4, 4, 4}, {1.0, 1.0, 1.0}));
  const auto& u = cfg.field<GravitySector, PotentialField>();
  for (std::size_t s = 0; s < u.slots(); ++s) u(GlobalSite{s}) = 1.0;

  // du/dt = -50 u^3 => exact u(t) = 1 / sqrt(1 + 100 t)
  constexpr double dt = 0.01;
  constexpr std::size_t steps = 50;  // T = 0.5
  cfg.clock.dt = (dt);

  NonlinearImex evolver(ExplicitSubEvolver{0.0}, NonlinearStiffLaw{50.0});
  for (std::size_t n = 0; n < steps; ++n) {
    evolver.apply(ctx, cfg);
    assert(evolver.lastStats().converged);
  }

  const double exact = 1.0 / std::sqrt(1.0 + 100.0 * 0.5);
  const double err = std::abs(u(GlobalSite{0}) - exact);
  std::cout << "[Test 4: StrangImex Nonlinear Stiff] u(0.5)=" << u(GlobalSite{0})
            << " exact=" << exact << " err=" << err
            << " iters=" << evolver.lastStats().first_half_iters << "\n";
  assert(err < 1.0e-3);
}

}  // namespace

int main() {
  testPeriodicPoisson();
  testScreenedHelmholtzAnisotropic();
  testStrangImexLinearConvergence();
  testStrangImexNonlinearAnalyticJac();
  std::cout << "All 4 tests passed!\n";
  return 0;
}
