#include <cassert>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <numbers>
#include <tuple>

#include "Kosmic/Configuration/FieldConfiguration.h"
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

struct GravitySector {};
struct PotentialField {
  using value_type = double;
  static constexpr Placement placement = Placement::SITE;
};
struct DensityField {
  using value_type = double;
  static constexpr Placement placement = Placement::SITE;
};

using EllipticConfig =
    FieldConfiguration<UniformLattice<3>, SerialBackend,
                       SectorFieldEntry<GravitySector, PotentialField, UniformLattice<3>, SerialBackend>,
                       SectorFieldEntry<GravitySector, DensityField, UniformLattice<3>, SerialBackend>>;

struct ExplicitGrowthLaw {
  using reads = law::ReadSet<law::Reads<GravitySector, PotentialField, law::Point>>;
  using writes = law::WriteSet<law::AccumulatesRate<GravitySector, PotentialField>>;

  double rate = 0.5;

  template <typename Context, typename Config, typename RateTuple>
  void evaluateRates(const Context& ctx, const Config& config, double /*t*/, RateTuple& rates) const {
    const auto& l = config.lattice();
    const auto& u = config.template field<GravitySector, PotentialField>();
    auto& du = std::get<0>(rates);
    const double r = rate;
    forEachOwnedElement<Placement::SITE>(
        ctx.backend(), l, KOSMIC_LAMBDA(std::size_t s) { du[s] = r * u[s]; });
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
    auto& du = std::get<0>(rates);
    const double lam = lambda;
    forEachOwnedElement<Placement::SITE>(
        ctx.backend(), l, KOSMIC_LAMBDA(std::size_t s) { du[s] = -lam * u[s]; });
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
    auto& du = std::get<0>(rates);
    const double g = gamma;
    forEachOwnedElement<Placement::SITE>(
        ctx.backend(), l, KOSMIC_LAMBDA(std::size_t s) { du[s] = -g * u[s] * u[s] * u[s]; });
  }

  template <typename Context, typename Config, typename JacTuple>
  void evaluateDiagonalJacobian(const Context& ctx, const Config& config, double /*t*/,
                                JacTuple& jac) const {
    const auto& l = config.lattice();
    const auto& u = config.template field<GravitySector, PotentialField>();
    auto& j0 = std::get<0>(jac);
    const double g = gamma;
    forEachOwnedElement<Placement::SITE>(
        ctx.backend(), l, KOSMIC_LAMBDA(std::size_t s) { j0[s] = -3.0 * g * u[s] * u[s]; });
  }
};

struct ExplicitSubEvolver {
  double rate = 0.0;

  template <typename Context, typename Config>
  void step(const Context& ctx, Config& config, double dt) const {
    const auto& l = config.lattice();
    auto& u = config.template field<GravitySector, PotentialField>();
    const double factor = std::exp(rate * dt);
    forEachOwnedElement<Placement::SITE>(
        ctx.backend(), l, KOSMIC_LAMBDA(std::size_t s) { u[s] *= factor; });
  }
};

using MgStrategy = MultigridEllipticStrategy<EllipticConfig, GravitySector, PotentialField,
                                             GravitySector, DensityField>;
using MgConstraint = EllipticResidualConstraint<GravitySector, PotentialField,
                                                GravitySector, DensityField>;
using LinearImex = StrangImexEvolver<EllipticConfig, ExplicitGrowthLaw, StiffDecayLaw>;
using NonlinearImex = StrangImexEvolver<EllipticConfig, ExplicitSubEvolver, NonlinearStiffLaw>;

// Compile-time concept conformance checks against kosmic::core.
static_assert(strategy::InPlace<MgStrategy, SingleProcessContext>);
static_assert(stage::Constraint<MgConstraint, EllipticConfig, SingleProcessContext>);
static_assert(strategy::InPlace<LinearImex, SingleProcessContext>);
static_assert(strategy::InPlace<NonlinearImex, SingleProcessContext>);

void testPeriodicPoisson() {
  SingleProcessContext ctx{};
  constexpr std::size_t N = 16;
  constexpr double h = 0.25;
  EllipticConfig cfg(UniformLattice<3>({N, N, N}, {h, h, h}));
  const auto& l = cfg.lattice();

  const double L = static_cast<double>(N) * h;
  const double k = 2.0 * std::numbers::pi / L;
  // Exact discrete eigenvalue of 7-point Laplacian for sin(kx)cos(ky)sin(kz).
  const double eig = 3.0 * (2.0 * std::cos(k * h) - 2.0) / (h * h);
  constexpr double rhs_scale = 2.0;

  auto& rho = cfg.field<GravitySector, DensityField>();
  auto& phi = cfg.field<GravitySector, PotentialField>();
  for (std::size_t i = 0; i < N; ++i) {
    for (std::size_t j = 0; j < N; ++j) {
      for (std::size_t m = 0; m < N; ++m) {
        const std::size_t idx = l.linearIndex({i, j, m});
        const double u_exact =
            std::sin(k * static_cast<double>(i) * h) * std::cos(k * static_cast<double>(j) * h) *
            std::sin(k * static_cast<double>(m) * h);
        // Add a nonzero constant background (+3.5) to test automatic zero-mean projection.
        rho[idx] = (eig * u_exact) / rhs_scale + 3.5;
        phi[idx] = 1.25;  // Nonzero initial guess.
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
        const std::size_t idx = l.linearIndex({i, j, m});
        const double u_exact =
            std::sin(k * static_cast<double>(i) * h) * std::cos(k * static_cast<double>(j) * h) *
            std::sin(k * static_cast<double>(m) * h);
        max_err = std::max(max_err, std::abs(phi[idx] - u_exact));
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
  SingleProcessContext ctx{};
  constexpr std::size_t N = 16;
  constexpr double hx = 0.25;
  constexpr double hy = 0.5;
  constexpr double hz = 0.25;
  constexpr double mu_sq = 2.5;
  EllipticConfig cfg(UniformLattice<3>({N, N, N}, {hx, hy, hz}));
  const auto& l = cfg.lattice();

  const double kx = 2.0 * std::numbers::pi / (static_cast<double>(N) * hx);
  const double ky = 2.0 * std::numbers::pi / (static_cast<double>(N) * hy);
  const double kz = 2.0 * std::numbers::pi / (static_cast<double>(N) * hz);
  const double eig = (2.0 * std::cos(kx * hx) - 2.0) / (hx * hx) +
                     (2.0 * std::cos(ky * hy) - 2.0) / (hy * hy) +
                     (2.0 * std::cos(kz * hz) - 2.0) / (hz * hz) - mu_sq;

  auto& rho = cfg.field<GravitySector, DensityField>();
  auto& phi = cfg.field<GravitySector, PotentialField>();
  for (std::size_t i = 0; i < N; ++i) {
    for (std::size_t j = 0; j < N; ++j) {
      for (std::size_t m = 0; m < N; ++m) {
        const std::size_t idx = l.linearIndex({i, j, m});
        const double u_exact = 0.4 + std::cos(kx * static_cast<double>(i) * hx) *
                                         std::sin(ky * static_cast<double>(j) * hy) *
                                         std::cos(kz * static_cast<double>(m) * hz);
        rho[idx] = -mu_sq * 0.4 + eig * (u_exact - 0.4);
        phi[idx] = 0.0;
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
        const std::size_t idx = l.linearIndex({i, j, m});
        const double u_exact = 0.4 + std::cos(kx * static_cast<double>(i) * hx) *
                                         std::sin(ky * static_cast<double>(j) * hy) *
                                         std::cos(kz * static_cast<double>(m) * hz);
        max_err = std::max(max_err, std::abs(phi[idx] - u_exact));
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
  SingleProcessContext ctx{};
  EllipticConfig cfg(UniformLattice<3>({4, 4, 4}, {1.0, 1.0, 1.0}));
  auto& u = cfg.field<GravitySector, PotentialField>();
  for (std::size_t s = 0; s < u.size(); ++s) u[s] = 1.0;

  cfg.clock.setDt(dt);
  LinearImex evolver(ExplicitGrowthLaw{0.5}, StiffDecayLaw{10.0});
  const std::size_t steps = static_cast<std::size_t>(std::llround(1.0 / dt));
  for (std::size_t n = 0; n < steps; ++n) {
    evolver.apply(ctx, cfg);
    assert(evolver.lastStats().converged);
  }
  assert(cfg.clock.step_count == steps);
  const double exact = std::exp(-9.5);
  return std::abs(u[0] - exact);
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
  SingleProcessContext ctx{};
  EllipticConfig cfg(UniformLattice<3>({4, 4, 4}, {1.0, 1.0, 1.0}));
  auto& u = cfg.field<GravitySector, PotentialField>();
  for (std::size_t s = 0; s < u.size(); ++s) u[s] = 1.0;

  // du/dt = -50 u^3 => exact u(t) = 1 / sqrt(1 + 100 t)
  constexpr double dt = 0.01;
  constexpr std::size_t steps = 50;  // T = 0.5
  cfg.clock.setDt(dt);

  NonlinearImex evolver(ExplicitSubEvolver{0.0}, NonlinearStiffLaw{50.0});
  for (std::size_t n = 0; n < steps; ++n) {
    evolver.apply(ctx, cfg);
    assert(evolver.lastStats().converged);
  }

  const double exact = 1.0 / std::sqrt(1.0 + 100.0 * 0.5);
  const double err = std::abs(u[0] - exact);
  std::cout << "[Test 4: StrangImex Nonlinear Stiff] u(0.5)=" << u[0]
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
