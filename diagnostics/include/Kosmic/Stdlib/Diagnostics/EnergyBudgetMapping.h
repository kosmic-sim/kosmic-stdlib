#pragma once

#include <Kosmic/Lattice/Index.h>
#include <Kosmic/Configuration/Traversal.h>
#include <Kosmic/Lattice/StorageLattice.h>
#include <array>
#include <cmath>
#include <cstddef>
#include <type_traits>
#include <utility>

#include "Kosmic/Configuration/FieldConfiguration.h"
#include "Kosmic/Law/DynamicalLaw.h"
#include "Kosmic/Strategy/Strategy.h"


namespace kosmic::stdlib::detail {

#ifndef KOSMIC_STDLIB_PHYSICAL_TRAVERSAL_DEFINED
#define KOSMIC_STDLIB_PHYSICAL_TRAVERSAL_DEFINED
template <core::lattice::LatticePlacement P, typename L, typename B, typename F>
void forEachPhysicalElement(const B& backend, const L& lattice, const F& f) {
  if constexpr (core::lattice::OwnershipLattice<L>) {
    core::configuration::forEachOwnedElement<P>(backend, lattice, f);
  } else {
    core::configuration::forEachElement<P>(backend, lattice, f);
  }
}

template <core::lattice::LatticePlacement P, typename L, typename B, typename F>
double sumOverPhysicalElements(const B& backend, const L& lattice, const F& f) {
  if constexpr (core::lattice::OwnershipLattice<L>) {
    return core::configuration::sumOverOwnedElements<P>(backend, lattice, f);
  } else {
    using I = core::lattice::IndexOf<L, P>;
    double local = 0.0;
    if constexpr (P == core::lattice::LatticePlacement::HOMOGENEOUS) {
      local = f(I{0});
    } else {
      local = backend.exec.parallelSum(
          core::lattice::slotRange<P>(lattice).raw(), KOSMIC_LAMBDA(std::size_t raw) {
            const I i{raw};
            return core::lattice::isValidElement(lattice, i) ? f(i) : 0.0;
          });
    }
    return backend.dist.allReduceSum(local);
  }
}
#endif

}  // namespace kosmic::stdlib::detail

namespace kosmic::stdlib::diagnostics {

/// Optional background metric prefactors for conformal or cosmic FLRW energy densities:
///   rho_K = kinetic_scale  * <0.5 * pi^2>
///   rho_G = gradient_scale * <0.5 * |grad phi|^2>
///   rho_V = potential_scale * <V(phi)>
struct EnergyMetricFactors {
  double kinetic_scale = 1.0;
  double gradient_scale = 1.0;
  double potential_scale = 1.0;
};

struct ZeroPotential {
  [[nodiscard]] double operator()(double /*phi*/) const noexcept { return 0.0; }
};

struct QuadraticPotential {
  double mass = 1.0;
  [[nodiscard]] double operator()(double phi) const noexcept {
    return 0.5 * mass * mass * phi * phi;
  }
};

struct SymmetryBreakingPotential {
  /// Mexican-hat potential V(phi) = (lambda / 4) * (phi^2 - v^2)^2.
  double lambda = 1.0;
  double vev = 1.0;
  [[nodiscard]] double operator()(double phi) const noexcept {
    const double diff = phi * phi - vev * vev;
    return 0.25 * lambda * diff * diff;
  }
};

struct EnergyBudgetResult {
  double time = 0.0;
  std::size_t step_count = 0;

  double kinetic_density = 0.0;
  double gradient_density = 0.0;
  double potential_density = 0.0;
  double total_density = 0.0;
  double pressure = 0.0;
  double equation_of_state = 0.0;  ///< w = pressure / total_density (0 if total_density == 0).
};

/// Core-integrated scalar-sector energy budget and equation-of-state diagnostic mapping.
///
/// Works in any lattice dimension D using `kosmic::stdlib::detail::sumOverPhysicalElements` and
/// forward finite differences via `UniformLattice::neighbour` with zero heap allocations.
/// Satisfies `kosmic::core::strategy::Mapping<Self, Context>`.
template <typename Config, typename PhiSector, typename PhiField,
          typename PiSector, typename PiField, typename PotentialFn = ZeroPotential>
class EnergyBudgetMapping {
 public:
  using input = Config;
  using output = EnergyBudgetResult;

  using reads = core::law::ReadSet<
      core::law::Reads<PhiSector, PhiField, core::law::Star<1>>,
      core::law::Reads<PiSector, PiField, core::law::Point>>;

  explicit EnergyBudgetMapping(PotentialFn potential = {},
                               EnergyMetricFactors factors = {})
      : potential_(std::move(potential)), factors_(factors) {}

  template <typename Context>
  [[nodiscard]] EnergyBudgetResult apply(const Context& ctx, const Config& config) const {
    const auto& l = config.lattice();
    const auto& phi = config.template field<PhiSector, PhiField>();
    const auto& pi = config.template field<PiSector, PiField>();

    using Lattice = std::remove_cvref_t<decltype(l)>;
    using Index = typename std::remove_cvref_t<decltype(phi)>::index;
    constexpr std::size_t D = Lattice::dimension;
    constexpr core::lattice::LatticePlacement kPlacement = std::remove_cvref_t<decltype(phi)>::field::placement;

    std::array<double, D> inv_h2{};
    for (std::size_t axis = 0; axis < D; ++axis) {
      const double h = l.spacing(axis);
      inv_h2[axis] = 1.0 / (h * h);
    }

    const double total_sites = kosmic::stdlib::detail::sumOverPhysicalElements<kPlacement>(
        ctx.backend(), l, KOSMIC_LAMBDA(Index) { return 1.0; });

    EnergyBudgetResult res{};
    res.time = config.clock.t;
    res.step_count = config.clock.step;
    if (total_sites <= 0.0) return res;

    const double inv_n = 1.0 / total_sites;

    const double kin_sum = kosmic::stdlib::detail::sumOverPhysicalElements<kPlacement>(
        ctx.backend(), l, KOSMIC_LAMBDA(Index s) {
          const double p = static_cast<double>(pi(s));
          return 0.5 * p * p;
        });

    const double grad_sum = kosmic::stdlib::detail::sumOverPhysicalElements<kPlacement>(
        ctx.backend(), l, KOSMIC_LAMBDA(Index s) {
          const double phi_c = static_cast<double>(phi(s));
          double g2 = 0.0;
          for (std::size_t axis = 0; axis < D; ++axis) {
            const Index sp = l.neighbour(s, axis, core::lattice::Side::UPPER);
            const double diff = static_cast<double>(phi(sp)) - phi_c;
            g2 += diff * diff * inv_h2[axis];
          }
          return 0.5 * g2;
        });

    const PotentialFn pot = potential_;
    const double pot_sum = kosmic::stdlib::detail::sumOverPhysicalElements<kPlacement>(
        ctx.backend(), l, KOSMIC_LAMBDA(Index s) {
          return pot(static_cast<double>(phi(s)));
        });

    res.kinetic_density = factors_.kinetic_scale * (kin_sum * inv_n);
    res.gradient_density = factors_.gradient_scale * (grad_sum * inv_n);
    res.potential_density = factors_.potential_scale * (pot_sum * inv_n);
    res.total_density = res.kinetic_density + res.gradient_density + res.potential_density;

    // For a canonical scalar field in D spatial dimensions:
    //   p = rho_K - ((D - 2) / D)? Wait: in 3D, T^i_i / 3 = rho_K - (1/3) rho_G - rho_V.
    // General D-dimensional isotropic stress: p = rho_K - ((D - 2)/D)?
    // Specifically: T_{ij} = d_i phi d_j phi - delta_{ij} L, so (1/D) sum_i T_{ii}
    //   = (2/D) rho_G + (rho_K - rho_G - rho_V) = rho_K - ((D - 2)/D) rho_G - rho_V.
    // For D = 3: p = rho_K - (1/3) rho_G - rho_V.
    const double grad_pressure_coeff =
        (D >= 2) ? (static_cast<double>(D - 2) / static_cast<double>(D)) : -1.0;
    res.pressure =
        res.kinetic_density - grad_pressure_coeff * res.gradient_density - res.potential_density;
    res.equation_of_state =
        (std::abs(res.total_density) > 1.0e-30) ? (res.pressure / res.total_density) : 0.0;

    return res;
  }

  [[nodiscard]] const EnergyMetricFactors& metricFactors() const noexcept { return factors_; }
  void setMetricFactors(EnergyMetricFactors factors) noexcept { factors_ = factors; }

 private:
  PotentialFn potential_{};
  EnergyMetricFactors factors_{};
};

}  // namespace kosmic::stdlib::diagnostics
