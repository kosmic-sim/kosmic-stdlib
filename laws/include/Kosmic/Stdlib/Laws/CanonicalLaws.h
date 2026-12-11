#pragma once

#include <Kosmic/Configuration/Traversal.h>
#include <Kosmic/Lattice/StorageLattice.h>
#include <cmath>
#include <cstddef>
#include <type_traits>
#include <utility>

#include "Kosmic/Configuration/FieldConfiguration.h"
#include "Kosmic/Law/DynamicalLaw.h"
#include "Kosmic/Stdlib/Math/DualNumber.h"
#include "Kosmic/Stdlib/Operators/CovariantAndVectorOperators.h"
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

namespace kosmic::stdlib::laws {

/// Canonical scalar drift: phi += dt * kinetic_scale * pi.
/// Satisfies `kosmic::core::strategy::InPlace<Self, Context>`.
template <typename Config, typename Sector, typename PhiField, typename PiField>
class CanonicalScalarDrift {
 public:
  using input = Config;
  using output = Config;
  using reads = core::law::ReadSet<core::law::Reads<Sector, PiField, core::law::Point>>;
  using writes = core::law::WriteSet<core::law::AccumulatesCoordinate<Sector, PhiField>>;

  explicit CanonicalScalarDrift(double kinetic_scale = 1.0) noexcept
      : kinetic_scale_(kinetic_scale) {}

  template <typename Context>
  void step(const Context& ctx, Config& config, double dt) const {
    const auto& l = config.lattice();
    const auto& phi = config.template field<Sector, PhiField>();
    const auto& pi = config.template field<Sector, PiField>();
    using Index = typename std::remove_cvref_t<decltype(phi)>::index;
    constexpr core::lattice::LatticePlacement kPlacement = std::remove_cvref_t<decltype(phi)>::field::placement;
    const double coeff = dt * kinetic_scale_;

    kosmic::stdlib::detail::forEachPhysicalElement<kPlacement>(
        ctx.backend(), l, KOSMIC_LAMBDA(Index s) { phi(s) += coeff * pi(s); });
  }

  template <typename Context>
  void apply(const Context& ctx, Config& config) const {
    step(ctx, config, config.clock.dt);
  }

  void setKineticScale(double scale) noexcept { kinetic_scale_ = scale; }
  [[nodiscard]] double kineticScale() const noexcept { return kinetic_scale_; }

 private:
  double kinetic_scale_ = 1.0;
};

/// Spatial wave-equation Laplacian kick: pi += dt * gradient_scale * Laplacian2(phi).
/// Satisfies `kosmic::core::strategy::InPlace<Self, Context>`.
template <typename Config, typename Sector, typename PhiField, typename PiField>
class SpatialWaveKick {
 public:
  using input = Config;
  using output = Config;
  using reads = core::law::ReadSet<core::law::Reads<Sector, PhiField, core::law::Star<1>>>;
  using writes = core::law::WriteSet<core::law::AccumulatesMomentum<Sector, PiField>>;

  explicit SpatialWaveKick(double gradient_scale = 1.0) noexcept
      : gradient_scale_(gradient_scale) {}

  template <typename Context>
  void step(const Context& ctx, Config& config, double dt) const {
    const auto& l = config.lattice();
    const auto& phi = config.template field<Sector, PhiField>();
    const auto& pi = config.template field<Sector, PiField>();
    using Index = typename std::remove_cvref_t<decltype(pi)>::index;
    constexpr core::lattice::LatticePlacement kPlacement = std::remove_cvref_t<decltype(pi)>::field::placement;
    const double coeff = dt * gradient_scale_;

    kosmic::stdlib::detail::forEachPhysicalElement<kPlacement>(
        ctx.backend(), l, KOSMIC_LAMBDA(Index s) {
          pi(s) += coeff * operators::Laplacian2::apply(l, phi, s);
        });
  }

  template <typename Context>
  void apply(const Context& ctx, Config& config) const {
    step(ctx, config, config.clock.dt);
  }

  void setGradientScale(double scale) noexcept { gradient_scale_ = scale; }
  [[nodiscard]] double gradientScale() const noexcept { return gradient_scale_; }

 private:
  double gradient_scale_ = 1.0;
};

/// Automatic-differentiation potential kick: pi -= dt * potential_scale * (dV/dphi)(phi)
/// where `PotentialFn` is evaluated on `math::Dual` for exact analytic derivatives.
/// Satisfies `kosmic::core::strategy::InPlace<Self, Context>`.
template <typename Config, typename Sector, typename PhiField, typename PiField,
          typename PotentialFn>
class AutoDiffPotentialKick {
 public:
  using input = Config;
  using output = Config;
  using reads = core::law::ReadSet<core::law::Reads<Sector, PhiField, core::law::Point>>;
  using writes = core::law::WriteSet<core::law::AccumulatesMomentum<Sector, PiField>>;

  explicit AutoDiffPotentialKick(PotentialFn potential, double potential_scale = 1.0)
      : potential_(std::move(potential)), potential_scale_(potential_scale) {}

  template <typename Context>
  void step(const Context& ctx, Config& config, double dt) const {
    const auto& l = config.lattice();
    const auto& phi = config.template field<Sector, PhiField>();
    const auto& pi = config.template field<Sector, PiField>();
    using Index = typename std::remove_cvref_t<decltype(pi)>::index;
    constexpr core::lattice::LatticePlacement kPlacement = std::remove_cvref_t<decltype(pi)>::field::placement;
    const double coeff = dt * potential_scale_;
    const PotentialFn pot = potential_;

    kosmic::stdlib::detail::forEachPhysicalElement<kPlacement>(
        ctx.backend(), l, KOSMIC_LAMBDA(Index s) {
          const double dV = math::derivative(pot, static_cast<double>(phi(s)));
          pi(s) -= coeff * dV;
        });
  }

  template <typename Context>
  void apply(const Context& ctx, Config& config) const {
    step(ctx, config, config.clock.dt);
  }

 private:
  PotentialFn potential_;
  double potential_scale_ = 1.0;
};

/// Biquadratic portal coupling kick for V_int = (g^2 / 2) * phi^2 * chi^2:
///   pi_phi -= dt * scale * g^2 * chi^2 * phi
///   pi_chi -= dt * scale * g^2 * phi^2 * chi
/// Satisfies `kosmic::core::strategy::InPlace<Self, Context>`.
template <typename Config, typename SectorA, typename PhiA, typename PiA,
          typename SectorB, typename PhiB, typename PiB>
class PortalCouplingKick {
 public:
  using input = Config;
  using output = Config;
  using reads = core::law::ReadSet<
      core::law::Reads<SectorA, PhiA, core::law::Point>,
      core::law::Reads<SectorB, PhiB, core::law::Point>>;
  using writes = core::law::WriteSet<
      core::law::AccumulatesMomentum<SectorA, PiA>,
      core::law::AccumulatesMomentum<SectorB, PiB>>;

  explicit PortalCouplingKick(double g_sq, double scale = 1.0) noexcept
      : g_sq_(g_sq), scale_(scale) {}

  template <typename Context>
  void step(const Context& ctx, Config& config, double dt) const {
    const auto& l = config.lattice();
    const auto& phi_a = config.template field<SectorA, PhiA>();
    const auto& phi_b = config.template field<SectorB, PhiB>();
    const auto& pi_a = config.template field<SectorA, PiA>();
    const auto& pi_b = config.template field<SectorB, PiB>();

    using Index = typename std::remove_cvref_t<decltype(pi_a)>::index;
    constexpr core::lattice::LatticePlacement kPlacement = std::remove_cvref_t<decltype(pi_a)>::field::placement;
    const double coeff = dt * scale_ * g_sq_;

    kosmic::stdlib::detail::forEachPhysicalElement<kPlacement>(
        ctx.backend(), l, KOSMIC_LAMBDA(Index s) {
          const double a = static_cast<double>(phi_a(s));
          const double b = static_cast<double>(phi_b(s));
          pi_a(s) -= coeff * b * b * a;
          pi_b(s) -= coeff * a * a * b;
        });
  }

  template <typename Context>
  void apply(const Context& ctx, Config& config) const {
    step(ctx, config, config.clock.dt);
  }

 private:
  double g_sq_ = 0.0;
  double scale_ = 1.0;
};

}  // namespace kosmic::stdlib::laws
