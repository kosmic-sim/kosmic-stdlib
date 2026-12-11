#pragma once

#include <Kosmic/Lattice/Index.h>
#include <Kosmic/Configuration/Traversal.h>
#include <Kosmic/Lattice/StorageLattice.h>
#include <cmath>
#include <cstddef>
#include <string_view>
#include <type_traits>

#include "Kosmic/Configuration/FieldConfiguration.h"
#include "Kosmic/Law/DynamicalLaw.h"
#include "Kosmic/Stage/Constraint.h"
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

namespace kosmic::stdlib::gauge {

/// Core-integrated U(1) gauge link drift: A_i += dt * electric_scale * E_i.
/// Satisfies `kosmic::core::strategy::InPlace<Self, Context>`.
template <typename Config, typename GaugeSector, typename AxField, typename AyField,
          typename AzField, typename ExField, typename EyField, typename EzField>
class AbelianElectricDrift {
 public:
  using input = Config;
  using output = Config;

  using reads = core::law::ReadSet<
      core::law::Reads<GaugeSector, ExField, core::law::Point>,
      core::law::Reads<GaugeSector, EyField, core::law::Point>,
      core::law::Reads<GaugeSector, EzField, core::law::Point>>;
  using writes = core::law::WriteSet<
      core::law::AccumulatesCoordinate<GaugeSector, AxField>,
      core::law::AccumulatesCoordinate<GaugeSector, AyField>,
      core::law::AccumulatesCoordinate<GaugeSector, AzField>>;

  explicit AbelianElectricDrift(double electric_scale = 1.0) noexcept
      : electric_scale_(electric_scale) {}

  template <typename Context>
  void step(const Context& ctx, Config& config, double dt) const {
    const auto& l = config.lattice();
    const auto& ax = config.template field<GaugeSector, AxField>();
    const auto& ay = config.template field<GaugeSector, AyField>();
    const auto& az = config.template field<GaugeSector, AzField>();
    const auto& ex = config.template field<GaugeSector, ExField>();
    const auto& ey = config.template field<GaugeSector, EyField>();
    const auto& ez = config.template field<GaugeSector, EzField>();

    using Index = typename std::remove_cvref_t<decltype(ax)>::index;
    constexpr core::lattice::LatticePlacement kPlacement = std::remove_cvref_t<decltype(ax)>::field::placement;
    const double coeff = dt * electric_scale_;

    kosmic::stdlib::detail::forEachPhysicalElement<kPlacement>(
        ctx.backend(), l, KOSMIC_LAMBDA(Index s) {
          ax(s) += coeff * ex(s);
          ay(s) += coeff * ey(s);
          az(s) += coeff * ez(s);
        });
  }

  template <typename Context>
  void apply(const Context& ctx, Config& config) const {
    step(ctx, config, config.clock.dt);
  }

  void setElectricScale(double scale) noexcept { electric_scale_ = scale; }
  [[nodiscard]] double electricScale() const noexcept { return electric_scale_; }

 private:
  double electric_scale_ = 1.0;
};

/// Core-integrated 3D Abelian Maxwell plaquette kick:
///   dE_mu / dt = -magnetic_scale * sum_{nu != mu} D^-_nu F_{mu nu}
/// where F_{mu nu} = D^+_mu A_nu - D^+_nu A_mu.
///
/// Exact discrete identity: div^- (sum_{nu != mu} D^-_nu F_{mu nu}) == 0,
/// so Gauss's law div^- E = 0 is preserved to machine precision on every leapfrog step.
/// Satisfies `kosmic::core::strategy::InPlace<Self, Context>`.
template <typename Config, typename GaugeSector, typename AxField, typename AyField,
          typename AzField, typename ExField, typename EyField, typename EzField>
class AbelianPlaquetteKick {
 public:
  using input = Config;
  using output = Config;

  using reads = core::law::ReadSet<
      core::law::Reads<GaugeSector, AxField, core::law::Box<1>>,
      core::law::Reads<GaugeSector, AyField, core::law::Box<1>>,
      core::law::Reads<GaugeSector, AzField, core::law::Box<1>>>;
  using writes = core::law::WriteSet<
      core::law::AccumulatesMomentum<GaugeSector, ExField>,
      core::law::AccumulatesMomentum<GaugeSector, EyField>,
      core::law::AccumulatesMomentum<GaugeSector, EzField>>;

  explicit AbelianPlaquetteKick(double magnetic_scale = 1.0) noexcept
      : magnetic_scale_(magnetic_scale) {}

  template <typename Context>
  void step(const Context& ctx, Config& config, double dt) const {
    const auto& l = config.lattice();
    static_assert(std::remove_cvref_t<decltype(l)>::dimension == 3,
                  "AbelianPlaquetteKick requires a 3D UniformLattice.");

    const auto& ax = config.template field<GaugeSector, AxField>();
    const auto& ay = config.template field<GaugeSector, AyField>();
    const auto& az = config.template field<GaugeSector, AzField>();
    const auto& ex = config.template field<GaugeSector, ExField>();
    const auto& ey = config.template field<GaugeSector, EyField>();
    const auto& ez = config.template field<GaugeSector, EzField>();

    using Index = typename std::remove_cvref_t<decltype(ex)>::index;
    constexpr core::lattice::LatticePlacement kPlacement = std::remove_cvref_t<decltype(ex)>::field::placement;
    const double coeff = dt * magnetic_scale_;

    kosmic::stdlib::detail::forEachPhysicalElement<kPlacement>(
        ctx.backend(), l, KOSMIC_LAMBDA(Index s) {
          using operators::FieldStrengthForward;

          const Index sxm = l.neighbour(s, 0, core::lattice::Side::LOWER);
          const Index sym = l.neighbour(s, 1, core::lattice::Side::LOWER);
          const Index szm = l.neighbour(s, 2, core::lattice::Side::LOWER);

          const double inv_hx = 1.0 / l.spacing(0);
          const double inv_hy = 1.0 / l.spacing(1);
          const double inv_hz = 1.0 / l.spacing(2);

          // dE_x/dt = -D^-_y F_{xy} - D^-_z F_{xz}
          const double f_xy_c = FieldStrengthForward::apply(l, ax, ay, s, 0, 1);
          const double f_xy_ym = FieldStrengthForward::apply(l, ax, ay, sym, 0, 1);
          const double f_xz_c = FieldStrengthForward::apply(l, ax, az, s, 0, 2);
          const double f_xz_zm = FieldStrengthForward::apply(l, ax, az, szm, 0, 2);
          const double force_x = -((f_xy_c - f_xy_ym) * inv_hy + (f_xz_c - f_xz_zm) * inv_hz);

          // dE_y/dt = -D^-_x F_{yx} - D^-_z F_{yz} = +D^-_x F_{xy} - D^-_z F_{yz}
          const double f_xy_xm = FieldStrengthForward::apply(l, ax, ay, sxm, 0, 1);
          const double f_yz_c = FieldStrengthForward::apply(l, ay, az, s, 1, 2);
          const double f_yz_zm = FieldStrengthForward::apply(l, ay, az, szm, 1, 2);
          const double force_y = ((f_xy_c - f_xy_xm) * inv_hx - (f_yz_c - f_yz_zm) * inv_hz);

          // dE_z/dt = -D^-_x F_{zx} - D^-_y F_{zy} = +D^-_x F_{xz} + D^-_y F_{yz}
          const double f_xz_xm = FieldStrengthForward::apply(l, ax, az, sxm, 0, 2);
          const double f_yz_ym = FieldStrengthForward::apply(l, ay, az, sym, 1, 2);
          const double force_z = ((f_xz_c - f_xz_xm) * inv_hx + (f_yz_c - f_yz_ym) * inv_hy);

          ex(s) += coeff * force_x;
          ey(s) += coeff * force_y;
          ez(s) += coeff * force_z;
        });
  }

  template <typename Context>
  void apply(const Context& ctx, Config& config) const {
    step(ctx, config, config.clock.dt);
  }

  void setMagneticScale(double scale) noexcept { magnetic_scale_ = scale; }
  [[nodiscard]] double magneticScale() const noexcept { return magnetic_scale_; }

 private:
  double magnetic_scale_ = 1.0;
};

/// Core-integrated U(1) Gauss-law stage constraint:
///   G_rms = || div^- E - rho ||_2 / max(|| div^- E ||_2 + || rho ||_2, 1.0)
/// When MatterSector = void, checks vacuum Gauss law div^- E = 0; otherwise evaluates the
/// Noether charge density rho = 2 g Im(phi^* pi) of a coupled complex scalar sector.
/// Satisfies `kosmic::core::stage::Constraint<Self, Config, Context>`.
template <typename GaugeSector, typename ExField, typename EyField, typename EzField,
          typename MatterSector = void, typename PhiField = void, typename PiField = void>
class AbelianGaussLawConstraint {
 public:
  template <typename MS, typename PF, typename PiF>
  struct ReadsHelper {
    using type = core::law::ReadSet<core::law::Reads<GaugeSector, ExField, core::law::Star<1>>,
                                    core::law::Reads<GaugeSector, EyField, core::law::Star<1>>,
                                    core::law::Reads<GaugeSector, EzField, core::law::Star<1>>,
                                    core::law::Reads<MS, PF, core::law::Point>,
                                    core::law::Reads<MS, PiF, core::law::Point>>;
  };
  template <typename PF, typename PiF>
  struct ReadsHelper<void, PF, PiF> {
    using type = core::law::ReadSet<core::law::Reads<GaugeSector, ExField, core::law::Star<1>>,
                                    core::law::Reads<GaugeSector, EyField, core::law::Star<1>>,
                                    core::law::Reads<GaugeSector, EzField, core::law::Star<1>>>;
  };
  using reads = typename ReadsHelper<MatterSector, PhiField, PiField>::type;

  static constexpr std::string_view name = "abelian_gauss_law_l2";

  explicit AbelianGaussLawConstraint(double gauge_coupling = 0.0,
                                     double charge_scale = 1.0) noexcept
      : g_(gauge_coupling), charge_scale_(charge_scale) {}

  template <typename Context, typename Config>
  [[nodiscard]] double evaluate(const Context& ctx, const Config& config) const {
    const auto& l = config.lattice();
    static_assert(std::remove_cvref_t<decltype(l)>::dimension == 3,
                  "AbelianGaussLawConstraint requires a 3D UniformLattice.");

    const auto& ex = config.template field<GaugeSector, ExField>();
    const auto& ey = config.template field<GaugeSector, EyField>();
    const auto& ez = config.template field<GaugeSector, EzField>();

    using Index = typename std::remove_cvref_t<decltype(ex)>::index;
    constexpr core::lattice::LatticePlacement kPlacement = std::remove_cvref_t<decltype(ex)>::field::placement;

    const double total_sites = kosmic::stdlib::detail::sumOverPhysicalElements<kPlacement>(
        ctx.backend(), l, KOSMIC_LAMBDA(Index) { return 1.0; });
    if (total_sites <= 0.0) return 0.0;

    if constexpr (std::is_void_v<MatterSector>) {
      const double div_sq = kosmic::stdlib::detail::sumOverPhysicalElements<kPlacement>(
          ctx.backend(), l, KOSMIC_LAMBDA(Index s) {
            const double d = operators::DivergenceBackward3D::apply(l, ex, ey, ez, s);
            return d * d;
          });
      return std::sqrt(div_sq / total_sites);
    } else {
      const auto& phi = config.template field<MatterSector, PhiField>();
      const auto& pi = config.template field<MatterSector, PiField>();
      const double g = g_;
      const double cscale = charge_scale_;

      const double res_sq = kosmic::stdlib::detail::sumOverPhysicalElements<kPlacement>(
          ctx.backend(), l, KOSMIC_LAMBDA(Index s) {
            const double d = operators::DivergenceBackward3D::apply(l, ex, ey, ez, s);
            const double rho = cscale * operators::U1CovariantOperators::chargeDensity(phi, pi, s, g);
            const double r = d - rho;
            return r * r;
          });

      const double div_sq = kosmic::stdlib::detail::sumOverPhysicalElements<kPlacement>(
          ctx.backend(), l, KOSMIC_LAMBDA(Index s) {
            const double d = operators::DivergenceBackward3D::apply(l, ex, ey, ez, s);
            return d * d;
          });

      const double rho_sq = kosmic::stdlib::detail::sumOverPhysicalElements<kPlacement>(
          ctx.backend(), l, KOSMIC_LAMBDA(Index s) {
            const double rho = cscale * operators::U1CovariantOperators::chargeDensity(phi, pi, s, g);
            return rho * rho;
          });

      const double res_rms = std::sqrt(res_sq / total_sites);
      const double norm = std::sqrt(div_sq / total_sites) + std::sqrt(rho_sq / total_sites);
      return res_rms / (norm > 1.0 ? norm : 1.0);
    }
  }

 private:
  double g_ = 0.0;
  double charge_scale_ = 1.0;
};

}  // namespace kosmic::stdlib::gauge
