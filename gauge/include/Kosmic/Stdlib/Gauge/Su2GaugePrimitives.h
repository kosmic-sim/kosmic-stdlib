#pragma once

#include <Kosmic/Lattice/Index.h>
#include <Kosmic/Configuration/Traversal.h>
#include <Kosmic/Lattice/StorageLattice.h>
#include <array>
#include <cmath>
#include <cstddef>
#include <string_view>
#include <type_traits>

#include "Kosmic/Configuration/FieldConfiguration.h"
#include "Kosmic/Law/DynamicalLaw.h"
#include "Kosmic/Stage/Constraint.h"
#include "Kosmic/Stdlib/Math/LieGroup.h"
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

/// Core-integrated SU(2) compact link drift:
///   U_i(x) -> exp(i * dt * g * h_i * electric_scale * E_i(x) . sigma / 2) * U_i(x)
/// where `UxField, UyField, UzField` have `value_type = math::SU2` and
/// `ExField, EyField, EzField` have `value_type = std::array<double, 3>`.
/// Satisfies `kosmic::core::strategy::InPlace<Self, Context>`.
template <typename Config, typename GaugeSector, typename UxField, typename UyField,
          typename UzField, typename ExField, typename EyField, typename EzField>
class Su2LinkDrift {
 public:
  using input = Config;
  using output = Config;

  using reads = core::law::ReadSet<
      core::law::Reads<GaugeSector, ExField, core::law::Point>,
      core::law::Reads<GaugeSector, EyField, core::law::Point>,
      core::law::Reads<GaugeSector, EzField, core::law::Point>>;
  using writes = core::law::WriteSet<
      core::law::AccumulatesCoordinate<GaugeSector, UxField>,
      core::law::AccumulatesCoordinate<GaugeSector, UyField>,
      core::law::AccumulatesCoordinate<GaugeSector, UzField>>;

  explicit Su2LinkDrift(double gauge_coupling = 1.0, double electric_scale = 1.0) noexcept
      : g_(gauge_coupling), electric_scale_(electric_scale) {}

  template <typename Context>
  void step(const Context& ctx, Config& config, double dt) const {
    const auto& l = config.lattice();
    static_assert(std::remove_cvref_t<decltype(l)>::dimension == 3,
                  "Su2LinkDrift requires a 3D UniformLattice.");

    const auto& ux = config.template field<GaugeSector, UxField>();
    const auto& uy = config.template field<GaugeSector, UyField>();
    const auto& uz = config.template field<GaugeSector, UzField>();
    const auto& ex = config.template field<GaugeSector, ExField>();
    const auto& ey = config.template field<GaugeSector, EyField>();
    const auto& ez = config.template field<GaugeSector, EzField>();

    using Index = typename std::remove_cvref_t<decltype(ux)>::index;
    constexpr core::lattice::LatticePlacement kPlacement = std::remove_cvref_t<decltype(ux)>::field::placement;

    const double cx = dt * g_ * l.spacing(0) * electric_scale_;
    const double cy = dt * g_ * l.spacing(1) * electric_scale_;
    const double cz = dt * g_ * l.spacing(2) * electric_scale_;

    kosmic::stdlib::detail::forEachPhysicalElement<kPlacement>(
        ctx.backend(), l, KOSMIC_LAMBDA(Index s) {
          const auto& e0 = ex(s);
          const auto& e1 = ey(s);
          const auto& e2 = ez(s);
          ux(s) = (math::SU2::expAlgebra({cx * e0[0], cx * e0[1], cx * e0[2]}) * ux(s)).projected();
          uy(s) = (math::SU2::expAlgebra({cy * e1[0], cy * e1[1], cy * e1[2]}) * uy(s)).projected();
          uz(s) = (math::SU2::expAlgebra({cz * e2[0], cz * e2[1], cz * e2[2]}) * uz(s)).projected();
        });
  }

  template <typename Context>
  void apply(const Context& ctx, Config& config) const {
    step(ctx, config, config.clock.dt);
  }

 private:
  double g_ = 1.0;
  double electric_scale_ = 1.0;
};

/// Core-integrated 3D SU(2) Wilson plaquette kick:
///   dE_mu^a(x)/dt = -(magnetic_scale / (g h_mu)) * sum_{nu != mu} (1 / h_nu^2) *
///                   2 * Tr(-i (sigma_a/2) [U_{mu nu}(x) + U_{mu,-nu}(x)])
/// Preserves the non-Abelian lattice Gauss law D^-_mu E_mu = 0 to machine precision under leapfrog.
/// Satisfies `kosmic::core::strategy::InPlace<Self, Context>`.
template <typename Config, typename GaugeSector, typename UxField, typename UyField,
          typename UzField, typename ExField, typename EyField, typename EzField>
class Su2PlaquetteKick {
 public:
  using input = Config;
  using output = Config;

  using reads = core::law::ReadSet<
      core::law::Reads<GaugeSector, UxField, core::law::Box<1>>,
      core::law::Reads<GaugeSector, UyField, core::law::Box<1>>,
      core::law::Reads<GaugeSector, UzField, core::law::Box<1>>>;
  using writes = core::law::WriteSet<
      core::law::AccumulatesMomentum<GaugeSector, ExField>,
      core::law::AccumulatesMomentum<GaugeSector, EyField>,
      core::law::AccumulatesMomentum<GaugeSector, EzField>>;

  explicit Su2PlaquetteKick(double gauge_coupling = 1.0, double magnetic_scale = 1.0) noexcept
      : g_(gauge_coupling), magnetic_scale_(magnetic_scale) {}

  template <typename Context>
  void step(const Context& ctx, Config& config, double dt) const {
    const auto& l = config.lattice();
    static_assert(std::remove_cvref_t<decltype(l)>::dimension == 3,
                  "Su2PlaquetteKick requires a 3D UniformLattice.");

    const auto& ux = config.template field<GaugeSector, UxField>();
    const auto& uy = config.template field<GaugeSector, UyField>();
    const auto& uz = config.template field<GaugeSector, UzField>();
    const auto& ex = config.template field<GaugeSector, ExField>();
    const auto& ey = config.template field<GaugeSector, EyField>();
    const auto& ez = config.template field<GaugeSector, EzField>();

    using Index = typename std::remove_cvref_t<decltype(ex)>::index;
    constexpr core::lattice::LatticePlacement kPlacement = std::remove_cvref_t<decltype(ex)>::field::placement;

    const double hx = l.spacing(0);
    const double hy = l.spacing(1);
    const double hz = l.spacing(2);
    const double inv_hx2 = 1.0 / (hx * hx);
    const double inv_hy2 = 1.0 / (hy * hy);
    const double inv_hz2 = 1.0 / (hz * hz);
    const double pref_x = -2.0 * dt * magnetic_scale_ / (g_ * hx);
    const double pref_y = -2.0 * dt * magnetic_scale_ / (g_ * hy);
    const double pref_z = -2.0 * dt * magnetic_scale_ / (g_ * hz);

    kosmic::stdlib::detail::forEachPhysicalElement<kPlacement>(
        ctx.backend(), l, KOSMIC_LAMBDA(Index s) {
          const Index sxp = l.neighbour(s, 0, core::lattice::Side::UPPER);
          const Index syp = l.neighbour(s, 1, core::lattice::Side::UPPER);
          const Index szp = l.neighbour(s, 2, core::lattice::Side::UPPER);
          const Index sxm = l.neighbour(s, 0, core::lattice::Side::LOWER);
          const Index sym = l.neighbour(s, 1, core::lattice::Side::LOWER);
          const Index szm = l.neighbour(s, 2, core::lattice::Side::LOWER);

          const Index sxp_ym = l.neighbour(sxp, 1, core::lattice::Side::LOWER);
          const Index sxp_zm = l.neighbour(sxp, 2, core::lattice::Side::LOWER);
          const Index syp_xm = l.neighbour(syp, 0, core::lattice::Side::LOWER);
          const Index syp_zm = l.neighbour(syp, 2, core::lattice::Side::LOWER);
          const Index szp_xm = l.neighbour(szp, 0, core::lattice::Side::LOWER);
          const Index szp_ym = l.neighbour(szp, 1, core::lattice::Side::LOWER);

          // Forward & backward staples for U_x:
          // P_{x,+y} = Ux(s) Uy(s+x) Ux^dag(s+y) Uy^dag(s)
          // P_{x,-y} = Ux(s) Uy^dag(s+x-y) Ux^dag(s-y) Uy(s-y)
          const auto px_py = math::plaquette(ux(s), uy(sxp), ux(syp), uy(s)).algebraProjection();
          const auto px_my =
              (ux(s) * uy(sxp_ym).dagger() * ux(sym).dagger() * uy(sym)).algebraProjection();
          const auto px_pz = math::plaquette(ux(s), uz(sxp), ux(szp), uz(s)).algebraProjection();
          const auto px_mz =
              (ux(s) * uz(sxp_zm).dagger() * ux(szm).dagger() * uz(szm)).algebraProjection();

          const auto py_px = math::plaquette(uy(s), ux(syp), uy(sxp), ux(s)).algebraProjection();
          const auto py_mx =
              (uy(s) * ux(syp_xm).dagger() * uy(sxm).dagger() * ux(sxm)).algebraProjection();
          const auto py_pz = math::plaquette(uy(s), uz(syp), uy(szp), uz(s)).algebraProjection();
          const auto py_mz =
              (uy(s) * uz(syp_zm).dagger() * uy(szm).dagger() * uz(szm)).algebraProjection();

          const auto pz_px = math::plaquette(uz(s), ux(szp), uz(sxp), ux(s)).algebraProjection();
          const auto pz_mx =
              (uz(s) * ux(szp_xm).dagger() * uz(sxm).dagger() * ux(sxm)).algebraProjection();
          const auto pz_py = math::plaquette(uz(s), uy(szp), uz(syp), uy(s)).algebraProjection();
          const auto pz_my =
              (uz(s) * uy(szp_ym).dagger() * uz(sym).dagger() * uy(sym)).algebraProjection();

          for (std::size_t a = 0; a < 3; ++a) {
            ex(s)[a] += pref_x * ((px_py[a] + px_my[a]) * inv_hy2 + (px_pz[a] + px_mz[a]) * inv_hz2);
            ey(s)[a] += pref_y * ((py_px[a] + py_mx[a]) * inv_hx2 + (py_pz[a] + py_mz[a]) * inv_hz2);
            ez(s)[a] += pref_z * ((pz_px[a] + pz_mx[a]) * inv_hx2 + (pz_py[a] + pz_my[a]) * inv_hy2);
          }
        });
  }

  template <typename Context>
  void apply(const Context& ctx, Config& config) const {
    step(ctx, config, config.clock.dt);
  }

 private:
  double g_ = 1.0;
  double magnetic_scale_ = 1.0;
};

/// Core-integrated non-Abelian SU(2) covariant Gauss-law stage constraint:
///   (D^- . E)^a(x) = sum_mu [ E_mu^a(x) - (U_mu^\dagger(x-mu) E_mu(x-mu) U_mu(x-mu))^a ] / h_mu = 0.
/// Satisfies `kosmic::core::stage::Constraint<Self, Config, Context>`.
template <typename GaugeSector, typename UxField, typename UyField, typename UzField,
          typename ExField, typename EyField, typename EzField>
class Su2GaussLawConstraint {
 public:
  using reads = core::law::ReadSet<
      core::law::Reads<GaugeSector, UxField, core::law::Star<1>>,
      core::law::Reads<GaugeSector, UyField, core::law::Star<1>>,
      core::law::Reads<GaugeSector, UzField, core::law::Star<1>>,
      core::law::Reads<GaugeSector, ExField, core::law::Star<1>>,
      core::law::Reads<GaugeSector, EyField, core::law::Star<1>>,
      core::law::Reads<GaugeSector, EzField, core::law::Star<1>>>;

  static constexpr std::string_view name = "su2_gauss_law_l2";

  template <typename Context, typename Config>
  [[nodiscard]] double evaluate(const Context& ctx, const Config& config) const {
    const auto& l = config.lattice();
    static_assert(std::remove_cvref_t<decltype(l)>::dimension == 3,
                  "Su2GaussLawConstraint requires a 3D UniformLattice.");

    const auto& ux = config.template field<GaugeSector, UxField>();
    const auto& uy = config.template field<GaugeSector, UyField>();
    const auto& uz = config.template field<GaugeSector, UzField>();
    const auto& ex = config.template field<GaugeSector, ExField>();
    const auto& ey = config.template field<GaugeSector, EyField>();
    const auto& ez = config.template field<GaugeSector, EzField>();

    using Index = typename std::remove_cvref_t<decltype(ex)>::index;
    constexpr core::lattice::LatticePlacement kPlacement = std::remove_cvref_t<decltype(ex)>::field::placement;

    const double total_sites = kosmic::stdlib::detail::sumOverPhysicalElements<kPlacement>(
        ctx.backend(), l, KOSMIC_LAMBDA(Index) { return 1.0; });
    if (total_sites <= 0.0) return 0.0;

    const double inv_hx = 1.0 / l.spacing(0);
    const double inv_hy = 1.0 / l.spacing(1);
    const double inv_hz = 1.0 / l.spacing(2);

    const double sum_sq = kosmic::stdlib::detail::sumOverPhysicalElements<kPlacement>(
        ctx.backend(), l, KOSMIC_LAMBDA(Index s) {
          const Index sxm = l.neighbour(s, 0, core::lattice::Side::LOWER);
          const Index sym = l.neighbour(s, 1, core::lattice::Side::LOWER);
          const Index szm = l.neighbour(s, 2, core::lattice::Side::LOWER);

          const auto ex_tr = ux(sxm).dagger().adjointRotate(ex(sxm));
          const auto ey_tr = uy(sym).dagger().adjointRotate(ey(sym));
          const auto ez_tr = uz(szm).dagger().adjointRotate(ez(szm));

          double g2 = 0.0;
          for (std::size_t a = 0; a < 3; ++a) {
            const double ga = (ex(s)[a] - ex_tr[a]) * inv_hx + (ey(s)[a] - ey_tr[a]) * inv_hy +
                              (ez(s)[a] - ez_tr[a]) * inv_hz;
            g2 += ga * ga;
          }
          return g2;
        });

    return std::sqrt(sum_sq / (3.0 * total_sites));
  }
};

}  // namespace kosmic::stdlib::gauge
