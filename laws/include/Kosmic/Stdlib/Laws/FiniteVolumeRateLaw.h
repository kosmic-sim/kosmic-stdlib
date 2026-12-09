#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <tuple>
#include <type_traits>
#include <utility>

#include "Kosmic/Configuration/FieldConfiguration.h"
#include "Kosmic/Law/DynamicalLaw.h"

namespace kosmic::stdlib::laws {

namespace detail {

[[nodiscard]] inline double minmod(double a, double b) noexcept {
  if (a * b <= 0.0) return 0.0;
  return (std::abs(a) < std::abs(b)) ? a : b;
}

}  // namespace detail

/// Core-integrated D-dimensional MUSCL-minmod + HLL finite-volume scalar conservation rate law:
///   du/dt = -sum_axis D^-_axis F^{HLL}_axis(u)
///
/// `FluxFn` must provide:
///   - `double flux(double u, std::size_t axis) const`
///   - `double maxWaveSpeed(double u, std::size_t axis) const`
///
/// Exposes `reads`, `writes`, and `evaluateRates(ctx, config, t, rates)` so it plugs directly
/// into `StrangImexEvolver` or `ImplicitMidpointEvolver`.
template <typename Sector, typename Field, typename FluxFn>
class FiniteVolumeRateLaw {
 public:
  using reads = core::law::ReadSet<core::law::Reads<Sector, Field, core::law::Star<2>>>;
  using writes = core::law::WriteSet<core::law::AccumulatesRate<Sector, Field>>;

  explicit FiniteVolumeRateLaw(FluxFn flux_fn) : flux_fn_(std::move(flux_fn)) {}

  template <typename Context, typename Config, typename RateTuple>
  void evaluateRates(const Context& ctx, const Config& config, double /*t*/,
                     RateTuple& rates) const {
    const auto& l = config.lattice();
    const auto& u = config.template field<Sector, Field>();
    auto& du = std::get<0>(rates);

    using Lattice = std::remove_cvref_t<decltype(l)>;
    using Index = typename std::remove_cvref_t<decltype(u)>::index;
    constexpr std::size_t D = Lattice::dimension;
    constexpr core::Placement kPlacement = std::remove_cvref_t<decltype(u)>::placement;
    const FluxFn flux_fn = flux_fn_;

    core::configuration::forEachOwnedElement<kPlacement>(
        ctx.backend(), l, KOSMIC_LAMBDA(Index s) {
          double rhs = 0.0;
          for (std::size_t axis = 0; axis < D; ++axis) {
            const Index sm1 = l.neighbour(s, axis, core::Side::LOW);
            const Index sm2 = l.neighbour(sm1, axis, core::Side::LOW);
            const Index sp1 = l.neighbour(s, axis, core::Side::HIGH);
            const Index sp2 = l.neighbour(sp1, axis, core::Side::HIGH);

            const double um2 = static_cast<double>(u[sm2]);
            const double um1 = static_cast<double>(u[sm1]);
            const double u0 = static_cast<double>(u[s]);
            const double up1 = static_cast<double>(u[sp1]);
            const double up2 = static_cast<double>(u[sp2]);

            const double slope_m1 = detail::minmod(u0 - um1, um1 - um2);
            const double slope_0 = detail::minmod(up1 - u0, u0 - um1);
            const double slope_p1 = detail::minmod(up2 - up1, up1 - u0);

            auto hllFlux = [&](double uL, double uR) noexcept -> double {
              const double fL = flux_fn.flux(uL, axis);
              const double fR = flux_fn.flux(uR, axis);
              const double a = std::max(flux_fn.maxWaveSpeed(uL, axis),
                                        flux_fn.maxWaveSpeed(uR, axis));
              return 0.5 * (fL + fR) - 0.5 * a * (uR - uL);
            };

            const double f_plus = hllFlux(u0 + 0.5 * slope_0, up1 - 0.5 * slope_p1);
            const double f_minus = hllFlux(um1 + 0.5 * slope_m1, u0 - 0.5 * slope_0);
            rhs -= (f_plus - f_minus) / l.spacing(axis);
          }
          du[s] = rhs;
        });
  }

 private:
  FluxFn flux_fn_;
};

}  // namespace kosmic::stdlib::laws
