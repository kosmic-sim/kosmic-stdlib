#pragma once

#include <Kosmic/Lattice/Index.h>
#include <Kosmic/Configuration/Traversal.h>
#include <Kosmic/Lattice/StorageLattice.h>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <type_traits>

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

struct TopologicalWindingResult {
  double time = 0.0;
  std::size_t step_count = 0;

  /// Total number of plaquettes pierced by a nonzero winding (|n| > 0).
  std::size_t pierced_plaquettes = 0;

  /// Pierced plaquette counts grouped by normal axis (0: yz-plane, 1: zx-plane, 2: xy-plane).
  std::array<std::size_t, 3> pierced_by_normal{0, 0, 0};

  /// Net signed winding flux across each periodic plane (identically 0 on a periodic 3-torus).
  std::array<std::int64_t, 3> net_signed_flux{0, 0, 0};

  /// Raw lattice-aligned string length sum(|n_{mu nu}| * h_perp).
  double manhattan_string_length = 0.0;

  /// Isotropically corrected Euclidean string length estimate ((2/3) * manhattan_string_length).
  double string_length = 0.0;

  /// String length per unit comoving volume (string_length / V).
  double string_length_density = 0.0;
};

namespace detail {

[[nodiscard]] inline double wrapAnglePi(double delta) noexcept {
  constexpr double kTwoPi = 2.0 * std::numbers::pi;
  delta = std::remainder(delta, kTwoPi);
  if (delta <= -std::numbers::pi) delta += kTwoPi;
  if (delta > std::numbers::pi) delta -= kTwoPi;
  return delta;
}

template <typename T>
struct IsStdComplex : std::false_type {};
template <typename T>
struct IsStdComplex<std::complex<T>> : std::true_type {};

}  // namespace detail

/// Core-integrated 3D U(1) plaquette winding & cosmic-string length diagnostic mapping.
///
/// Supports either:
///   - A complex scalar field `Field` with `value_type = std::complex<double>`
///     (pass `ImSector = ReSector, ImField = ReField`), OR
///   - Two real scalar fields `(ReSector, ReField)` and `(ImSector, ImField)` representing
///     Re(phi) and Im(phi).
///
/// Computes the integer winding number n_{mu nu} on every elementary plaquette via
/// `UniformLattice::neighbour` and `sumOverOwnedElements`, satisfying
/// `kosmic::core::strategy::Mapping<Self, Context>`.
template <typename Config, typename ReSector, typename ReField,
          typename ImSector = ReSector, typename ImField = ReField>
class TopologicalWindingMapping {
 public:
  using input = Config;
  using output = TopologicalWindingResult;

  using reads = std::conditional_t<
      std::is_same_v<ReSector, ImSector> && std::is_same_v<ReField, ImField>,
      core::law::ReadSet<core::law::Reads<ReSector, ReField, core::law::Box<1>>>,
      core::law::ReadSet<core::law::Reads<ReSector, ReField, core::law::Box<1>>,
                         core::law::Reads<ImSector, ImField, core::law::Box<1>>>>;

  /// Optional Manhattan-to-Euclidean isotropic length correction factor (default: 2/3).
  explicit TopologicalWindingMapping(double isotropic_factor = 2.0 / 3.0) noexcept
      : isotropic_factor_(isotropic_factor) {}

  template <typename Context>
  [[nodiscard]] TopologicalWindingResult apply(const Context& ctx, const Config& config) const {
    const auto& l = config.lattice();
    static_assert(std::remove_cvref_t<decltype(l)>::dimension == 3,
                  "TopologicalWindingMapping requires a 3D UniformLattice.");

    const auto& re_field = config.template field<ReSector, ReField>();
    const auto& im_field = config.template field<ImSector, ImField>();

    using Index = typename std::remove_cvref_t<decltype(re_field)>::index;
    using ReValue = typename std::remove_cvref_t<decltype(re_field)>::valueType;
    constexpr core::lattice::LatticePlacement kPlacement = std::remove_cvref_t<decltype(re_field)>::field::placement;
    constexpr bool kSingleComplex =
        std::is_same_v<ReSector, ImSector> && std::is_same_v<ReField, ImField> &&
        detail::IsStdComplex<ReValue>::value;

    auto phaseAt = [re_field, im_field](Index s) noexcept -> double {
      if constexpr (kSingleComplex) {
        const auto z = re_field(s);
        return std::atan2(static_cast<double>(z.imag()), static_cast<double>(z.real()));
      } else {
        return std::atan2(static_cast<double>(im_field(s)), static_cast<double>(re_field(s)));
      }
    };

    // Plane definitions: (axis_a, axis_b, normal_axis).
    constexpr std::array<std::array<std::size_t, 3>, 3> kPlanes{{
        {1, 2, 0},  // yz-plane, normal x
        {2, 0, 1},  // zx-plane, normal y
        {0, 1, 2},  // xy-plane, normal z
    }};

    const auto ext = l.extents();
    const double volume = (static_cast<double>(ext[0]) * l.spacing(0)) *
                          (static_cast<double>(ext[1]) * l.spacing(1)) *
                          (static_cast<double>(ext[2]) * l.spacing(2));

    TopologicalWindingResult res{};
    res.time = config.clock.t;
    res.step_count = config.clock.step;

    constexpr double kInvTwoPi = 1.0 / (2.0 * std::numbers::pi);

    for (std::size_t p = 0; p < 3; ++p) {
      const std::size_t ax_a = kPlanes[p][0];
      const std::size_t ax_b = kPlanes[p][1];
      const std::size_t ax_n = kPlanes[p][2];

      const double abs_sum = kosmic::stdlib::detail::sumOverPhysicalElements<kPlacement>(
          ctx.backend(), l, KOSMIC_LAMBDA(Index s) {
            const Index sa = l.neighbour(s, ax_a, core::lattice::Side::UPPER);
            const Index sb = l.neighbour(s, ax_b, core::lattice::Side::UPPER);
            const Index sab = l.neighbour(sa, ax_b, core::lattice::Side::UPPER);

            const double t0 = phaseAt(s);
            const double ta = phaseAt(sa);
            const double tb = phaseAt(sb);
            const double tab = phaseAt(sab);

            const double loop = detail::wrapAnglePi(ta - t0) + detail::wrapAnglePi(tab - ta) +
                                detail::wrapAnglePi(tb - tab) + detail::wrapAnglePi(t0 - tb);
            const double winding = std::round(loop * kInvTwoPi);
            return std::abs(winding);
          });

      const double signed_sum = kosmic::stdlib::detail::sumOverPhysicalElements<kPlacement>(
          ctx.backend(), l, KOSMIC_LAMBDA(Index s) {
            const Index sa = l.neighbour(s, ax_a, core::lattice::Side::UPPER);
            const Index sb = l.neighbour(s, ax_b, core::lattice::Side::UPPER);
            const Index sab = l.neighbour(sa, ax_b, core::lattice::Side::UPPER);

            const double t0 = phaseAt(s);
            const double ta = phaseAt(sa);
            const double tb = phaseAt(sb);
            const double tab = phaseAt(sab);

            const double loop = detail::wrapAnglePi(ta - t0) + detail::wrapAnglePi(tab - ta) +
                                detail::wrapAnglePi(tb - tab) + detail::wrapAnglePi(t0 - tb);
            return std::round(loop * kInvTwoPi);
          });

      const auto count = static_cast<std::size_t>(std::llround(abs_sum));
      res.pierced_by_normal[ax_n] = count;
      res.pierced_plaquettes += count;
      res.net_signed_flux[ax_n] = static_cast<std::int64_t>(std::llround(signed_sum));
      res.manhattan_string_length += static_cast<double>(count) * l.spacing(ax_n);
    }

    res.string_length = isotropic_factor_ * res.manhattan_string_length;
    res.string_length_density = (volume > 0.0) ? (res.string_length / volume) : 0.0;
    return res;
  }

  [[nodiscard]] double isotropicFactor() const noexcept { return isotropic_factor_; }
  void setIsotropicFactor(double factor) noexcept { isotropic_factor_ = factor; }

 private:
  double isotropic_factor_ = 2.0 / 3.0;
};

}  // namespace kosmic::stdlib::diagnostics
