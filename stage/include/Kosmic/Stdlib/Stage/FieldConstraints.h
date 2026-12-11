#pragma once

#include <Kosmic/Configuration/Traversal.h>
#include <Kosmic/Lattice/StorageLattice.h>
#include <cmath>
#include <cstddef>
#include <string_view>
#include <type_traits>
#include <utility>

#include "Kosmic/Configuration/FieldConfiguration.h"
#include "Kosmic/Law/DynamicalLaw.h"
#include "Kosmic/Stage/Constraint.h"
#include "Kosmic/Stage/StageLimit.h"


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

namespace kosmic::stdlib::stage {

/// Core-integrated stage constraint returning the count of non-finite (NaN/Inf) entries in a field.
/// Satisfies `kosmic::core::stage::Constraint<Self, Config, Context>`.
template <typename Sector, typename Field>
class FiniteFieldConstraint {
 public:
  using reads = core::law::ReadSet<core::law::Reads<Sector, Field, core::law::Point>>;
  static constexpr std::string_view name = "non_finite_field_count";

  template <typename Context, typename Config>
  [[nodiscard]] double evaluate(const Context& ctx, const Config& config) const {
    const auto& l = config.lattice();
    const auto& f = config.template field<Sector, Field>();
    using Index = typename std::remove_cvref_t<decltype(f)>::index;
    constexpr core::lattice::LatticePlacement kP = std::remove_cvref_t<decltype(f)>::field::placement;

    return kosmic::stdlib::detail::sumOverPhysicalElements<kP>(
        ctx.backend(), l, KOSMIC_LAMBDA(Index s) {
          return std::isfinite(static_cast<double>(f(s))) ? 0.0 : 1.0;
        });
  }
};

/// Core-integrated stage constraint returning the RMS unitarity error of a Lie-group link field
/// (`value_type` exposing `.unitarityError()`, e.g. `math::U1` or `math::SU2`).
/// Satisfies `kosmic::core::stage::Constraint<Self, Config, Context>`.
template <typename Sector, typename LinkField>
class LinkUnitarityConstraint {
 public:
  using reads = core::law::ReadSet<core::law::Reads<Sector, LinkField, core::law::Point>>;
  static constexpr std::string_view name = "link_unitarity_rms_error";

  template <typename Context, typename Config>
  [[nodiscard]] double evaluate(const Context& ctx, const Config& config) const {
    const auto& l = config.lattice();
    const auto& u = config.template field<Sector, LinkField>();
    using Index = typename std::remove_cvref_t<decltype(u)>::index;
    constexpr core::lattice::LatticePlacement kP = std::remove_cvref_t<decltype(u)>::field::placement;

    const double total = kosmic::stdlib::detail::sumOverPhysicalElements<kP>(
        ctx.backend(), l, KOSMIC_LAMBDA(Index) { return 1.0; });
    if (total <= 0.0) return 0.0;

    const double sq = kosmic::stdlib::detail::sumOverPhysicalElements<kP>(
        ctx.backend(), l, KOSMIC_LAMBDA(Index s) {
          const double e = u(s).unitarityError();
          return e * e;
        });
    return std::sqrt(sq / total);
  }
};

/// Core-integrated stage limit wrapping any user predicate `bool(const Config&)`.
/// Satisfies `kosmic::core::stage::StageLimit<Self, Config>`.
template <typename Predicate>
class PredicateStageLimit {
 public:
  explicit PredicateStageLimit(Predicate pred) : pred_(std::move(pred)) {}

  template <typename Config>
  [[nodiscard]] bool reached(const Config& config) const {
    return static_cast<bool>(pred_(config));
  }

 private:
  Predicate pred_;
};

}  // namespace kosmic::stdlib::stage
