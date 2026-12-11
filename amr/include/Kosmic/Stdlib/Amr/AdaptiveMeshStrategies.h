#pragma once

#include <Kosmic/Configuration/Traversal.h>
#include <Kosmic/Lattice/StorageLattice.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <type_traits>
#include <utility>
#include <vector>

#include "Kosmic/Configuration/FieldConfiguration.h"
#include "Kosmic/Law/DynamicalLaw.h"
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

namespace kosmic::stdlib::amr {

/// Axis-aligned 3D patch bounding box in lattice index coordinates [lo, hi).
struct PatchBox3D {
  std::array<std::size_t, 3> lo{0, 0, 0};
  std::array<std::size_t, 3> hi{0, 0, 0};
  std::size_t level = 0;

  [[nodiscard]] std::size_t cellCount() const noexcept {
    return (hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2]);
  }
};

struct RefinementTagReport {
  double time = 0.0;
  std::size_t step_count = 0;
  std::size_t tagged_cells = 0;
  double tagged_fraction = 0.0;
  double max_indicator = 0.0;
  std::vector<PatchBox3D> proposed_patches;
};

/// Core-integrated AMR gradient-refinement indicator mapping:
/// flags cells where |grad phi| * h > threshold and clusters them into a bounding PatchBox3D.
/// Satisfies `kosmic::core::strategy::Mapping<Self, Context>`.
template <typename Config, typename Sector, typename Field>
class GradientRefinementIndicatorMapping {
 public:
  using input = Config;
  using output = RefinementTagReport;
  using reads = core::law::ReadSet<core::law::Reads<Sector, Field, core::law::Star<1>>>;

  explicit GradientRefinementIndicatorMapping(double threshold = 0.25,
                                              std::size_t buffer_cells = 1) noexcept
      : threshold_(threshold), buffer_cells_(buffer_cells) {}

  template <typename Context>
  [[nodiscard]] RefinementTagReport apply(const Context& ctx, const Config& config) const {
    const auto& l = config.lattice();
    static_assert(std::remove_cvref_t<decltype(l)>::dimension == 3,
                  "GradientRefinementIndicatorMapping requires a 3D UniformLattice.");

    const auto& f = config.template field<Sector, Field>();
    using Index = typename std::remove_cvref_t<decltype(f)>::index;
    constexpr core::lattice::LatticePlacement kP = std::remove_cvref_t<decltype(f)>::field::placement;

    const auto ext = l.extents();
    const std::size_t n_tot = ext[0] * ext[1] * ext[2];
    std::vector<double> indicator(n_tot, 0.0);
    double* ind_ptr = indicator.data();

    kosmic::stdlib::detail::forEachPhysicalElement<kP>(
        ctx.backend(), l, KOSMIC_LAMBDA(Index s) {
          const double gx = static_cast<double>(operators::CentralDiff::apply(l, f, s, 0)) * l.spacing(0);
          const double gy = static_cast<double>(operators::CentralDiff::apply(l, f, s, 1)) * l.spacing(1);
          const double gz = static_cast<double>(operators::CentralDiff::apply(l, f, s, 2)) * l.spacing(2);
          ind_ptr[s.value] = std::sqrt(gx * gx + gy * gy + gz * gz);
        });

    RefinementTagReport report{};
    report.time = config.clock.t;
    report.step_count = config.clock.step;

    std::array<std::size_t, 3> lo = ext;
    std::array<std::size_t, 3> hi = {0, 0, 0};

    for (std::size_t s = 0; s < n_tot; ++s) {
      report.max_indicator = std::max(report.max_indicator, indicator[s]);
      if (indicator[s] > threshold_) {
        ++report.tagged_cells;
        const auto c = l.multi(Index{s});
        for (std::size_t d = 0; d < 3; ++d) {
          lo[d] = std::min(lo[d], c[d]);
          hi[d] = std::max(hi[d], c[d] + 1);
        }
      }
    }

    report.tagged_fraction =
        (n_tot > 0) ? (static_cast<double>(report.tagged_cells) / static_cast<double>(n_tot)) : 0.0;

    if (report.tagged_cells > 0) {
      PatchBox3D box{};
      box.level = 1;
      for (std::size_t d = 0; d < 3; ++d) {
        box.lo[d] = (lo[d] > buffer_cells_) ? (lo[d] - buffer_cells_) : 0;
        box.hi[d] = std::min(ext[d], hi[d] + buffer_cells_);
      }
      report.proposed_patches.push_back(box);
    }

    return report;
  }

 private:
  double threshold_ = 0.25;
  std::size_t buffer_cells_ = 1;
};

/// Core-integrated conditional strategy combinator: runs `InnerStrategy` only when `Predicate(ctx, cfg)` is true.
/// Satisfies `kosmic::core::strategy::InPlace<Self, Context>`.
template <typename Config, typename Predicate, typename InnerStrategy>
class ConditionalStrategy {
 public:
  using input = Config;
  using output = Config;

  ConditionalStrategy(Predicate pred, InnerStrategy inner)
      : pred_(std::move(pred)), inner_(std::move(inner)) {}

  template <typename Context>
  void apply(const Context& ctx, Config& config) {
    if (pred_(ctx, config)) {
      inner_.apply(ctx, config);
    }
  }

 private:
  Predicate pred_;
  InnerStrategy inner_;
};

/// Core-integrated periodic strategy combinator: runs `InnerStrategy` every `stride` clock steps.
/// Satisfies `kosmic::core::strategy::InPlace<Self, Context>`.
template <typename Config, typename InnerStrategy>
class PeriodicStrategy {
 public:
  using input = Config;
  using output = Config;

  PeriodicStrategy(std::size_t stride, InnerStrategy inner)
      : stride_(stride > 0 ? stride : 1), inner_(std::move(inner)) {}

  template <typename Context>
  void apply(const Context& ctx, Config& config) {
    if (config.clock.step % stride_ == 0) {
      inner_.apply(ctx, config);
    }
  }

 private:
  std::size_t stride_ = 1;
  InnerStrategy inner_;
};

/// Core-integrated adaptive subcycling strategy: executes `substeps` sub-steps of `SubEvolver`
/// at `dt / substeps` whenever `substeps > 1`, preserving `config.clock`.
/// Satisfies `kosmic::core::strategy::InPlace<Self, Context>`.
template <typename Config, typename SubEvolver, typename SubstepPolicy>
class AdaptiveSubcycleStrategy {
 public:
  using input = Config;
  using output = Config;

  AdaptiveSubcycleStrategy(SubEvolver evolver, SubstepPolicy policy)
      : evolver_(std::move(evolver)), policy_(std::move(policy)) {}

  template <typename Context>
  void apply(const Context& ctx, Config& config) {
    const std::size_t n = std::max<std::size_t>(1, policy_(ctx, config));
    const double dt = config.clock.dt;
    const double sub_dt = dt / static_cast<double>(n);
    for (std::size_t i = 0; i < n; ++i) {
      evolver_.step(ctx, config, sub_dt);
    }
    config.clock.t += dt; ++config.clock.step;
    last_substeps_ = n;
  }

  [[nodiscard]] std::size_t lastSubsteps() const noexcept { return last_substeps_; }

 private:
  SubEvolver evolver_;
  SubstepPolicy policy_;
  std::size_t last_substeps_ = 1;
};

}  // namespace kosmic::stdlib::amr
