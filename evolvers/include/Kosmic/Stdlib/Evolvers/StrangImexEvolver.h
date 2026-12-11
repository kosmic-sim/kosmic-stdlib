#pragma once

#include <Kosmic/Configuration/Traversal.h>
#include <Kosmic/Lattice/StorageLattice.h>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <tuple>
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

namespace kosmic::stdlib::evolvers {

struct StrangImexConfig {
  /// RMS residual stopping tolerance for each implicit midpoint half-step.
  double tolerance = 1.0e-12;

  /// Maximum Newton/fixed-point iterations per implicit half-step.
  std::size_t max_iterations = 24;

  /// Damping factor in (0, 1] for diagonal Newton updates (1.0 = full Newton).
  double damping = 1.0;

  /// Relative finite-difference step for matrix-free diagonal Jacobian fallback.
  double fd_epsilon = 1.0e-7;
};

struct StrangImexStepStats {
  std::size_t first_half_iters = 0;
  std::size_t second_half_iters = 0;
  double max_residual = 0.0;
  bool converged = false;
};

namespace detail {

template <typename Config, typename... Items>
auto cloneWriteTuple(const Config& config, core::law::WriteSet<Items...>) {
  return std::make_tuple(
      config.template field<typename Items::sector, typename Items::field>().clone()...);
}


template <typename Step, typename Context, typename Config>
concept HasStepMethod = requires(Step& step, const Context& ctx, Config& cfg, double dt) {
  step.step(ctx, cfg, dt);
};

template <typename Law, typename Context, typename Config, typename Tuple>
concept HasDiagonalJacobian =
    requires(const Law& law, const Context& ctx, const Config& cfg, double t, Tuple& jac) {
      law.evaluateDiagonalJacobian(ctx, cfg, t, jac);
    };

template <typename WriteSetType>
struct WriteSetList;

template <typename... Items>
struct WriteSetList<core::law::WriteSet<Items...>> {
  static constexpr std::size_t size = sizeof...(Items);

  template <std::size_t I>
  using item = std::tuple_element_t<I, std::tuple<Items...>>;
};

template <typename WriteItem, typename Context, typename Config, typename Storage>
void copyFieldToStorage(const Context& ctx, const Config& config, Storage& dst) {
  const auto& l = config.lattice();
  const auto& src = config.template field<typename WriteItem::sector, typename WriteItem::field>();
  using Index = typename std::remove_cvref_t<decltype(src)>::index;
  constexpr core::lattice::LatticePlacement kPlacement = std::remove_cvref_t<decltype(src)>::field::placement;

  kosmic::stdlib::detail::forEachPhysicalElement<kPlacement>(
      ctx.backend(), l, KOSMIC_LAMBDA(Index s) { dst(s) = src(s); });
}

template <typename WriteItem, typename Context, typename Config, typename Storage>
void copyStorageToField(const Context& ctx, const Storage& src, Config& config) {
  const auto& l = config.lattice();
  const auto& dst = config.template field<typename WriteItem::sector, typename WriteItem::field>();
  using Index = typename std::remove_cvref_t<decltype(dst)>::index;
  constexpr core::lattice::LatticePlacement kPlacement = std::remove_cvref_t<decltype(dst)>::field::placement;

  kosmic::stdlib::detail::forEachPhysicalElement<kPlacement>(
      ctx.backend(), l, KOSMIC_LAMBDA(Index s) { dst(s) = src(s); });
}

template <typename WriteItem, typename Context, typename Config, typename Storage>
void setMidpointField(const Context& ctx, const Storage& y_old, const Storage& y_cur,
                      Config& config) {
  const auto& l = config.lattice();
  const auto& dst = config.template field<typename WriteItem::sector, typename WriteItem::field>();
  using Index = typename std::remove_cvref_t<decltype(dst)>::index;
  constexpr core::lattice::LatticePlacement kPlacement = std::remove_cvref_t<decltype(dst)>::field::placement;

  kosmic::stdlib::detail::forEachPhysicalElement<kPlacement>(
      ctx.backend(), l, KOSMIC_LAMBDA(Index s) { dst(s) = 0.5 * (y_old(s) + y_cur(s)); });
}

template <typename WriteItem, typename Context, typename Config, typename Storage>
[[nodiscard]] double computeImplicitResidualSqSum(const Context& ctx, const Config& config,
                                                  const Storage& y_old, const Storage& y_cur,
                                                  const Storage& rate, double h,
                                                  double& out_count) {
  const auto& l = config.lattice();
  using Index = typename std::remove_cvref_t<decltype(y_cur)>::index;
  constexpr core::lattice::LatticePlacement kPlacement = std::remove_cvref_t<decltype(y_cur)>::field::placement;

  out_count += kosmic::stdlib::detail::sumOverPhysicalElements<kPlacement>(
      ctx.backend(), l, KOSMIC_LAMBDA(Index) { return 1.0; });

  return kosmic::stdlib::detail::sumOverPhysicalElements<kPlacement>(
      ctx.backend(), l, KOSMIC_LAMBDA(Index s) {
        const double r = static_cast<double>(y_cur(s) - y_old(s) - h * rate(s));
        return r * r;
      });
}

template <typename WriteItem, typename Context, typename Config, typename Storage>
void applyDiagonalNewtonUpdate(const Context& ctx, const Config& config, const Storage& y_old,
                               Storage& y_cur, const Storage& rate, const Storage& diag_jac,
                               double h, double damping) {
  const auto& l = config.lattice();
  using Index = typename std::remove_cvref_t<decltype(y_cur)>::index;
  using Value = typename std::remove_cvref_t<decltype(y_cur)>::valueType;
  constexpr core::lattice::LatticePlacement kPlacement = std::remove_cvref_t<decltype(y_cur)>::field::placement;

  kosmic::stdlib::detail::forEachPhysicalElement<kPlacement>(
      ctx.backend(), l, KOSMIC_LAMBDA(Index s) {
        const double r = static_cast<double>(y_cur(s) - y_old(s) - h * rate(s));
        const double denom = 1.0 - 0.5 * h * static_cast<double>(diag_jac(s));
        const double safe_denom = (std::abs(denom) > 1.0e-12) ? denom : 1.0;
        y_cur(s) = static_cast<Value>(static_cast<double>(y_cur(s)) - damping * (r / safe_denom));
      });
}

}  // namespace detail

/// Core-integrated 2nd-order Strang IMEX (Implicit-Explicit) evolver.
///
/// Splits dy/dt = E(y, t) + I(y, t) on a `FieldConfiguration` as:
///   1. Implicit midpoint half-step on `StiffRateLaw`   (dt / 2)
///   2. Explicit full step on `ExplicitStep`            (dt)
///   3. Implicit midpoint half-step on `StiffRateLaw`   (dt / 2)
///
/// `ExplicitStep` may be either:
///   - A sub-evolver exposing `step(ctx, config, dt)`, OR
///   - A rate law exposing `writes` (`core::law::WriteSet<...>`) and
///     `evaluateRates(ctx, config, eval_time, rates)`, which is advanced with 2nd-order
///     explicit midpoint (RK2).
///
/// `StiffRateLaw` must expose `writes` (`core::law::WriteSet<...>`) and
/// `evaluateRates(ctx, config, eval_time, rates)`, and may optionally expose
/// `evaluateDiagonalJacobian(ctx, config, eval_time, diag_jac)` for analytic Newton steps
/// (otherwise a matrix-free finite-difference diagonal Jacobian is computed automatically).
///
/// Satisfies `kosmic::core::strategy::InPlace<Self, Context>`.
template <typename Config, typename ExplicitStep, typename StiffRateLaw>
class StrangImexEvolver {
 public:
  using input = Config;
  using output = Config;
  using stiff_writes = typename StiffRateLaw::writes;

  static_assert(core::law::IsWriteSet<stiff_writes>::value,
                "StiffRateLaw::writes must be a kosmic::core::law::WriteSet.");

  StrangImexEvolver(ExplicitStep explicit_step, StiffRateLaw stiff_law,
                    StrangImexConfig cfg = {})
      : explicit_step_(std::move(explicit_step)),
        stiff_law_(std::move(stiff_law)),
        cfg_(cfg) {}

  /// Advances fields by `dt` without mutating `config.clock`.
  template <typename Context>
  void step(const Context& ctx, Config& config, double dt) {
    const double t0 = config.clock.t;
    const double half_dt = 0.5 * dt;

    StrangImexStepStats stats{};
    double res1 = 0.0;
    double res2 = 0.0;

    const bool ok1 = implicitMidpointStep(ctx, config, t0, half_dt, stats.first_half_iters, res1);
    advanceExplicit(ctx, config, t0, dt);
    const bool ok2 =
        implicitMidpointStep(ctx, config, t0 + half_dt, half_dt, stats.second_half_iters, res2);

    stats.max_residual = (res1 > res2) ? res1 : res2;
    stats.converged = ok1 && ok2;
    last_stats_ = stats;
  }

  /// `core::strategy::InPlace` entry point: steps by `config.clock.dt` and advances the clock.
  template <typename Context>
  void apply(const Context& ctx, Config& config) {
    const double dt = config.clock.dt;
    step(ctx, config, dt);
    config.clock.t += dt; ++config.clock.step;
  }

  [[nodiscard]] const StrangImexStepStats& lastStats() const noexcept { return last_stats_; }
  [[nodiscard]] const StrangImexConfig& config() const noexcept { return cfg_; }
  void setConfig(StrangImexConfig cfg) noexcept { cfg_ = cfg; }

  [[nodiscard]] ExplicitStep& explicitStep() noexcept { return explicit_step_; }
  [[nodiscard]] const ExplicitStep& explicitStep() const noexcept { return explicit_step_; }
  [[nodiscard]] StiffRateLaw& stiffLaw() noexcept { return stiff_law_; }
  [[nodiscard]] const StiffRateLaw& stiffLaw() const noexcept { return stiff_law_; }

 private:
  template <typename Context>
  void advanceExplicit(const Context& ctx, Config& config, double t0, double dt) {
    if constexpr (detail::HasStepMethod<ExplicitStep, Context, Config>) {
      explicit_step_.step(ctx, config, dt);
    } else {
      using exp_writes = typename ExplicitStep::writes;
      static_assert(core::law::IsWriteSet<exp_writes>::value,
                    "ExplicitStep must provide step(ctx, config, dt) or a WriteSet + evaluateRates.");
      explicitRk2Midpoint<exp_writes>(ctx, config, t0, dt);
    }
  }

  template <typename ExpWrites, typename Context>
  void explicitRk2Midpoint(const Context& ctx, Config& config, double t0, double dt) {
    using List = detail::WriteSetList<ExpWrites>;
    auto y0 = detail::cloneWriteTuple(config, ExpWrites{});
    auto k1 = detail::cloneWriteTuple(config, ExpWrites{});
    auto k2 = detail::cloneWriteTuple(config, ExpWrites{});

    explicit_step_.evaluateRates(ctx, config, t0, k1);

    // Stage 1: y_mid = y0 + (dt / 2) * k1 written into config.
    [&]<std::size_t... Is>(std::index_sequence<Is...>) {
      (
          [&] {
            using Item = typename List::template item<Is>;
            const auto& l = config.lattice();
            const auto& dst = config.template field<typename Item::sector, typename Item::field>();
            const auto& y0_i = std::get<Is>(y0);
            const auto& k1_i = std::get<Is>(k1);
            using Index = typename std::remove_cvref_t<decltype(dst)>::index;
            constexpr core::lattice::LatticePlacement kPlacement = std::remove_cvref_t<decltype(dst)>::field::placement;
            kosmic::stdlib::detail::forEachPhysicalElement<kPlacement>(
                ctx.backend(), l, KOSMIC_LAMBDA(Index s) {
                  dst(s) = y0_i(s) + 0.5 * dt * k1_i(s);
                });
          }(),
          ...);
    }(std::make_index_sequence<List::size>{});

    explicit_step_.evaluateRates(ctx, config, t0 + 0.5 * dt, k2);

    // Final update: y_next = y0 + dt * k2.
    [&]<std::size_t... Is>(std::index_sequence<Is...>) {
      (
          [&] {
            using Item = typename List::template item<Is>;
            const auto& l = config.lattice();
            const auto& dst = config.template field<typename Item::sector, typename Item::field>();
            const auto& y0_i = std::get<Is>(y0);
            const auto& k2_i = std::get<Is>(k2);
            using Index = typename std::remove_cvref_t<decltype(dst)>::index;
            constexpr core::lattice::LatticePlacement kPlacement = std::remove_cvref_t<decltype(dst)>::field::placement;
            kosmic::stdlib::detail::forEachPhysicalElement<kPlacement>(
                ctx.backend(), l, KOSMIC_LAMBDA(Index s) {
                  dst(s) = y0_i(s) + dt * k2_i(s);
                });
          }(),
          ...);
    }(std::make_index_sequence<List::size>{});
  }

  template <typename Context>
  bool implicitMidpointStep(const Context& ctx, Config& config, double t_start, double h,
                            std::size_t& out_iters, double& out_residual) {
    using List = detail::WriteSetList<stiff_writes>;
    constexpr std::size_t kNumFields = List::size;

    auto y_old = detail::cloneWriteTuple(config, stiff_writes{});
    auto y_cur = detail::cloneWriteTuple(config, stiff_writes{});
    auto rate0 = detail::cloneWriteTuple(config, stiff_writes{});
    auto diag_jac = detail::cloneWriteTuple(config, stiff_writes{});

    const double t_mid = t_start + 0.5 * h;
    bool converged = false;
    out_iters = 0;
    out_residual = 0.0;

    for (std::size_t iter = 0; iter < cfg_.max_iterations; ++iter) {
      // Load midpoint y_mid = 0.5 * (y_old + y_cur) into config.
      [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        (detail::setMidpointField<typename List::template item<Is>>(
             ctx, std::get<Is>(y_old), std::get<Is>(y_cur), config),
         ...);
      }(std::make_index_sequence<kNumFields>{});

      stiff_law_.evaluateRates(ctx, config, t_mid, rate0);

      double sq_sum = 0.0;
      double total_count = 0.0;
      [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        ((sq_sum += detail::computeImplicitResidualSqSum<typename List::template item<Is>>(
              ctx, config, std::get<Is>(y_old), std::get<Is>(y_cur), std::get<Is>(rate0), h,
              total_count)),
         ...);
      }(std::make_index_sequence<kNumFields>{});

      out_residual = (total_count > 0.0) ? std::sqrt(sq_sum / total_count) : 0.0;
      if (out_residual <= cfg_.tolerance) {
        converged = true;
        break;
      }

      if constexpr (detail::HasDiagonalJacobian<StiffRateLaw, Context, Config,
                                                decltype(diag_jac)>) {
        stiff_law_.evaluateDiagonalJacobian(ctx, config, t_mid, diag_jac);
      } else {
        auto rate_eps = detail::cloneWriteTuple(config, stiff_writes{});
        const double fd_eps = cfg_.fd_epsilon;
        [&]<std::size_t... Is>(std::index_sequence<Is...>) {
          (
              [&] {
                using Item = typename List::template item<Is>;
                const auto& l = config.lattice();
                const auto& f_mid =
                    config.template field<typename Item::sector, typename Item::field>();
                const auto& y_old_i = std::get<Is>(y_old);
                const auto& y_cur_i = std::get<Is>(y_cur);
                const auto& r0_i = std::get<Is>(rate0);
                auto& jac_i = std::get<Is>(diag_jac);
                using Index = typename std::remove_cvref_t<decltype(f_mid)>::index;
                using Value = typename std::remove_cvref_t<decltype(f_mid)>::valueType;
                constexpr core::lattice::LatticePlacement kPlacement =
                    std::remove_cvref_t<decltype(f_mid)>::field::placement;

                // Perturb field Is by eps = fd_eps * max(1, |y_mid|).
                kosmic::stdlib::detail::forEachPhysicalElement<kPlacement>(
                    ctx.backend(), l, KOSMIC_LAMBDA(Index s) {
                      const double ym = 0.5 * static_cast<double>(y_old_i(s) + y_cur_i(s));
                      const double eps = fd_eps * (std::abs(ym) > 1.0 ? std::abs(ym) : 1.0);
                      f_mid(s) = static_cast<Value>(ym + eps);
                    });

                stiff_law_.evaluateRates(ctx, config, t_mid, rate_eps);
                const auto& re_i = std::get<Is>(rate_eps);

                kosmic::stdlib::detail::forEachPhysicalElement<kPlacement>(
                    ctx.backend(), l, KOSMIC_LAMBDA(Index s) {
                      const double ym = 0.5 * static_cast<double>(y_old_i(s) + y_cur_i(s));
                      const double eps = fd_eps * (std::abs(ym) > 1.0 ? std::abs(ym) : 1.0);
                      jac_i(s) = static_cast<Value>(
                          (static_cast<double>(re_i(s)) - static_cast<double>(r0_i(s))) / eps);
                      f_mid(s) = static_cast<Value>(ym);
                    });
              }(),
              ...);
        }(std::make_index_sequence<kNumFields>{});
      }

      [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        (detail::applyDiagonalNewtonUpdate<typename List::template item<Is>>(
             ctx, config, std::get<Is>(y_old), std::get<Is>(y_cur), std::get<Is>(rate0),
             std::get<Is>(diag_jac), h, cfg_.damping),
         ...);
      }(std::make_index_sequence<kNumFields>{});

      out_iters = iter + 1;
    }

    // Write converged y_cur back into config.
    [&]<std::size_t... Is>(std::index_sequence<Is...>) {
      (detail::copyStorageToField<typename List::template item<Is>>(ctx, std::get<Is>(y_cur),
                                                                    config),
       ...);
    }(std::make_index_sequence<kNumFields>{});

    return converged;
  }

  ExplicitStep explicit_step_;
  StiffRateLaw stiff_law_;
  StrangImexConfig cfg_{};
  StrangImexStepStats last_stats_{};
};

}  // namespace kosmic::stdlib::evolvers
