#pragma once

#include <cmath>
#include <cstddef>
#include <tuple>
#include <type_traits>
#include <utility>

#include "Kosmic/Configuration/FieldConfiguration.h"
#include "Kosmic/Law/DynamicalLaw.h"
#include "Kosmic/Strategy/Strategy.h"

namespace kosmic::stdlib::evolvers {

struct ImplicitMidpointConfig {
  double tolerance = 1.0e-12;
  std::size_t max_iterations = 32;
  double relaxation = 1.0;
};

/// Core-integrated 2nd-order A-stable symplectic Implicit Midpoint (Gauss-Legendre 1-stage)
/// evolver for any `RateLaw` exposing `writes` (`WriteSet<...>`) and `evaluateRates(ctx, cfg, t, rates)`.
/// Satisfies `kosmic::core::strategy::InPlace<Self, Context>`.
template <typename Config, typename RateLaw>
class ImplicitMidpointEvolver {
 public:
  using input = Config;
  using output = Config;
  using writes = typename RateLaw::writes;

  static_assert(core::law::IsWriteSet<writes>,
                "RateLaw::writes must be a kosmic::core::law::WriteSet.");

  explicit ImplicitMidpointEvolver(RateLaw law, ImplicitMidpointConfig cfg = {})
      : law_(std::move(law)), cfg_(cfg) {}

  template <typename Context>
  void step(const Context& ctx, Config& config, double dt) {
    stepImpl(ctx, config, dt, writes{});
  }

  template <typename Context>
  void apply(const Context& ctx, Config& config) {
    const double dt = config.clock.dt();
    step(ctx, config, dt);
    config.clock.advance(dt);
  }

  [[nodiscard]] std::size_t lastIterations() const noexcept { return last_iters_; }
  [[nodiscard]] double lastResidual() const noexcept { return last_residual_; }
  [[nodiscard]] bool converged() const noexcept { return converged_; }

 private:
  template <typename Context, typename... WriteItems>
  void stepImpl(const Context& ctx, Config& config, double dt,
                core::law::WriteSet<WriteItems...>) {
    constexpr std::size_t kN = sizeof...(WriteItems);
    auto y0 = config.template cloneFields<writes>();
    auto y_cur = config.template cloneFields<writes>();
    auto rates = config.template cloneFields<writes>();

    const double t_mid = config.clock.time + 0.5 * dt;
    converged_ = false;
    last_iters_ = 0;
    last_residual_ = 0.0;

    for (std::size_t iter = 0; iter < cfg_.max_iterations; ++iter) {
      [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        (
            [&] {
              using Item = std::tuple_element_t<Is, std::tuple<WriteItems...>>;
              const auto& l = config.lattice();
              auto& dst = config.template field<typename Item::sector, typename Item::field>();
              const auto& y0_i = std::get<Is>(y0);
              const auto& yc_i = std::get<Is>(y_cur);
              using Index = typename std::remove_cvref_t<decltype(dst)>::index;
              constexpr core::Placement kP = std::remove_cvref_t<decltype(dst)>::placement;
              core::configuration::forEachOwnedElement<kP>(
                  ctx.backend(), l, KOSMIC_LAMBDA(Index s) { dst[s] = 0.5 * (y0_i[s] + yc_i[s]); });
            }(),
            ...);
      }(std::make_index_sequence<kN>{});

      law_.evaluateRates(ctx, config, t_mid, rates);

      double sq_sum = 0.0;
      double total_count = 0.0;
      const double omega = cfg_.relaxation;
      [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        (
            [&] {
              const auto& l = config.lattice();
              const auto& y0_i = std::get<Is>(y0);
              auto& yc_i = std::get<Is>(y_cur);
              const auto& r_i = std::get<Is>(rates);
              using Index = typename std::remove_cvref_t<decltype(yc_i)>::index;
              constexpr core::Placement kP = std::remove_cvref_t<decltype(yc_i)>::placement;

              total_count += core::configuration::sumOverOwnedElements<kP>(
                  ctx.backend(), l, KOSMIC_LAMBDA(Index) { return 1.0; });
              sq_sum += core::configuration::sumOverOwnedElements<kP>(
                  ctx.backend(), l, KOSMIC_LAMBDA(Index s) {
                    const double diff = static_cast<double>(y0_i[s] + dt * r_i[s] - yc_i[s]);
                    return diff * diff;
                  });
              core::configuration::forEachOwnedElement<kP>(
                  ctx.backend(), l, KOSMIC_LAMBDA(Index s) {
                    yc_i[s] = yc_i[s] + omega * (y0_i[s] + dt * r_i[s] - yc_i[s]);
                  });
            }(),
            ...);
      }(std::make_index_sequence<kN>{});

      last_iters_ = iter + 1;
      last_residual_ = (total_count > 0.0) ? std::sqrt(sq_sum / total_count) : 0.0;
      if (last_residual_ <= cfg_.tolerance) {
        converged_ = true;
        break;
      }
    }

    [&]<std::size_t... Is>(std::index_sequence<Is...>) {
      (
          [&] {
            using Item = std::tuple_element_t<Is, std::tuple<WriteItems...>>;
            const auto& l = config.lattice();
            auto& dst = config.template field<typename Item::sector, typename Item::field>();
            const auto& yc_i = std::get<Is>(y_cur);
            using Index = typename std::remove_cvref_t<decltype(dst)>::index;
            constexpr core::Placement kP = std::remove_cvref_t<decltype(dst)>::placement;
            core::configuration::forEachOwnedElement<kP>(
                ctx.backend(), l, KOSMIC_LAMBDA(Index s) { dst[s] = yc_i[s]; });
          }(),
          ...);
    }(std::make_index_sequence<kN>{});
  }

  RateLaw law_;
  ImplicitMidpointConfig cfg_{};
  std::size_t last_iters_ = 0;
  double last_residual_ = 0.0;
  bool converged_ = false;
};

}  // namespace kosmic::stdlib::evolvers
