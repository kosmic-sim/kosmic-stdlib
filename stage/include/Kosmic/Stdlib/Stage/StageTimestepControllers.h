#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <tuple>
#include <type_traits>
#include <utility>

#include "Kosmic/Stage/TimeStepController.h"

namespace kosmic::stdlib::stage {

/// Core-integrated CFL timestep controller: sets dt = cfl * min_axis(h_axis) / (max_speed * sqrt(D)).
/// Satisfies `kosmic::core::stage::TimestepController<Self, Config, Context>`.
class CflTimestepController {
 public:
  explicit CflTimestepController(double cfl = 0.25, double max_wave_speed = 1.0,
                                 double min_dt = 1.0e-12, double max_dt = 1.0) noexcept
      : cfl_(cfl), max_speed_(max_wave_speed), min_dt_(min_dt), max_dt_(max_dt) {}

  template <typename Context, typename Config>
  void update(const Context& /*ctx*/, Config& config) const noexcept {
    const auto& l = config.lattice();
    constexpr std::size_t D = std::remove_cvref_t<decltype(l)>::dimension;
    double h_min = std::numeric_limits<double>::infinity();
    for (std::size_t axis = 0; axis < D; ++axis) {
      h_min = std::min(h_min, l.spacing(axis));
    }
    const double dt_cfl = cfl_ * h_min / (std::max(max_speed_, 1.0e-30) * std::sqrt(double(D)));
    config.clock.setDt(std::clamp(dt_cfl, min_dt_, max_dt_));
  }

 private:
  double cfl_ = 0.25;
  double max_speed_ = 1.0;
  double min_dt_ = 1.0e-12;
  double max_dt_ = 1.0;
};

/// Core-integrated Hubble-time timestep controller: enforces dt <= fraction / max(|H|, H_floor).
/// Satisfies `kosmic::core::stage::TimestepController<Self, Config, Context>`.
template <typename HubbleFn>
class HubbleTimestepController {
 public:
  explicit HubbleTimestepController(HubbleFn hubble_fn, double hubble_fraction = 0.05,
                                    double min_dt = 1.0e-12, double max_dt = 1.0)
      : hubble_fn_(std::move(hubble_fn)),
        fraction_(hubble_fraction),
        min_dt_(min_dt),
        max_dt_(max_dt) {}

  template <typename Context, typename Config>
  void update(const Context& ctx, Config& config) const {
    const double h = std::abs(static_cast<double>(hubble_fn_(ctx, config)));
    const double dt_h = (h > 1.0e-30) ? (fraction_ / h) : max_dt_;
    config.clock.setDt(std::clamp(dt_h, min_dt_, max_dt_));
  }

 private:
  HubbleFn hubble_fn_;
  double fraction_ = 0.05;
  double min_dt_ = 1.0e-12;
  double max_dt_ = 1.0;
};

/// Composes multiple `TimestepController`s and sets `config.clock.dt()` to the minimum proposed dt.
/// Satisfies `kosmic::core::stage::TimestepController<Self, Config, Context>`.
template <typename... Controllers>
class MinTimestepController {
 public:
  explicit MinTimestepController(Controllers... ctrls) : ctrls_(std::move(ctrls)...) {}

  template <typename Context, typename Config>
  void update(const Context& ctx, Config& config) {
    double best_dt = std::numeric_limits<double>::infinity();
    std::apply(
        [&](auto&... c) {
          (
              [&] {
                c.update(ctx, config);
                best_dt = std::min(best_dt, config.clock.dt());
              }(),
              ...);
        },
        ctrls_);
    if (std::isfinite(best_dt)) {
      config.clock.setDt(best_dt);
    }
  }

 private:
  std::tuple<Controllers...> ctrls_;
};

}  // namespace kosmic::stdlib::stage
