#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <type_traits>

#include "Kosmic/Configuration/FieldConfiguration.h"
#include "Kosmic/Law/DynamicalLaw.h"
#include "Kosmic/Strategy/Strategy.h"

namespace kosmic::stdlib::evolvers {

struct LangevinThermostatConfig {
  double damping_gamma = 0.1;  ///< Friction coefficient gamma >= 0.
  double temperature = 0.0;    ///< Thermal bath temperature T (0 = pure damping).
  std::uint64_t seed = 1337;
};

/// Core-integrated exact Ornstein-Uhlenbeck (O-step of BAOAB) Langevin momentum thermostat:
///   pi(t + dt) = exp(-gamma dt) * pi(t) + sqrt((1 - exp(-2 gamma dt)) * T / dV) * N(0, 1)
/// where dV = prod_axis h_axis is the lattice cell volume so <pi(x) pi(y)> = T delta(x - y) / dV.
///
/// Composes directly with Hamiltonian drift/kick laws via Strang splitting (BAOAB).
/// Satisfies `kosmic::core::strategy::InPlace<Self, Context>`.
template <typename Config, typename Sector, typename PiField>
class LangevinThermostatStrategy {
 public:
  using input = Config;
  using output = Config;
  using writes = core::law::WriteSet<core::law::AccumulatesMomentum<Sector, PiField>>;

  explicit LangevinThermostatStrategy(LangevinThermostatConfig cfg = {})
      : cfg_(cfg), rng_(cfg.seed) {}

  template <typename Context>
  void step(const Context& ctx, Config& config, double dt) {
    const auto& l = config.lattice();
    auto& pi = config.template field<Sector, PiField>();

    using Lattice = std::remove_cvref_t<decltype(l)>;
    using Index = typename std::remove_cvref_t<decltype(pi)>::index;
    constexpr std::size_t D = Lattice::dimension;
    constexpr core::Placement kP = std::remove_cvref_t<decltype(pi)>::placement;

    double cell_vol = 1.0;
    for (std::size_t axis = 0; axis < D; ++axis) cell_vol *= l.spacing(axis);

    const double decay = std::exp(-cfg_.damping_gamma * dt);
    const double noise_var =
        (cfg_.temperature > 0.0 && cell_vol > 0.0)
            ? ((1.0 - decay * decay) * cfg_.temperature / cell_vol)
            : 0.0;
    const double noise_std = std::sqrt(noise_var > 0.0 ? noise_var : 0.0);

    if (noise_std == 0.0) {
      core::configuration::forEachOwnedElement<kP>(
          ctx.backend(), l, KOSMIC_LAMBDA(Index s) { pi[s] *= decay; });
      return;
    }

    // Deterministic per-site noise generation using the stateful PRNG stream.
    std::normal_distribution<double> normal(0.0, noise_std);
    const std::size_t n = pi.size();
    std::vector<double> xi(n);
    for (std::size_t i = 0; i < n; ++i) xi[i] = normal(rng_);

    const double* xi_ptr = xi.data();
    core::configuration::forEachOwnedElement<kP>(
        ctx.backend(), l, KOSMIC_LAMBDA(Index s) { pi[s] = decay * pi[s] + xi_ptr[s]; });
  }

  template <typename Context>
  void apply(const Context& ctx, Config& config) {
    step(ctx, config, config.clock.dt());
  }

  [[nodiscard]] const LangevinThermostatConfig& config() const noexcept { return cfg_; }
  void setConfig(LangevinThermostatConfig cfg) noexcept { cfg_ = cfg; }

 private:
  LangevinThermostatConfig cfg_{};
  std::mt19937_64 rng_;
};

}  // namespace kosmic::stdlib::evolvers
