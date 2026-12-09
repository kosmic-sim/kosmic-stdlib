#pragma once

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string_view>

#include "Kosmic/Law/DynamicalLaw.h"
#include "Kosmic/Stage/Constraint.h"
#include "Kosmic/Strategy/Strategy.h"

namespace kosmic::stdlib::background {

enum class FlrwTimeCoordinate { COSMIC, CONFORMAL };

/// Spatially flat FLRW metric background state (natural units, reduced Planck mass M_Pl).
struct FlrwState {
  double a = 1.0;          ///< Scale factor a(t) or a(tau).
  double a_prime = 0.0;    ///< da/dt (COSMIC) or da/dtau (CONFORMAL).
  double hubble = 0.0;     ///< Physical Hubble rate H = (da/dt)/a = (da/dtau)/a^2.
  double rho_total = 0.0;  ///< Total energy density rho.
  double p_total = 0.0;    ///< Total isotropic pressure p.
  double w_eff = 0.0;      ///< Effective equation of state w = p / rho.
  double e_folds = 0.0;    ///< ln(a / a_0).
  FlrwTimeCoordinate time_coord = FlrwTimeCoordinate::COSMIC;
};

/// Analytical fixed FLRW background law for power-law (radiation, matter, kination) or
/// de Sitter expansion, with zero ODE discretization error.
class FixedFlrwBackground {
 public:
  enum class Mode { POWER_LAW, DE_SITTER };

  static FixedFlrwBackground radiation(double a0, double h0, double t0 = 0.0,
                                       FlrwTimeCoordinate coord = FlrwTimeCoordinate::COSMIC) {
    return FixedFlrwBackground(Mode::POWER_LAW, a0, h0, t0, 1.0 / 3.0, coord);
  }

  static FixedFlrwBackground matter(double a0, double h0, double t0 = 0.0,
                                    FlrwTimeCoordinate coord = FlrwTimeCoordinate::COSMIC) {
    return FixedFlrwBackground(Mode::POWER_LAW, a0, h0, t0, 0.0, coord);
  }

  static FixedFlrwBackground deSitter(double a0, double h0, double t0 = 0.0,
                                      FlrwTimeCoordinate coord = FlrwTimeCoordinate::COSMIC) {
    return FixedFlrwBackground(Mode::DE_SITTER, a0, h0, t0, -1.0, coord);
  }

  [[nodiscard]] FlrwState evaluate(double t, double m_pl = 1.0) const {
    FlrwState st{};
    st.time_coord = coord_;
    st.w_eff = w_;
    const double dt = t - t0_;

    if (mode_ == Mode::DE_SITTER) {
      if (coord_ == FlrwTimeCoordinate::COSMIC) {
        st.a = a0_ * std::exp(h0_ * dt);
        st.a_prime = h0_ * st.a;
        st.hubble = h0_;
      } else {
        const double denom = 1.0 - a0_ * h0_ * dt;
        if (denom <= 0.0) {
          throw std::domain_error("FixedFlrwBackground: de Sitter conformal time reached future infinity.");
        }
        st.a = a0_ / denom;
        st.a_prime = h0_ * st.a * st.a;
        st.hubble = h0_;
      }
    } else {
      // Constant equation of state w > -1:
      //   Cosmic time:    a(t)   = a0 * [1 + (3/2)(1+w) H0 (t - t0)]^(2 / (3(1+w)))
      //   Conformal time: a(tau) = a0 * [1 + (1/2)(1+3w) a0 H0 (tau - tau0)]^(2 / (1+3w))
      if (coord_ == FlrwTimeCoordinate::COSMIC) {
        const double p = 2.0 / (3.0 * (1.0 + w_));
        const double arg = 1.0 + (h0_ / p) * dt;
        if (arg <= 0.0) {
          throw std::domain_error("FixedFlrwBackground: cosmic time hit singularity (a <= 0).");
        }
        st.a = a0_ * std::pow(arg, p);
        st.hubble = h0_ / arg;
        st.a_prime = st.a * st.hubble;
      } else {
        const double q = 2.0 / (1.0 + 3.0 * w_);
        const double arg = 1.0 + (a0_ * h0_ / q) * dt;
        if (arg <= 0.0) {
          throw std::domain_error("FixedFlrwBackground: conformal time hit singularity (a <= 0).");
        }
        st.a = a0_ * std::pow(arg, q);
        st.a_prime = a0_ * a0_ * h0_ * std::pow(arg, q - 1.0);
        st.hubble = st.a_prime / (st.a * st.a);
      }
    }

    st.rho_total = 3.0 * m_pl * m_pl * st.hubble * st.hubble;
    st.p_total = w_ * st.rho_total;
    st.e_folds = std::log(st.a / a0_);
    return st;
  }

 private:
  FixedFlrwBackground(Mode mode, double a0, double h0, double t0, double w,
                      FlrwTimeCoordinate coord)
      : mode_(mode), a0_(a0), h0_(h0), t0_(t0), w_(w), coord_(coord) {}

  Mode mode_ = Mode::POWER_LAW;
  double a0_ = 1.0;
  double h0_ = 1.0;
  double t0_ = 0.0;
  double w_ = 1.0 / 3.0;
  FlrwTimeCoordinate coord_ = FlrwTimeCoordinate::COSMIC;
};

/// Symplectic Velocity-Verlet integrator for the self-consistent spatially flat FLRW
/// Raychaudhuri equation coupled to any `core::strategy::Mapping` returning `{total_density, pressure}`
/// (such as `kosmic::stdlib::diagnostics::EnergyBudgetMapping`).
///
///   COSMIC time (t):      d^2 a / dt^2   = -a / (6 M_Pl^2) * (rho + 3 p)
///   CONFORMAL time (tau): d^2 a / dtau^2 = +a^3 / (6 M_Pl^2) * (rho - 3 p)
class SelfConsistentFriedmannEvolver {
 public:
  explicit SelfConsistentFriedmannEvolver(double m_pl = 1.0,
                                          FlrwTimeCoordinate coord = FlrwTimeCoordinate::COSMIC)
      : m_pl_(m_pl), coord_(coord) {
    if (m_pl_ <= 0.0) {
      throw std::invalid_argument("SelfConsistentFriedmannEvolver: m_pl must be > 0.");
    }
  }

  /// Initializes a consistent expanding Friedmann state from (a0, rho0, p0).
  [[nodiscard]] FlrwState initializeFromDensity(double a0, double rho0, double p0) const {
    if (a0 <= 0.0 || rho0 < 0.0) {
      throw std::invalid_argument("SelfConsistentFriedmannEvolver: require a0 > 0 and rho0 >= 0.");
    }
    FlrwState st{};
    st.a = a0;
    st.rho_total = rho0;
    st.p_total = p0;
    st.w_eff = (rho0 > 1.0e-30) ? (p0 / rho0) : 0.0;
    st.hubble = std::sqrt(rho0 / (3.0 * m_pl_ * m_pl_));
    st.a_prime = (coord_ == FlrwTimeCoordinate::COSMIC) ? (st.a * st.hubble)
                                                        : (st.a * st.a * st.hubble);
    st.e_folds = 0.0;
    st.time_coord = coord_;
    return st;
  }

  /// Half-kick for Velocity-Verlet splitting: advances `a_prime` by `0.5 * dt * accel(a, rho, p)`.
  void kick(FlrwState& st, double rho, double p, double half_dt) const noexcept {
    st.rho_total = rho;
    st.p_total = p;
    st.w_eff = (std::abs(rho) > 1.0e-30) ? (p / rho) : 0.0;
    const double accel = acceleration(st.a, rho, p);
    st.a_prime += half_dt * accel;
    st.hubble = (coord_ == FlrwTimeCoordinate::COSMIC) ? (st.a_prime / st.a)
                                                       : (st.a_prime / (st.a * st.a));
  }

  /// Full drift for Velocity-Verlet splitting: advances `a` by `dt * a_prime`.
  void drift(FlrwState& st, double dt, double a0 = 1.0) const noexcept {
    st.a += dt * st.a_prime;
    st.hubble = (coord_ == FlrwTimeCoordinate::COSMIC) ? (st.a_prime / st.a)
                                                       : (st.a_prime / (st.a * st.a));
    st.e_folds = std::log(st.a / a0);
  }

  /// Convenience full step when rho(a) and p(a) are evaluated from a live FieldConfiguration
  /// via any `core::strategy::Mapping` (e.g. `EnergyBudgetMapping`).
  template <typename Context, typename Config, typename EnergyMapping>
  void stepWithMapping(const Context& ctx, const Config& config, const EnergyMapping& energy_map,
                       FlrwState& st, double dt, double a0 = 1.0) const {
    const auto e0 = energy_map.apply(ctx, config);
    kick(st, e0.total_density, e0.pressure, 0.5 * dt);
    drift(st, dt, a0);
    const auto e1 = energy_map.apply(ctx, config);
    kick(st, e1.total_density, e1.pressure, 0.5 * dt);
  }

  /// Normalized Friedmann Hamiltonian constraint violation:
  ///   |3 M_Pl^2 H^2 - rho| / max(3 M_Pl^2 H^2 + rho, 1e-30).
  [[nodiscard]] double hamiltonianConstraintResidual(const FlrwState& st) const noexcept {
    const double lhs = 3.0 * m_pl_ * m_pl_ * st.hubble * st.hubble;
    const double rhs = st.rho_total;
    const double denom = std::abs(lhs) + std::abs(rhs);
    return (denom > 1.0e-30) ? (std::abs(lhs - rhs) / denom) : 0.0;
  }

  [[nodiscard]] double mPl() const noexcept { return m_pl_; }
  [[nodiscard]] FlrwTimeCoordinate timeCoordinate() const noexcept { return coord_; }

 private:
  [[nodiscard]] double acceleration(double a, double rho, double p) const noexcept {
    const double inv_6m2 = 1.0 / (6.0 * m_pl_ * m_pl_);
    if (coord_ == FlrwTimeCoordinate::COSMIC) {
      return -a * (rho + 3.0 * p) * inv_6m2;
    }
    return (a * a * a) * (rho - 3.0 * p) * inv_6m2;
  }

  double m_pl_ = 1.0;
  FlrwTimeCoordinate coord_ = FlrwTimeCoordinate::COSMIC;
};

/// Core-integrated stage constraint wrapping `SelfConsistentFriedmannEvolver` so the
/// Friedmann Hamiltonian constraint can be monitored alongside field constraints.
/// Satisfies `kosmic::core::stage::Constraint<Self, Config, Context>`.
template <typename EnergyMapping>
class FriedmannHamiltonianConstraint {
 public:
  using reads = typename EnergyMapping::reads;
  static constexpr std::string_view name = "friedmann_hamiltonian_constraint";

  FriedmannHamiltonianConstraint(const FlrwState* state, EnergyMapping energy_map,
                                 double m_pl = 1.0) noexcept
      : state_(state), energy_map_(std::move(energy_map)), m_pl_(m_pl) {}

  template <typename Context, typename Config>
  [[nodiscard]] double evaluate(const Context& ctx, const Config& config) const {
    if (state_ == nullptr) return 0.0;
    const auto e = energy_map_.apply(ctx, config);
    const double lhs = 3.0 * m_pl_ * m_pl_ * state_->hubble * state_->hubble;
    const double rhs = e.total_density;
    const double denom = std::abs(lhs) + std::abs(rhs);
    return (denom > 1.0e-30) ? (std::abs(lhs - rhs) / denom) : 0.0;
  }

 private:
  const FlrwState* state_ = nullptr;
  EnergyMapping energy_map_{};
  double m_pl_ = 1.0;
};

}  // namespace kosmic::stdlib::background
