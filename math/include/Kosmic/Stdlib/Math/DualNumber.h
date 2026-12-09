#pragma once

#include <cmath>

namespace kosmic::stdlib::math {

/// Forward-mode automatic differentiation dual number: x + dx * eps (eps^2 = 0).
/// Usable inside `KOSMIC_LAMBDA` kernels for exact analytic potential derivatives dV/dphi.
struct Dual {
  double val = 0.0;
  double deriv = 0.0;

  constexpr Dual() noexcept = default;
  constexpr Dual(double v, double d = 0.0) noexcept : val(v), deriv(d) {}

  [[nodiscard]] static constexpr Dual variable(double v) noexcept { return Dual(v, 1.0); }
  [[nodiscard]] static constexpr Dual constant(double v) noexcept { return Dual(v, 0.0); }

  [[nodiscard]] constexpr Dual operator+() const noexcept { return *this; }
  [[nodiscard]] constexpr Dual operator-() const noexcept { return Dual(-val, -deriv); }

  [[nodiscard]] friend constexpr Dual operator+(Dual a, Dual b) noexcept {
    return Dual(a.val + b.val, a.deriv + b.deriv);
  }
  [[nodiscard]] friend constexpr Dual operator-(Dual a, Dual b) noexcept {
    return Dual(a.val - b.val, a.deriv - b.deriv);
  }
  [[nodiscard]] friend constexpr Dual operator*(Dual a, Dual b) noexcept {
    return Dual(a.val * b.val, a.deriv * b.val + a.val * b.deriv);
  }
  [[nodiscard]] friend constexpr Dual operator/(Dual a, Dual b) noexcept {
    return Dual(a.val / b.val, (a.deriv * b.val - a.val * b.deriv) / (b.val * b.val));
  }
};

[[nodiscard]] inline Dual sin(Dual x) noexcept {
  return Dual(std::sin(x.val), std::cos(x.val) * x.deriv);
}
[[nodiscard]] inline Dual cos(Dual x) noexcept {
  return Dual(std::cos(x.val), -std::sin(x.val) * x.deriv);
}
[[nodiscard]] inline Dual exp(Dual x) noexcept {
  const double e = std::exp(x.val);
  return Dual(e, e * x.deriv);
}
[[nodiscard]] inline Dual log(Dual x) noexcept {
  return Dual(std::log(x.val), x.deriv / x.val);
}
[[nodiscard]] inline Dual sqrt(Dual x) noexcept {
  const double s = std::sqrt(x.val);
  return Dual(s, 0.5 * x.deriv / s);
}
[[nodiscard]] inline Dual tanh(Dual x) noexcept {
  const double t = std::tanh(x.val);
  return Dual(t, (1.0 - t * t) * x.deriv);
}
[[nodiscard]] inline Dual pow(Dual x, double p) noexcept {
  const double v = std::pow(x.val, p);
  return Dual(v, p * std::pow(x.val, p - 1.0) * x.deriv);
}

/// Evaluates dF/dx at x using forward-mode AD.
template <typename Fn>
[[nodiscard]] inline double derivative(const Fn& fn, double x) noexcept {
  return fn(Dual::variable(x)).deriv;
}

}  // namespace kosmic::stdlib::math
