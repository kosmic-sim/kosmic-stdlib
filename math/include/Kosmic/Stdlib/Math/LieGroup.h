#pragma once

#include <array>
#include <cmath>
#include <complex>

namespace kosmic::stdlib::math {

/// Compact U(1) Lie group element u = exp(i theta) stored as (re, im) on the unit circle.
struct U1 {
  double re = 1.0;
  double im = 0.0;

  constexpr U1() noexcept = default;
  constexpr U1(double r, double i) noexcept : re(r), im(i) {}

  [[nodiscard]] static constexpr U1 identity() noexcept { return U1(1.0, 0.0); }
  [[nodiscard]] static U1 exp(double theta) noexcept {
    return U1(std::cos(theta), std::sin(theta));
  }
  [[nodiscard]] double log() const noexcept { return std::atan2(im, re); }
  [[nodiscard]] constexpr U1 dagger() const noexcept { return U1(re, -im); }
  [[nodiscard]] double norm() const noexcept { return std::hypot(re, im); }
  [[nodiscard]] U1 projected() const noexcept {
    const double n = norm();
    return (n > 0.0) ? U1(re / n, im / n) : identity();
  }
  [[nodiscard]] constexpr U1 operator*(U1 rhs) const noexcept {
    return U1(re * rhs.re - im * rhs.im, re * rhs.im + im * rhs.re);
  }
  [[nodiscard]] constexpr double unitarityError() const noexcept {
    return std::abs(re * re + im * im - 1.0);
  }
};

/// Compact SU(2) Lie group element U = a0 * I + i * (a1 sigma1 + a2 sigma2 + a3 sigma3)
/// stored as a unit quaternion (a0, a1, a2, a3) with a0^2 + a1^2 + a2^2 + a3^2 = 1.
/// Algebra elements X = i * sum_a X_a (sigma_a / 2) map via exp(X) = cos(|X|/2) I + i (X_hat . sigma) sin(|X|/2).
struct SU2 {
  double a0 = 1.0;
  double a1 = 0.0;
  double a2 = 0.0;
  double a3 = 0.0;

  constexpr SU2() noexcept = default;
  constexpr SU2(double c0, double c1, double c2, double c3) noexcept
      : a0(c0), a1(c1), a2(c2), a3(c3) {}

  [[nodiscard]] static constexpr SU2 identity() noexcept { return SU2(1.0, 0.0, 0.0, 0.0); }

  /// Exponential map from su(2) algebra vector v = (v1, v2, v3): exp(i * v . sigma / 2).
  [[nodiscard]] static SU2 expAlgebra(const std::array<double, 3>& v) noexcept {
    const double norm = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    const double half = 0.5 * norm;
    const double c = std::cos(half);
    const double s = (norm > 1.0e-12) ? (std::sin(half) / norm) : (0.5 - norm * norm / 48.0);
    return SU2(c, s * v[0], s * v[1], s * v[2]);
  }

  /// Hermitian conjugate U^\dagger.
  [[nodiscard]] constexpr SU2 dagger() const noexcept { return SU2(a0, -a1, -a2, -a3); }

  /// Group multiplication U * V in Pauli representation (a0 I + i a.sigma)(b0 I + i b.sigma).
  [[nodiscard]] constexpr SU2 operator*(const SU2& b) const noexcept {
    return SU2(a0 * b.a0 - a1 * b.a1 - a2 * b.a2 - a3 * b.a3,
               a0 * b.a1 + a1 * b.a0 - a2 * b.a3 + a3 * b.a2,
               a0 * b.a2 + a2 * b.a0 - a3 * b.a1 + a1 * b.a3,
               a0 * b.a3 + a3 * b.a0 - a1 * b.a2 + a2 * b.a1);
  }

  /// Adjoint action U (v . sigma) U^\dagger returned as a 3-vector in su(2).
  [[nodiscard]] std::array<double, 3> adjointRotate(const std::array<double, 3>& v) const noexcept {
    const SU2 v_mat(0.0, v[0], v[1], v[2]);
    const SU2 rot = (*this) * v_mat * dagger();
    return {rot.a1, rot.a2, rot.a3};
  }

  /// Extracts the anti-Hermitian traceless algebra components Tr(-i sigma_a U) / 2 = a_a.
  [[nodiscard]] constexpr std::array<double, 3> algebraProjection() const noexcept {
    return {a1, a2, a3};
  }

  /// Real trace Tr(U) / 2 = a0.
  [[nodiscard]] constexpr double halfTrace() const noexcept { return a0; }

  [[nodiscard]] double normSq() const noexcept {
    return a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
  }

  [[nodiscard]] double unitarityError() const noexcept { return std::abs(normSq() - 1.0); }

  [[nodiscard]] SU2 projected() const noexcept {
    const double n = std::sqrt(normSq());
    return (n > 0.0) ? SU2(a0 / n, a1 / n, a2 / n, a3 / n) : identity();
  }
};

/// Elementary Wilson plaquette U_{mu nu} = U_mu(x) U_nu(x+mu) U_mu^\dagger(x+nu) U_nu^\dagger(x).
template <typename Group>
[[nodiscard]] constexpr Group plaquette(const Group& u_mu_x, const Group& u_nu_x_pmu,
                                        const Group& u_mu_x_pnu, const Group& u_nu_x) noexcept {
  return u_mu_x * u_nu_x_pmu * u_mu_x_pnu.dagger() * u_nu_x.dagger();
}

}  // namespace kosmic::stdlib::math
