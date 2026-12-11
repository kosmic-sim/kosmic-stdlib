#pragma once

#include <Kosmic/Lattice/Index.h>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <type_traits>

#include "Kosmic/Configuration/FieldConfiguration.h"

namespace kosmic::stdlib::operators {

/// Stateless finite-difference, vector-calculus, and U(1) gauge-covariant lattice operators
/// callable directly inside `KOSMIC_LAMBDA` kernels on any `UniformLattice<D>`.

struct ForwardDiff {
  template <typename Lattice, typename Storage>
  [[nodiscard]] static auto apply(const Lattice& l, const Storage& f,
                                  typename Storage::index s, std::size_t axis) noexcept {
    const auto sp = l.neighbour(s, axis, core::lattice::Side::UPPER);
    return (f(sp) - f(s)) / l.spacing(axis);
  }
};

struct BackwardDiff {
  template <typename Lattice, typename Storage>
  [[nodiscard]] static auto apply(const Lattice& l, const Storage& f,
                                  typename Storage::index s, std::size_t axis) noexcept {
    const auto sm = l.neighbour(s, axis, core::lattice::Side::LOWER);
    return (f(s) - f(sm)) / l.spacing(axis);
  }
};

struct CentralDiff {
  template <typename Lattice, typename Storage>
  [[nodiscard]] static auto apply(const Lattice& l, const Storage& f,
                                  typename Storage::index s, std::size_t axis) noexcept {
    const auto sp = l.neighbour(s, axis, core::lattice::Side::UPPER);
    const auto sm = l.neighbour(s, axis, core::lattice::Side::LOWER);
    return (f(sp) - f(sm)) / (2.0 * l.spacing(axis));
  }
};

/// 2nd-order (2D+1)-point Laplacian on UniformLattice<D>.
struct Laplacian2 {
  template <typename Lattice, typename Storage>
  [[nodiscard]] static auto apply(const Lattice& l, const Storage& f,
                                  typename Storage::index s) noexcept {
    using Value = typename std::remove_cvref_t<Storage>::valueType;
    constexpr std::size_t D = std::remove_cvref_t<Lattice>::dimension;
    Value acc{};
    const Value fc = f(s);
    for (std::size_t axis = 0; axis < D; ++axis) {
      const auto sp = l.neighbour(s, axis, core::lattice::Side::UPPER);
      const auto sm = l.neighbour(s, axis, core::lattice::Side::LOWER);
      const double inv_h2 = 1.0 / (l.spacing(axis) * l.spacing(axis));
      acc += (f(sp) + f(sm) - 2.0 * fc) * inv_h2;
    }
    return acc;
  }
};

/// 4th-order (4D+1)-point Laplacian on UniformLattice<D>:
/// (-f_{i+2} + 16 f_{i+1} - 30 f_i + 16 f_{i-1} - f_{i-2}) / (12 h^2).
struct Laplacian4 {
  template <typename Lattice, typename Storage>
  [[nodiscard]] static auto apply(const Lattice& l, const Storage& f,
                                  typename Storage::index s) noexcept {
    using Value = typename std::remove_cvref_t<Storage>::valueType;
    constexpr std::size_t D = std::remove_cvref_t<Lattice>::dimension;
    Value acc{};
    const Value fc = f(s);
    for (std::size_t axis = 0; axis < D; ++axis) {
      const auto sp1 = l.neighbour(s, axis, core::lattice::Side::UPPER);
      const auto sp2 = l.neighbour(sp1, axis, core::lattice::Side::UPPER);
      const auto sm1 = l.neighbour(s, axis, core::lattice::Side::LOWER);
      const auto sm2 = l.neighbour(sm1, axis, core::lattice::Side::LOWER);
      const double inv_12h2 = 1.0 / (12.0 * l.spacing(axis) * l.spacing(axis));
      acc += (-f(sp2) + 16.0 * f(sp1) - 30.0 * fc + 16.0 * f(sm1) - f(sm2)) * inv_12h2;
    }
    return acc;
  }
};

/// Backward divergence of a 3-component vector field: div^- V = sum_mu D^-_mu V_mu.
/// Exact discrete negative adjoint of `ForwardDiff` (preserves Gauss's law to machine precision).
struct DivergenceBackward3D {
  template <typename Lattice, typename StorageX, typename StorageY, typename StorageZ>
  [[nodiscard]] static double apply(const Lattice& l, const StorageX& vx, const StorageY& vy,
                                    const StorageZ& vz, typename StorageX::index s) noexcept {
    static_assert(std::remove_cvref_t<Lattice>::dimension == 3,
                  "DivergenceBackward3D requires a 3D UniformLattice.");
    return static_cast<double>(BackwardDiff::apply(l, vx, s, 0)) +
           static_cast<double>(BackwardDiff::apply(l, vy, s, 1)) +
           static_cast<double>(BackwardDiff::apply(l, vz, s, 2));
  }
};

/// Forward field-strength plaquette tensor F_{mu nu}(s) = D^+_mu A_nu(s) - D^+_nu A_mu(s).
struct FieldStrengthForward {
  template <typename Lattice, typename StorageMu, typename StorageNu>
  [[nodiscard]] static double apply(const Lattice& l, const StorageMu& a_mu,
                                    const StorageNu& a_nu, typename StorageMu::index s,
                                    std::size_t mu, std::size_t nu) noexcept {
    return static_cast<double>(ForwardDiff::apply(l, a_nu, s, mu)) -
           static_cast<double>(ForwardDiff::apply(l, a_mu, s, nu));
  }
};

/// Forward 3D curl: (curl^+ A)_alpha = epsilon_{alpha beta gamma} D^+_beta A_gamma.
/// Satisfies div^- (curl^+ A) == 0 identically on a periodic 3D lattice.
struct CurlForward3D {
  template <typename Lattice, typename StorageX, typename StorageY, typename StorageZ>
  [[nodiscard]] static std::array<double, 3> apply(const Lattice& l, const StorageX& ax,
                                                   const StorageY& ay, const StorageZ& az,
                                                   typename StorageX::index s) noexcept {
    static_assert(std::remove_cvref_t<Lattice>::dimension == 3,
                  "CurlForward3D requires a 3D UniformLattice.");
    return {
        FieldStrengthForward::apply(l, ay, az, s, 1, 2),  // B_x = F_{yz}
        FieldStrengthForward::apply(l, az, ax, s, 2, 0),  // B_y = F_{zx}
        FieldStrengthForward::apply(l, ax, ay, s, 0, 1),  // B_z = F_{xy}
    };
  }
};

/// U(1) gauge-covariant operators for a complex scalar field phi(s) coupled to link potentials A_mu(s)
/// with gauge coupling g: U_mu(s) = exp(-i g h_mu A_mu(s)).
struct U1CovariantOperators {
  [[nodiscard]] static std::complex<double> linkPhase(double g, double h, double a_mu) noexcept {
    const double arg = -g * h * a_mu;
    return std::complex<double>(std::cos(arg), std::sin(arg));
  }

  /// Forward covariant derivative: D^+_mu phi(s) = (U_mu(s) phi(s + mu) - phi(s)) / h_mu.
  template <typename Lattice, typename ComplexStorage, typename GaugeStorage>
  [[nodiscard]] static std::complex<double> forwardDiff(const Lattice& l,
                                                        const ComplexStorage& phi,
                                                        const GaugeStorage& a_mu,
                                                        typename ComplexStorage::index s,
                                                        std::size_t axis, double g) noexcept {
    const double h = l.spacing(axis);
    const auto sp = l.neighbour(s, axis, core::lattice::Side::UPPER);
    const auto u = linkPhase(g, h, static_cast<double>(a_mu(s)));
    return (u * static_cast<std::complex<double>>(phi(sp)) -
            static_cast<std::complex<double>>(phi(s))) /
           h;
  }

  /// 3D gauge-covariant Laplacian:
  /// (D^2 phi)(s) = sum_mu [U_mu(s) phi(s+mu) + U_mu^*(s-mu) phi(s-mu) - 2 phi(s)] / h_mu^2.
  template <typename Lattice, typename ComplexStorage, typename GaugeX, typename GaugeY,
            typename GaugeZ>
  [[nodiscard]] static std::complex<double> laplacian3D(const Lattice& l,
                                                        const ComplexStorage& phi,
                                                        const GaugeX& ax, const GaugeY& ay,
                                                        const GaugeZ& az,
                                                        typename ComplexStorage::index s,
                                                        double g) noexcept {
    static_assert(std::remove_cvref_t<Lattice>::dimension == 3,
                  "U1CovariantOperators::laplacian3D requires a 3D UniformLattice.");
    const auto phi_c = static_cast<std::complex<double>>(phi(s));

    auto axisTerm = [&](const auto& a_field, std::size_t axis) noexcept -> std::complex<double> {
      const double h = l.spacing(axis);
      const auto sp = l.neighbour(s, axis, core::lattice::Side::UPPER);
      const auto sm = l.neighbour(s, axis, core::lattice::Side::LOWER);
      const auto u_fwd = linkPhase(g, h, static_cast<double>(a_field(s)));
      const auto u_bwd = std::conj(linkPhase(g, h, static_cast<double>(a_field(sm))));
      return (u_fwd * static_cast<std::complex<double>>(phi(sp)) +
              u_bwd * static_cast<std::complex<double>>(phi(sm)) - 2.0 * phi_c) /
             (h * h);
    };

    return axisTerm(ax, 0) + axisTerm(ay, 1) + axisTerm(az, 2);
  }

  /// Gauge-invariant U(1) Noether link current:
  /// J_mu(s) = (2 g / h_mu) * Im[ phi^*(s) * U_mu(s) * phi(s + mu) ].
  /// Satisfies exact discrete current conservation d_t rho + div^- J = 0.
  template <typename Lattice, typename ComplexStorage, typename GaugeStorage>
  [[nodiscard]] static double linkCurrent(const Lattice& l, const ComplexStorage& phi,
                                          const GaugeStorage& a_mu, typename ComplexStorage::index s,
                                          std::size_t axis, double g) noexcept {
    const double h = l.spacing(axis);
    const auto sp = l.neighbour(s, axis, core::lattice::Side::UPPER);
    const auto u = linkPhase(g, h, static_cast<double>(a_mu(s)));
    const auto prod = std::conj(static_cast<std::complex<double>>(phi(s))) * u *
                      static_cast<std::complex<double>>(phi(sp));
    return (2.0 * g / h) * prod.imag();
  }

  /// Gauge-invariant U(1) Noether charge density: rho(s) = 2 g Im[ phi^*(s) pi(s) ].
  template <typename ComplexStorage, typename MomentumStorage, typename Index>
  [[nodiscard]] static double chargeDensity(const ComplexStorage& phi, const MomentumStorage& pi,
                                            Index s, double g) noexcept {
    const auto prod = std::conj(static_cast<std::complex<double>>(phi(s))) *
                      static_cast<std::complex<double>>(pi(s));
    return 2.0 * g * prod.imag();
  }
};

}  // namespace kosmic::stdlib::operators
