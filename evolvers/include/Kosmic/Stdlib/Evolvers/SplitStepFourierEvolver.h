#pragma once

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <numbers>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "Kosmic/Configuration/FieldConfiguration.h"
#include "Kosmic/Law/DynamicalLaw.h"
#include "Kosmic/Strategy/Strategy.h"

namespace kosmic::stdlib::evolvers {

namespace detail {

inline bool isPow2(std::size_t n) noexcept { return n > 0 && (n & (n - 1)) == 0; }

inline void fft1d(std::complex<double>* data, std::size_t n, std::size_t stride,
                  bool inverse) noexcept {
  for (std::size_t i = 1, j = 0; i < n; ++i) {
    std::size_t bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) std::swap(data[i * stride], data[j * stride]);
  }
  const double sign = inverse ? 1.0 : -1.0;
  for (std::size_t len = 2; len <= n; len <<= 1) {
    const double ang = sign * 2.0 * std::numbers::pi / static_cast<double>(len);
    const std::complex<double> wlen(std::cos(ang), std::sin(ang));
    const std::size_t half = len >> 1;
    for (std::size_t i = 0; i < n; i += len) {
      std::complex<double> w(1.0, 0.0);
      for (std::size_t j = 0; j < half; ++j) {
        const auto u = data[(i + j) * stride];
        const auto v = data[(i + j + half) * stride] * w;
        data[(i + j) * stride] = u + v;
        data[(i + j + half) * stride] = u - v;
        w *= wlen;
      }
    }
  }
}

inline void fft3d(std::vector<std::complex<double>>& buf, const std::array<std::size_t, 3>& ext,
                  bool inverse) {
  const std::size_t nx = ext[0], ny = ext[1], nz = ext[2];
  if (!isPow2(nx) || !isPow2(ny) || !isPow2(nz)) {
    throw std::invalid_argument("SplitStepFourierEvolver: requires power-of-two 3D extents.");
  }
  for (std::size_t i = 0; i < nx; ++i)
    for (std::size_t j = 0; j < ny; ++j) fft1d(buf.data() + (i * ny + j) * nz, nz, 1, inverse);
  for (std::size_t i = 0; i < nx; ++i)
    for (std::size_t k = 0; k < nz; ++k) fft1d(buf.data() + i * ny * nz + k, ny, nz, inverse);
  for (std::size_t j = 0; j < ny; ++j)
    for (std::size_t k = 0; k < nz; ++k) fft1d(buf.data() + j * nz + k, nx, ny * nz, inverse);
  if (inverse) {
    const double inv_n = 1.0 / static_cast<double>(nx * ny * nz);
    for (auto& z : buf) z *= inv_n;
  }
}

inline double signedK(std::size_t n, std::size_t N, double L) noexcept {
  const std::ptrdiff_t sn =
      (n <= N / 2) ? static_cast<std::ptrdiff_t>(n)
                   : static_cast<std::ptrdiff_t>(n) - static_cast<std::ptrdiff_t>(N);
  return (2.0 * std::numbers::pi / L) * static_cast<double>(sn);
}

}  // namespace detail

/// Core-integrated 2nd-order unitary Split-Step Fourier (kick-drift-kick) evolver for the
/// 3D Schrodinger / Gross-Pitaevskii / Fuzzy Dark Matter equation:
///   i dpsi/dt = [ -(1 / (2 m)) Laplacian + V(x, |psi|^2) ] psi
///
/// `PotentialField` is optional: pass `PotentialSector = void, PotentialField = void` for free
/// or pure Gross-Pitaevskii (`g_self * |psi|^2`) evolution.
/// Preserves total probability norm sum |psi|^2 to machine precision.
/// Satisfies `kosmic::core::strategy::InPlace<Self, Context>`.
template <typename Config, typename WaveSector, typename PsiField,
          typename PotentialSector = void, typename PotentialField = void>
class SplitStepFourierEvolver {
 public:
  using input = Config;
  using output = Config;
  using writes = core::law::WriteSet<core::law::AccumulatesCoordinate<WaveSector, PsiField>>;

  explicit SplitStepFourierEvolver(double mass = 1.0, double g_self = 0.0,
                                   double potential_scale = 1.0) noexcept
      : mass_(mass), g_self_(g_self), potential_scale_(potential_scale) {}

  template <typename Context>
  void step(const Context& ctx, Config& config, double dt) const {
    const auto& l = config.lattice();
    static_assert(std::remove_cvref_t<decltype(l)>::dimension == 3,
                  "SplitStepFourierEvolver requires a 3D UniformLattice.");

    auto& psi = config.template field<WaveSector, PsiField>();
    using Index = typename std::remove_cvref_t<decltype(psi)>::index;
    constexpr core::Placement kP = std::remove_cvref_t<decltype(psi)>::placement;

    auto potentialHalfKick = [&](double half_dt) {
      const double g_s = g_self_;
      const double p_scale = potential_scale_;
      if constexpr (std::is_void_v<PotentialSector>) {
        if (g_s == 0.0) return;
        core::configuration::forEachOwnedElement<kP>(
            ctx.backend(), l, KOSMIC_LAMBDA(Index s) {
              const std::complex<double> z = psi[s];
              const double phase = -half_dt * g_s * std::norm(z);
              psi[s] = z * std::complex<double>(std::cos(phase), std::sin(phase));
            });
      } else {
        const auto& pot = config.template field<PotentialSector, PotentialField>();
        core::configuration::forEachOwnedElement<kP>(
            ctx.backend(), l, KOSMIC_LAMBDA(Index s) {
              const std::complex<double> z = psi[s];
              const double v = p_scale * static_cast<double>(pot[s]) + g_s * std::norm(z);
              const double phase = -half_dt * v;
              psi[s] = z * std::complex<double>(std::cos(phase), std::sin(phase));
            });
      }
    };

    // 1. Potential half-kick (dt / 2).
    potentialHalfKick(0.5 * dt);

    // 2. Exact spectral kinetic drift (dt): psi_hat(k) *= exp(-i dt k^2 / (2 m)).
    const auto ext = l.extents();
    const std::size_t nx = ext[0], ny = ext[1], nz = ext[2];
    const double lx = static_cast<double>(nx) * l.spacing(0);
    const double ly = static_cast<double>(ny) * l.spacing(1);
    const double lz = static_cast<double>(nz) * l.spacing(2);

    std::vector<std::complex<double>> buf(nx * ny * nz);
    std::complex<double>* raw = buf.data();
    core::configuration::forEachOwnedElement<kP>(
        ctx.backend(), l, KOSMIC_LAMBDA(Index s) { raw[s] = psi[s]; });

    detail::fft3d(buf, ext, false);

    const double kin_pref = -dt / (2.0 * mass_);
    for (std::size_t i = 0; i < nx; ++i) {
      const double kx = detail::signedK(i, nx, lx);
      for (std::size_t j = 0; j < ny; ++j) {
        const double ky = detail::signedK(j, ny, ly);
        for (std::size_t k = 0; k < nz; ++k) {
          const double kz = detail::signedK(k, nz, lz);
          const double phase = kin_pref * (kx * kx + ky * ky + kz * kz);
          buf[(i * ny + j) * nz + k] *= std::complex<double>(std::cos(phase), std::sin(phase));
        }
      }
    }

    detail::fft3d(buf, ext, true);

    core::configuration::forEachOwnedElement<kP>(
        ctx.backend(), l, KOSMIC_LAMBDA(Index s) { psi[s] = raw[s]; });

    // 3. Potential half-kick (dt / 2).
    potentialHalfKick(0.5 * dt);
  }

  template <typename Context>
  void apply(const Context& ctx, Config& config) const {
    const double dt = config.clock.dt();
    step(ctx, config, dt);
    config.clock.advance(dt);
  }

 private:
  double mass_ = 1.0;
  double g_self_ = 0.0;
  double potential_scale_ = 1.0;
};

}  // namespace kosmic::stdlib::evolvers
