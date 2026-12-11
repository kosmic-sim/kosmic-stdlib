#pragma once

#include <Kosmic/Configuration/Traversal.h>
#include <Kosmic/Lattice/StorageLattice.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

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

namespace kosmic::stdlib::ic {

/// Common cosmological / QFT isotropic 3D power spectra P(k) (natural units, [P] = L^3).
struct PowerLawSpectrum {
  double amplitude = 1.0;
  double pivot_k = 1.0;
  double spectral_index = 0.0;

  [[nodiscard]] double operator()(double k) const noexcept {
    if (k <= 0.0) return 0.0;
    return amplitude * std::pow(k / pivot_k, spectral_index);
  }
};

struct ScaleInvariantSpectrum {
  /// Dimensionless amplitude A_s such that Delta^2(k) = k^3 P(k) / (2 pi^2) = A_s.
  double dimensionless_amplitude = 1.0e-9;

  [[nodiscard]] double operator()(double k) const noexcept {
    if (k <= 0.0) return 0.0;
    return (2.0 * std::numbers::pi * std::numbers::pi * dimensionless_amplitude) / (k * k * k);
  }
};

struct VacuumModeSpectrum {
  /// Minkowski / Bunch-Davies free-field vacuum spectrum P(k) = 1 / (2 * sqrt(k^2 + m^2)).
  double mass = 0.0;
  double scale = 1.0;

  [[nodiscard]] double operator()(double k) const noexcept {
    const double omega = std::sqrt(k * k + mass * mass);
    return (omega > 0.0) ? (scale / (2.0 * omega)) : 0.0;
  }
};

struct GaussianRandomFieldConfig {
  std::uint64_t seed = 42;
  double k_min = 0.0;
  double k_max = 0.0;  ///< 0.0 disables the UV cutoff.
  bool include_zero_mode = false;
  bool add_to_existing = false;
};

namespace detail {

template <typename Context>
concept HasFft3DService = requires(const Context& ctx, std::vector<std::complex<double>>& buf,
                                   std::array<std::size_t, 3> ext) {
  ctx.fft().inverse3D(buf, ext);
};

inline bool isPowerOfTwo(std::size_t n) noexcept { return n > 0 && (n & (n - 1)) == 0; }

inline void fft1dInPlace(std::complex<double>* data, std::size_t n, std::size_t stride,
                         bool inverse) noexcept {
  for (std::size_t i = 1, j = 0; i < n; ++i) {
    std::size_t bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      std::swap(data[i * stride], data[j * stride]);
    }
  }
  const double sign = inverse ? 1.0 : -1.0;
  for (std::size_t len = 2; len <= n; len <<= 1) {
    const double ang = sign * 2.0 * std::numbers::pi / static_cast<double>(len);
    const std::complex<double> wlen(std::cos(ang), std::sin(ang));
    const std::size_t half = len >> 1;
    for (std::size_t i = 0; i < n; i += len) {
      std::complex<double> w(1.0, 0.0);
      for (std::size_t j = 0; j < half; ++j) {
        const std::complex<double> u = data[(i + j) * stride];
        const std::complex<double> v = data[(i + j + half) * stride] * w;
        data[(i + j) * stride] = u + v;
        data[(i + j + half) * stride] = u - v;
        w *= wlen;
      }
    }
  }
}

inline void inverseFft3dUnnormalized(std::vector<std::complex<double>>& buf,
                                     const std::array<std::size_t, 3>& ext) {
  const std::size_t nx = ext[0];
  const std::size_t ny = ext[1];
  const std::size_t nz = ext[2];
  if (!isPowerOfTwo(nx) || !isPowerOfTwo(ny) || !isPowerOfTwo(nz)) {
    throw std::invalid_argument(
        "GaussianRandomFieldStrategy: fallback FFT requires power-of-two 3D lattice extents.");
  }
  for (std::size_t i = 0; i < nx; ++i) {
    for (std::size_t j = 0; j < ny; ++j) {
      fft1dInPlace(buf.data() + (i * ny + j) * nz, nz, 1, true);
    }
  }
  for (std::size_t i = 0; i < nx; ++i) {
    for (std::size_t k = 0; k < nz; ++k) {
      fft1dInPlace(buf.data() + i * ny * nz + k, ny, nz, true);
    }
  }
  for (std::size_t j = 0; j < ny; ++j) {
    for (std::size_t k = 0; k < nz; ++k) {
      fft1dInPlace(buf.data() + j * nz + k, nx, ny * nz, true);
    }
  }
}

inline double signedWaveNumber(std::size_t n, std::size_t N, double box_len) noexcept {
  const std::ptrdiff_t signed_n =
      (n <= N / 2) ? static_cast<std::ptrdiff_t>(n) : static_cast<std::ptrdiff_t>(n) - static_cast<std::ptrdiff_t>(N);
  return (2.0 * std::numbers::pi / box_len) * static_cast<double>(signed_n);
}

}  // namespace detail

/// Core-integrated 3D Hermitian Gaussian Random Field initial-condition generator.
///
/// Generates a real-space field phi(x) with discrete Fourier modes satisfying
///   <|phi_hat(k)|^2> = P(|k|) / V,   V = Lx * Ly * Lz,
/// under the inverse DFT phi(x) = sum_k phi_hat(k) exp(+i k . x), so Parseval's identity gives
///   <phi(x)^2> = (1/V) sum_k P(|k|) -> integral d^3k / (2 pi)^3 P(k).
///
/// Uses `ctx.fft()` when available on `Context`, and falls back to an exact built-in radix-2
/// 3D FFT otherwise. Satisfies `kosmic::core::strategy::InPlace<Self, Context>`.
template <typename Config, typename TargetSector, typename TargetField,
          typename SpectrumFn = PowerLawSpectrum>
class GaussianRandomFieldStrategy {
 public:
  using input = Config;
  using output = Config;
  using writes = core::law::WriteSet<
      core::law::AccumulatesRate<TargetSector, TargetField>>;

  explicit GaussianRandomFieldStrategy(SpectrumFn spectrum = {},
                                       GaussianRandomFieldConfig cfg = {})
      : spectrum_(std::move(spectrum)), cfg_(cfg) {}

  template <typename Context>
  void apply(const Context& ctx, Config& config) {
    const auto& l = config.lattice();
    static_assert(std::remove_cvref_t<decltype(l)>::dimension == 3,
                  "GaussianRandomFieldStrategy requires a 3D UniformLattice.");

    const auto& dst = config.template field<TargetSector, TargetField>();
    using Index = typename std::remove_cvref_t<decltype(dst)>::index;
    using Value = typename std::remove_cvref_t<decltype(dst)>::valueType;
    constexpr core::lattice::LatticePlacement kPlacement = std::remove_cvref_t<decltype(dst)>::field::placement;

    const auto ext = l.extents();
    const std::size_t nx = ext[0];
    const std::size_t ny = ext[1];
    const std::size_t nz = ext[2];
    const std::size_t n_tot = nx * ny * nz;

    const double lx = static_cast<double>(nx) * l.spacing(0);
    const double ly = static_cast<double>(ny) * l.spacing(1);
    const double lz = static_cast<double>(nz) * l.spacing(2);
    const double volume = lx * ly * lz;

    std::vector<std::complex<double>> kbuf(n_tot, std::complex<double>(0.0, 0.0));
    std::mt19937_64 rng(cfg_.seed);
    std::normal_distribution<double> normal(0.0, 1.0);

    auto linear = [ny, nz](std::size_t i, std::size_t j, std::size_t k) noexcept -> std::size_t {
      return (i * ny + j) * nz + k;
    };

    for (std::size_t i = 0; i < nx; ++i) {
      const std::size_t ci = (i == 0) ? 0 : (nx - i);
      const double kx = detail::signedWaveNumber(i, nx, lx);
      for (std::size_t j = 0; j < ny; ++j) {
        const std::size_t cj = (j == 0) ? 0 : (ny - j);
        const double ky = detail::signedWaveNumber(j, ny, ly);
        for (std::size_t k = 0; k < nz; ++k) {
          const std::size_t ck = (k == 0) ? 0 : (nz - k);
          const std::size_t idx = linear(i, j, k);
          const std::size_t cidx = linear(ci, cj, ck);
          if (idx > cidx) continue;

          if (i == 0 && j == 0 && k == 0 && !cfg_.include_zero_mode) {
            kbuf[idx] = std::complex<double>(0.0, 0.0);
            continue;
          }

          const double kz = detail::signedWaveNumber(k, nz, lz);
          const double kmag = std::sqrt(kx * kx + ky * ky + kz * kz);
          if (kmag < cfg_.k_min || (cfg_.k_max > 0.0 && kmag > cfg_.k_max)) {
            continue;
          }

          const double pk = spectrum_(kmag);
          if (pk <= 0.0) continue;

          if (idx == cidx) {
            // Self-conjugate mode (DC or Nyquist corners): strictly real Gaussian draw.
            const double sigma = std::sqrt(pk / volume);
            kbuf[idx] = std::complex<double>(sigma * normal(rng), 0.0);
          } else {
            // Conjugate pair (k, -k): complex circular Gaussian with E[|z|^2] = P(k) / V.
            const double sigma = std::sqrt(0.5 * pk / volume);
            const std::complex<double> z(sigma * normal(rng), sigma * normal(rng));
            kbuf[idx] = z;
            kbuf[cidx] = std::conj(z);
          }
        }
      }
    }

    if constexpr (detail::HasFft3DService<Context>) {
      ctx.fft().inverse3D(kbuf, ext);
    } else {
      detail::inverseFft3dUnnormalized(kbuf, ext);
    }

    const std::complex<double>* raw = kbuf.data();
    const bool add = cfg_.add_to_existing;
    kosmic::stdlib::detail::forEachPhysicalElement<kPlacement>(
        ctx.backend(), l, KOSMIC_LAMBDA(Index s) {
          const double val = raw[s.value].real();
          dst(s) = add ? static_cast<Value>(static_cast<double>(dst(s)) + val)
                       : static_cast<Value>(val);
        });
  }

  [[nodiscard]] const GaussianRandomFieldConfig& config() const noexcept { return cfg_; }
  void setConfig(GaussianRandomFieldConfig cfg) noexcept { cfg_ = cfg; }

 private:
  SpectrumFn spectrum_{};
  GaussianRandomFieldConfig cfg_{};
};

}  // namespace kosmic::stdlib::ic
