#pragma once

#include <Kosmic/Configuration/Traversal.h>
#include <Kosmic/Lattice/StorageLattice.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <numbers>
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

namespace kosmic::stdlib::diagnostics {

struct PowerSpectrumConfig {
  /// Number of radial |k| shells between k_min and k_max.
  std::size_t num_bins = 16;

  /// If true, uses logarithmically spaced |k| bins; otherwise linearly spaced bins.
  bool use_log_bins = false;

  /// If true, subtracts the global spatial mean before transforming (removes DC spike).
  bool subtract_mean = true;
};

struct PowerSpectrumResult {
  double time = 0.0;
  std::size_t step_count = 0;
  double field_mean = 0.0;
  double field_variance = 0.0;
  double spectral_variance = 0.0;

  std::vector<double> k_bin;
  std::vector<double> power;                ///< Dimensionful P(k) = V * <|phi_hat(k)|^2>.
  std::vector<double> dimensionless_power;  ///< Delta^2(k) = k^3 P(k) / (2 pi^2).
  std::vector<std::size_t> mode_counts;
};

namespace detail {

template <typename Context>
concept HasForwardFft3DService = requires(const Context& ctx,
                                          std::vector<std::complex<double>>& buf,
                                          std::array<std::size_t, 3> ext) {
  ctx.fft().forward3D(buf, ext);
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

inline void forwardFft3dNormalized(std::vector<std::complex<double>>& buf,
                                   const std::array<std::size_t, 3>& ext) {
  const std::size_t nx = ext[0];
  const std::size_t ny = ext[1];
  const std::size_t nz = ext[2];
  if (!isPowerOfTwo(nx) || !isPowerOfTwo(ny) || !isPowerOfTwo(nz)) {
    throw std::invalid_argument(
        "PowerSpectrumMapping: fallback FFT requires power-of-two 3D lattice extents.");
  }
  for (std::size_t i = 0; i < nx; ++i) {
    for (std::size_t j = 0; j < ny; ++j) {
      fft1dInPlace(buf.data() + (i * ny + j) * nz, nz, 1, false);
    }
  }
  for (std::size_t i = 0; i < nx; ++i) {
    for (std::size_t k = 0; k < nz; ++k) {
      fft1dInPlace(buf.data() + i * ny * nz + k, ny, nz, false);
    }
  }
  for (std::size_t j = 0; j < ny; ++j) {
    for (std::size_t k = 0; k < nz; ++k) {
      fft1dInPlace(buf.data() + j * nz + k, nx, ny * nz, false);
    }
  }
  const double inv_n = 1.0 / static_cast<double>(nx * ny * nz);
  for (auto& z : buf) z *= inv_n;
}

inline double signedWaveNumber(std::size_t n, std::size_t N, double box_len) noexcept {
  const std::ptrdiff_t signed_n =
      (n <= N / 2) ? static_cast<std::ptrdiff_t>(n)
                   : static_cast<std::ptrdiff_t>(n) - static_cast<std::ptrdiff_t>(N);
  return (2.0 * std::numbers::pi / box_len) * static_cast<double>(signed_n);
}

}  // namespace detail

/// Core-integrated 3D isotropic radial power-spectrum diagnostic mapping.
///
/// Satisfies `kosmic::core::strategy::Mapping<Self, Context>` with
/// `input = Config`, `output = PowerSpectrumResult`, so it composes directly with
/// `PeriodicMappingRecorder` and stage diagnostics.
///
/// Uses the exact inverse Fourier convention of `GaussianRandomFieldStrategy`:
///   phi_hat(k) = (1 / N_tot) sum_x phi(x) exp(-i k . x),
///   P(k)       = V * <|phi_hat(k)|^2>_shell,
///   Delta^2(k) = k^3 P(k) / (2 pi^2).
template <typename Config, typename SourceSector, typename SourceField>
class PowerSpectrumMapping {
 public:
  using input = Config;
  using output = PowerSpectrumResult;
  using reads = core::law::ReadSet<
      core::law::Reads<SourceSector, SourceField, core::law::Global<core::law::Point>>>;

  explicit PowerSpectrumMapping(PowerSpectrumConfig cfg = {}) : cfg_(cfg) {}

  template <typename Context>
  [[nodiscard]] PowerSpectrumResult apply(const Context& ctx, const Config& config) const {
    const auto& l = config.lattice();
    static_assert(std::remove_cvref_t<decltype(l)>::dimension == 3,
                  "PowerSpectrumMapping requires a 3D UniformLattice.");
    if (cfg_.num_bins == 0) {
      throw std::invalid_argument("PowerSpectrumMapping: num_bins must be >= 1.");
    }

    const auto& src = config.template field<SourceSector, SourceField>();
    using Index = typename std::remove_cvref_t<decltype(src)>::index;
    constexpr core::lattice::LatticePlacement kPlacement = std::remove_cvref_t<decltype(src)>::field::placement;

    const auto ext = l.extents();
    const std::size_t nx = ext[0];
    const std::size_t ny = ext[1];
    const std::size_t nz = ext[2];
    const std::size_t n_tot = nx * ny * nz;

    const double lx = static_cast<double>(nx) * l.spacing(0);
    const double ly = static_cast<double>(ny) * l.spacing(1);
    const double lz = static_cast<double>(nz) * l.spacing(2);
    const double volume = lx * ly * lz;

    const double total_sites = kosmic::stdlib::detail::sumOverPhysicalElements<kPlacement>(
        ctx.backend(), l, KOSMIC_LAMBDA(Index) { return 1.0; });
    const double sum_val = kosmic::stdlib::detail::sumOverPhysicalElements<kPlacement>(
        ctx.backend(), l, KOSMIC_LAMBDA(Index s) { return static_cast<double>(src(s)); });
    const double mean = (total_sites > 0.0) ? (sum_val / total_sites) : 0.0;

    const double sum_var = kosmic::stdlib::detail::sumOverPhysicalElements<kPlacement>(
        ctx.backend(), l, KOSMIC_LAMBDA(Index s) {
          const double d = static_cast<double>(src(s)) - mean;
          return d * d;
        });

    PowerSpectrumResult out{};
    out.time = config.clock.t;
    out.step_count = config.clock.step;
    out.field_mean = mean;
    out.field_variance = (total_sites > 0.0) ? (sum_var / total_sites) : 0.0;

    std::vector<std::complex<double>> buf(n_tot, std::complex<double>(0.0, 0.0));
    std::complex<double>* raw = buf.data();
    const double offset = cfg_.subtract_mean ? mean : 0.0;
    kosmic::stdlib::detail::forEachPhysicalElement<kPlacement>(
        ctx.backend(), l, KOSMIC_LAMBDA(Index s) {
          raw[s.value] = std::complex<double>(static_cast<double>(src(s)) - offset, 0.0);
        });

    if constexpr (detail::HasForwardFft3DService<Context>) {
      ctx.fft().forward3D(buf, ext);
    } else {
      detail::forwardFft3dNormalized(buf, ext);
    }

    const double k_fund_x = 2.0 * std::numbers::pi / lx;
    const double k_fund_y = 2.0 * std::numbers::pi / ly;
    const double k_fund_z = 2.0 * std::numbers::pi / lz;
    const double k_min = std::min({k_fund_x, k_fund_y, k_fund_z});

    const double k_nyq_x = std::numbers::pi / l.spacing(0);
    const double k_nyq_y = std::numbers::pi / l.spacing(1);
    const double k_nyq_z = std::numbers::pi / l.spacing(2);
    const double k_max = std::sqrt(k_nyq_x * k_nyq_x + k_nyq_y * k_nyq_y + k_nyq_z * k_nyq_z);

    const std::size_t nbins = cfg_.num_bins;
    std::vector<double> k_accum(nbins, 0.0);
    std::vector<double> p_accum(nbins, 0.0);
    std::vector<std::size_t> counts(nbins, 0);

    const double log_kmin = std::log(k_min);
    const double log_span = std::log(k_max) - log_kmin;
    const double lin_span = k_max - k_min;

    double spectral_var = 0.0;
    for (std::size_t i = 0; i < nx; ++i) {
      const double kx = detail::signedWaveNumber(i, nx, lx);
      for (std::size_t j = 0; j < ny; ++j) {
        const double ky = detail::signedWaveNumber(j, ny, ly);
        for (std::size_t k = 0; k < nz; ++k) {
          const std::size_t idx = (i * ny + j) * nz + k;
          const double p2 = std::norm(buf[idx]);
          if (i == 0 && j == 0 && k == 0) {
            if (!cfg_.subtract_mean) spectral_var += p2;
            continue;
          }
          spectral_var += p2;

          const double kz = detail::signedWaveNumber(k, nz, lz);
          const double kmag = std::sqrt(kx * kx + ky * ky + kz * kz);
          if (kmag < k_min || kmag > k_max * (1.0 + 1.0e-12)) continue;

          double frac = 0.0;
          if (cfg_.use_log_bins && log_span > 0.0) {
            frac = (std::log(kmag) - log_kmin) / log_span;
          } else if (lin_span > 0.0) {
            frac = (kmag - k_min) / lin_span;
          }
          std::size_t bin = static_cast<std::size_t>(std::floor(frac * static_cast<double>(nbins)));
          if (bin >= nbins) bin = nbins - 1;

          k_accum[bin] += kmag;
          p_accum[bin] += volume * p2;
          ++counts[bin];
        }
      }
    }

    out.spectral_variance = spectral_var;
    out.k_bin.reserve(nbins);
    out.power.reserve(nbins);
    out.dimensionless_power.reserve(nbins);
    out.mode_counts.reserve(nbins);

    constexpr double kInvTwoPiSq = 1.0 / (2.0 * std::numbers::pi * std::numbers::pi);
    for (std::size_t b = 0; b < nbins; ++b) {
      if (counts[b] == 0) continue;
      const double inv_c = 1.0 / static_cast<double>(counts[b]);
      const double km = k_accum[b] * inv_c;
      const double pk = p_accum[b] * inv_c;
      out.k_bin.push_back(km);
      out.power.push_back(pk);
      out.dimensionless_power.push_back(km * km * km * pk * kInvTwoPiSq);
      out.mode_counts.push_back(counts[b]);
    }

    return out;
  }

  [[nodiscard]] const PowerSpectrumConfig& config() const noexcept { return cfg_; }
  void setConfig(PowerSpectrumConfig cfg) noexcept { cfg_ = cfg; }

 private:
  PowerSpectrumConfig cfg_{};
};

}  // namespace kosmic::stdlib::diagnostics
