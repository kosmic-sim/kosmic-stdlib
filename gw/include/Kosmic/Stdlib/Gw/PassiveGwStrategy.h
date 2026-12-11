#pragma once

#include <Kosmic/Configuration/Traversal.h>
#include <Kosmic/Lattice/StorageLattice.h>
#include <algorithm>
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
#include "Kosmic/Stdlib/Operators/CovariantAndVectorOperators.h"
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

namespace kosmic::stdlib::gw {

/// Symmetric 3x3 tensor stored in Voigt order: {xx, yy, zz, xy, xz, yz}.
struct SymTensor3 {
  std::array<double, 6> c{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

  [[nodiscard]] double& operator[](std::size_t i) noexcept { return c[i]; }
  [[nodiscard]] const double& operator[](std::size_t i) const noexcept { return c[i]; }

  [[nodiscard]] SymTensor3 operator+(const SymTensor3& o) const noexcept {
    SymTensor3 r{};
    for (std::size_t i = 0; i < 6; ++i) r.c[i] = c[i] + o.c[i];
    return r;
  }
  [[nodiscard]] SymTensor3 operator-(const SymTensor3& o) const noexcept {
    SymTensor3 r{};
    for (std::size_t i = 0; i < 6; ++i) r.c[i] = c[i] - o.c[i];
    return r;
  }
  [[nodiscard]] SymTensor3 operator*(double s) const noexcept {
    SymTensor3 r{};
    for (std::size_t i = 0; i < 6; ++i) r.c[i] = c[i] * s;
    return r;
  }
  SymTensor3& operator+=(const SymTensor3& o) noexcept {
    for (std::size_t i = 0; i < 6; ++i) c[i] += o.c[i];
    return *this;
  }
  [[nodiscard]] friend SymTensor3 operator*(double s, const SymTensor3& t) noexcept { return t * s; }
};

struct GwSpectrumResult {
  double time = 0.0;
  std::size_t step_count = 0;
  double total_gw_energy_density = 0.0;
  std::vector<double> k_bin;
  std::vector<double> omega_gw;  ///< (1 / rho_crit) * d rho_GW / d ln k.
  std::vector<std::size_t> mode_counts;
};

namespace detail {

inline bool isPow2(std::size_t n) noexcept { return n > 0 && (n & (n - 1)) == 0; }

inline void fft1d(std::complex<double>* data, std::size_t n, std::size_t stride) noexcept {
  for (std::size_t i = 1, j = 0; i < n; ++i) {
    std::size_t bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) std::swap(data[i * stride], data[j * stride]);
  }
  for (std::size_t len = 2; len <= n; len <<= 1) {
    const double ang = -2.0 * std::numbers::pi / static_cast<double>(len);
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

inline void forwardFft3dNormalized(std::vector<std::complex<double>>& buf,
                                   const std::array<std::size_t, 3>& ext) {
  const std::size_t nx = ext[0], ny = ext[1], nz = ext[2];
  if (!isPow2(nx) || !isPow2(ny) || !isPow2(nz)) {
    throw std::invalid_argument("GwSpectrumMapping: requires power-of-two 3D lattice extents.");
  }
  for (std::size_t i = 0; i < nx; ++i)
    for (std::size_t j = 0; j < ny; ++j) fft1d(buf.data() + (i * ny + j) * nz, nz, 1);
  for (std::size_t i = 0; i < nx; ++i)
    for (std::size_t k = 0; k < nz; ++k) fft1d(buf.data() + i * ny * nz + k, ny, nz);
  for (std::size_t j = 0; j < ny; ++j)
    for (std::size_t k = 0; k < nz; ++k) fft1d(buf.data() + j * nz + k, nx, ny * nz);
  const double inv_n = 1.0 / static_cast<double>(nx * ny * nz);
  for (auto& z : buf) z *= inv_n;
}

inline double signedK(std::size_t n, std::size_t N, double L) noexcept {
  const std::ptrdiff_t sn =
      (n <= N / 2) ? static_cast<std::ptrdiff_t>(n)
                   : static_cast<std::ptrdiff_t>(n) - static_cast<std::ptrdiff_t>(N);
  return (2.0 * std::numbers::pi / L) * static_cast<double>(sn);
}

/// Applies the transverse-traceless projector Lambda_{ij,lm}(k_hat) to a complex 3x3 symmetric
/// tensor (Voigt order {xx, yy, zz, xy, xz, yz}) and returns sum_{i,j} |T^{TT}_{ij}|^2.
inline double ttProjectedNormSq(const std::array<std::complex<double>, 6>& v, double kx, double ky,
                                double kz) noexcept {
  const double k2 = kx * kx + ky * ky + kz * kz;
  if (k2 <= 0.0) return 0.0;
  const double inv_k2 = 1.0 / k2;
  const std::array<double, 3> khat = {kx * std::sqrt(inv_k2), ky * std::sqrt(inv_k2),
                                      kz * std::sqrt(inv_k2)};

  double P[3][3];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) P[i][j] = (i == j ? 1.0 : 0.0) - khat[i] * khat[j];

  std::complex<double> T[3][3] = {
      {v[0], v[3], v[4]},
      {v[3], v[1], v[5]},
      {v[4], v[5], v[2]},
  };

  // M = P * T * P
  std::complex<double> PT[3][3]{};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      for (int m = 0; m < 3; ++m) PT[i][j] += P[i][m] * T[m][j];

  std::complex<double> M[3][3]{};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      for (int m = 0; m < 3; ++m) M[i][j] += PT[i][m] * P[m][j];

  const std::complex<double> trace = M[0][0] + M[1][1] + M[2][2];
  double norm_sq = 0.0;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      const auto tt = M[i][j] - 0.5 * P[i][j] * trace;
      norm_sq += std::norm(tt);
    }
  }
  return norm_sq;
}

}  // namespace detail

/// Core-integrated passive gravitational-wave tensor evolution strategy (Garcia-Bellido et al.):
///   d u_{ij} / dt  = pi_{ij}
///   d pi_{ij} / dt = Laplacian2(u_{ij}) - friction * pi_{ij} + source_prefactor * (d_i phi d_j phi)
///
/// Operates directly on `FieldConfiguration` where `UField` and `PiField` have `value_type = SymTensor3`.
/// Satisfies `kosmic::core::strategy::InPlace<Self, Context>`.
template <typename Config, typename GwSector, typename UField, typename PiField,
          typename SourceSector, typename SourcePhiField>
class PassiveGwEvolutionStrategy {
 public:
  using input = Config;
  using output = Config;

  using reads = core::law::ReadSet<
      core::law::Reads<GwSector, UField, core::law::Star<1>>,
      core::law::Reads<GwSector, PiField, core::law::Point>,
      core::law::Reads<SourceSector, SourcePhiField, core::law::Star<1>>>;
  using writes = core::law::WriteSet<
      core::law::AccumulatesCoordinate<GwSector, UField>,
      core::law::AccumulatesMomentum<GwSector, PiField>>;

  explicit PassiveGwEvolutionStrategy(double source_prefactor = 2.0,
                                      double hubble_friction = 0.0) noexcept
      : source_prefactor_(source_prefactor), friction_(hubble_friction) {}

  template <typename Context>
  void step(const Context& ctx, Config& config, double dt) const {
    const auto& l = config.lattice();
    static_assert(std::remove_cvref_t<decltype(l)>::dimension == 3,
                  "PassiveGwEvolutionStrategy requires a 3D UniformLattice.");

    const auto& u = config.template field<GwSector, UField>();
    const auto& pi = config.template field<GwSector, PiField>();
    const auto& phi = config.template field<SourceSector, SourcePhiField>();

    using Index = typename std::remove_cvref_t<decltype(u)>::index;
    constexpr core::lattice::LatticePlacement kP = std::remove_cvref_t<decltype(u)>::field::placement;

    const double src_pref = source_prefactor_;
    const double damp = 1.0 / (1.0 + 0.5 * friction_ * dt);
    const double damp_num = 1.0 - 0.5 * friction_ * dt;

    // Velocity-Verlet kick-drift-kick on passive tensor sector.
    auto kick = [&](double half_dt) {
      kosmic::stdlib::detail::forEachPhysicalElement<kP>(
          ctx.backend(), l, KOSMIC_LAMBDA(Index s) {
            const auto lap = operators::Laplacian2::apply(l, u, s);
            const double gx = static_cast<double>(operators::CentralDiff::apply(l, phi, s, 0));
            const double gy = static_cast<double>(operators::CentralDiff::apply(l, phi, s, 1));
            const double gz = static_cast<double>(operators::CentralDiff::apply(l, phi, s, 2));

            const SymTensor3 src{{gx * gx, gy * gy, gz * gz, gx * gy, gx * gz, gy * gz}};
            const SymTensor3 force = lap + src_pref * src;
            pi(s) = (pi(s) * damp_num + force * half_dt) * damp;
          });
    };

    kick(0.5 * dt);
    kosmic::stdlib::detail::forEachPhysicalElement<kP>(
        ctx.backend(), l, KOSMIC_LAMBDA(Index s) { u(s) += pi(s) * dt; });
    kick(0.5 * dt);
  }

  template <typename Context>
  void apply(const Context& ctx, Config& config) const {
    step(ctx, config, config.clock.dt);
  }

  void setHubbleFriction(double friction) noexcept { friction_ = friction; }
  void setSourcePrefactor(double pref) noexcept { source_prefactor_ = pref; }

 private:
  double source_prefactor_ = 2.0;
  double friction_ = 0.0;
};

/// Core-integrated k-space transverse-traceless GW energy spectrum mapping:
///   rho_GW = (M_Pl^2 / (4 a^2)) * <|pi^{TT}_{ij}|^2>
///   Omega_GW(k) = (1 / rho_crit) * d rho_GW / d ln k
/// Satisfies `kosmic::core::strategy::Mapping<Self, Context>`.
template <typename Config, typename GwSector, typename PiField>
class GwSpectrumMapping {
 public:
  using input = Config;
  using output = GwSpectrumResult;
  using reads = core::law::ReadSet<
      core::law::Reads<GwSector, PiField, core::law::Global<core::law::Point>>>;

  explicit GwSpectrumMapping(std::size_t num_bins = 12, double m_pl = 1.0,
                             double rho_crit = 1.0, double scale_factor = 1.0) noexcept
      : num_bins_(num_bins), m_pl_(m_pl), rho_crit_(rho_crit), a_(scale_factor) {}

  template <typename Context>
  [[nodiscard]] GwSpectrumResult apply(const Context& ctx, const Config& config) const {
    const auto& l = config.lattice();
    static_assert(std::remove_cvref_t<decltype(l)>::dimension == 3,
                  "GwSpectrumMapping requires a 3D UniformLattice.");

    const auto& pi = config.template field<GwSector, PiField>();
    using Index = typename std::remove_cvref_t<decltype(pi)>::index;
    constexpr core::lattice::LatticePlacement kP = std::remove_cvref_t<decltype(pi)>::field::placement;

    const auto ext = l.extents();
    const std::size_t nx = ext[0], ny = ext[1], nz = ext[2];
    const std::size_t n_tot = nx * ny * nz;
    const double lx = static_cast<double>(nx) * l.spacing(0);
    const double ly = static_cast<double>(ny) * l.spacing(1);
    const double lz = static_cast<double>(nz) * l.spacing(2);
    const double volume = lx * ly * lz;

    std::array<std::vector<std::complex<double>>, 6> kbuf;
    for (std::size_t c = 0; c < 6; ++c) {
      kbuf[c].assign(n_tot, std::complex<double>(0.0, 0.0));
      std::complex<double>* raw = kbuf[c].data();
      kosmic::stdlib::detail::forEachPhysicalElement<kP>(
          ctx.backend(), l, KOSMIC_LAMBDA(Index s) { raw[s.value] = std::complex<double>(pi(s)[c], 0.0); });
      detail::forwardFft3dNormalized(kbuf[c], ext);
    }

    const double k_min =
        std::min({2.0 * std::numbers::pi / lx, 2.0 * std::numbers::pi / ly, 2.0 * std::numbers::pi / lz});
    const double k_max =
        std::sqrt(std::pow(std::numbers::pi / l.spacing(0), 2) +
                  std::pow(std::numbers::pi / l.spacing(1), 2) +
                  std::pow(std::numbers::pi / l.spacing(2), 2));

    std::vector<double> k_acc(num_bins_, 0.0);
    std::vector<double> tt_acc(num_bins_, 0.0);
    std::vector<std::size_t> counts(num_bins_, 0);
    double total_tt_sq = 0.0;

    for (std::size_t i = 0; i < nx; ++i) {
      const double kx = detail::signedK(i, nx, lx);
      for (std::size_t j = 0; j < ny; ++j) {
        const double ky = detail::signedK(j, ny, ly);
        for (std::size_t k = 0; k < nz; ++k) {
          if (i == 0 && j == 0 && k == 0) continue;
          const std::size_t idx = (i * ny + j) * nz + k;
          const double kz = detail::signedK(k, nz, lz);
          const double kmag = std::sqrt(kx * kx + ky * ky + kz * kz);
          const std::array<std::complex<double>, 6> v = {
              kbuf[0][idx], kbuf[1][idx], kbuf[2][idx], kbuf[3][idx], kbuf[4][idx], kbuf[5][idx]};
          const double tt2 = detail::ttProjectedNormSq(v, kx, ky, kz);
          total_tt_sq += tt2;

          double frac = (k_max > k_min) ? ((kmag - k_min) / (k_max - k_min)) : 0.0;
          std::size_t bin = static_cast<std::size_t>(std::floor(frac * static_cast<double>(num_bins_)));
          if (bin >= num_bins_) bin = num_bins_ - 1;
          k_acc[bin] += kmag;
          tt_acc[bin] += tt2;
          ++counts[bin];
        }
      }
    }

    GwSpectrumResult out{};
    out.time = config.clock.t;
    out.step_count = config.clock.step;
    const double rho_pref = (m_pl_ * m_pl_) / (4.0 * a_ * a_);
    out.total_gw_energy_density = rho_pref * total_tt_sq;

    constexpr double kInvTwoPiSq = 1.0 / (2.0 * std::numbers::pi * std::numbers::pi);
    for (std::size_t b = 0; b < num_bins_; ++b) {
      if (counts[b] == 0) continue;
      const double inv_c = 1.0 / static_cast<double>(counts[b]);
      const double km = k_acc[b] * inv_c;
      const double mean_tt2 = tt_acc[b] * inv_c;
      const double d_rho_dlnk = rho_pref * (km * km * km * kInvTwoPiSq) * (volume * mean_tt2);
      out.k_bin.push_back(km);
      out.omega_gw.push_back((rho_crit_ > 0.0) ? (d_rho_dlnk / rho_crit_) : d_rho_dlnk);
      out.mode_counts.push_back(counts[b]);
    }
    return out;
  }

 private:
  std::size_t num_bins_ = 12;
  double m_pl_ = 1.0;
  double rho_crit_ = 1.0;
  double a_ = 1.0;
};

}  // namespace kosmic::stdlib::gw
