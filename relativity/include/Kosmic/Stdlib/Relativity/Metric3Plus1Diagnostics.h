#pragma once

#include <Kosmic/Configuration/Traversal.h>
#include <Kosmic/Lattice/StorageLattice.h>
#include <array>
#include <cmath>
#include <cstddef>
#include <string_view>
#include <type_traits>

#include "Kosmic/Configuration/FieldConfiguration.h"
#include "Kosmic/Law/DynamicalLaw.h"
#include "Kosmic/Stage/Constraint.h"
#include "Kosmic/Stdlib/Gw/PassiveGwStrategy.h"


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

namespace kosmic::stdlib::relativity {

using MetricTensor3 = gw::SymTensor3;  ///< Voigt order: {xx, yy, zz, xy, xz, yz}.

/// Determinant of a symmetric 3x3 spatial metric gamma_{ij}.
[[nodiscard]] inline double determinant3(const MetricTensor3& g) noexcept {
  const double xx = g[0], yy = g[1], zz = g[2];
  const double xy = g[3], xz = g[4], yz = g[5];
  return xx * (yy * zz - yz * yz) - xy * (xy * zz - yz * xz) + xz * (xy * yz - yy * xz);
}

/// Inverse of a symmetric 3x3 spatial metric gamma^{ij}.
[[nodiscard]] inline MetricTensor3 inverse3(const MetricTensor3& g) noexcept {
  const double det = determinant3(g);
  const double inv_det = (std::abs(det) > 1.0e-30) ? (1.0 / det) : 0.0;
  const double xx = g[0], yy = g[1], zz = g[2];
  const double xy = g[3], xz = g[4], yz = g[5];
  return MetricTensor3{{
      (yy * zz - yz * yz) * inv_det,
      (xx * zz - xz * xz) * inv_det,
      (xx * yy - xy * xy) * inv_det,
      (xz * yz - xy * zz) * inv_det,
      (xy * yz - xz * yy) * inv_det,
      (xy * xz - xx * yz) * inv_det,
  }};
}

/// Trace gamma^{ij} K_{ij} of a symmetric tensor K_{ij} with inverse metric gamma^{ij}.
[[nodiscard]] inline double trace3(const MetricTensor3& g_inv, const MetricTensor3& k) noexcept {
  return g_inv[0] * k[0] + g_inv[1] * k[1] + g_inv[2] * k[2] +
         2.0 * (g_inv[3] * k[3] + g_inv[4] * k[4] + g_inv[5] * k[5]);
}

/// Full contraction K_{ij} K^{ij} = gamma^{im} gamma^{jn} K_{ij} K_{mn}.
[[nodiscard]] inline double contractSq3(const MetricTensor3& g_inv,
                                        const MetricTensor3& k) noexcept {
  auto at = [](const MetricTensor3& m, int i, int j) noexcept -> double {
    if (i == j) return m[static_cast<std::size_t>(i)];
    if ((i == 0 && j == 1) || (i == 1 && j == 0)) return m[3];
    if ((i == 0 && j == 2) || (i == 2 && j == 0)) return m[4];
    return m[5];
  };

  double k_up[3][3]{};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      double s = 0.0;
      for (int m = 0; m < 3; ++m) {
        for (int n = 0; n < 3; ++n) {
          s += at(g_inv, i, m) * at(g_inv, j, n) * at(k, m, n);
        }
      }
      k_up[i][j] = s;
    }
  }

  double acc = 0.0;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) acc += at(k, i, j) * k_up[i][j];
  return acc;
}

/// Core-integrated ADM Hamiltonian constraint stage check:
///   H = R^{(3)} + K^2 - K_{ij} K^{ij} - (2 / M_Pl^2) * rho_energy = 0
/// where `RicciField` and `EnergyDensityField` are scalar fields on `FieldConfiguration`
/// and `GammaField`, `KField` have `value_type = MetricTensor3`.
/// Satisfies `kosmic::core::stage::Constraint<Self, Config, Context>`.
template <typename MetricSector, typename GammaField, typename KField, typename RicciField,
          typename MatterSector, typename EnergyDensityField>
class AdmHamiltonianConstraint {
 public:
  using reads = core::law::ReadSet<
      core::law::Reads<MetricSector, GammaField, core::law::Point>,
      core::law::Reads<MetricSector, KField, core::law::Point>,
      core::law::Reads<MetricSector, RicciField, core::law::Point>,
      core::law::Reads<MatterSector, EnergyDensityField, core::law::Point>>;

  static constexpr std::string_view name = "adm_hamiltonian_constraint_l2";

  explicit AdmHamiltonianConstraint(double m_pl = 1.0) noexcept : m_pl_(m_pl) {}

  template <typename Context, typename Config>
  [[nodiscard]] double evaluate(const Context& ctx, const Config& config) const {
    const auto& l = config.lattice();
    const auto& gamma = config.template field<MetricSector, GammaField>();
    const auto& k_ext = config.template field<MetricSector, KField>();
    const auto& ricci = config.template field<MetricSector, RicciField>();
    const auto& rho = config.template field<MatterSector, EnergyDensityField>();

    using Index = typename std::remove_cvref_t<decltype(gamma)>::index;
    constexpr core::lattice::LatticePlacement kP = std::remove_cvref_t<decltype(gamma)>::field::placement;

    const double total_sites = kosmic::stdlib::detail::sumOverPhysicalElements<kP>(
        ctx.backend(), l, KOSMIC_LAMBDA(Index) { return 1.0; });
    if (total_sites <= 0.0) return 0.0;

    const double two_inv_mpl2 = 2.0 / (m_pl_ * m_pl_);
    const double sum_sq = kosmic::stdlib::detail::sumOverPhysicalElements<kP>(
        ctx.backend(), l, KOSMIC_LAMBDA(Index s) {
          const MetricTensor3 g_inv = inverse3(gamma(s));
          const double tr_k = trace3(g_inv, k_ext(s));
          const double k_ij_kij = contractSq3(g_inv, k_ext(s));
          const double h =
              static_cast<double>(ricci(s)) + tr_k * tr_k - k_ij_kij -
              two_inv_mpl2 * static_cast<double>(rho(s));
          return h * h;
        });

    return std::sqrt(sum_sq / total_sites);
  }

 private:
  double m_pl_ = 1.0;
};

}  // namespace kosmic::stdlib::relativity
