#pragma once

#include <Kosmic/Lattice/Index.h>
#include <Kosmic/Configuration/Traversal.h>
#include <Kosmic/Lattice/StorageLattice.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <vector>

#include "Kosmic/Configuration/FieldConfiguration.h"
#include "Kosmic/Law/DynamicalLaw.h"
#include "Kosmic/Stage/Constraint.h"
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

namespace kosmic::stdlib::elliptic {

struct MultigridEllipticConfig {
  /// Screening mass squared mu^2 in (Laplacian - mu^2) u = rhs_scale * f.
  /// When 0.0, solves periodic Poisson with automatic zero-mean projection.
  double screening_mass_sq = 0.0;

  /// Multiplicative prefactor alpha on the source field f (e.g. 4*pi*G*a^2).
  double rhs_scale = 1.0;

  /// Relative L2 residual stopping tolerance: ||r||_2 / max(||alpha*f||_2, 1.0).
  double tolerance = 1.0e-10;

  /// Maximum number of V-cycles per apply() call.
  std::size_t max_cycles = 40;

  /// Pre- and post-smoothing red-black Gauss-Seidel sweeps per multigrid level.
  std::size_t pre_sweeps = 2;
  std::size_t post_sweeps = 2;

  /// Number of red-black Gauss-Seidel sweeps on the coarsest grid.
  std::size_t coarse_sweeps = 32;

  /// If true, warm-starts from the current values in SolutionField; otherwise zeros u first.
  bool warm_start = true;
};

struct MultigridSolveStats {
  std::size_t cycles = 0;
  double residual_l2 = 0.0;
  double relative_residual = 0.0;
  bool converged = false;
};

namespace detail {

struct GridLevel3D {
  std::size_t nx = 0;
  std::size_t ny = 0;
  std::size_t nz = 0;
  double hx = 1.0;
  double hy = 1.0;
  double hz = 1.0;
  std::vector<double> u;
  std::vector<double> rhs;
  std::vector<double> res;

  GridLevel3D(std::size_t x, std::size_t y, std::size_t z, double dx, double dy, double dz)
      : nx(x),
        ny(y),
        nz(z),
        hx(dx),
        hy(dy),
        hz(dz),
        u(x * y * z, 0.0),
        rhs(x * y * z, 0.0),
        res(x * y * z, 0.0) {}

  [[nodiscard]] std::size_t idx(std::size_t i, std::size_t j, std::size_t k) const noexcept {
    return (i * ny + j) * nz + k;
  }

  [[nodiscard]] std::size_t size() const noexcept { return nx * ny * nz; }
};

inline void subtractMean(std::vector<double>& v) noexcept {
  if (v.empty()) return;
  double sum = 0.0;
  for (double x : v) sum += x;
  const double mean = sum / static_cast<double>(v.size());
  for (double& x : v) x -= mean;
}

inline void smoothRedBlack(GridLevel3D& g, double mu_sq, std::size_t sweeps) noexcept {
  const double inv_hx2 = 1.0 / (g.hx * g.hx);
  const double inv_hy2 = 1.0 / (g.hy * g.hy);
  const double inv_hz2 = 1.0 / (g.hz * g.hz);
  const double inv_diag = 1.0 / (2.0 * (inv_hx2 + inv_hy2 + inv_hz2) + mu_sq);

  for (std::size_t s = 0; s < sweeps; ++s) {
    for (std::size_t color = 0; color < 2; ++color) {
      for (std::size_t i = 0; i < g.nx; ++i) {
        const std::size_t im = (i == 0) ? (g.nx - 1) : (i - 1);
        const std::size_t ip = (i + 1 == g.nx) ? 0 : (i + 1);
        for (std::size_t j = 0; j < g.ny; ++j) {
          const std::size_t jm = (j == 0) ? (g.ny - 1) : (j - 1);
          const std::size_t jp = (j + 1 == g.ny) ? 0 : (j + 1);
          const std::size_t k_start = (i + j + color) & 1U;
          for (std::size_t k = k_start; k < g.nz; k += 2) {
            const std::size_t km = (k == 0) ? (g.nz - 1) : (k - 1);
            const std::size_t kp = (k + 1 == g.nz) ? 0 : (k + 1);
            const double nbr =
                (g.u[g.idx(im, j, k)] + g.u[g.idx(ip, j, k)]) * inv_hx2 +
                (g.u[g.idx(i, jm, k)] + g.u[g.idx(i, jp, k)]) * inv_hy2 +
                (g.u[g.idx(i, j, km)] + g.u[g.idx(i, j, kp)]) * inv_hz2;
            const std::size_t id = g.idx(i, j, k);
            g.u[id] = (nbr - g.rhs[id]) * inv_diag;
          }
        }
      }
    }
  }
}

inline double computeResidual(GridLevel3D& g, double mu_sq) noexcept {
  const double inv_hx2 = 1.0 / (g.hx * g.hx);
  const double inv_hy2 = 1.0 / (g.hy * g.hy);
  const double inv_hz2 = 1.0 / (g.hz * g.hz);
  const double diag = 2.0 * (inv_hx2 + inv_hy2 + inv_hz2) + mu_sq;

  double sum_sq = 0.0;
  for (std::size_t i = 0; i < g.nx; ++i) {
    const std::size_t im = (i == 0) ? (g.nx - 1) : (i - 1);
    const std::size_t ip = (i + 1 == g.nx) ? 0 : (i + 1);
    for (std::size_t j = 0; j < g.ny; ++j) {
      const std::size_t jm = (j == 0) ? (g.ny - 1) : (j - 1);
      const std::size_t jp = (j + 1 == g.ny) ? 0 : (j + 1);
      for (std::size_t k = 0; k < g.nz; ++k) {
        const std::size_t km = (k == 0) ? (g.nz - 1) : (k - 1);
        const std::size_t kp = (k + 1 == g.nz) ? 0 : (k + 1);
        const std::size_t id = g.idx(i, j, k);
        const double lu =
            (g.u[g.idx(im, j, k)] + g.u[g.idx(ip, j, k)]) * inv_hx2 +
            (g.u[g.idx(i, jm, k)] + g.u[g.idx(i, jp, k)]) * inv_hy2 +
            (g.u[g.idx(i, j, km)] + g.u[g.idx(i, j, kp)]) * inv_hz2 - diag * g.u[id];
        const double r = g.rhs[id] - lu;
        g.res[id] = r;
        sum_sq += r * r;
      }
    }
  }
  return std::sqrt(sum_sq / static_cast<double>(g.size()));
}

inline void restrictFullWeighting(const GridLevel3D& fine, GridLevel3D& coarse) noexcept {
  constexpr double w1d[3] = {0.25, 0.5, 0.25};
  for (std::size_t I = 0; I < coarse.nx; ++I) {
    const std::size_t fi = 2 * I;
    const std::size_t fx[3] = {(fi == 0) ? (fine.nx - 1) : (fi - 1), fi,
                               (fi + 1 == fine.nx) ? 0 : (fi + 1)};
    for (std::size_t J = 0; J < coarse.ny; ++J) {
      const std::size_t fj = 2 * J;
      const std::size_t fy[3] = {(fj == 0) ? (fine.ny - 1) : (fj - 1), fj,
                                 (fj + 1 == fine.ny) ? 0 : (fj + 1)};
      for (std::size_t K = 0; K < coarse.nz; ++K) {
        const std::size_t fk = 2 * K;
        const std::size_t fz[3] = {(fk == 0) ? (fine.nz - 1) : (fk - 1), fk,
                                   (fk + 1 == fine.nz) ? 0 : (fk + 1)};
        double sum = 0.0;
        for (int a = 0; a < 3; ++a) {
          for (int b = 0; b < 3; ++b) {
            const double wab = w1d[a] * w1d[b];
            for (int c = 0; c < 3; ++c) {
              sum += wab * w1d[c] * fine.res[fine.idx(fx[a], fy[b], fz[c])];
            }
          }
        }
        coarse.rhs[coarse.idx(I, J, K)] = sum;
      }
    }
  }
}

inline void prolongateAddTrilinear(const GridLevel3D& coarse, GridLevel3D& fine) noexcept {
  for (std::size_t i = 0; i < fine.nx; ++i) {
    const std::size_t I0 = i / 2;
    const std::size_t I1 = (I0 + 1 == coarse.nx) ? 0 : (I0 + 1);
    const double tx = (i & 1U) ? 0.5 : 0.0;
    const double wx0 = 1.0 - tx;
    const double wx1 = tx;
    for (std::size_t j = 0; j < fine.ny; ++j) {
      const std::size_t J0 = j / 2;
      const std::size_t J1 = (J0 + 1 == coarse.ny) ? 0 : (J0 + 1);
      const double ty = (j & 1U) ? 0.5 : 0.0;
      const double wy0 = 1.0 - ty;
      const double wy1 = ty;
      for (std::size_t k = 0; k < fine.nz; ++k) {
        const std::size_t K0 = k / 2;
        const std::size_t K1 = (K0 + 1 == coarse.nz) ? 0 : (K0 + 1);
        const double tz = (k & 1U) ? 0.5 : 0.0;
        const double wz0 = 1.0 - tz;
        const double wz1 = tz;

        const double c000 = coarse.u[coarse.idx(I0, J0, K0)];
        const double c001 = coarse.u[coarse.idx(I0, J0, K1)];
        const double c010 = coarse.u[coarse.idx(I0, J1, K0)];
        const double c011 = coarse.u[coarse.idx(I0, J1, K1)];
        const double c100 = coarse.u[coarse.idx(I1, J0, K0)];
        const double c101 = coarse.u[coarse.idx(I1, J0, K1)];
        const double c110 = coarse.u[coarse.idx(I1, J1, K0)];
        const double c111 = coarse.u[coarse.idx(I1, J1, K1)];

        const double val =
            wx0 * (wy0 * (wz0 * c000 + wz1 * c001) + wy1 * (wz0 * c010 + wz1 * c011)) +
            wx1 * (wy0 * (wz0 * c100 + wz1 * c101) + wy1 * (wz0 * c110 + wz1 * c111));
        fine.u[fine.idx(i, j, k)] += val;
      }
    }
  }
}

inline void vCycle(std::vector<GridLevel3D>& levels, std::size_t lvl,
                   const MultigridEllipticConfig& cfg) noexcept {
  GridLevel3D& g = levels[lvl];
  if (lvl + 1 == levels.size()) {
    smoothRedBlack(g, cfg.screening_mass_sq, cfg.coarse_sweeps);
    if (cfg.screening_mass_sq == 0.0) {
      subtractMean(g.u);
    }
    return;
  }

  smoothRedBlack(g, cfg.screening_mass_sq, cfg.pre_sweeps);
  computeResidual(g, cfg.screening_mass_sq);

  GridLevel3D& coarse = levels[lvl + 1];
  restrictFullWeighting(g, coarse);
  if (cfg.screening_mass_sq == 0.0) {
    subtractMean(coarse.rhs);
  }
  std::fill(coarse.u.begin(), coarse.u.end(), 0.0);

  vCycle(levels, lvl + 1, cfg);

  prolongateAddTrilinear(coarse, g);
  smoothRedBlack(g, cfg.screening_mass_sq, cfg.post_sweeps);
  if (cfg.screening_mass_sq == 0.0) {
    subtractMean(g.u);
  }
}

}  // namespace detail

/// Core-integrated 3D periodic geometric multigrid elliptic solver.
/// Satisfies `kosmic::core::strategy::InPlace<Self, Context>`.
/// Solves (Laplacian - screening_mass_sq) u = rhs_scale * f on a 3D UniformLattice.
template <typename Config, typename SolutionSector, typename SolutionField,
          typename SourceSector, typename SourceField>
class MultigridEllipticStrategy {
 public:
  using input = Config;
  using output = Config;

  using reads = core::law::ReadSet<
      core::law::Reads<SourceSector, SourceField, core::law::Point>,
      core::law::Reads<SolutionSector, SolutionField, core::law::Star<1>>>;
  using writes = core::law::WriteSet<
      core::law::AccumulatesRate<SolutionSector, SolutionField>>;

  explicit MultigridEllipticStrategy(MultigridEllipticConfig cfg = {}) : cfg_(cfg) {}

  template <typename Context>
  void apply(const Context& ctx, Config& config) {
    const auto& l = config.lattice();
    static_assert(std::remove_cvref_t<decltype(l)>::dimension == 3,
                  "MultigridEllipticStrategy requires a 3D UniformLattice.");
    if (cfg_.screening_mass_sq < 0.0) {
      throw std::invalid_argument("MultigridEllipticStrategy: screening_mass_sq must be >= 0.");
    }

    const auto& sol = config.template field<SolutionSector, SolutionField>();
    const auto& src = config.template field<SourceSector, SourceField>();
    using Index = typename std::remove_cvref_t<decltype(sol)>::index;
    constexpr core::lattice::LatticePlacement kPlacement = std::remove_cvref_t<decltype(sol)>::field::placement;

    ensureHierarchy(l);
    auto& fine = levels_.front();

    // Extract source & initial guess from FieldConfiguration via core owned traversal.
    const double rhs_scale = cfg_.rhs_scale;
    const bool warm = cfg_.warm_start;
    double* fine_u = fine.u.data();
    double* fine_rhs = fine.rhs.data();
    kosmic::stdlib::detail::forEachPhysicalElement<kPlacement>(
        ctx.backend(), l, KOSMIC_LAMBDA(Index s) {
          fine_rhs[s.value] = rhs_scale * static_cast<double>(src(s));
          fine_u[s.value] = warm ? static_cast<double>(sol(s)) : 0.0;
        });

    if (cfg_.screening_mass_sq == 0.0) {
      detail::subtractMean(fine.rhs);
      detail::subtractMean(fine.u);
    }

    double rhs_sq_sum = 0.0;
    for (double v : fine.rhs) rhs_sq_sum += v * v;
    const double rhs_norm = std::sqrt(rhs_sq_sum / static_cast<double>(fine.size()));
    const double denom = std::max(rhs_norm, 1.0);

    MultigridSolveStats stats{};
    stats.residual_l2 = detail::computeResidual(fine, cfg_.screening_mass_sq);
    stats.relative_residual = stats.residual_l2 / denom;
    stats.converged = (stats.relative_residual <= cfg_.tolerance);

    for (std::size_t cyc = 0; cyc < cfg_.max_cycles && !stats.converged; ++cyc) {
      detail::vCycle(levels_, 0, cfg_);
      stats.cycles = cyc + 1;
      stats.residual_l2 = detail::computeResidual(fine, cfg_.screening_mass_sq);
      stats.relative_residual = stats.residual_l2 / denom;
      if (stats.relative_residual <= cfg_.tolerance) {
        stats.converged = true;
      }
    }

    // Scatter converged solution back into FieldConfiguration via core owned traversal.
    using SolValue = typename std::remove_cvref_t<decltype(sol)>::valueType;
    kosmic::stdlib::detail::forEachPhysicalElement<kPlacement>(
        ctx.backend(), l, KOSMIC_LAMBDA(Index s) {
          sol(s) = static_cast<SolValue>(fine_u[s.value]);
        });

    last_stats_ = stats;
  }

  [[nodiscard]] const MultigridSolveStats& lastStats() const noexcept { return last_stats_; }
  [[nodiscard]] const MultigridEllipticConfig& config() const noexcept { return cfg_; }
  void setConfig(MultigridEllipticConfig cfg) noexcept { cfg_ = cfg; }

 private:
  template <typename Lattice>
  void ensureHierarchy(const Lattice& l) {
    const auto ext = l.extents();
    const double hx = l.spacing(0);
    const double hy = l.spacing(1);
    const double hz = l.spacing(2);

    if (!levels_.empty() && levels_[0].nx == ext[0] && levels_[0].ny == ext[1] &&
        levels_[0].nz == ext[2] && levels_[0].hx == hx && levels_[0].hy == hy &&
        levels_[0].hz == hz) {
      return;
    }

    levels_.clear();
    std::size_t nx = ext[0];
    std::size_t ny = ext[1];
    std::size_t nz = ext[2];
    double dx = hx;
    double dy = hy;
    double dz = hz;
    levels_.emplace_back(nx, ny, nz, dx, dy, dz);

    while ((nx % 2 == 0) && (ny % 2 == 0) && (nz % 2 == 0) && nx >= 4 && ny >= 4 && nz >= 4) {
      nx /= 2;
      ny /= 2;
      nz /= 2;
      dx *= 2.0;
      dy *= 2.0;
      dz *= 2.0;
      levels_.emplace_back(nx, ny, nz, dx, dy, dz);
    }
  }

  MultigridEllipticConfig cfg_{};
  std::vector<detail::GridLevel3D> levels_{};
  MultigridSolveStats last_stats_{};
};

/// Core-integrated stage constraint measuring the discrete L2 residual of
/// (Laplacian - screening_mass_sq) u = rhs_scale * f directly on FieldConfiguration.
/// Satisfies `kosmic::core::stage::Constraint<Self, Config, Context>`.
template <typename SolutionSector, typename SolutionField,
          typename SourceSector, typename SourceField>
class EllipticResidualConstraint {
 public:
  using reads = core::law::ReadSet<
      core::law::Reads<SolutionSector, SolutionField, core::law::Star<1>>,
      core::law::Reads<SourceSector, SourceField, core::law::Point>>;

  static constexpr std::string_view name = "elliptic_residual_l2";

  explicit EllipticResidualConstraint(double screening_mass_sq = 0.0,
                                      double rhs_scale = 1.0) noexcept
      : screening_mass_sq_(screening_mass_sq), rhs_scale_(rhs_scale) {}

  template <typename Context, typename Config>
  [[nodiscard]] double evaluate(const Context& ctx, const Config& config) const {
    const auto& l = config.lattice();
    const auto& u = config.template field<SolutionSector, SolutionField>();
    const auto& f = config.template field<SourceSector, SourceField>();

    using Lattice = std::remove_cvref_t<decltype(l)>;
    using Index = typename std::remove_cvref_t<decltype(u)>::index;
    constexpr std::size_t D = Lattice::dimension;
    constexpr core::lattice::LatticePlacement kPlacement = std::remove_cvref_t<decltype(u)>::field::placement;

    std::array<double, D> inv_h2{};
    for (std::size_t axis = 0; axis < D; ++axis) {
      const double h = l.spacing(axis);
      inv_h2[axis] = 1.0 / (h * h);
    }

    const double total_sites = kosmic::stdlib::detail::sumOverPhysicalElements<kPlacement>(
        ctx.backend(), l, KOSMIC_LAMBDA(Index) { return 1.0; });
    if (total_sites <= 0.0) return 0.0;

    const double rhs_scale = rhs_scale_;
    double rhs_mean = 0.0;
    if (screening_mass_sq_ == 0.0) {
      const double rhs_sum = kosmic::stdlib::detail::sumOverPhysicalElements<kPlacement>(
          ctx.backend(), l, KOSMIC_LAMBDA(Index s) {
            return rhs_scale * static_cast<double>(f(s));
          });
      rhs_mean = rhs_sum / total_sites;
    }

    const double mu_sq = screening_mass_sq_;
    const double sum_sq = kosmic::stdlib::detail::sumOverPhysicalElements<kPlacement>(
        ctx.backend(), l, KOSMIC_LAMBDA(Index s) {
          const double uc = static_cast<double>(u(s));
          double lap = 0.0;
          for (std::size_t axis = 0; axis < D; ++axis) {
            const Index sm = l.neighbour(s, axis, core::lattice::Side::LOWER);
            const Index sp = l.neighbour(s, axis, core::lattice::Side::UPPER);
            lap += (static_cast<double>(u(sm)) + static_cast<double>(u(sp)) - 2.0 * uc) *
                   inv_h2[axis];
          }
          const double lhs = lap - mu_sq * uc;
          const double rhs = rhs_scale * static_cast<double>(f(s)) - rhs_mean;
          const double r = lhs - rhs;
          return r * r;
        });

    return std::sqrt(sum_sq / total_sites);
  }

 private:
  double screening_mass_sq_ = 0.0;
  double rhs_scale_ = 1.0;
};

}  // namespace kosmic::stdlib::elliptic
