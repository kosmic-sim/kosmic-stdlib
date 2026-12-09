#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <queue>
#include <type_traits>
#include <vector>

#include "Kosmic/Configuration/FieldConfiguration.h"
#include "Kosmic/Law/DynamicalLaw.h"
#include "Kosmic/Strategy/Strategy.h"

namespace kosmic::stdlib::diagnostics {

struct OverdensityClump {
  std::size_t cell_count = 0;
  double total_mass = 0.0;
  double peak_density = 0.0;
  std::array<double, 3> center_of_mass{0.0, 0.0, 0.0};
};

struct HaloCatalogResult {
  double time = 0.0;
  std::size_t step_count = 0;
  double mean_density = 0.0;
  std::vector<OverdensityClump> clumps;
};

/// Core-integrated 3D periodic overdensity clump / halo finder (6-connected lattice FoF).
/// Identifies connected regions where rho(s) >= threshold_ratio * mean_rho with at least
/// `min_cells` cells, sorted by descending `total_mass`.
/// Satisfies `kosmic::core::strategy::Mapping<Self, Context>`.
template <typename Config, typename Sector, typename DensityField>
class HaloFinderMapping {
 public:
  using input = Config;
  using output = HaloCatalogResult;
  using reads = core::law::ReadSet<
      core::law::Reads<Sector, DensityField, core::law::Global<core::law::Point>>>;

  explicit HaloFinderMapping(double overdensity_threshold = 5.0,
                             std::size_t min_cells = 4) noexcept
      : threshold_(overdensity_threshold), min_cells_(min_cells) {}

  template <typename Context>
  [[nodiscard]] HaloCatalogResult apply(const Context& ctx, const Config& config) const {
    const auto& l = config.lattice();
    static_assert(std::remove_cvref_t<decltype(l)>::dimension == 3,
                  "HaloFinderMapping requires a 3D UniformLattice.");

    const auto& rho = config.template field<Sector, DensityField>();
    using Index = typename std::remove_cvref_t<decltype(rho)>::index;
    constexpr core::Placement kP = std::remove_cvref_t<decltype(rho)>::placement;

    const auto ext = l.extents();
    const std::size_t n_tot = ext[0] * ext[1] * ext[2];
    const double cell_vol = l.spacing(0) * l.spacing(1) * l.spacing(2);

    const double sum_rho = core::configuration::sumOverOwnedElements<kP>(
        ctx.backend(), l, KOSMIC_LAMBDA(Index s) { return static_cast<double>(rho[s]); });
    const double mean_rho = (n_tot > 0) ? (sum_rho / static_cast<double>(n_tot)) : 0.0;
    const double cutoff = threshold_ * mean_rho;

    HaloCatalogResult out{};
    out.time = config.clock.time;
    out.step_count = config.clock.step_count;
    out.mean_density = mean_rho;

    if (mean_rho <= 0.0 || n_tot == 0) return out;

    std::vector<std::uint8_t> visited(n_tot, 0);
    std::queue<Index> q;

    for (Index seed = 0; seed < n_tot; ++seed) {
      if (visited[seed] || static_cast<double>(rho[seed]) < cutoff) continue;

      visited[seed] = 1;
      q.push(seed);

      OverdensityClump clump{};
      const auto seed_c = l.coords(seed);
      std::array<double, 3> rel_pos_sum{0.0, 0.0, 0.0};

      while (!q.empty()) {
        const Index cur = q.front();
        q.pop();

        const double val = static_cast<double>(rho[cur]);
        const double dm = val * cell_vol;
        clump.cell_count += 1;
        clump.total_mass += dm;
        clump.peak_density = std::max(clump.peak_density, val);

        const auto c = l.coords(cur);
        for (std::size_t d = 0; d < 3; ++d) {
          // Minimum-image displacement relative to seed cell to avoid periodic wrap artifacts.
          double delta = static_cast<double>(c[d]) - static_cast<double>(seed_c[d]);
          const double n_d = static_cast<double>(ext[d]);
          if (delta > 0.5 * n_d) delta -= n_d;
          if (delta < -0.5 * n_d) delta += n_d;
          rel_pos_sum[d] += dm * delta * l.spacing(d);
        }

        for (std::size_t axis = 0; axis < 3; ++axis) {
          for (core::Side side : {core::Side::LOW, core::Side::HIGH}) {
            const Index nb = l.neighbour(cur, axis, side);
            if (!visited[nb] && static_cast<double>(rho[nb]) >= cutoff) {
              visited[nb] = 1;
              q.push(nb);
            }
          }
        }
      }

      if (clump.cell_count >= min_cells_ && clump.total_mass > 0.0) {
        for (std::size_t d = 0; d < 3; ++d) {
          const double box_len = static_cast<double>(ext[d]) * l.spacing(d);
          double pos = static_cast<double>(seed_c[d]) * l.spacing(d) +
                       rel_pos_sum[d] / clump.total_mass;
          pos = std::fmod(pos, box_len);
          if (pos < 0.0) pos += box_len;
          clump.center_of_mass[d] = pos;
        }
        out.clumps.push_back(clump);
      }
    }

    std::sort(out.clumps.begin(), out.clumps.end(),
              [](const OverdensityClump& a, const OverdensityClump& b) {
                return a.total_mass > b.total_mass;
              });
    return out;
  }

 private:
  double threshold_ = 5.0;
  std::size_t min_cells_ = 4;
};

}  // namespace kosmic::stdlib::diagnostics
