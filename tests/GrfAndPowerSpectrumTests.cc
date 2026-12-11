#include <cassert>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <numbers>
#include <vector>

#include "Kosmic/Configuration/FieldConfiguration.h"
#include <Kosmic/Configuration/Traversal.h>
#include <Kosmic/Context/SingleProcessContext.h>
#include <Kosmic/Execution/Serial.h>
#include <Kosmic/Lattice/UniformLattice.h>
#include <Kosmic/Spacetime/Geometry.h>
#include <Kosmic/Spacetime/Spacetime.h>
#include <Kosmic/Theory/Field.h>
#include <Kosmic/Theory/Sector.h>

#include "Kosmic/Stdlib/Diagnostics/PowerSpectrumMapping.h"
#include "Kosmic/Stdlib/InitialConditions/GaussianRandomFieldStrategy.h"
#include "Kosmic/Strategy/Strategy.h"

namespace {

using namespace kosmic::core;
using namespace kosmic::core::configuration;
using namespace kosmic::core::lattice;
using namespace kosmic::stdlib::ic;
using namespace kosmic::stdlib::diagnostics;


using TestSpacetime = kosmic::core::theory::Spacetime<3, kosmic::core::theory::MetricSignature::MOSTLY_PLUS>;
using TestGeometry = kosmic::core::spacetime::EuclideanGeometry<TestSpacetime>;
using Lattice3D = kosmic::core::lattice::UniformLattice<TestGeometry>;
using TestBackend = kosmic::core::execution::SerialBackend;
using TestContext = kosmic::core::context::SerialContext<3>;

inline Lattice3D makePeriodicLattice(std::array<std::size_t, 3> extents,
                                     std::array<double, 3> spacing) {
  kosmic::core::spacetime::CoordinateDomain<3> dom{};
  for (std::size_t a = 0; a < 3; ++a) {
    dom.lower[a] = 0.0;
    dom.upper[a] = static_cast<double>(extents[a]) * spacing[a];
    dom.periodic[a] = true;
  }
  return Lattice3D(TestGeometry(dom), extents);
}

using PhiField = theory::Field<"phi", LatticePlacement::SITE, double>;
using ScalarSector = theory::Sector<"scalar", theory::FieldSet<PhiField>>;
using ScalarConfig = FieldConfiguration<Lattice3D, TestBackend, ScalarSector>;

using GrfStrategy =
    GaussianRandomFieldStrategy<ScalarConfig, ScalarSector, PhiField, PowerLawSpectrum>;
using PsMapping = PowerSpectrumMapping<ScalarConfig, ScalarSector, PhiField>;

// Compile-time core concept checks.
static_assert(strategy::InPlace<GrfStrategy, TestContext>);
static_assert(strategy::Mapping<PsMapping, TestContext>);

void testParsevalAndWhiteNoiseEnsemble() {
  TestContext ctx{TestBackend{}};
  constexpr std::size_t N = 16;
  constexpr double h = 0.5;
  ScalarConfig cfg(ctx.backend(), makePeriodicLattice({N, N, N}, {h, h, h}));

  // Flat white-noise spectrum P(k) = P0 = 3.2.
  constexpr double P0 = 3.2;
  PowerLawSpectrum white{P0, 1.0, 0.0};
  PsMapping ps_map(PowerSpectrumConfig{.num_bins = 8, .use_log_bins = false, .subtract_mean = true});

  constexpr std::size_t kRealizations = 40;
  std::vector<double> mean_pk;
  double max_parseval_rel_err = 0.0;

  for (std::size_t r = 0; r < kRealizations; ++r) {
    GaussianRandomFieldConfig ic_cfg{};
    ic_cfg.seed = 1000 + r;
    GrfStrategy grf(white, ic_cfg);
    grf.apply(ctx, cfg);

    const auto res = ps_map.apply(ctx, cfg);
    const double rel_parseval =
        std::abs(res.field_variance - res.spectral_variance) / std::max(res.field_variance, 1.0e-30);
    max_parseval_rel_err = std::max(max_parseval_rel_err, rel_parseval);

    if (mean_pk.empty()) mean_pk.assign(res.power.size(), 0.0);
    for (std::size_t b = 0; b < res.power.size(); ++b) {
      mean_pk[b] += res.power[b] / static_cast<double>(kRealizations);
    }
  }

  // Check well-populated middle bins (bins 1..5) match P0 within ~10% Monte Carlo noise.
  double max_rel_pk_err = 0.0;
  for (std::size_t b = 1; b + 1 < mean_pk.size(); ++b) {
    const double rel = std::abs(mean_pk[b] - P0) / P0;
    max_rel_pk_err = std::max(max_rel_pk_err, rel);
  }

  std::cout << "[Test 1: Parseval + GRF Ensemble] max_parseval_rel_err=" << max_parseval_rel_err
            << " max_midbin_pk_rel_err=" << max_rel_pk_err << "\n";
  assert(max_parseval_rel_err < 1.0e-13);
  assert(max_rel_pk_err < 0.10);
}

void testSinglePlaneWaveExactPeak() {
  TestContext ctx{TestBackend{}};
  constexpr std::size_t N = 16;
  constexpr double h = 0.25;
  ScalarConfig cfg(ctx.backend(), makePeriodicLattice({N, N, N}, {h, h, h}));
  const auto& l = cfg.lattice();
  const double L = static_cast<double>(N) * h;
  const double V = L * L * L;
  const double k0 = 2.0 * std::numbers::pi * 2.0 / L;  // mode n = (2, 0, 0)
  constexpr double amp = 2.5;

  // phi(x) = amp * cos(k0 * x) => two Fourier modes (+k0, -k0) each with |phi_hat|^2 = amp^2 / 4.
  const auto& phi = cfg.field<ScalarSector, PhiField>();
  for (std::size_t i = 0; i < N; ++i) {
    const double val = amp * std::cos(k0 * static_cast<double>(i) * h);
    for (std::size_t j = 0; j < N; ++j) {
      for (std::size_t k = 0; k < N; ++k) {
        phi(l.linear(GlobalMultiIndex<3>{{i, j, k}})) = val;
      }
    }
  }

  PsMapping ps_map(PowerSpectrumConfig{.num_bins = 16, .use_log_bins = false, .subtract_mean = true});
  const auto res = ps_map.apply(ctx, cfg);

  // Total variance of amp * cos(k0 x) is amp^2 / 2.
  const double expected_var = 0.5 * amp * amp;
  double total_p_times_count = 0.0;
  for (std::size_t b = 0; b < res.power.size(); ++b) {
    total_p_times_count += res.power[b] * static_cast<double>(res.mode_counts[b]);
  }
  const double reconstructed_var = total_p_times_count / V;

  std::cout << "[Test 2: Single Plane Wave] field_var=" << res.field_variance
            << " expected=" << expected_var << " reconstructed_var=" << reconstructed_var << "\n";
  assert(std::abs(res.field_variance - expected_var) < 1.0e-12);
  assert(std::abs(reconstructed_var - expected_var) < 1.0e-12);
}

void testAddToExistingAndCutoff() {
  TestContext ctx{TestBackend{}};
  constexpr std::size_t N = 8;
  constexpr double h = 1.0;
  ScalarConfig cfg(ctx.backend(), makePeriodicLattice({N, N, N}, {h, h, h}));
  const auto& phi = cfg.field<ScalarSector, PhiField>();
  for (std::size_t s = 0; s < phi.slots(); ++s) phi(GlobalSite{s}) = 5.0;

  GaussianRandomFieldConfig ic_cfg{};
  ic_cfg.seed = 77;
  ic_cfg.add_to_existing = true;
  ic_cfg.include_zero_mode = false;
  GaussianRandomFieldStrategy<ScalarConfig, ScalarSector, PhiField, VacuumModeSpectrum> grf(
      VacuumModeSpectrum{.mass = 0.5, .scale = 1.0}, ic_cfg);
  grf.apply(ctx, cfg);

  PsMapping ps_map(PowerSpectrumConfig{.num_bins = 6, .use_log_bins = true, .subtract_mean = true});
  const auto res = ps_map.apply(ctx, cfg);

  std::cout << "[Test 3: Add-to-Existing Vacuum] mean=" << res.field_mean
            << " var=" << res.field_variance << " log_bins=" << res.k_bin.size() << "\n";
  assert(std::abs(res.field_mean - 5.0) < 1.0e-12);
  assert(res.field_variance > 0.0);
  assert(!res.k_bin.empty());
}

}  // namespace

int main() {
  testParsevalAndWhiteNoiseEnsemble();
  testSinglePlaneWaveExactPeak();
  testAddToExistingAndCutoff();
  std::cout << "All 3 GRF & PowerSpectrum tests passed!\n";
  return 0;
}
