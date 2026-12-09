# Kosmic Standard Library (`src/stdlib/`)

Header-only C++20 library of composable numerical operators, dynamical laws, evolvers, gauge primitives, elliptic solvers, FLRW backgrounds, initial-condition generators, diagnostics, AMR hooks, 3+1 relativity constraints, and stage controllers—integrated directly with `kosmic::core` (`FieldConfiguration`, `UniformLattice`, `forEachOwnedElement`, `sumOverOwnedElements`, `KOSMIC_LAMBDA`, `ReadSet`/`WriteSet`, `strategy::InPlace`/`Mapping`, and `stage::*`).

## Modules (24 Headers across 13 Modules)

- `amr/`: `AdaptiveMeshStrategies.h` (`PatchBox3D`, `GradientRefinementIndicatorMapping`, `ConditionalStrategy`, `PeriodicStrategy`, `AdaptiveSubcycleStrategy`)
- `background/`: `FlrwBackgroundLaws.h` (`FlrwState`, `FixedFlrwBackground`, `SelfConsistentFriedmannEvolver`, `FriedmannHamiltonianConstraint`)
- `diagnostics/`: `EnergyBudgetMapping.h`, `HaloFinderMapping.h`, `PowerSpectrumMapping.h`, `TopologicalWindingMapping.h`
- `elliptic/`: `MultigridEllipticStrategy.h` (`MultigridEllipticStrategy`, `EllipticResidualConstraint`)
- `evolvers/`: `ImplicitMidpointEvolver.h`, `LangevinStochasticStrategy.h`, `SplitStepFourierEvolver.h`, `StrangImexEvolver.h`
- `gauge/`: `AbelianGaugePrimitives.h`, `Su2GaugePrimitives.h`
- `gw/`: `PassiveGwStrategy.h` (`SymTensor3`, `PassiveGwEvolutionStrategy`, `GwSpectrumMapping`)
- `initial_conditions/`: `GaussianRandomFieldStrategy.h`
- `laws/`: `CanonicalLaws.h`, `FiniteVolumeRateLaw.h`
- `math/`: `DualNumber.h`, `LieGroup.h`
- `operators/`: `CovariantAndVectorOperators.h`
- `relativity/`: `Metric3Plus1Diagnostics.h`
- `stage/`: `FieldConstraints.h`, `StageTimestepControllers.h`, `StrategyRecorder.h`

## CMake Integration

Add `add_subdirectory(src/stdlib)` in your root `CMakeLists.txt` and link against `Kosmic::Stdlib` (or individual module targets such as `Kosmic::Stdlib::Gauge`, `Kosmic::Stdlib::Evolvers`, etc.).
