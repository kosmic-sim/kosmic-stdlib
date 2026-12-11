# Kosmic Standard Library (src/stdlib/)
# Header-only C++20 composable physics & numerical primitives built on kosmic::core.

add_subdirectory(amr)
add_subdirectory(background)
add_subdirectory(diagnostics)
add_subdirectory(elliptic)
add_subdirectory(evolvers)
add_subdirectory(gauge)
add_subdirectory(gw)
add_subdirectory(initial_conditions)
add_subdirectory(laws)
add_subdirectory(math)
add_subdirectory(operators)
add_subdirectory(relativity)
add_subdirectory(stage)

add_library(kosmic_stdlib INTERFACE)
add_library(Kosmic::Stdlib ALIAS kosmic_stdlib)
target_link_libraries(kosmic_stdlib INTERFACE
  Kosmic::Stdlib::Amr
  Kosmic::Stdlib::Background
  Kosmic::Stdlib::Diagnostics
  Kosmic::Stdlib::Elliptic
  Kosmic::Stdlib::Evolvers
  Kosmic::Stdlib::Gauge
  Kosmic::Stdlib::Gw
  Kosmic::Stdlib::InitialConditions
  Kosmic::Stdlib::Laws
  Kosmic::Stdlib::Math
  Kosmic::Stdlib::Operators
  Kosmic::Stdlib::Relativity
  Kosmic::Stdlib::Stage
)

option(KOSMIC_STDLIB_BUILD_TESTS "Build kosmic-stdlib tests" OFF)
if(KOSMIC_STDLIB_BUILD_TESTS)
  enable_testing()
  foreach(test_name
    FullStdlibIntegrationTests
    GrfAndPowerSpectrumTests
    MultigridAndImexEvolverTests
    OperatorsGaugeBackgroundTests
    TopologicalAndEnergyTests
  )
    add_executable(${test_name} tests/${test_name}.cc)
    target_link_libraries(${test_name} PRIVATE Kosmic::Stdlib Kosmic::Core)
    add_test(NAME ${test_name} COMMAND ${test_name})
  endforeach()
endif()
