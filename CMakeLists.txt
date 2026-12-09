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
