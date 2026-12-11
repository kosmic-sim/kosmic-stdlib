add_library(kosmic_stdlib_gauge INTERFACE)
add_library(Kosmic::Stdlib::Gauge ALIAS kosmic_stdlib_gauge)
target_include_directories(kosmic_stdlib_gauge INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_compile_features(kosmic_stdlib_gauge INTERFACE cxx_std_20)
target_link_libraries(kosmic_stdlib_gauge INTERFACE Kosmic::Stdlib::Operators Kosmic::Stdlib::Math Kosmic::Configuration Kosmic::Law Kosmic::Lattice Kosmic::Stage Kosmic::Strategy)
