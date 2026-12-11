add_library(kosmic_stdlib_diagnostics INTERFACE)
add_library(Kosmic::Stdlib::Diagnostics ALIAS kosmic_stdlib_diagnostics)
target_include_directories(kosmic_stdlib_diagnostics INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_compile_features(kosmic_stdlib_diagnostics INTERFACE cxx_std_20)
target_link_libraries(kosmic_stdlib_diagnostics INTERFACE Kosmic::Configuration Kosmic::Law Kosmic::Lattice Kosmic::Strategy)
