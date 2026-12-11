add_library(kosmic_stdlib_evolvers INTERFACE)
add_library(Kosmic::Stdlib::Evolvers ALIAS kosmic_stdlib_evolvers)
target_include_directories(kosmic_stdlib_evolvers INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_compile_features(kosmic_stdlib_evolvers INTERFACE cxx_std_20)
target_link_libraries(kosmic_stdlib_evolvers INTERFACE Kosmic::Configuration Kosmic::Law Kosmic::Lattice Kosmic::Strategy)
