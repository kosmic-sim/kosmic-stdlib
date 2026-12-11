add_library(kosmic_stdlib_gw INTERFACE)
add_library(Kosmic::Stdlib::Gw ALIAS kosmic_stdlib_gw)
target_include_directories(kosmic_stdlib_gw INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_compile_features(kosmic_stdlib_gw INTERFACE cxx_std_20)
target_link_libraries(kosmic_stdlib_gw INTERFACE Kosmic::Stdlib::Operators Kosmic::Configuration Kosmic::Law Kosmic::Lattice Kosmic::Strategy)
