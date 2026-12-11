add_library(kosmic_stdlib_relativity INTERFACE)
add_library(Kosmic::Stdlib::Relativity ALIAS kosmic_stdlib_relativity)
target_include_directories(kosmic_stdlib_relativity INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_compile_features(kosmic_stdlib_relativity INTERFACE cxx_std_20)
target_link_libraries(kosmic_stdlib_relativity INTERFACE Kosmic::Stdlib::Gw Kosmic::Configuration Kosmic::Law Kosmic::Lattice Kosmic::Stage)
