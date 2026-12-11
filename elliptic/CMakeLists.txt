add_library(kosmic_stdlib_elliptic INTERFACE)
add_library(Kosmic::Stdlib::Elliptic ALIAS kosmic_stdlib_elliptic)
target_include_directories(kosmic_stdlib_elliptic INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_compile_features(kosmic_stdlib_elliptic INTERFACE cxx_std_20)
target_link_libraries(kosmic_stdlib_elliptic INTERFACE Kosmic::Configuration Kosmic::Law Kosmic::Lattice Kosmic::Stage Kosmic::Strategy)
