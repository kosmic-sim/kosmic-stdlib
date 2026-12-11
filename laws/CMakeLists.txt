add_library(kosmic_stdlib_laws INTERFACE)
add_library(Kosmic::Stdlib::Laws ALIAS kosmic_stdlib_laws)
target_include_directories(kosmic_stdlib_laws INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_compile_features(kosmic_stdlib_laws INTERFACE cxx_std_20)
target_link_libraries(kosmic_stdlib_laws INTERFACE Kosmic::Stdlib::Operators Kosmic::Stdlib::Math Kosmic::Configuration Kosmic::Law Kosmic::Lattice)
