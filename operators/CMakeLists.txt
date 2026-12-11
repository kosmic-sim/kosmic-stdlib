add_library(kosmic_stdlib_operators INTERFACE)
add_library(Kosmic::Stdlib::Operators ALIAS kosmic_stdlib_operators)
target_include_directories(kosmic_stdlib_operators INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_compile_features(kosmic_stdlib_operators INTERFACE cxx_std_20)
target_link_libraries(kosmic_stdlib_operators INTERFACE Kosmic::Configuration Kosmic::Lattice)
