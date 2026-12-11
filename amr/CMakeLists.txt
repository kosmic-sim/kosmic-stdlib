add_library(kosmic_stdlib_amr INTERFACE)
add_library(Kosmic::Stdlib::Amr ALIAS kosmic_stdlib_amr)
target_include_directories(kosmic_stdlib_amr INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_compile_features(kosmic_stdlib_amr INTERFACE cxx_std_20)
target_link_libraries(kosmic_stdlib_amr INTERFACE Kosmic::Stdlib::Operators Kosmic::Core)
