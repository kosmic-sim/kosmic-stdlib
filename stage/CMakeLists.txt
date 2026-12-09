add_library(kosmic_stdlib_stage INTERFACE)
add_library(Kosmic::Stdlib::Stage ALIAS kosmic_stdlib_stage)
target_include_directories(kosmic_stdlib_stage INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_compile_features(kosmic_stdlib_stage INTERFACE cxx_std_20)
