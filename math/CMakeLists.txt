add_library(kosmic_stdlib_math INTERFACE)
add_library(Kosmic::Stdlib::Math ALIAS kosmic_stdlib_math)
target_include_directories(kosmic_stdlib_math INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_compile_features(kosmic_stdlib_math INTERFACE cxx_std_20)
