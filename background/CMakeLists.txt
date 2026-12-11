add_library(kosmic_stdlib_background INTERFACE)
add_library(Kosmic::Stdlib::Background ALIAS kosmic_stdlib_background)
target_include_directories(kosmic_stdlib_background INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_compile_features(kosmic_stdlib_background INTERFACE cxx_std_20)
target_link_libraries(kosmic_stdlib_background INTERFACE Kosmic::Law Kosmic::Stage Kosmic::Strategy)
