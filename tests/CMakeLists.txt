find_package(Catch2 REQUIRED Catch2::Catch2WithMain)
include(Catch)

add_executable(famlies_tests
    blis/types.cpp
    blis/operand.cpp
    blis/error.cpp
    blis/runtime.cpp
    blis/level1.cpp
    blis/level2.cpp
    blis/level3.cpp
    blis/small_matrix.cpp
    blis/mixed.cpp
    blis/offset.cpp)
target_include_directories(famlies_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(famlies_tests PRIVATE famlies Catch2::Catch2WithMain)
target_compile_options(famlies_tests PRIVATE ${FAMLIES_WARNINGS})

catch_discover_tests(famlies_tests)
