find_package(Catch2 REQUIRED Catch2::Catch2WithMain)
include(Catch)

set(FAMLIES_TEST_WARNINGS
    $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall>
    $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wextra>
    $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wpedantic>
    $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wshadow>
    $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wconversion>
    $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wsign-conversion>
    $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wold-style-cast>)

add_executable(famlies_tests
    blis/types.cpp
    blis/operand.cpp
    blis/error.cpp
    blis/runtime.cpp
    blis/level1.cpp
    blis/level2.cpp
    blis/level3.cpp)
target_include_directories(famlies_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(famlies_tests PRIVATE famlies Catch2::Catch2WithMain)
target_compile_options(famlies_tests PRIVATE ${FAMLIES_TEST_WARNINGS})

catch_discover_tests(famlies_tests)
