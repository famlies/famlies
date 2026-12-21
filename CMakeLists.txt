cmake_minimum_required(VERSION 3.31)

project(famlies
    VERSION 0.1.0
    DESCRIPTION
    "Framework for Advanced (Multi)Linear\
     Infrastructure in Engineering and Science"
    LANGUAGES C CXX)

list(PREPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake/modules")
include("${PROJECT_SOURCE_DIR}/external/versions.cmake")

find_package(BLIS REQUIRED)

add_library(famlies INTERFACE)
add_library(famlies::famlies ALIAS famlies)
target_compile_features(famlies INTERFACE cxx_std_23)
target_link_libraries(famlies INTERFACE BLIS::BLIS)
target_sources(famlies INTERFACE
    FILE_SET HEADERS
    FILES
    famlies/famlies.hpp
    famlies/error.hpp
    famlies/blis.hpp
    famlies/blis/error.hpp
    famlies/blis/types.hpp
    famlies/blis/operand.hpp
    famlies/blis/runtime.hpp
    famlies/blis/detail/check.hpp
    famlies/blis/detail/object.hpp
    famlies/blis/detail/vectors.hpp
    famlies/blis/level1.hpp
    famlies/blis/level2.hpp
    famlies/blis/level3.hpp)

if(PROJECT_IS_TOP_LEVEL)
  include(CTest)
endif()

# For famlies's own programs: the tests and the examples.
set(FAMLIES_WARNINGS
    $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall>
    $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wextra>
    $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wpedantic>
    $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wshadow>
    $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wconversion>
    $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wsign-conversion>
    $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wold-style-cast>)

if(PROJECT_IS_TOP_LEVEL AND BUILD_TESTING)
  add_subdirectory(tests)
endif()

option(FAMLIES_BUILD_EXAMPLES "Build the examples and run them as tests"
       ${PROJECT_IS_TOP_LEVEL})
if(FAMLIES_BUILD_EXAMPLES)
  add_subdirectory(examples)
endif()

option(FAMLIES_INSTALL "Generate famlies's install and export rules"
       ${PROJECT_IS_TOP_LEVEL})

if(FAMLIES_INSTALL)
  include(GNUInstallDirs)
  include(CMakePackageConfigHelpers)

  set(FAMLIES_INSTALL_BLIS_LIBDIR "${CMAKE_INSTALL_LIBDIR}/famlies")
  # Beside the library, not in famlies's header tree: this folder is
  # BLIS::BLIS's include path, so anything else in it is reachable by bare name.
  set(FAMLIES_INSTALL_BLIS_INCLUDEDIR "${FAMLIES_INSTALL_BLIS_LIBDIR}/include")

  # Unset when BLIS::BLIS was defined by a superproject
  if(NOT BLIS_LIBRARY OR NOT BLIS_INCLUDE_DIR)
    message(FATAL_ERROR
                "FAMLIES_INSTALL needs the BLIS this project builds, but "
                "BLIS::BLIS came from elsewhere. Install that BLIS as its own "
                "package and turn FAMLIES_INSTALL off.")
  endif()
  install(FILES "${BLIS_LIBRARY}"
            DESTINATION "${FAMLIES_INSTALL_BLIS_LIBDIR}")
  install(DIRECTORY "${BLIS_INCLUDE_DIR}/"
            DESTINATION "${FAMLIES_INSTALL_BLIS_INCLUDEDIR}")

  install(TARGETS famlies
            EXPORT famlies-targets
            FILE_SET HEADERS)
  install(EXPORT famlies-targets
            FILE famlies-targets.cmake
            NAMESPACE famlies::
            DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/famlies")

  cmake_path(GET BLIS_LIBRARY FILENAME FAMLIES_BLIS_LIBRARY_NAME)
  configure_package_config_file(
        "${PROJECT_SOURCE_DIR}/cmake/famlies-config.cmake.in"
        "${PROJECT_BINARY_DIR}/famlies-config.cmake"
        INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/famlies"
        PATH_VARS FAMLIES_INSTALL_BLIS_LIBDIR FAMLIES_INSTALL_BLIS_INCLUDEDIR)

  write_basic_package_version_file(
        "${PROJECT_BINARY_DIR}/famlies-config-version.cmake"
        COMPATIBILITY SameMinorVersion)

  install(FILES "${PROJECT_BINARY_DIR}/famlies-config.cmake"
                  "${PROJECT_BINARY_DIR}/famlies-config-version.cmake"
            DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/famlies")
endif()
