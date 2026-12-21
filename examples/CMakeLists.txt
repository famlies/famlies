# Each example is a program and a test. A test passes if the program prints
# exactly what the `// prints: ` comments in its source say, in order; one
# without such comments passes if it compiles and exits with 0.
foreach(name IN ITEMS operands level1 level2 level3 errors compile_time)
  add_executable(famlies_example_${name} ${name}.cpp)
  target_link_libraries(famlies_example_${name} PRIVATE famlies)
  target_compile_options(famlies_example_${name} PRIVATE ${FAMLIES_WARNINGS})
  add_test(NAME example.${name} COMMAND famlies_example_${name})

  set(source "${CMAKE_CURRENT_SOURCE_DIR}/${name}.cpp")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${source}")
  file(STRINGS "${source}" comments REGEX "// prints: ")
  set(output "")
  foreach(comment IN LISTS comments)
    string(REGEX REPLACE ".*// prints: " "" line "${comment}")
    string(APPEND output "${line}\n")
  endforeach()
  if(output)
    # The output, literally: every regular expression operator escaped.
    string(REGEX REPLACE "([][^$.*+?()|\\])" "\\\\\\1" output "${output}")
    set_tests_properties(example.${name}
                         PROPERTIES PASS_REGULAR_EXPRESSION "^${output}$")
  endif()
endforeach()
