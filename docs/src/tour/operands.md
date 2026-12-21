# Operands

What an operation takes: storage viewed by a `std::mdspan`, and wrappers
that say how the operation reads it.

Each section is a function from a program in the repository's `examples/`,
which the tests compile and run: the shortest call comes first, then the other
forms. `show` prints a value on one line, a matrix row by row in brackets, and
the tests check that it prints what each `// prints:` comment says. `.value()`
throws if a call fails; [Errors](errors.md) shows how to handle a result
instead.

## Storage and layouts

```cpp
{{#include ../../../examples/operands.cpp:storage}}
```

## Parts of a matrix

```cpp
{{#include ../../../examples/operands.cpp:parts}}
```

## Fixed and run-time extents

```cpp
{{#include ../../../examples/operands.cpp:extents}}
```

## Wrappers

```cpp
{{#include ../../../examples/operands.cpp:wrappers}}
```
