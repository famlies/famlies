# Level 2

Matrix-vector operations.

Each section is a function from a program in the repository's `examples/`,
which the tests compile and run: the shortest call comes first, then the other
forms. `show` prints a value on one line, a matrix row by row in brackets, and
the tests check that it prints what each `// prints:` comment says. `.value()`
throws if a call fails; [Errors](errors.md) shows how to handle a result
instead.

## `gemv`

```cpp
{{#include ../../../examples/level2.cpp:gemv}}
```

## `symv`

```cpp
{{#include ../../../examples/level2.cpp:symv}}
```

## `hemv`

```cpp
{{#include ../../../examples/level2.cpp:hemv}}
```

## `trmv`

```cpp
{{#include ../../../examples/level2.cpp:trmv}}
```

## `trsv`

```cpp
{{#include ../../../examples/level2.cpp:trsv}}
```

## `ger`

```cpp
{{#include ../../../examples/level2.cpp:ger}}
```

## `syr`

```cpp
{{#include ../../../examples/level2.cpp:syr}}
```

## `her`

```cpp
{{#include ../../../examples/level2.cpp:her}}
```

## `syr2`

```cpp
{{#include ../../../examples/level2.cpp:syr2}}
```

## `her2`

```cpp
{{#include ../../../examples/level2.cpp:her2}}
```
