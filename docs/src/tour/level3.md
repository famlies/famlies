# Level 3

Matrix-matrix operations. Each takes, last, a `runtime`: how BLIS
parallelizes it, and for `gemm`, whether small problems may take BLIS's
small-matrix path. Every operation but `trsm` takes operands of different
element types.

Each section is a function from a program in the repository's `examples/`,
which the tests compile and run: the shortest call comes first, then the other
forms. `show` prints a value on one line, a matrix row by row in brackets, and
the tests check that it prints what each `// prints:` comment says. `.value()`
throws if a call fails; [Errors](errors.md) shows how to handle a result
instead.

## `gemm`

```cpp
{{#include ../../../examples/level3.cpp:gemm}}
```

## `gemmt`

```cpp
{{#include ../../../examples/level3.cpp:gemmt}}
```

## `trsm`

```cpp
{{#include ../../../examples/level3.cpp:trsm}}
```

## `trmm`

```cpp
{{#include ../../../examples/level3.cpp:trmm}}
```

## `trmm3`

```cpp
{{#include ../../../examples/level3.cpp:trmm3}}
```

## `symm`

```cpp
{{#include ../../../examples/level3.cpp:symm}}
```

## `hemm`

```cpp
{{#include ../../../examples/level3.cpp:hemm}}
```

## `syrk`

```cpp
{{#include ../../../examples/level3.cpp:syrk}}
```

## `herk`

```cpp
{{#include ../../../examples/level3.cpp:herk}}
```

## `syr2k`

```cpp
{{#include ../../../examples/level3.cpp:syr2k}}
```

## `her2k`

```cpp
{{#include ../../../examples/level3.cpp:her2k}}
```
