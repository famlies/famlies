# Level 1

Operations on vectors, and on whole matrices or one of their diagonals.

Each section is a function from a program in the repository's `examples/`,
which the tests compile and run: the shortest call comes first, then the other
forms. `show` prints a value on one line, a matrix row by row in brackets, and
the tests check that it prints what each `// prints:` comment says. `.value()`
throws if a call fails; [Errors](errors.md) shows how to handle a result
instead.

## `axpy`

```cpp
{{#include ../../../examples/level1.cpp:axpy}}
```

## `axpby`

```cpp
{{#include ../../../examples/level1.cpp:axpby}}
```

## `add`

```cpp
{{#include ../../../examples/level1.cpp:add}}
```

## `sub`

```cpp
{{#include ../../../examples/level1.cpp:sub}}
```

## `xpby`

```cpp
{{#include ../../../examples/level1.cpp:xpby}}
```

## `copy`

```cpp
{{#include ../../../examples/level1.cpp:copy}}
```

## `scal`

```cpp
{{#include ../../../examples/level1.cpp:scal}}
```

## `invscal`

```cpp
{{#include ../../../examples/level1.cpp:invscal}}
```

## `invert`

```cpp
{{#include ../../../examples/level1.cpp:invert}}
```

## `set`

```cpp
{{#include ../../../examples/level1.cpp:set}}
```

## `set_imag`

```cpp
{{#include ../../../examples/level1.cpp:set_imag}}
```

## `shift`

```cpp
{{#include ../../../examples/level1.cpp:shift}}
```

## `swap_elements`

```cpp
{{#include ../../../examples/level1.cpp:swap_elements}}
```

## `dot`

```cpp
{{#include ../../../examples/level1.cpp:dot}}
```

## `norm_f`, `norm_1`, `norm_inf`

```cpp
{{#include ../../../examples/level1.cpp:norms}}
```

## `abs_sum`

```cpp
{{#include ../../../examples/level1.cpp:abs_sum}}
```

## `index_of_max_abs`

```cpp
{{#include ../../../examples/level1.cpp:index_of_max_abs}}
```
