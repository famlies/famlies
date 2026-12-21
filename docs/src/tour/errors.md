# Errors and compile-time checks

No operation throws. One that can fail returns a `famlies::result`, which holds
either its value or the error that stopped it.

```cpp
{{#include ../../../examples/errors.cpp:example}}
```

A call whose operands cannot work does not compile. These checks are written
as concepts, so that a call that does not compile can be shown in a program
that does:

```cpp
{{#include ../../../examples/compile_time.cpp:example}}
```
