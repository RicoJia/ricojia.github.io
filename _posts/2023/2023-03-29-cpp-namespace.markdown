---
layout: post
title: C++ - Namespace
date: 2023-03-18 13:19
subtitle: Nested Namespace, Anonymous Namespace, namespace detail
comments: true
header-img: img/post-bg-alitrip.jpg
tags:
  - C++
---
## Nested Namespace

In C++17 and later, nested namespace can be condensed: 

```cpp
namespace halo {
namespace optimizers {

	...

}  // namespace optimizers
}  // namespace halo

// equivalent
namespace halo::optimizers {
	...
}  // namespace halo::optimizers
```



## C++ Anonymous Namespaces: The Modern Way to Hide File-Local Code

In C and C++, it is common to write helper functions or file-local variables that should only be used inside a single source file. These helpers are implementation details. They are not part of the public API, and other `.cpp` files should not be able to reference them.

In C, the usual way to do this is with `static`:

```cpp
static int helper_function() {    return 42;}
```

For free functions and global variables, `static` gives the symbol **internal linkage**, meaning it is only visible within that translation unit, usually a single `.cpp` file.

In modern C++, the preferred approach is often an **anonymous namespace**. Everything declared inside `namespace { ... }` is placed in an unnamed, file-local namespace. The effect is similar to using `static`: **the names are only visible within that `.cpp` file**. An anonymous namespace gives **internal linkage** to the things declared inside it. For example, two `.cpp` files can both have a function named `helper()` inside anonymous namespaces. They do not conflict at link time because each one is local to its own translation unit.

```cpp
namespace {  
  
int helper_function() {  
	return 42;  
}  
  
int cached_value = 10;  
  
} // namespace
```

One reason anonymous namespaces are considered the more idiomatic C++ solution for file-local implementation details: You cannot make a class or struct itself `static` in the same way you can make a function `static`.

```cpp
namespace {
 struct ParserState {    int line_number;};
}
```

Anonymous namespaces should generally **not** be used in header files. Because every `.cpp` file that includes the header gets its own separate copy of the declarations inside the anonymous namespace.

## Why `namespace detail`?

So what do you do with helpers that have to live in a header, like the helpers of a template? A common choice is `namespace detail`. In C++ that name only means "internal to this header, don't call it": it's a convention (Boost uses `detail`, Eigen uses `internal`), not a language feature.

```cpp
// my_lib/geometry.hpp
namespace my_lib {
namespace detail {

inline double wrap(double a) { return std::atan2(std::sin(a), std::cos(a)); }

}  // namespace detail

inline double angle_diff(double a, double b) { return detail::wrap(a - b); }

}  // namespace my_lib
```

- Unlike an anonymous namespace, nothing is hidden. `my_lib::detail::wrap` still has external linkage, and any file that includes the header can call it. The compiler doesn't enforce anything.
- What it buys you: the helper is out of the way of `my_lib::` (autocomplete, name clashes with user code), and readers know it can change without notice.
- Functions defined in a header need `inline` (or to be templates), otherwise two `.cpp` files including it break the one-definition rule at link time.
