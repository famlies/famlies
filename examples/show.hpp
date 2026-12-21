#pragma once

// show(v) prints a scalar, a vector or a matrix on one line: a matrix row by
// row, each row in brackets, and a complex number as a+bi.

#include <complex>
#include <cstddef>
#include <format>
#include <mdspan>
#include <print>
#include <string>

namespace examples
{

// Adding a zero turns -0, as conjugating makes of a zero imaginary part, to 0.
template <class T> std::string str(const T& v)
{
    if constexpr (requires { v.imag(); })
        return std::format("{}{:+}i", v.real() + 0, v.imag() + 0);
    else
        return std::format("{}", v + 0);
}

template <class T> void show(const T& v)
{ std::println("{}", str(v)); }

template <class T, class E, class L, class A>
void show(const std::mdspan<T, E, L, A>& v)
{
    std::string s;
    if constexpr (E::rank() == 1)
        for (std::size_t i = 0; i < v.extent(0); ++i)
            s += (i == 0 ? "" : " ") + str(v[i]);
    else
        for (std::size_t i = 0; i < v.extent(0); ++i)
        {
            s += i == 0 ? "[" : " [";
            for (std::size_t j = 0; j < v.extent(1); ++j)
                s += (j == 0 ? "" : " ") + str(v[i, j]);
            s += "]";
        }
    std::println("{}", s);
}

} // namespace examples
