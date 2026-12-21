// Level 1: each operation's shortest call, then its other forms. What a line
// prints is in its comment, which the tests check.

#include "show.hpp"

#include <famlies/blis.hpp>

#include <array>
#include <complex>
#include <mdspan>

namespace blis = famlies::blis;
using blis::uplo;
using cd = std::complex<double>;
using examples::show;

namespace tour
{

// ANCHOR: axpy
void axpy()
{
    std::array x_data{1.0, 2.0, 3.0};
    std::array y_data{10.0, 20.0, 30.0};
    const std::mdspan x(x_data.data(), 3);
    const std::mdspan y(y_data.data(), 3);

    // y := y + 2 x
    blis::axpy(2.0, x, y).value();
    show(y); // prints: 12 24 36

    // On matrices, here with A transposed: B := B + 2 A^T
    std::array a_data{1.0, 2.0, 3.0, 4.0};
    std::array b_data{10.0, 20.0, 30.0, 40.0};
    const std::mdspan a(a_data.data(), 2, 2);
    const std::mdspan b(b_data.data(), 2, 2);
    blis::axpy(2.0, blis::transpose(a), b).value();
    show(b); // prints: [12 26] [34 48]

    // On one diagonal of each: 0 is the main one, 1 the one above it
    blis::axpy(2.0, blis::diagonal(a, 1), blis::diagonal(b, 1)).value();
    show(b); // prints: [12 30] [34 48]

    // Complex, with x conjugated: v := v + i conj(u)
    std::array u_data{cd(1, 1), cd(2, -1)};
    std::array v_data{cd(0, 0), cd(0, 0)};
    const std::mdspan u(u_data.data(), 2);
    const std::mdspan v(v_data.data(), 2);
    blis::axpy(cd(0, 1), blis::conjugate(u), v).value();
    show(v); // prints: 1+1i -1+2i
}

// ANCHOR_END: axpy

// ANCHOR: axpby
void axpby()
{
    std::array x_data{1.0, 2.0, 3.0};
    std::array y_data{10.0, 20.0, 30.0};
    const std::mdspan x(x_data.data(), 3);
    const std::mdspan y(y_data.data(), 3);

    // y := 3 y + 2 x
    blis::axpby(2.0, x, 3.0, y).value();
    show(y); // prints: 32 64 96

    // B := 0.5 B + 2 A^T
    std::array a_data{1.0, 2.0, 3.0, 4.0};
    std::array b_data{10.0, 20.0, 30.0, 40.0};
    const std::mdspan a(a_data.data(), 2, 2);
    const std::mdspan b(b_data.data(), 2, 2);
    blis::axpby(2.0, blis::transpose(a), 0.5, b).value();
    show(b); // prints: [7 16] [19 28]

    // Diagonals have no axpby of their own; vector() makes them vectors
    blis::axpby(2.0,
                blis::diagonal(a).vector(),
                0.5,
                blis::diagonal(b).vector())
        .value();
    show(b); // prints: [5.5 16] [19 22]
}

// ANCHOR_END: axpby

// ANCHOR: add
void add()
{
    std::array x_data{1.0, 2.0, 3.0};
    std::array y_data{10.0, 20.0, 30.0};
    const std::mdspan x(x_data.data(), 3);
    const std::mdspan y(y_data.data(), 3);

    // y := y + x
    blis::add(x, y).value();
    show(y); // prints: 11 22 33

    // A triangular A adds only its triangle: B := B + upper(A)
    std::array a_data{1.0, 2.0, 3.0, 4.0};
    std::array b_data{10.0, 20.0, 30.0, 40.0};
    const std::mdspan a(a_data.data(), 2, 2);
    const std::mdspan b(b_data.data(), 2, 2);
    blis::add(blis::triangular(a, uplo::upper), b).value();
    show(b); // prints: [11 22] [30 44]

    // The diagonal below the main one
    blis::add(blis::diagonal(a, -1), blis::diagonal(b, -1)).value();
    show(b); // prints: [11 22] [33 44]
}

// ANCHOR_END: add

// ANCHOR: sub
void sub()
{
    std::array x_data{1.0, 2.0, 3.0};
    std::array y_data{10.0, 20.0, 30.0};
    const std::mdspan x(x_data.data(), 3);
    const std::mdspan y(y_data.data(), 3);

    // y := y - x
    blis::sub(x, y).value();
    show(y); // prints: 9 18 27

    // B := B - A^T, then the same on the main diagonal only
    std::array a_data{1.0, 2.0, 3.0, 4.0};
    std::array b_data{10.0, 20.0, 30.0, 40.0};
    const std::mdspan a(a_data.data(), 2, 2);
    const std::mdspan b(b_data.data(), 2, 2);
    blis::sub(blis::transpose(a), b).value();
    show(b); // prints: [9 17] [28 36]
    blis::sub(blis::diagonal(a), blis::diagonal(b)).value();
    show(b); // prints: [8 17] [28 32]
}

// ANCHOR_END: sub

// ANCHOR: xpby
void xpby()
{
    std::array x_data{1.0, 2.0, 3.0};
    std::array y_data{10.0, 20.0, 30.0};
    const std::mdspan x(x_data.data(), 3);
    const std::mdspan y(y_data.data(), 3);

    // y := x + 2 y
    blis::xpby(x, 2.0, y).value();
    show(y); // prints: 21 42 63

    // B := A^T + 0.5 B, then the same on the main diagonal only
    std::array a_data{1.0, 2.0, 3.0, 4.0};
    std::array b_data{10.0, 20.0, 30.0, 40.0};
    const std::mdspan a(a_data.data(), 2, 2);
    const std::mdspan b(b_data.data(), 2, 2);
    blis::xpby(blis::transpose(a), 0.5, b).value();
    show(b); // prints: [6 13] [17 24]
    blis::xpby(blis::diagonal(a), 0.5, blis::diagonal(b)).value();
    show(b); // prints: [4 13] [17 16]
}

// ANCHOR_END: xpby

// ANCHOR: copy
void copy()
{
    std::array x_data{1.0, 2.0, 3.0};
    std::array y_data{0.0, 0.0, 0.0};
    const std::mdspan x(x_data.data(), 3);
    const std::mdspan y(y_data.data(), 3);

    // y := x
    blis::copy(x, y).value();
    show(y); // prints: 1 2 3

    // B := A^T
    std::array a_data{1.0, 2.0, 3.0, 4.0};
    std::array b_data{0.0, 0.0, 0.0, 0.0};
    const std::mdspan a(a_data.data(), 2, 2);
    const std::mdspan b(b_data.data(), 2, 2);
    blis::copy(blis::transpose(a), b).value();
    show(b); // prints: [1 3] [2 4]

    // Only a triangle, here without its diagonal, which is unit
    std::array c_data{0.0, 0.0, 0.0, 0.0};
    const std::mdspan c(c_data.data(), 2, 2);
    blis::copy(blis::triangular(a, uplo::lower, blis::diag::unit), c).value();
    show(c); // prints: [0 0] [3 0]

    // Only the main diagonal
    blis::copy(blis::diagonal(a), blis::diagonal(c)).value();
    show(c); // prints: [1 0] [3 4]
}

// ANCHOR_END: copy

// ANCHOR: scal
void scal()
{
    std::array x_data{1.0, 2.0, 3.0};
    const std::mdspan x(x_data.data(), 3);

    // x := 2 x
    blis::scal(2.0, x).value();
    show(x); // prints: 2 4 6

    // In place on a matrix, and on one of its diagonals
    std::array a_data{1.0, 2.0, 3.0, 4.0};
    const std::mdspan a(a_data.data(), 2, 2);
    blis::scal(2.0, a).value();
    show(a); // prints: [2 4] [6 8]
    blis::scal(10.0, blis::diagonal(a)).value();
    show(a); // prints: [20 4] [6 80]

    // Out of place: y := 0.5 x, B := 0.5 A^T, and on a diagonal
    std::array y_data{0.0, 0.0, 0.0};
    std::array b_data{0.0, 0.0, 0.0, 0.0};
    const std::mdspan y(y_data.data(), 3);
    const std::mdspan b(b_data.data(), 2, 2);
    blis::scal(0.5, x, y).value();
    show(y); // prints: 1 2 3
    blis::scal(0.5, blis::transpose(a), b).value();
    show(b); // prints: [10 3] [2 40]
    blis::scal(-1.0, blis::diagonal(a, 1), blis::diagonal(b, 1)).value();
    show(b); // prints: [10 -4] [2 40]
}

// ANCHOR_END: scal

// ANCHOR: invscal
void invscal()
{
    std::array x_data{1.0, 2.0, 3.0};
    const std::mdspan x(x_data.data(), 3);

    // x := x / 2
    blis::invscal(2.0, x).value();
    show(x); // prints: 0.5 1 1.5

    // On a matrix, and on one of its diagonals
    std::array a_data{1.0, 2.0, 3.0, 4.0};
    const std::mdspan a(a_data.data(), 2, 2);
    blis::invscal(2.0, a).value();
    show(a); // prints: [0.5 1] [1.5 2]
    blis::invscal(0.5, blis::diagonal(a)).value();
    show(a); // prints: [1 1] [1.5 4]
}

// ANCHOR_END: invscal

// ANCHOR: invert
void invert()
{
    std::array a_data{2.0, 4.0, 5.0, 8.0};
    const std::mdspan a(a_data.data(), 2, 2);

    // a_ii := 1 / a_ii, then the same above the main diagonal
    blis::invert(blis::diagonal(a)).value();
    show(a); // prints: [0.5 4] [5 0.125]
    blis::invert(blis::diagonal(a, 1)).value();
    show(a); // prints: [0.5 0.25] [5 0.125]
}

// ANCHOR_END: invert

// ANCHOR: set
void set()
{
    std::array x_data{1.0, 2.0, 3.0};
    const std::mdspan x(x_data.data(), 3);

    // x_i := 7
    blis::set(7.0, x).value();
    show(x); // prints: 7 7 7

    // A := 0, then its diagonal to 1: the identity
    std::array a_data{1.0, 2.0, 3.0, 4.0};
    const std::mdspan a(a_data.data(), 2, 2);
    blis::set(0.0, a).value();
    blis::set(1.0, blis::diagonal(a)).value();
    show(a); // prints: [1 0] [0 1]
}

// ANCHOR_END: set

// ANCHOR: set_imag
void set_imag()
{
    std::array h_data{cd(2, 1), cd(1, 1), cd(1, -1), cd(3, 5)};
    const std::mdspan h(h_data.data(), 2, 2);

    // Im h_ii := 0, on complex matrices only
    blis::set_imag(0.0, blis::diagonal(h)).value();
    show(h); // prints: [2+0i 1+1i] [1-1i 3+0i]
}

// ANCHOR_END: set_imag

// ANCHOR: shift
void shift()
{
    std::array a_data{1.0, 2.0, 3.0, 4.0};
    const std::mdspan a(a_data.data(), 2, 2);

    // A := A + 10 I, then add 1 below the main diagonal
    blis::shift(10.0, blis::diagonal(a)).value();
    show(a); // prints: [11 2] [3 14]
    blis::shift(1.0, blis::diagonal(a, -1)).value();
    show(a); // prints: [11 2] [4 14]
}

// ANCHOR_END: shift

// ANCHOR: swap_elements
void swap_elements()
{
    std::array x_data{1.0, 2.0};
    std::array y_data{3.0, 4.0};
    const std::mdspan x(x_data.data(), 2);
    const std::mdspan y(y_data.data(), 2);

    // x, y := y, x
    blis::swap_elements(x, y).value();
    show(x); // prints: 3 4

    // The same on matrices
    std::array a_data{1.0, 2.0, 3.0, 4.0};
    std::array b_data{5.0, 6.0, 7.0, 8.0};
    const std::mdspan a(a_data.data(), 2, 2);
    const std::mdspan b(b_data.data(), 2, 2);
    blis::swap_elements(a, b).value();
    show(a); // prints: [5 6] [7 8]
}

// ANCHOR_END: swap_elements

// ANCHOR: dot
void dot()
{
    std::array x_data{1.0, 2.0, 3.0};
    std::array y_data{10.0, 20.0, 30.0};
    const std::mdspan x(x_data.data(), 3);
    const std::mdspan y(y_data.data(), 3);

    // x^T y
    show(blis::dot(x, y).value()); // prints: 140

    // For complex vectors, conjugate one for the inner product u^H u
    std::array u_data{cd(1, 1), cd(2, 0)};
    const std::mdspan u(u_data.data(), 2);
    show(blis::dot(u, u).value());                  // prints: 4+2i
    show(blis::dot(blis::conjugate(u), u).value()); // prints: 6+0i

    // beta rho + alpha u^H u, here 1 * 10 + 2 * 6
    show(blis::dot(cd(2), blis::conjugate(u), u, cd(1), cd(10)).value());
    // prints: 22+0i
}

// ANCHOR_END: dot

// ANCHOR: norms
void norms()
{
    std::array x_data{3.0, -4.0};
    const std::mdspan x(x_data.data(), 2);

    // ||x||_2, ||x||_1, ||x||_inf
    show(blis::norm_f(x).value());   // prints: 5
    show(blis::norm_1(x).value());   // prints: 7
    show(blis::norm_inf(x).value()); // prints: 4

    // Of a matrix: Frobenius, largest column sum, largest row sum
    std::array a_data{1.0, -2.0, -4.0, 2.0};
    const std::mdspan a(a_data.data(), 2, 2);
    show(blis::norm_f(a).value());   // prints: 5
    show(blis::norm_1(a).value());   // prints: 5
    show(blis::norm_inf(a).value()); // prints: 6

    // Of a triangle only, with a unit diagonal: [1 -2] [0 1]
    show(blis::norm_1(blis::triangular(a, uplo::upper, blis::diag::unit))
             .value()); // prints: 3
}

// ANCHOR_END: norms

// ANCHOR: abs_sum
void abs_sum()
{
    std::array x_data{3.0, -4.0};
    const std::mdspan x(x_data.data(), 2);

    // The sum of |x_i|
    show(blis::abs_sum(x).value()); // prints: 7

    // For complex elements, of |Re| + |Im|, unlike norm_1
    std::array u_data{cd(3, 4), cd(-1, 0)};
    const std::mdspan u(u_data.data(), 2);
    show(blis::abs_sum(u).value()); // prints: 8
    show(blis::norm_1(u).value());  // prints: 6

    // Of every element of a matrix
    std::array a_data{1.0, -2.0, -4.0, 2.0};
    const std::mdspan a(a_data.data(), 2, 2);
    show(blis::abs_sum(a).value()); // prints: 9
}

// ANCHOR_END: abs_sum

// ANCHOR: index_of_max_abs
void index_of_max_abs()
{
    std::array x_data{1.0, -7.0, 3.0};
    const std::mdspan x(x_data.data(), 3);

    // The first i with the largest |x_i|
    show(blis::index_of_max_abs(x).value()); // prints: 1

    // On a diagonal, as a vector
    std::array a_data{1.0, 2.0, 3.0, 4.0, 9.0, 6.0, 7.0, 8.0, 5.0};
    const std::mdspan a(a_data.data(), 3, 3);
    show(blis::index_of_max_abs(blis::diagonal(a).vector()).value());
    // prints: 1
}

// ANCHOR_END: index_of_max_abs

} // namespace tour

int main()
{
    tour::axpy();
    tour::axpby();
    tour::add();
    tour::sub();
    tour::xpby();
    tour::copy();
    tour::scal();
    tour::invscal();
    tour::invert();
    tour::set();
    tour::set_imag();
    tour::shift();
    tour::swap_elements();
    tour::dot();
    tour::norms();
    tour::abs_sum();
    tour::index_of_max_abs();
}
