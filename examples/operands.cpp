// Operands: storage of any layout viewed by std::mdspan, parts of a larger
// matrix, extents fixed at compile time, and the wrappers that say how an
// operation reads an operand. What a line prints is in its comment, which the
// tests check.

#include "show.hpp"

#include <famlies/blis.hpp>

#include <array>
#include <complex>
#include <cstddef>
#include <mdspan>
#include <vector>

namespace blis = famlies::blis;
using blis::uplo;
using examples::show;

namespace tour
{

// ANCHOR: storage
void storage()
{
    // Any contiguous storage; std::mdspan gives it a shape. Row-major is the
    // default layout; layout_left is column-major.
    const std::array a_data{1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
    const std::vector b_data{1.0, 0.0, 0.0, 1.0, 1.0, 1.0};
    std::array c_data{0.0, 0.0, 0.0, 0.0};
    const std::mdspan a(a_data.data(), 2, 3); // [1 2 3] [4 5 6]
    const std::
        mdspan<const double, std::dextents<std::size_t, 2>, std::layout_left>
            b(b_data.data(), 3, 2); // [1 1] [0 1] [0 1]
    const std::mdspan<double, std::dextents<std::size_t, 2>, std::layout_left>
        c(c_data.data(), 2, 2);

    // Layouts mix freely in one call
    blis::gemm(1.0, a, b, 0.0, c).value();
    show(c); // prints: [1 6] [4 15]
}

// ANCHOR_END: storage

// ANCHOR: parts
void parts()
{
    // M is 3 x 3 and column-major: m[i, j] = 10 i + j
    std::array m_data{0.0, 10.0, 20.0, 1.0, 11.0, 21.0, 2.0, 12.0, 22.0};
    const std::mdspan<double, std::dextents<std::size_t, 2>, std::layout_left>
        m(m_data.data(), 3, 3);

    // Row 1 of M: 3 elements, 3 apart
    using vector =
        std::mdspan<double, std::dextents<std::size_t, 1>, std::layout_stride>;
    const vector row(
        &m[1, 0],
        {std::dextents<std::size_t, 1>(3), std::array{m.stride(1)}});
    show(row); // prints: 10 11 12

    // The 2 x 2 block of M from m[1, 1]: M's strides, from that element
    using matrix =
        std::mdspan<double, std::dextents<std::size_t, 2>, std::layout_stride>;
    const matrix block(&m[1, 1],
                       {
                           std::dextents<std::size_t, 2>(2, 2),
                           std::array{m.stride(0), m.stride(1)}
    });
    show(block); // prints: [11 12] [21 22]

    // Both are operands like any other
    blis::scal(2.0, row).value();
    blis::set(0.0, block).value();
    show(m); // prints: [0 1 2] [20 0 0] [20 0 0]
}

// ANCHOR_END: parts

// ANCHOR: extents
void extents()
{
    // A is 2 x 3 in its type; B has 3 rows in its type and n columns at run
    // time; C has 2 rows in its type
    const std::size_t n = 4;
    const std::array a_data{1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    const std::vector b_data(3 * n, 1.0);
    std::vector c_data(2 * n, 0.0);
    using fixed_2x3 = std::extents<std::size_t, 2, 3>;
    using rows_3 = std::extents<std::size_t, 3, std::dynamic_extent>;
    using rows_2 = std::extents<std::size_t, 2, std::dynamic_extent>;
    const std::mdspan<const double, fixed_2x3> a(a_data.data());
    const std::mdspan<const double, rows_3> b(b_data.data(), n);
    const std::mdspan<double, rows_2> c(c_data.data(), n);

    // The extents in the types are checked at compile time (a mismatch does
    // not compile); only n against n is checked when the call runs
    blis::gemm(1.0, a, b, 0.0, c).value();
    show(c); // prints: [3 3 3 3] [3 3 3 3]
}

// ANCHOR_END: extents

// ANCHOR: wrappers
void wrappers()
{
    using cd = std::complex<double>;
    std::array a_data{cd(1, 1), cd(2, 0), cd(3, 0), cd(4, 0)};
    std::array b_data{cd(0, 0), cd(0, 0), cd(0, 0), cd(0, 0)};
    const std::mdspan a(a_data.data(), 2, 2); // [1+i 2] [3 4]
    const std::mdspan b(b_data.data(), 2, 2);

    // How A is applied, without touching its storage
    blis::copy(blis::transpose(a), b).value();
    show(b); // prints: [1+1i 3+0i] [2+0i 4+0i]
    blis::copy(blis::conjugate(a), b).value();
    show(b);                                 // prints: [1-1i 2+0i] [3+0i 4+0i]
    blis::copy(blis::adjoint(a), b).value(); // conjugate(transpose(a))
    show(b);                                 // prints: [1-1i 3+0i] [2+0i 4+0i]

    // Which part of A is read: a triangle (here with a unit diagonal) or one
    // diagonal. symmetric(a, t), hermitian(a, t) and triangle(c, t) are in the
    // Level 2 and Level 3 operations that take them.
    blis::set(cd(0), b).value();
    blis::copy(blis::triangular(a, uplo::upper, blis::diag::unit), b).value();
    show(b); // prints: [0+0i 2+0i] [0+0i 0+0i]
    blis::copy(blis::diagonal(a), blis::diagonal(b)).value();
    show(b); // prints: [1+1i 2+0i] [0+0i 4+0i]

    // A triangle bounded by another diagonal than the main one: here the
    // lower triangle up to diagonal -1, the one below the main diagonal
    blis::set(cd(0), b).value();
    blis::copy(blis::triangular(a, uplo::lower, blis::diag::non_unit, -1), b)
        .value();
    show(b); // prints: [0+0i 0+0i] [3+0i 0+0i]

    // Wrappers compose, and a vector can be conjugated too
    const auto d = blis::diagonal(blis::conjugate(a)).vector();
    show(blis::dot(d, blis::conjugate(d)).value()); // prints: 18+0i
}

// ANCHOR_END: wrappers

} // namespace tour

int main()
{
    tour::storage();
    tour::parts();
    tour::extents();
    tour::wrappers();
}
