// Level 2: each operation's shortest call, then its other forms. What a line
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

// ANCHOR: gemv
void gemv()
{
    std::array a_data{1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
    std::array x_data{1.0, 1.0, 1.0};
    std::array y_data{0.0, 0.0};
    const std::mdspan a(a_data.data(), 2, 3);
    const std::mdspan x(x_data.data(), 3);
    const std::mdspan y(y_data.data(), 2);

    // y := A x
    blis::gemv(1.0, a, x, 0.0, y).value();
    show(y); // prints: 6 15

    // z := 3 z + 2 A^T y
    std::array z_data{1.0, 1.0, 1.0};
    const std::mdspan z(z_data.data(), 3);
    blis::gemv(2.0, blis::transpose(a), y, 3.0, z).value();
    show(z); // prints: 135 177 219

    // Complex, with C conjugate-transposed: w := C^H v
    std::array c_data{cd(1, 0), cd(0, 1), cd(2, 0), cd(0, 0)};
    std::array v_data{cd(1, 0), cd(1, 0)};
    std::array w_data{cd(0, 0), cd(0, 0)};
    const std::mdspan c(c_data.data(), 2, 2);
    const std::mdspan v(v_data.data(), 2);
    const std::mdspan w(w_data.data(), 2);
    blis::gemv(cd(1), blis::adjoint(c), v, cd(0), w).value();
    show(w); // prints: 3+0i 0-1i
}

// ANCHOR_END: gemv

// ANCHOR: symv
void symv()
{
    // S = [2 1] [1 3], given its lower triangle: the 9 is not read
    std::array s_data{2.0, 9.0, 1.0, 3.0};
    std::array x_data{1.0, 1.0};
    std::array y_data{0.0, 0.0};
    const std::mdspan s(s_data.data(), 2, 2);
    const std::mdspan x(x_data.data(), 2);
    const std::mdspan y(y_data.data(), 2);

    // y := S x
    blis::symv(1.0, blis::symmetric(s, uplo::lower), x, 0.0, y).value();
    show(y); // prints: 3 4

    // Complex symmetric (not Hermitian) T = [1 i] [i 1], given its upper
    // triangle and conjugated: w := 2 w + conj(T) v
    std::array t_data{cd(1, 0), cd(0, 1), cd(9, 9), cd(1, 0)};
    std::array v_data{cd(1, 0), cd(0, 0)};
    std::array w_data{cd(1, 0), cd(1, 0)};
    const std::mdspan t(t_data.data(), 2, 2);
    const std::mdspan v(v_data.data(), 2);
    const std::mdspan w(w_data.data(), 2);
    blis::symv(cd(1),
               blis::conjugate(blis::symmetric(t, uplo::upper)),
               v,
               cd(2),
               w)
        .value();
    show(w); // prints: 3+0i 2-1i
}

// ANCHOR_END: symv

// ANCHOR: hemv
void hemv()
{
    // H = [2 1-i] [1+i 3], given its upper triangle. Neither the lower one
    // nor the imaginary parts of the diagonal are read.
    std::array h_data{cd(2, 5), cd(1, -1), cd(9, 9), cd(3, 5)};
    std::array v_data{cd(1, 0), cd(1, 0)};
    std::array w_data{cd(0, 0), cd(0, 0)};
    const std::mdspan h(h_data.data(), 2, 2);
    const std::mdspan v(v_data.data(), 2);
    const std::mdspan w(w_data.data(), 2);

    // w := H v
    blis::hemv(cd(1), blis::hermitian(h, uplo::upper), v, cd(0), w).value();
    show(w); // prints: 3-1i 4+1i

    // w := w + conj(H) conj(v), which is conj(H v)
    blis::hemv(cd(1),
               blis::conjugate(blis::hermitian(h, uplo::upper)),
               blis::conjugate(v),
               cd(1),
               w)
        .value();
    show(w); // prints: 6+0i 8+0i
}

// ANCHOR_END: hemv

// ANCHOR: trmv
void trmv()
{
    // L = [2 0] [1 1], given its lower triangle: the 9 is not read
    std::array l_data{2.0, 9.0, 1.0, 1.0};
    std::array x_data{1.0, 2.0};
    const std::mdspan l(l_data.data(), 2, 2);
    const std::mdspan x(x_data.data(), 2);

    // x := L x
    blis::trmv(1.0, blis::triangular(l, uplo::lower), x).value();
    show(x); // prints: 2 3

    // x := 2 U^T x, with U = [1 0] [1 1]: L with a unit diagonal
    const auto u = blis::triangular(l, uplo::lower, blis::diag::unit);
    blis::trmv(2.0, blis::transpose(u), x).value();
    show(x); // prints: 10 6
}

// ANCHOR_END: trmv

// ANCHOR: trsv
void trsv()
{
    // L = [2 0] [1 1], given its lower triangle: the 9 is not read
    std::array l_data{2.0, 9.0, 1.0, 1.0};
    std::array x_data{2.0, 3.0};
    const std::mdspan l(l_data.data(), 2, 2);
    const std::mdspan x(x_data.data(), 2);

    // Solves L z = x, z written into x
    blis::trsv(1.0, blis::triangular(l, uplo::lower), x).value();
    show(x); // prints: 1 2

    // Solves U^T z = 2 x, with U = [1 0] [1 1]: L with a unit diagonal
    const auto u = blis::triangular(l, uplo::lower, blis::diag::unit);
    blis::trsv(2.0, blis::transpose(u), x).value();
    show(x); // prints: -2 4
}

// ANCHOR_END: trsv

// ANCHOR: ger
void ger()
{
    std::array x_data{1.0, 2.0};
    std::array y_data{3.0, 4.0};
    std::array a_data{0.0, 0.0, 0.0, 0.0};
    const std::mdspan x(x_data.data(), 2);
    const std::mdspan y(y_data.data(), 2);
    const std::mdspan a(a_data.data(), 2, 2);

    // A := A + x y^T
    blis::ger(1.0, x, y, a).value();
    show(a); // prints: [3 4] [6 8]

    // Complex, with v conjugated: C := C + u v^H
    std::array u_data{cd(1, 0), cd(0, 1)};
    std::array v_data{cd(0, 1), cd(1, 0)};
    std::array c_data{cd(0, 0), cd(0, 0), cd(0, 0), cd(0, 0)};
    const std::mdspan u(u_data.data(), 2);
    const std::mdspan v(v_data.data(), 2);
    const std::mdspan c(c_data.data(), 2, 2);
    blis::ger(cd(1), u, blis::conjugate(v), c).value();
    show(c); // prints: [0-1i 1+0i] [1+0i 0+1i]
}

// ANCHOR_END: ger

// ANCHOR: syr
void syr()
{
    std::array x_data{1.0, 2.0};
    std::array a_data{0.0, 9.0, 0.0, 0.0};
    const std::mdspan x(x_data.data(), 2);
    const std::mdspan a(a_data.data(), 2, 2);

    // A := A + x x^T, on the lower triangle: the 9 stays
    blis::syr(1.0, x, blis::symmetric(a, uplo::lower)).value();
    show(a); // prints: [1 9] [2 4]

    // A := A + 2 x x^T, on the upper triangle
    blis::syr(2.0, x, blis::symmetric(a, uplo::upper)).value();
    show(a); // prints: [3 13] [2 12]
}

// ANCHOR_END: syr

// ANCHOR: her
void her()
{
    std::array u_data{cd(1, 0), cd(0, 1)};
    std::array h_data{cd(0, 0), cd(0, 0), cd(0, 0), cd(0, 0)};
    const std::mdspan u(u_data.data(), 2);
    const std::mdspan h(h_data.data(), 2, 2);

    // H := H + u u^H, on the lower triangle. The scale is real.
    blis::her(1.0, u, blis::hermitian(h, uplo::lower)).value();
    show(h); // prints: [1+0i 0+0i] [0+1i 1+0i]

    // H := H + 2 conj(u) conj(u)^H, on the upper triangle
    blis::her(2.0, blis::conjugate(u), blis::hermitian(h, uplo::upper)).value();
    show(h); // prints: [3+0i 0+2i] [0+1i 3+0i]
}

// ANCHOR_END: her

// ANCHOR: syr2
void syr2()
{
    std::array x_data{1.0, 0.0};
    std::array y_data{0.0, 1.0};
    std::array a_data{0.0, 0.0, 0.0, 0.0};
    const std::mdspan x(x_data.data(), 2);
    const std::mdspan y(y_data.data(), 2);
    const std::mdspan a(a_data.data(), 2, 2);

    // A := A + x y^T + y x^T, on the lower triangle
    blis::syr2(1.0, x, y, blis::symmetric(a, uplo::lower)).value();
    show(a); // prints: [0 0] [1 0]

    // A := A + 2 x y^T + 2 y x^T, on the upper triangle
    blis::syr2(2.0, x, y, blis::symmetric(a, uplo::upper)).value();
    show(a); // prints: [0 2] [1 0]
}

// ANCHOR_END: syr2

// ANCHOR: her2
void her2()
{
    std::array u_data{cd(1, 0), cd(0, 0)};
    std::array v_data{cd(0, 0), cd(1, 0)};
    std::array h_data{cd(0, 0), cd(0, 0), cd(0, 0), cd(0, 0)};
    const std::mdspan u(u_data.data(), 2);
    const std::mdspan v(v_data.data(), 2);
    const std::mdspan h(h_data.data(), 2, 2);

    // H := H + u v^H + v u^H, on the lower triangle
    blis::her2(cd(1), u, v, blis::hermitian(h, uplo::lower)).value();
    show(h); // prints: [0+0i 0+0i] [1+0i 0+0i]

    // H := H + i u v^H - i v u^H, on the upper triangle
    blis::her2(cd(0, 1), u, v, blis::hermitian(h, uplo::upper)).value();
    show(h); // prints: [0+0i 0+1i] [1+0i 0+0i]
}

// ANCHOR_END: her2

} // namespace tour

int main()
{
    tour::gemv();
    tour::symv();
    tour::hemv();
    tour::trmv();
    tour::trsv();
    tour::ger();
    tour::syr();
    tour::her();
    tour::syr2();
    tour::her2();
}
