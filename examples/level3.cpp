// Level 3: each operation's shortest call, then its other forms, which take a
// runtime last. What a line prints is in its comment, which the tests check.

#include "show.hpp"

#include <famlies/blis.hpp>

#include <array>
#include <complex>
#include <mdspan>

namespace blis = famlies::blis;
using blis::side;
using blis::uplo;
using cd = std::complex<double>;
using examples::show;

namespace tour
{

// ANCHOR: gemm
void gemm()
{
    std::array a_data{1.0, 2.0, 3.0, 4.0};
    std::array b_data{5.0, 6.0, 7.0, 8.0};
    std::array c_data{0.0, 0.0, 0.0, 0.0};
    const std::mdspan a(a_data.data(), 2, 2);
    const std::mdspan b(b_data.data(), 2, 2);
    const std::mdspan c(c_data.data(), 2, 2);

    // C := A B, parallelized as the calling thread's settings say
    // (BLIS_NUM_THREADS, ...)
    blis::gemm(1.0, a, b, 0.0, c).value();
    show(c); // prints: [19 22] [43 50]

    // C := C + 2 A^T B, on two threads
    blis::gemm(2.0, blis::transpose(a), b, 1.0, c, blis::runtime::threads(2))
        .value();
    show(c); // prints: [71 82] [119 138]

    // Complex, with P conjugate-transposed: Q := P^H P. runtime{} is the
    // calling thread's settings, the same as passing no runtime.
    std::array p_data{cd(1, 0), cd(0, 1)};
    std::array q_data{cd(0, 0), cd(0, 0), cd(0, 0), cd(0, 0)};
    const std::mdspan p(p_data.data(), 1, 2);
    const std::mdspan q(q_data.data(), 2, 2);
    blis::gemm(cd(1), blis::adjoint(p), p, cd(0), q, blis::runtime{}).value();
    show(q); // prints: [1+0i 0+1i] [0-1i 1+0i]

    // C := A B, on two threads, with small problems kept off BLIS's
    // small-matrix path: the same product, computed the way large ones are
    blis::gemm(1.0,
               a,
               b,
               0.0,
               c,
               blis::runtime::threads(2).small_matrix_path(false))
        .value();
    show(c); // prints: [19 22] [43 50]

    // Operands of different element types: F in single precision, B and C in
    // double. The product is computed in C's precision.
    std::array f_data{1.0f, 2.0f, 3.0f, 4.0f};
    const std::mdspan f(f_data.data(), 2, 2);
    blis::gemm(1.0, f, b, 0.0, c).value();
    show(c); // prints: [19 22] [43 50]
}

// ANCHOR_END: gemm

// ANCHOR: gemmt
void gemmt()
{
    std::array a_data{1.0, 2.0, 3.0, 4.0};
    std::array c_data{9.0, 9.0, 9.0, 9.0};
    const std::mdspan a(a_data.data(), 2, 2);
    const std::mdspan c(c_data.data(), 2, 2);

    // C := A A^T on the lower triangle of C only: the 9 above it stays
    blis::gemmt(1.0, a, blis::transpose(a), 0.0, blis::triangle(c, uplo::lower))
        .value();
    show(c); // prints: [5 9] [11 25]

    // C := C + 2 A A^T on the upper triangle, threads set per loop: 2 over the
    // rows of C (the ic loop), 1 in each other loop
    blis::gemmt(2.0,
                a,
                blis::transpose(a),
                1.0,
                blis::triangle(c, uplo::upper),
                blis::runtime::ways(1, 2, 1, 1))
        .value();
    show(c); // prints: [15 31] [11 75]
}

// ANCHOR_END: gemmt

// ANCHOR: trsm
void trsm()
{
    // L = [2 0] [1 1], given its lower triangle: the 9 is not read
    std::array l_data{2.0, 9.0, 1.0, 1.0};
    std::array b_data{2.0, 4.0, 3.0, 5.0};
    const std::mdspan l(l_data.data(), 2, 2);
    const std::mdspan b(b_data.data(), 2, 2);

    // Solves L X = B, X written into b
    blis::trsm<side::left>(1.0, blis::triangular(l, uplo::lower), b).value();
    show(b); // prints: [1 2] [2 3]

    // Solves X U^T = 2 B, with U = [1 0] [1 1]: L with a unit diagonal. The
    // threads are launched the way BLIS was configured to by default. Naming
    // thread_impl::openmp, posix or hpx instead makes a call fail with
    // errc::internal if BLIS was not built with it.
    const auto u = blis::triangular(l, uplo::lower, blis::diag::unit);
    blis::trsm<side::right>(
        2.0,
        blis::transpose(u),
        b,
        blis::runtime::threads(2, blis::default_thread_impl))
        .value();
    show(b); // prints: [2 2] [4 2]
}

// ANCHOR_END: trsm

// ANCHOR: trmm
void trmm()
{
    // L = [2 0] [1 1], given its lower triangle: the 9 is not read
    std::array l_data{2.0, 9.0, 1.0, 1.0};
    std::array b_data{1.0, 2.0, 2.0, 3.0};
    const std::mdspan l(l_data.data(), 2, 2);
    const std::mdspan b(b_data.data(), 2, 2);

    // B := L B
    blis::trmm<side::left>(1.0, blis::triangular(l, uplo::lower), b).value();
    show(b); // prints: [2 4] [3 5]

    // B := 2 B U^T, with U = [1 0] [1 1]: L with a unit diagonal. Under
    // thread_impl::single it runs on one thread, whatever the count.
    const auto u = blis::triangular(l, uplo::lower, blis::diag::unit);
    blis::trmm<side::right>(
        2.0,
        blis::transpose(u),
        b,
        blis::runtime::threads(2, blis::thread_impl::single))
        .value();
    show(b); // prints: [4 12] [6 16]
}

// ANCHOR_END: trmm

// ANCHOR: trmm3
void trmm3()
{
    // L = [2 0] [1 1], given its lower triangle: the 9 is not read
    std::array l_data{2.0, 9.0, 1.0, 1.0};
    std::array b_data{1.0, 2.0, 3.0, 4.0};
    std::array c_data{0.0, 0.0, 0.0, 0.0};
    const std::mdspan l(l_data.data(), 2, 2);
    const std::mdspan b(b_data.data(), 2, 2);
    const std::mdspan c(c_data.data(), 2, 2);

    // C := L B, leaving B as it is
    blis::trmm3<side::left>(1.0, blis::triangular(l, uplo::lower), b, 0.0, c)
        .value();
    show(c); // prints: [2 4] [4 6]

    // C := C + 2 B^T L^T. Under thread_impl::single it runs on one thread,
    // whatever the ways.
    blis::trmm3<side::right>(
        2.0,
        blis::transpose(blis::triangular(l, uplo::lower)),
        blis::transpose(b),
        1.0,
        c,
        blis::runtime::ways(2, 1, 1, 1, blis::thread_impl::single))
        .value();
    show(c); // prints: [6 12] [12 18]
}

// ANCHOR_END: trmm3

// ANCHOR: symm
void symm()
{
    // S = [2 1] [1 3], given its lower triangle: the 9 is not read
    std::array s_data{2.0, 9.0, 1.0, 3.0};
    std::array b_data{1.0, 0.0, 0.0, 1.0};
    std::array c_data{0.0, 0.0, 0.0, 0.0};
    const std::mdspan s(s_data.data(), 2, 2);
    const std::mdspan b(b_data.data(), 2, 2);
    const std::mdspan c(c_data.data(), 2, 2);

    // C := S B, here with B = I
    blis::symm<side::left>(1.0, blis::symmetric(s, uplo::lower), b, 0.0, c)
        .value();
    show(c); // prints: [2 1] [1 3]

    // C := C + 2 E^T S, with S on the right and E = [1 0] [1 0]
    std::array e_data{1.0, 0.0, 1.0, 0.0};
    const std::mdspan e(e_data.data(), 2, 2);
    blis::symm<side::right>(2.0,
                            blis::symmetric(s, uplo::lower),
                            blis::transpose(e),
                            1.0,
                            c,
                            blis::runtime::threads(2))
        .value();
    show(c); // prints: [8 9] [1 3]
}

// ANCHOR_END: symm

// ANCHOR: hemm
void hemm()
{
    // H = [2 1-i] [1+i 3], given its upper triangle: the 9s are not read
    std::array h_data{cd(2, 0), cd(1, -1), cd(9, 9), cd(3, 0)};
    std::array b_data{cd(1, 0), cd(0, 0), cd(0, 0), cd(1, 0)};
    std::array c_data{cd(0, 0), cd(0, 0), cd(0, 0), cd(0, 0)};
    const std::mdspan h(h_data.data(), 2, 2);
    const std::mdspan b(b_data.data(), 2, 2);
    const std::mdspan c(c_data.data(), 2, 2);

    // C := H B, here with B = I
    blis::hemm<side::left>(cd(1), blis::hermitian(h, uplo::upper), b, cd(0), c)
        .value();
    show(c); // prints: [2+0i 1-1i] [1+1i 3+0i]

    // C := B conj(H), with H on the right and conjugated, on four threads
    blis::hemm<side::right>(cd(1),
                            blis::conjugate(blis::hermitian(h, uplo::upper)),
                            b,
                            cd(0),
                            c,
                            blis::runtime::threads(4))
        .value();
    show(c); // prints: [2+0i 1+1i] [1-1i 3+0i]
}

// ANCHOR_END: hemm

// ANCHOR: syrk
void syrk()
{
    std::array a_data{1.0, 2.0, 3.0, 4.0};
    std::array c_data{9.0, 9.0, 9.0, 9.0};
    const std::mdspan a(a_data.data(), 2, 2);
    const std::mdspan c(c_data.data(), 2, 2);

    // C := A A^T, on the lower triangle of C: the 9 above it stays
    blis::syrk(1.0, a, 0.0, blis::symmetric(c, uplo::lower)).value();
    show(c); // prints: [5 9] [11 25]

    // C := C + 2 A^T A, on the upper triangle, with 2 threads over the
    // columns of C (the jc loop)
    blis::syrk(2.0,
               blis::transpose(a),
               1.0,
               blis::symmetric(c, uplo::upper),
               blis::runtime::ways(2, 1, 1, 1))
        .value();
    show(c); // prints: [25 37] [11 65]
}

// ANCHOR_END: syrk

// ANCHOR: herk
void herk()
{
    std::array p_data{cd(1, 0), cd(0, 1)};
    std::array h_data{cd(0, 0), cd(0, 0), cd(0, 0), cd(0, 0)};
    const std::mdspan p(p_data.data(), 2, 1);
    const std::mdspan h(h_data.data(), 2, 2);

    // H := P P^H, on the lower triangle. The scales are real.
    blis::herk(1.0, p, 0.0, blis::hermitian(h, uplo::lower)).value();
    show(h); // prints: [1+0i 0+0i] [0+1i 1+0i]

    // H := H + 2 Q^H Q, on the upper triangle, with Q = P^T, 1 x 2
    const std::mdspan q(p_data.data(), 1, 2);
    blis::herk(2.0,
               blis::adjoint(q),
               1.0,
               blis::hermitian(h, uplo::upper),
               blis::runtime::threads(2))
        .value();
    show(h); // prints: [3+0i 0+2i] [0+1i 3+0i]
}

// ANCHOR_END: herk

// ANCHOR: syr2k
void syr2k()
{
    std::array a_data{1.0, 0.0, 0.0, 1.0};
    std::array b_data{1.0, 2.0, 3.0, 4.0};
    std::array c_data{9.0, 9.0, 9.0, 9.0};
    const std::mdspan a(a_data.data(), 2, 2);
    const std::mdspan b(b_data.data(), 2, 2);
    const std::mdspan c(c_data.data(), 2, 2);

    // C := A B^T + B A^T, on the lower triangle, here with A = I
    blis::syr2k(1.0, a, b, 0.0, blis::symmetric(c, uplo::lower)).value();
    show(c); // prints: [2 9] [5 8]

    // C := C + 2 A^T B + 2 B^T A, on the upper triangle
    blis::syr2k(2.0,
                blis::transpose(a),
                blis::transpose(b),
                1.0,
                blis::symmetric(c, uplo::upper),
                blis::runtime::threads(2))
        .value();
    show(c); // prints: [6 19] [5 24]
}

// ANCHOR_END: syr2k

// ANCHOR: her2k
void her2k()
{
    std::array a_data{cd(1, 0), cd(0, 0), cd(0, 0), cd(1, 0)};
    std::array b_data{cd(0, 0), cd(0, 1), cd(0, 0), cd(0, 0)};
    std::array h_data{cd(0, 0), cd(0, 0), cd(0, 0), cd(0, 0)};
    const std::mdspan a(a_data.data(), 2, 2);
    const std::mdspan b(b_data.data(), 2, 2);
    const std::mdspan h(h_data.data(), 2, 2);

    // H := A B^H + B A^H, on the lower triangle, here with A = I. The second
    // scale is real.
    blis::her2k(cd(1), a, b, 0.0, blis::hermitian(h, uplo::lower)).value();
    show(h); // prints: [0+0i 0+0i] [0-1i 0+0i]

    // H := H + i A B^H - i B A^H, on the upper triangle
    blis::her2k(cd(0, 1),
                a,
                b,
                1.0,
                blis::hermitian(h, uplo::upper),
                blis::runtime::threads(2))
        .value();
    show(h); // prints: [0+0i 1+0i] [0-1i 0+0i]
}

// ANCHOR_END: her2k

} // namespace tour

int main()
{
    tour::gemm();
    tour::gemmt();
    tour::trsm();
    tour::trmm();
    tour::trmm3();
    tour::symm();
    tour::hemm();
    tour::syrk();
    tour::herk();
    tour::syr2k();
    tour::her2k();
}
