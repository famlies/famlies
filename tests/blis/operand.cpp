#include <famlies/blis.hpp>

#include "blis/testing.hpp"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <format>
#include <mdspan>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

using namespace famlies::testing;

TEST_CASE("operand wrappers carry their attributes in the type", "[operand]")
{
    using fixed = mdspan<double, extents<std::size_t, 2, 3>>;
    using blis::structure;
    using blis::trans;

    using t = decltype(blis::transpose(std::declval<fixed>()));
    STATIC_CHECK(t::transposition == trans::transpose);
    STATIC_CHECK(t::static_rows == 3);
    STATIC_CHECK(t::static_cols == 2);

    using tt = decltype(blis::transpose(std::declval<t>()));
    STATIC_CHECK(std::is_same_v<tt, blis::matrix_ref<fixed>>);

    using h = decltype(blis::adjoint(std::declval<fixed>()));
    STATIC_CHECK(h::transposition == trans::conj_transpose);

    using tri = decltype(blis::transpose(
        blis::triangular(std::declval<fixed>(), blis::uplo::upper)));
    STATIC_CHECK(tri::structure_kind == structure::triangular);
    STATIC_CHECK(tri::transposition == trans::transpose);

    std::array<double, 6> buf{};
    const auto r = blis::transpose(blis::triangular(fixed(buf.data()),
                                                    blis::uplo::upper,
                                                    blis::diag::unit));
    CHECK(r.triangle() == blis::uplo::upper);
    CHECK(r.diagonal() == blis::diag::unit);
    CHECK(r.rows() == 3);
    CHECK(r.cols() == 2);
}

namespace
{

using m33 = mdspan<double, extents<std::size_t, 3, 3>>;
using v3 = mdspan<double, extents<std::size_t, 3>>;

template <class A, class B, class C>
concept gemm_callable =
    requires(A a, B b, C c) { blis::gemm(1.0, a, b, 0.0, c); };

template <class A, class X, class Y>
concept gemv_callable =
    requires(A a, X x, Y y) { blis::gemv(1.0, a, x, 0.0, y); };

template <class A, class X, class Y>
concept symv_callable =
    requires(A a, X x, Y y) { blis::symv(1.0, a, x, 0.0, y); };

template <class A, class X, class Y>
concept hemv_callable =
    requires(A a, X x, Y y) { blis::hemv(1.0, a, x, 0.0, y); };

template <class A, class X>
concept trmv_callable = requires(A a, X x) { blis::trmv(1.0, a, x); };

template <class X, class Y, class A>
concept ger_callable = requires(X x, Y y, A a) { blis::ger(1.0, x, y, a); };

template <class X, class A>
concept syr_callable = requires(X x, A a) { blis::syr(1.0, x, a); };

template <class X, class A, class Alpha = double>
concept her_callable =
    requires(X x, A a, Alpha alpha) { blis::her(alpha, x, a); };

template <class X, class Y, class A>
concept syr2_callable = requires(X x, Y y, A a) { blis::syr2(1.0, x, y, a); };

template <class X, class Y, class A>
concept her2_callable = requires(X x, Y y, A a) { blis::her2(1.0, x, y, a); };

template <blis::side S, class A, class B>
concept trsm_callable = requires(A a, B b) { blis::trsm<S>(1.0, a, b); };

template <blis::side S, class A, class B>
concept trmm_callable = requires(A a, B b) { blis::trmm<S>(1.0, a, b); };

template <blis::side S, class A, class B, class C>
concept trmm3_callable =
    requires(A a, B b, C c) { blis::trmm3<S>(1.0, a, b, 0.0, c); };

template <blis::side S, class A, class B, class C>
concept symm_callable =
    requires(A a, B b, C c) { blis::symm<S>(1.0, a, b, 0.0, c); };

template <blis::side S, class A, class B, class C>
concept hemm_callable =
    requires(A a, B b, C c) { blis::hemm<S>(1.0, a, b, 0.0, c); };

template <class A, class C>
concept syrk_callable = requires(A a, C c) { blis::syrk(1.0, a, 0.0, c); };

template <class A, class C, class Alpha = double, class Beta = double>
concept herk_callable = requires(A a, C c, Alpha alpha, Beta beta) {
    blis::herk(alpha, a, beta, c);
};

template <class A, class B, class C>
concept syr2k_callable =
    requires(A a, B b, C c) { blis::syr2k(1.0, a, b, 0.0, c); };

template <class A, class B, class C, class Beta = double>
concept her2k_callable =
    requires(A a, B b, C c, Beta beta) { blis::her2k(1.0, a, b, beta, c); };

template <class A, class B, class C>
concept gemmt_callable =
    requires(A a, B b, C c) { blis::gemmt(1.0, a, b, 0.0, c); };

template <class A>
using triangle_of =
    decltype(blis::triangle(std::declval<A>(), blis::uplo::lower));

template <class X, class Y>
concept dot_callable = requires(X x, Y y) { blis::dot(x, y); };

template <class X, class Y>
concept copy_callable = requires(X x, Y y) { blis::copy(x, y); };

template <class X, class Y>
concept axpy_callable = requires(X x, Y y) { blis::axpy(1.0, x, y); };

template <class X, class Y>
concept axpby_callable = requires(X x, Y y) { blis::axpby(1.0, x, 0.0, y); };

template <class X, class Y>
concept swap_elements_callable =
    requires(X x, Y y) { blis::swap_elements(x, y); };

// Unqualified calls after `using namespace famlies::blis;`, which also find
// std::mdspan's functions by argument-dependent lookup.
namespace unqualified
{
using namespace famlies::blis;

template <class X, class Y>
concept swap_callable = requires(X& x, Y& y) { swap(x, y); };

template <class X, class Y>
concept swap_elements_callable = requires(X& x, Y& y) { swap_elements(x, y); };
} // namespace unqualified

template <class X>
concept scal_callable = requires(X x) { blis::scal(1.0, x); };

template <class X> concept set_callable = requires(X x) { blis::set(1.0, x); };

template <class X, class Y>
concept add_callable = requires(X x, Y y) { blis::add(x, y); };

template <class X, class Y>
concept sub_callable = requires(X x, Y y) { blis::sub(x, y); };

template <class X, class Y>
concept xpby_callable = requires(X x, Y y) { blis::xpby(x, 0.0, y); };

template <class X, class Y>
concept scal_into_callable = requires(X x, Y y) { blis::scal(1.0, x, y); };

template <class X>
concept invscal_callable = requires(X x) { blis::invscal(1.0, x); };

template <class X> concept invert_callable = requires(X x) { blis::invert(x); };

template <class X>
concept shift_callable = requires(X x) { blis::shift(1.0, x); };

template <class X, class Alpha = double>
concept set_imag_callable =
    requires(X x, Alpha alpha) { blis::set_imag(alpha, x); };

template <class X, class Y>
concept scaled_dot_callable =
    requires(X x, Y y) { blis::dot(1.0, x, y, 0.0, 0.0); };

template <class X> concept norm_1_callable = requires(X x) { blis::norm_1(x); };

template <class X>
concept abs_sum_callable = requires(X x) { blis::abs_sum(x); };

template <class A>
concept diagonal_callable = requires(A a) { blis::diagonal(a, 1); };

template <class A>
using diagonal_of = decltype(blis::diagonal(std::declval<A>()));

template <class D> concept vector_callable = requires(D d) { d.vector(); };

template <class A>
using transposed = decltype(blis::transpose(std::declval<A>()));

} // namespace

TEST_CASE("malformed calls are rejected at compile time", "[operand]")
{
    // Shapes that fit, as stored and through a transposition.
    STATIC_CHECK(gemm_callable<m23, m32, m22>);
    STATIC_CHECK(gemm_callable<blis::matrix_ref<m32,
                                                blis::structure::general,
                                                blis::trans::transpose>,
                               m32,
                               m22>);
    STATIC_CHECK(gemm_callable<matrix<double>, matrix<double>, matrix<double>>);

    // Inner, row, and column dimensions that cannot match.
    STATIC_CHECK(!gemm_callable<m23, m23, m22>);
    STATIC_CHECK(!gemm_callable<m23, m32, m33>);
    STATIC_CHECK(!gemm_callable<decltype(blis::transpose(std::declval<m23>())),
                                m32,
                                m22>);

    // Read-only output and structured inputs to gemm; mixed element types are
    // taken.
    STATIC_CHECK(
        !gemm_callable<m23,
                       m32,
                       mdspan<const double, extents<std::size_t, 2, 2>>>);
    STATIC_CHECK(gemm_callable<matrix<float>, matrix<double>, matrix<double>>);
    STATIC_CHECK(gemm_callable<matrix<std::complex<float>>,
                               matrix<double>,
                               matrix<float>>);
    STATIC_CHECK(!gemm_callable<decltype(blis::triangular(std::declval<m22>(),
                                                          blis::uplo::lower)),
                                m22,
                                m22>);

    // Not BLIS element types, or not a raw strided view.
    STATIC_CHECK(!gemm_callable<matrix<int>, matrix<int>, matrix<int>>);
    STATIC_CHECK(!gemm_callable<m22, m22, mdspan<double, dextents<int, 3>>>);

    // gemv
    STATIC_CHECK(gemv_callable<m23, v3, v2>);
    STATIC_CHECK(
        gemv_callable<decltype(blis::transpose(std::declval<m23>())), v2, v3>);
    STATIC_CHECK(!gemv_callable<m23, v2, v2>);
    STATIC_CHECK(!gemv_callable<m23, v3, v3>);

    // symv and hemv need a square matrix of their structure, conjugated or
    // not; BLIS would ignore a transposition.
    using sym22 =
        decltype(blis::symmetric(std::declval<m22>(), blis::uplo::lower));
    using sym23 =
        decltype(blis::symmetric(std::declval<m23>(), blis::uplo::lower));
    using her22 =
        decltype(blis::hermitian(std::declval<m22>(), blis::uplo::upper));
    using csym22 = decltype(blis::symmetric(
        std::declval<mdspan<const double, extents<std::size_t, 2, 2>>>(),
        blis::uplo::lower));
    using cv2_ = mdspan<const double, extents<std::size_t, 2>>;
    STATIC_CHECK(symv_callable<sym22, v2, v2>);
    STATIC_CHECK(symv_callable<csym22, cv2_, v2>);
    STATIC_CHECK(symv_callable<decltype(blis::conjugate(std::declval<sym22>())),
                               decltype(blis::conjugate(std::declval<v2>())),
                               v2>);
    STATIC_CHECK(!symv_callable<transposed<sym22>, v2, v2>);
    STATIC_CHECK(!symv_callable<m22, v2, v2>);
    STATIC_CHECK(!symv_callable<her22, v2, v2>);
    STATIC_CHECK(!symv_callable<sym23, v3, v2>);
    STATIC_CHECK(!symv_callable<sym22, v3, v2>);
    STATIC_CHECK(!symv_callable<sym22, v2, cv2_>);
    STATIC_CHECK(hemv_callable<her22, v2, v2>);
    STATIC_CHECK(hemv_callable<decltype(blis::conjugate(std::declval<her22>())),
                               v2,
                               v2>);
    STATIC_CHECK(!hemv_callable<transposed<her22>, v2, v2>);
    STATIC_CHECK(
        !hemv_callable<decltype(blis::adjoint(std::declval<her22>())), v2, v2>);
    STATIC_CHECK(!hemv_callable<sym22, v2, v2>);
    STATIC_CHECK(!hemv_callable<her22, v2, v3>);

    // trmv, like trsv, needs a square triangular matrix.
    using tri22_ =
        decltype(blis::triangular(std::declval<m22>(), blis::uplo::lower));
    STATIC_CHECK(trmv_callable<tri22_, v2>);
    STATIC_CHECK(
        trmv_callable<decltype(blis::adjoint(std::declval<tri22_>())), v2>);
    STATIC_CHECK(!trmv_callable<decltype(blis::triangular(std::declval<m23>(),
                                                          blis::uplo::lower)),
                                v3>);
    STATIC_CHECK(!trmv_callable<m22, v2>);
    STATIC_CHECK(!trmv_callable<tri22_, v3>);
    STATIC_CHECK(!trmv_callable<tri22_, cv2_>);

    // ger writes a mutable, general, untransposed matrix.
    STATIC_CHECK(ger_callable<v2, v3, m23>);
    STATIC_CHECK(
        ger_callable<cv2_, decltype(blis::conjugate(std::declval<v3>())), m23>);
    STATIC_CHECK(!ger_callable<v3, v2, m23>);
    STATIC_CHECK(
        !ger_callable<v2,
                      v3,
                      mdspan<const double, extents<std::size_t, 2, 3>>>);
    STATIC_CHECK(!ger_callable<v3, v2, transposed<m23>>);
    STATIC_CHECK(!ger_callable<v2, v2, sym22>);
    STATIC_CHECK(!ger_callable<v2, v3, matrix<float>>);

    // The updates write the triangle of a mutable, untransposed matrix of
    // their structure; her takes a real alpha.
    using zm22 = mdspan<std::complex<double>, extents<std::size_t, 2, 2>>;
    using zv2 = mdspan<std::complex<double>, extents<std::size_t, 2>>;
    using zher22 =
        decltype(blis::hermitian(std::declval<zm22>(), blis::uplo::lower));
    STATIC_CHECK(
        blis::mutable_structured_operand<sym22, blis::structure::symmetric>);
    STATIC_CHECK(
        blis::mutable_structured_operand<m22, blis::structure::general>);
    STATIC_CHECK(
        !blis::mutable_structured_operand<csym22, blis::structure::symmetric>);
    STATIC_CHECK(!blis::mutable_structured_operand<decltype(blis::conjugate(
                                                       std::declval<her22>())),
                                                   blis::structure::hermitian>);
    STATIC_CHECK(syr_callable<v2, sym22>);
    STATIC_CHECK(
        syr_callable<decltype(blis::conjugate(std::declval<cv2_>())), sym22>);
    STATIC_CHECK(!syr_callable<v2, m22>);
    STATIC_CHECK(!syr_callable<v2, her22>);
    STATIC_CHECK(!syr_callable<v2, csym22>);
    STATIC_CHECK(!syr_callable<v2, transposed<sym22>>);
    STATIC_CHECK(!syr_callable<v3, sym22>);
    STATIC_CHECK(!syr_callable<v2, sym23>);
    STATIC_CHECK(her_callable<v2, her22>);
    STATIC_CHECK(her_callable<zv2, zher22>);
    STATIC_CHECK(!her_callable<zv2, zher22, std::complex<double>>);
    STATIC_CHECK(!her_callable<v2, sym22>);
    STATIC_CHECK(!her_callable<v3, her22>);
    STATIC_CHECK(syr2_callable<v2, cv2_, sym22>);
    STATIC_CHECK(!syr2_callable<v2, v2, her22>);
    STATIC_CHECK(!syr2_callable<v2, v3, sym22>);
    STATIC_CHECK(!syr2_callable<v2, v2, csym22>);
    STATIC_CHECK(her2_callable<v2, v2, her22>);
    STATIC_CHECK(her2_callable<zv2, zv2, zher22>);
    STATIC_CHECK(!her2_callable<v2, v2, sym22>);
    STATIC_CHECK(!her2_callable<v3, v2, her22>);
    STATIC_CHECK(!her2_callable<v2, v2, transposed<her22>>);

    // trsm needs a square triangular matrix, on the side it says.
    using tri22 =
        decltype(blis::triangular(std::declval<m22>(), blis::uplo::lower));
    using tri23 =
        decltype(blis::triangular(std::declval<m23>(), blis::uplo::lower));
    STATIC_CHECK(trsm_callable<blis::side::left, tri22, m23>);
    STATIC_CHECK(trsm_callable<blis::side::right, tri22, m32>);
    STATIC_CHECK(!trsm_callable<blis::side::right, tri22, m23>);
    STATIC_CHECK(!trsm_callable<blis::side::left, tri23, m33>);
    STATIC_CHECK(!trsm_callable<blis::side::left, m22, m23>);
    // BLIS 2.1's trsm does not compute with mixed element types.
    STATIC_CHECK(
        !trsm_callable<blis::side::left,
                       decltype(blis::triangular(std::declval<matrix<float>>(),
                                                 blis::uplo::lower)),
                       matrix<double>>);

    // trmm, like trsm; trmm3 also takes a general B, as applied, of C's
    // shape, and writes a mutable C.
    using cm23 = mdspan<const double, extents<std::size_t, 2, 3>>;
    using cm22_ = mdspan<const double, extents<std::size_t, 2, 2>>;
    STATIC_CHECK(trmm_callable<blis::side::left, tri22, m23>);
    STATIC_CHECK(trmm_callable<blis::side::right,
                               decltype(blis::adjoint(std::declval<tri22>())),
                               m32>);
    STATIC_CHECK(!trmm_callable<blis::side::right, tri22, m23>);
    STATIC_CHECK(!trmm_callable<blis::side::left, tri23, m33>);
    STATIC_CHECK(!trmm_callable<blis::side::left, m22, m23>);
    STATIC_CHECK(!trmm_callable<blis::side::left, tri22, cm23>);
    STATIC_CHECK(trmm3_callable<blis::side::left, tri22, cm23, m23>);
    STATIC_CHECK(
        trmm3_callable<blis::side::right, tri22, transposed<m23>, m32>);
    STATIC_CHECK(!trmm3_callable<blis::side::right, tri22, m23, m23>);
    STATIC_CHECK(!trmm3_callable<blis::side::left, tri22, m32, m23>);
    STATIC_CHECK(!trmm3_callable<blis::side::left, tri22, sym22, m22>);
    STATIC_CHECK(!trmm3_callable<blis::side::left, sym22, m23, m23>);
    STATIC_CHECK(!trmm3_callable<blis::side::left, tri22, m23, cm23>);
    STATIC_CHECK(
        !trmm3_callable<blis::side::left, tri22, m23, transposed<m32>>);

    // symm and hemm: a square A of their structure, conjugated or not but not
    // transposed, on the side they say; a general B of C's shape.
    STATIC_CHECK(symm_callable<blis::side::left, sym22, m23, m23>);
    STATIC_CHECK(symm_callable<blis::side::left, csym22, cm23, m23>);
    STATIC_CHECK(symm_callable<blis::side::right,
                               decltype(blis::conjugate(std::declval<sym22>())),
                               transposed<m23>,
                               m32>);
    STATIC_CHECK(!symm_callable<blis::side::left, transposed<sym22>, m23, m23>);
    STATIC_CHECK(!symm_callable<blis::side::right, sym22, m23, m23>);
    STATIC_CHECK(!symm_callable<blis::side::left, sym23, m33, m23>);
    STATIC_CHECK(!symm_callable<blis::side::left, her22, m23, m23>);
    STATIC_CHECK(!symm_callable<blis::side::left, m22, m23, m23>);
    STATIC_CHECK(!symm_callable<blis::side::left, sym22, m32, m23>);
    STATIC_CHECK(!symm_callable<blis::side::left, sym22, m23, cm23>);
    STATIC_CHECK(hemm_callable<blis::side::left, her22, m23, m23>);
    STATIC_CHECK(hemm_callable<blis::side::left,
                               decltype(blis::conjugate(std::declval<her22>())),
                               m23,
                               m23>);
    STATIC_CHECK(hemm_callable<blis::side::right, her22, transposed<m23>, m32>);
    STATIC_CHECK(!hemm_callable<blis::side::left, transposed<her22>, m23, m23>);
    STATIC_CHECK(!hemm_callable<blis::side::left,
                                decltype(blis::adjoint(std::declval<her22>())),
                                m23,
                                m23>);
    STATIC_CHECK(!hemm_callable<blis::side::left, sym22, m23, m23>);
    STATIC_CHECK(!hemm_callable<blis::side::right, her22, m23, m23>);

    // The rank-k and rank-2k updates write the triangle of a mutable,
    // untransposed, square C of their structure, from general matrices as
    // applied; herk takes a real alpha and beta, her2k a real beta.
    using zm23 = mdspan<std::complex<double>, extents<std::size_t, 2, 3>>;
    STATIC_CHECK(syrk_callable<m23, sym22>);
    STATIC_CHECK(syrk_callable<transposed<m32>, sym22>);
    STATIC_CHECK(syrk_callable<decltype(blis::adjoint(std::declval<cm23>())),
                               decltype(blis::symmetric(std::declval<m33>(),
                                                        blis::uplo::upper))>);
    STATIC_CHECK(!syrk_callable<m32, sym22>);
    STATIC_CHECK(!syrk_callable<m23, sym23>);
    STATIC_CHECK(!syrk_callable<m23, m22>);
    STATIC_CHECK(!syrk_callable<m23, her22>);
    STATIC_CHECK(!syrk_callable<m23, csym22>);
    STATIC_CHECK(!syrk_callable<m23, transposed<sym22>>);
    STATIC_CHECK(!syrk_callable<tri22_, sym22>);
    STATIC_CHECK(syrk_callable<matrix<float>, sym22>);
    STATIC_CHECK(herk_callable<m23, her22>);
    STATIC_CHECK(herk_callable<zm23, zher22>);
    STATIC_CHECK(
        herk_callable<decltype(blis::adjoint(std::declval<zm23>())),
                      decltype(blis::hermitian(
                          std::declval<mdspan<std::complex<double>,
                                              extents<std::size_t, 3, 3>>>(),
                          blis::uplo::upper))>);
    STATIC_CHECK(!herk_callable<zm23, zher22, std::complex<double>>);
    STATIC_CHECK(!herk_callable<zm23, zher22, double, std::complex<double>>);
    STATIC_CHECK(!herk_callable<m23, sym22>);
    STATIC_CHECK(!herk_callable<m32, her22>);
    STATIC_CHECK(!herk_callable<m23, transposed<her22>>);
    STATIC_CHECK(syr2k_callable<m23, cm23, sym22>);
    STATIC_CHECK(syr2k_callable<transposed<m32>, m23, sym22>);
    STATIC_CHECK(!syr2k_callable<m23, m22, sym22>);
    STATIC_CHECK(!syr2k_callable<m32, m32, sym22>);
    STATIC_CHECK(!syr2k_callable<m23, transposed<m23>, sym22>);
    STATIC_CHECK(!syr2k_callable<m23, m23, her22>);
    STATIC_CHECK(!syr2k_callable<m23, m23, csym22>);
    STATIC_CHECK(!syr2k_callable<m23, m23, m22>);
    STATIC_CHECK(her2k_callable<m23, m23, her22>);
    STATIC_CHECK(her2k_callable<zm23, zm23, zher22>);
    STATIC_CHECK(!her2k_callable<zm23, zm23, zher22, std::complex<double>>);
    STATIC_CHECK(!her2k_callable<m23, m23, sym22>);
    STATIC_CHECK(!her2k_callable<m23, m22, her22>);
    STATIC_CHECK(!her2k_callable<m23, m23, transposed<her22>>);

    // gemmt writes one triangle of a mutable, square, general matrix, named
    // with triangle().
    STATIC_CHECK(blis::mutable_triangle_operand<triangle_of<m22>>);
    STATIC_CHECK(blis::triangle_operand<triangle_of<cm22_>>);
    STATIC_CHECK(!blis::mutable_triangle_operand<triangle_of<cm22_>>);
    STATIC_CHECK(gemmt_callable<m23, m32, triangle_of<m22>>);
    STATIC_CHECK(gemmt_callable<transposed<m32>,
                                decltype(blis::adjoint(std::declval<cm23>())),
                                triangle_of<m22>>);
    STATIC_CHECK(gemmt_callable<matrix<double>,
                                matrix<double>,
                                triangle_of<matrix<double>>>);
    STATIC_CHECK(!gemmt_callable<m23, m32, m22>);
    STATIC_CHECK(!gemmt_callable<m23, m32, sym22>);
    STATIC_CHECK(!gemmt_callable<m23, m32, tri22>);
    STATIC_CHECK(!gemmt_callable<m23, m32, triangle_of<cm22_>>);
    STATIC_CHECK(!gemmt_callable<m23, m23, triangle_of<m22>>);
    STATIC_CHECK(!gemmt_callable<m32, m23, triangle_of<m22>>);
    STATIC_CHECK(!gemmt_callable<m22, m23, triangle_of<m23>>);
    STATIC_CHECK(!gemmt_callable<sym22, m22, triangle_of<m22>>);
    STATIC_CHECK(gemmt_callable<matrix<float>,
                                matrix<double>,
                                triangle_of<matrix<double>>>);

    // dot
    STATIC_CHECK(dot_callable<v2, v2>);
    STATIC_CHECK(
        dot_callable<decltype(blis::conjugate(std::declval<v2>())), v2>);
    STATIC_CHECK(!dot_callable<v2, v3>);
    STATIC_CHECK(!dot_callable<v2, vector<float>>);

    // Level 1 on vectors: sizes, read-only outputs, element types.
    using cv2 = mdspan<const double, extents<std::size_t, 2>>;
    using conj_v2 = decltype(blis::conjugate(std::declval<v2>()));
    STATIC_CHECK(copy_callable<v2, v2>);
    STATIC_CHECK(copy_callable<conj_v2, v2>);
    STATIC_CHECK(!copy_callable<v2, v3>);
    STATIC_CHECK(!copy_callable<v2, cv2>);
    STATIC_CHECK(!copy_callable<v2, vector<float>>);
    STATIC_CHECK(axpby_callable<conj_v2, v2>);
    STATIC_CHECK(!axpby_callable<v2, v3>);
    STATIC_CHECK(!axpby_callable<v2, cv2>);
    STATIC_CHECK(swap_elements_callable<v2, vector<double>>);
    STATIC_CHECK(!swap_elements_callable<v2, v3>);
    STATIC_CHECK(!swap_elements_callable<v2, cv2>);
    STATIC_CHECK(!swap_elements_callable<conj_v2, v2>);
    STATIC_CHECK(!swap_elements_callable<v2, vector<float>>);
    // An unqualified swap(x, y) of two views of one type is std::mdspan's,
    // which exchanges the views, not their elements. famlies has no swap, so
    // one of two different types does not compile rather than reach famlies.
    STATIC_CHECK(std::is_void_v<decltype(swap(std::declval<v2&>(),
                                              std::declval<v2&>()))>);
    STATIC_CHECK(!unqualified::swap_callable<v2, vector<double>>);
    STATIC_CHECK(unqualified::swap_elements_callable<v2, vector<double>>);
    STATIC_CHECK(scal_callable<v2>);
    STATIC_CHECK(!scal_callable<cv2>);
    STATIC_CHECK(!scal_callable<conj_v2>);
    STATIC_CHECK(set_callable<v2>);
    STATIC_CHECK(!set_callable<cv2>);
    STATIC_CHECK(norm_1_callable<cv2>);
    STATIC_CHECK(abs_sum_callable<cv2>);
    STATIC_CHECK(add_callable<conj_v2, v2>);
    STATIC_CHECK(!add_callable<v2, v3>);
    STATIC_CHECK(!add_callable<v2, cv2>);
    STATIC_CHECK(!add_callable<v2, vector<float>>);
    STATIC_CHECK(sub_callable<conj_v2, v2>);
    STATIC_CHECK(!sub_callable<v2, cv2>);
    STATIC_CHECK(xpby_callable<conj_v2, v2>);
    STATIC_CHECK(!xpby_callable<v2, v3>);
    STATIC_CHECK(!xpby_callable<v2, cv2>);
    STATIC_CHECK(scal_into_callable<conj_v2, v2>);
    STATIC_CHECK(!scal_into_callable<v2, v3>);
    STATIC_CHECK(!scal_into_callable<v2, cv2>);
    STATIC_CHECK(invscal_callable<v2>);
    STATIC_CHECK(!invscal_callable<cv2>);
    STATIC_CHECK(!invscal_callable<conj_v2>);
    STATIC_CHECK(invert_callable<v2>);
    STATIC_CHECK(!invert_callable<cv2>);
    STATIC_CHECK(!invert_callable<conj_v2>);
    STATIC_CHECK(scaled_dot_callable<cv2, conj_v2>);
    STATIC_CHECK(!scaled_dot_callable<v2, v3>);
    STATIC_CHECK(!scaled_dot_callable<v2, vector<float>>);
    // Diagonal-only operations.
    STATIC_CHECK(!shift_callable<v2>);
    STATIC_CHECK(!set_imag_callable<vector<std::complex<double>>>);

    // On matrices: shapes as applied, structures BLIS reads as they say.
    using cm22 = mdspan<const double, extents<std::size_t, 2, 2>>;
    STATIC_CHECK(copy_callable<m23, m23>);
    STATIC_CHECK(copy_callable<transposed<m32>, m23>);
    STATIC_CHECK(copy_callable<decltype(blis::triangular(std::declval<m22>(),
                                                         blis::uplo::lower)),
                               m22>);
    STATIC_CHECK(!copy_callable<m23, m32>);
    STATIC_CHECK(!copy_callable<transposed<m23>, m23>);
    STATIC_CHECK(!copy_callable<m22, cm22>);
    STATIC_CHECK(!copy_callable<m22, transposed<m22>>);
    STATIC_CHECK(!copy_callable<matrix<float>, matrix<double>>);
    STATIC_CHECK(!copy_callable<decltype(blis::symmetric(std::declval<m22>(),
                                                         blis::uplo::lower)),
                                m22>);
    STATIC_CHECK(axpy_callable<transposed<m32>, m23>);
    STATIC_CHECK(!axpy_callable<m23, m32>);
    STATIC_CHECK(!axpy_callable<decltype(blis::hermitian(std::declval<m22>(),
                                                         blis::uplo::lower)),
                                m22>);
    STATIC_CHECK(scal_callable<m22>);
    STATIC_CHECK(!scal_callable<cm22>);
    STATIC_CHECK(!scal_callable<transposed<m22>>);
    STATIC_CHECK(set_callable<m22>);
    STATIC_CHECK(add_callable<transposed<m32>, m23>);
    STATIC_CHECK(add_callable<decltype(blis::triangular(std::declval<m22>(),
                                                        blis::uplo::lower)),
                              m22>);
    STATIC_CHECK(!add_callable<m23, m32>);
    STATIC_CHECK(!add_callable<m22, cm22>);
    STATIC_CHECK(!add_callable<decltype(blis::symmetric(std::declval<m22>(),
                                                        blis::uplo::lower)),
                               m22>);
    STATIC_CHECK(sub_callable<transposed<m32>, m23>);
    STATIC_CHECK(!sub_callable<m22, transposed<m22>>);
    STATIC_CHECK(xpby_callable<transposed<m32>, m23>);
    STATIC_CHECK(!xpby_callable<m23, m32>);
    STATIC_CHECK(!xpby_callable<decltype(blis::hermitian(std::declval<m22>(),
                                                         blis::uplo::lower)),
                                m22>);
    STATIC_CHECK(scal_into_callable<transposed<m32>, m23>);
    STATIC_CHECK(!scal_into_callable<m23, m32>);
    STATIC_CHECK(!scal_into_callable<m22, cm22>);
    STATIC_CHECK(invscal_callable<m22>);
    STATIC_CHECK(!invscal_callable<cm22>);
    STATIC_CHECK(!invscal_callable<transposed<m22>>);
    STATIC_CHECK(norm_1_callable<transposed<m23>>);
    STATIC_CHECK(
        norm_1_callable<decltype(blis::triangular(std::declval<m22>(),
                                                  blis::uplo::upper))>);
    STATIC_CHECK(
        !norm_1_callable<decltype(blis::symmetric(std::declval<m22>(),
                                                  blis::uplo::upper))>);
    // BLIS has these on vectors only; famlies runs them on each column, of
    // general matrices only.
    using lower22 =
        decltype(blis::triangular(std::declval<m22>(), blis::uplo::lower));
    STATIC_CHECK(swap_elements_callable<m22, matrix<double>>);
    STATIC_CHECK(unqualified::swap_elements_callable<m22, matrix<double>>);
    STATIC_CHECK(!swap_elements_callable<m23, m32>);
    STATIC_CHECK(!swap_elements_callable<m22, cm22>);
    STATIC_CHECK(!swap_elements_callable<m22, transposed<m22>>);
    STATIC_CHECK(!swap_elements_callable<m22, matrix<float>>);
    STATIC_CHECK(!swap_elements_callable<m22, v2>);
    STATIC_CHECK(axpby_callable<transposed<m32>, m23>);
    STATIC_CHECK(
        axpby_callable<decltype(blis::adjoint(std::declval<cm22>())), m22>);
    STATIC_CHECK(!axpby_callable<m23, m32>);
    STATIC_CHECK(!axpby_callable<m22, cm22>);
    STATIC_CHECK(!axpby_callable<m22, transposed<m22>>);
    STATIC_CHECK(!axpby_callable<lower22, m22>);
    STATIC_CHECK(!axpby_callable<matrix<float>, matrix<double>>);
    STATIC_CHECK(abs_sum_callable<cm22>);
    STATIC_CHECK(
        abs_sum_callable<decltype(blis::adjoint(std::declval<m23>()))>);
    STATIC_CHECK(!abs_sum_callable<lower22>);
    STATIC_CHECK(invert_callable<m22>);
    STATIC_CHECK(!invert_callable<cm22>);
    STATIC_CHECK(!invert_callable<transposed<m22>>);
    STATIC_CHECK(!invert_callable<lower22>);
    // Diagonal-only operations.
    STATIC_CHECK(!shift_callable<m22>);
    STATIC_CHECK(!set_imag_callable<
                 mdspan<std::complex<double>, extents<std::size_t, 2, 2>>>);

    // On diagonals: the matrices' shapes as applied; the output is a
    // mutable, untransposed matrix.
    STATIC_CHECK(diagonal_callable<m23>);
    STATIC_CHECK(
        diagonal_callable<decltype(blis::adjoint(std::declval<m23>()))>);
    STATIC_CHECK(
        !diagonal_callable<decltype(blis::triangular(std::declval<m22>(),
                                                     blis::uplo::lower))>);
    STATIC_CHECK(!diagonal_callable<v2>);
    STATIC_CHECK(diagonal_of<transposed<m23>>::static_rows == 3);
    STATIC_CHECK(copy_callable<diagonal_of<m23>, diagonal_of<m23>>);
    STATIC_CHECK(copy_callable<diagonal_of<transposed<m32>>, diagonal_of<m23>>);
    STATIC_CHECK(!copy_callable<diagonal_of<m23>, diagonal_of<m32>>);
    STATIC_CHECK(!copy_callable<diagonal_of<m22>, diagonal_of<cm22>>);
    STATIC_CHECK(
        !copy_callable<diagonal_of<m22>, diagonal_of<transposed<m22>>>);
    STATIC_CHECK(!copy_callable<diagonal_of<m22>, m22>);
    STATIC_CHECK(!copy_callable<m22, diagonal_of<m22>>);
    STATIC_CHECK(!copy_callable<diagonal_of<matrix<float>>,
                                diagonal_of<matrix<double>>>);
    STATIC_CHECK(axpy_callable<diagonal_of<transposed<m32>>, diagonal_of<m23>>);
    STATIC_CHECK(!axpy_callable<diagonal_of<m23>, diagonal_of<m32>>);
    STATIC_CHECK(scal_callable<diagonal_of<m23>>);
    STATIC_CHECK(!scal_callable<diagonal_of<cm22>>);
    STATIC_CHECK(!scal_callable<diagonal_of<transposed<m22>>>);
    STATIC_CHECK(set_callable<diagonal_of<m23>>);
    STATIC_CHECK(!set_callable<diagonal_of<cm22>>);
    STATIC_CHECK(add_callable<diagonal_of<transposed<m32>>, diagonal_of<m23>>);
    STATIC_CHECK(!add_callable<diagonal_of<m23>, diagonal_of<m32>>);
    STATIC_CHECK(!add_callable<diagonal_of<m22>, diagonal_of<cm22>>);
    STATIC_CHECK(!add_callable<diagonal_of<m22>, m22>);
    STATIC_CHECK(sub_callable<diagonal_of<transposed<m32>>, diagonal_of<m23>>);
    STATIC_CHECK(!sub_callable<diagonal_of<m22>, diagonal_of<transposed<m22>>>);
    STATIC_CHECK(xpby_callable<diagonal_of<transposed<m32>>, diagonal_of<m23>>);
    STATIC_CHECK(!xpby_callable<diagonal_of<m23>, diagonal_of<m32>>);
    STATIC_CHECK(
        scal_into_callable<diagonal_of<transposed<m32>>, diagonal_of<m23>>);
    STATIC_CHECK(!scal_into_callable<diagonal_of<m22>, diagonal_of<cm22>>);
    STATIC_CHECK(invscal_callable<diagonal_of<m23>>);
    STATIC_CHECK(!invscal_callable<diagonal_of<cm22>>);
    STATIC_CHECK(invert_callable<diagonal_of<m23>>);
    STATIC_CHECK(!invert_callable<diagonal_of<transposed<m22>>>);
    STATIC_CHECK(shift_callable<diagonal_of<m23>>);
    STATIC_CHECK(!shift_callable<diagonal_of<cm22>>);
    // set_imag: complex elements only, and a real alpha.
    using z23 = mdspan<std::complex<double>, extents<std::size_t, 2, 3>>;
    STATIC_CHECK(set_imag_callable<diagonal_of<z23>>);
    STATIC_CHECK(!set_imag_callable<diagonal_of<m23>>);
    STATIC_CHECK(
        !set_imag_callable<diagonal_of<
            mdspan<const std::complex<double>, extents<std::size_t, 2, 3>>>>);
    STATIC_CHECK(!set_imag_callable<diagonal_of<transposed<z23>>>);
    STATIC_CHECK(!set_imag_callable<diagonal_of<z23>, std::complex<double>>);
    // BLIS has no diagonal version of these.
    STATIC_CHECK(!swap_elements_callable<diagonal_of<m22>, diagonal_of<m22>>);
    STATIC_CHECK(!axpby_callable<diagonal_of<m22>, diagonal_of<m22>>);
    STATIC_CHECK(!norm_1_callable<diagonal_of<m22>>);
    // They take a diagonal as a vector: a strided view, conjugated with its
    // matrix, and writable unless the matrix is const or conjugated, even
    // transposed. Only the vectors' sizes are compared, at run time.
    using dvec = decltype(std::declval<diagonal_of<m23>>().vector());
    STATIC_CHECK(std::is_same_v<
                 dvec,
                 mdspan<double, dextents<std::size_t, 1>, layout_stride>>);
    STATIC_CHECK(
        std::is_same_v<decltype(std::declval<diagonal_of<decltype(blis::adjoint(
                                    std::declval<m23>()))>>()
                                    .vector()),
                       blis::vector_ref<dvec, blis::conj::conjugate>>);
    STATIC_CHECK(swap_elements_callable<dvec, dvec>);
    STATIC_CHECK(
        axpby_callable<
            decltype(std::declval<diagonal_of<cm22>>().vector()),
            decltype(std::declval<diagonal_of<transposed<m32>>>().vector())>);
    STATIC_CHECK(
        !axpby_callable<dvec,
                        decltype(std::declval<diagonal_of<cm22>>().vector())>);
    STATIC_CHECK(norm_1_callable<dvec>);
    STATIC_CHECK(abs_sum_callable<
                 decltype(std::declval<diagonal_of<decltype(blis::conjugate(
                              std::declval<m22>()))>>()
                              .vector())>);
    // Only for the standard layouts, whose strides are positive.
    STATIC_CHECK(!vector_callable<diagonal_of<affine<double, 2>>>);
}

TEST_CASE("shapes known only at run time are checked at run time", "[operand]")
{
    // The buffer is a canary: a rejected call must not reach BLIS.
    std::vector<double> buf(12, 7.0);
    const matrix<double> a(buf.data(), 2, 3);
    const matrix<double> c(buf.data(), 2, 2);

    auto contract = [](const auto& r)
    {
        REQUIRE_FALSE(r.has_value());
        CHECK(r.error().source() == famlies::origin::famlies);
        CHECK(r.error().native_code() == 0);
        return r.error();
    };

    const auto gemm = contract(blis::gemm(1.0, a, a, 0.0, c));
    CHECK(gemm.code() == famlies::errc::dimension_mismatch);
    CHECK(std::string(gemm.operation()) == "gemm");
    CHECK(std::string(gemm.subject()) == "cols");
    CHECK(std::ranges::equal(gemm.values(), std::array{3, 2}));
    CHECK(std::format("{}", gemm) == "gemm: cols: dimension_mismatch, 3 != 2");

    const auto gemv = contract(blis::gemv(1.0,
                                          a,
                                          vector<double>(buf.data(), 2),
                                          0.0,
                                          vector<double>(buf.data(), 2)));
    CHECK(gemv.code() == famlies::errc::dimension_mismatch);
    CHECK(std::string(gemv.subject()) == "columns");

    const auto trsm = contract(
        blis::trsm<blis::side::left>(1.0,
                                     blis::triangular(a, blis::uplo::lower),
                                     c));
    CHECK(trsm.code() == famlies::errc::not_square);
    CHECK(std::format("{}", trsm) == "trsm: a: not_square, 2 x 3");

    const auto dot = contract(blis::dot(vector<double>(buf.data(), 2),
                                        vector<double>(buf.data(), 3)));
    CHECK(dot.code() == famlies::errc::dimension_mismatch);

    // Level 1, on vectors, matrices, and diagonals.
    const vector<double> x2(buf.data(), 2);
    const vector<double> x3(buf.data(), 3);
    auto mismatch = [&](const auto& r, const char* op, const char* subject)
    {
        const auto e = contract(r);
        CHECK(e.code() == famlies::errc::dimension_mismatch);
        CHECK(std::string(e.operation()) == op);
        CHECK(std::string(e.subject()) == subject);
        return e;
    };
    const auto copy = mismatch(blis::copy(x2, x3), "copy", "size");
    CHECK(std::ranges::equal(copy.values(), std::array{2, 3}));
    mismatch(blis::axpby(1.0, x3, 0.0, x2), "axpby", "size");
    mismatch(blis::swap_elements(x2, x3), "swap_elements", "size");
    mismatch(blis::add(x2, x3), "add", "size");
    mismatch(blis::sub(x3, x2), "sub", "size");
    mismatch(blis::xpby(x2, 0.0, x3), "xpby", "size");
    mismatch(blis::scal(1.0, x3, x2), "scal", "size");
    mismatch(blis::dot(1.0, x2, x3, 0.0, 0.0), "dot", "size");
    mismatch(blis::add(blis::transpose(a), c), "add", "rows");
    mismatch(blis::sub(a, c), "sub", "cols");
    mismatch(blis::xpby(a, 0.0, c), "xpby", "cols");
    mismatch(blis::scal(1.0, blis::transpose(a), c), "scal", "rows");
    mismatch(blis::add(blis::diagonal(a), blis::diagonal(c)), "add", "cols");
    mismatch(blis::sub(blis::diagonal(blis::transpose(a)), blis::diagonal(c)),
             "sub",
             "rows");
    mismatch(blis::xpby(blis::diagonal(a), 0.0, blis::diagonal(c)),
             "xpby",
             "cols");
    mismatch(blis::scal(1.0, blis::diagonal(a), blis::diagonal(c)),
             "scal",
             "cols");
    mismatch(blis::copy(a, c), "copy", "cols");
    mismatch(blis::axpby(1.0, blis::transpose(a), 0.0, c), "axpby", "rows");
    mismatch(blis::axpby(1.0, a, 0.0, c), "axpby", "cols");
    mismatch(blis::swap_elements(a, c), "swap_elements", "cols");
    mismatch(blis::swap_elements(matrix<double>(buf.data(), 3, 2),
                                 matrix<double>(buf.data(), 2, 2)),
             "swap_elements",
             "rows");
    const auto axpy =
        mismatch(blis::axpy(1.0, blis::transpose(a), c), "axpy", "rows");
    CHECK(std::ranges::equal(axpy.values(), std::array{3, 2}));
    mismatch(blis::copy(blis::diagonal(a), blis::diagonal(c)), "copy", "cols");
    mismatch(
        blis::axpy(1.0, blis::diagonal(blis::transpose(a)), blis::diagonal(c)),
        "axpy",
        "rows");
    // Diagonals of matrices of different shapes may have the same length,
    // but BLIS requires the shapes to match.
    mismatch(blis::copy(blis::diagonal(matrix<double>(buf.data(), 2, 2)),
                        blis::diagonal(matrix<double>(buf.data(), 2, 3))),
             "copy",
             "cols");
    // BLIS reads the offset of the source only.
    auto offset_mismatch =
        [&](const auto& r, const char* op, const char* subject)
    {
        const auto e = contract(r);
        CHECK(e.code() == famlies::errc::offset_mismatch);
        CHECK(std::string(e.operation()) == op);
        CHECK(std::string(e.subject()) == subject);
        return e;
    };
    const auto offset =
        offset_mismatch(blis::copy(blis::diagonal(c, 1), blis::diagonal(c)),
                        "copy",
                        "offset");
    CHECK(std::ranges::equal(offset.values(), std::array{1, 0}));
    CHECK(std::format("{}", offset) == "copy: offset: offset_mismatch, 1 != 0");
    const auto axpy_offset = offset_mismatch(
        blis::axpy(1.0, blis::diagonal(c, -1), blis::diagonal(c, 1)),
        "axpy",
        "offset");
    CHECK(std::ranges::equal(axpy_offset.values(), std::array{-1, 1}));
    offset_mismatch(blis::add(blis::diagonal(c, 1), blis::diagonal(c)),
                    "add",
                    "offset");
    offset_mismatch(blis::sub(blis::diagonal(c), blis::diagonal(c, -1)),
                    "sub",
                    "offset");
    offset_mismatch(blis::xpby(blis::diagonal(c, 1), 0.0, blis::diagonal(c)),
                    "xpby",
                    "offset");
    offset_mismatch(blis::scal(1.0, blis::diagonal(c, -1), blis::diagonal(c)),
                    "scal",
                    "offset");

    // Level 2: square matrices first, then the vectors' sizes.
    auto not_square =
        [&](const auto& r, const char* op, const char* subject = "a")
    {
        const auto e = contract(r);
        CHECK(e.code() == famlies::errc::not_square);
        CHECK(std::string(e.operation()) == op);
        CHECK(std::string(e.subject()) == subject);
        return e;
    };
    const auto lower = blis::uplo::lower;
    const auto symv =
        not_square(blis::symv(1.0, blis::symmetric(a, lower), x3, 0.0, x2),
                   "symv");
    CHECK(std::format("{}", symv) == "symv: a: not_square, 2 x 3");
    not_square(blis::hemv(1.0, blis::hermitian(a, lower), x3, 0.0, x2), "hemv");
    not_square(blis::trmv(1.0, blis::triangular(a, lower), x3), "trmv");
    not_square(blis::syr(1.0, x2, blis::symmetric(a, lower)), "syr");
    not_square(blis::her(1.0, x2, blis::hermitian(a, lower)), "her");
    not_square(blis::syr2(1.0, x2, x2, blis::symmetric(a, lower)), "syr2");
    not_square(blis::her2(1.0, x2, x2, blis::hermitian(a, lower)), "her2");
    mismatch(blis::symv(1.0, blis::symmetric(c, lower), x2, 0.0, x3),
             "symv",
             "rows");
    mismatch(blis::hemv(1.0, blis::hermitian(c, lower), x3, 0.0, x2),
             "hemv",
             "columns");
    mismatch(blis::trmv(1.0, blis::triangular(c, lower), x3), "trmv", "size");
    const auto ger = mismatch(blis::ger(1.0, x3, x3, a), "ger", "rows");
    CHECK(std::ranges::equal(ger.values(), std::array{2, 3}));
    mismatch(blis::ger(1.0, x2, x2, a), "ger", "columns");
    mismatch(blis::syr(1.0, x3, blis::symmetric(c, lower)), "syr", "size");
    mismatch(blis::her(1.0, x3, blis::hermitian(c, lower)), "her", "size");
    mismatch(blis::syr2(1.0, x3, x2, blis::symmetric(c, lower)),
             "syr2",
             "rows");
    mismatch(blis::her2(1.0, x2, x3, blis::hermitian(c, lower)),
             "her2",
             "columns");

    // Level 3: the square operand first, then the shapes.
    using blis::side;
    const auto sym = [&](auto m) { return blis::symmetric(m, lower); };
    const auto her = [&](auto m) { return blis::hermitian(m, lower); };
    const auto tri = [&](auto m) { return blis::triangular(m, lower); };
    const auto part = [&](auto m) { return blis::triangle(m, lower); };
    const auto a_t = blis::transpose(a);
    not_square(blis::trmm<side::left>(1.0, tri(a), c), "trmm");
    not_square(blis::trmm3<side::left>(1.0, tri(a), c, 0.0, c), "trmm3");
    not_square(blis::symm<side::left>(1.0, sym(a), c, 0.0, c), "symm");
    not_square(blis::hemm<side::right>(1.0, her(a), c, 0.0, c), "hemm");
    const auto syrk = not_square(blis::syrk(1.0, a, 0.0, sym(a)), "syrk", "c");
    CHECK(std::format("{}", syrk) == "syrk: c: not_square, 2 x 3");
    not_square(blis::herk(1.0, a, 0.0, her(a)), "herk", "c");
    not_square(blis::syr2k(1.0, a, a, 0.0, sym(a)), "syr2k", "c");
    not_square(blis::her2k(1.0, a, a, 0.0, her(a)), "her2k", "c");
    not_square(blis::gemmt(1.0, a, a_t, 0.0, part(a)), "gemmt", "c");
    mismatch(blis::trmm<side::right>(1.0, tri(c), a), "trmm", "size");
    mismatch(blis::trmm3<side::right>(1.0, tri(c), a, 0.0, a), "trmm3", "size");
    mismatch(blis::trmm3<side::left>(1.0, tri(c), a_t, 0.0, c),
             "trmm3",
             "rows");
    mismatch(blis::trmm3<side::left>(1.0, tri(c), c, 0.0, a), "trmm3", "cols");
    mismatch(blis::symm<side::right>(1.0, sym(c), a, 0.0, a), "symm", "size");
    mismatch(blis::symm<side::left>(1.0, sym(c), a_t, 0.0, c), "symm", "rows");
    mismatch(blis::symm<side::left>(1.0, sym(c), a, 0.0, c), "symm", "cols");
    mismatch(blis::hemm<side::right>(1.0, her(c), a, 0.0, a), "hemm", "size");
    mismatch(blis::hemm<side::left>(1.0, her(c), a_t, 0.0, c), "hemm", "rows");
    mismatch(blis::hemm<side::left>(1.0, her(c), c, 0.0, a), "hemm", "cols");
    const auto syrk_rows =
        mismatch(blis::syrk(1.0, a_t, 0.0, sym(c)), "syrk", "rows");
    CHECK(std::ranges::equal(syrk_rows.values(), std::array{3, 2}));
    mismatch(blis::herk(1.0, a_t, 0.0, her(c)), "herk", "rows");
    mismatch(blis::syr2k(1.0, a_t, a, 0.0, sym(c)), "syr2k", "rows");
    mismatch(blis::syr2k(1.0, a, a_t, 0.0, sym(c)), "syr2k", "cols");
    mismatch(blis::syr2k(1.0, a, c, 0.0, sym(c)), "syr2k", "inner");
    mismatch(blis::her2k(1.0, a_t, a, 0.0, her(c)), "her2k", "rows");
    mismatch(blis::her2k(1.0, a, a_t, 0.0, her(c)), "her2k", "cols");
    mismatch(blis::her2k(1.0, c, a, 0.0, her(c)), "her2k", "inner");
    mismatch(blis::gemmt(1.0, a_t, a, 0.0, part(c)), "gemmt", "rows");
    mismatch(blis::gemmt(1.0, c, a, 0.0, part(c)), "gemmt", "cols");
    mismatch(blis::gemmt(1.0, a, c, 0.0, part(c)), "gemmt", "inner");

    CHECK(std::ranges::all_of(buf, [](double v) { return v == 7.0; }));
}

TEST_CASE("a layout's offset to element (0, 0) is honoured", "[operand]")
{
    STATIC_CHECK(blis::matrix_view<affine<double, 2>>);
    STATIC_CHECK(blis::vector_view<affine<const double, 1>>);

    // Elements not in a view are a sentinel; they must be neither read (a
    // read would change the results) nor written.
    constexpr double sentinel = 1000;

    SECTION("gemm")
    {
        // A is 3 x 2, column-major with a padded leading dimension, from
        // offset 5. C is 3 x 4, row-major with a padded row, from offset 3.
        std::vector<double> abuf(12, sentinel);
        const auto a = make_affine<double, 2>(abuf.data(), {3, 2}, {1, 4}, 5);
        std::vector<double> cbuf(17, sentinel);
        const auto c = make_affine<double, 2>(cbuf.data(), {3, 4}, {5, 1}, 3);
        const auto b = values<double>(8, 2);
        const matrix<const double> bv(b.data(), 2, 4);
        for (std::size_t i = 0; i < 3; ++i)
        {
            for (std::size_t j = 0; j < 2; ++j)
                a[i, j] = value<double>(2 * i + j, 1);
            for (std::size_t j = 0; j < 4; ++j)
                c[i, j] = value<double>(4 * i + j, 3);
        }
        const auto cref = cbuf;

        REQUIRE(blis::gemm(2.0, a, bv, 0.5, c));

        std::vector<bool> in_c(cbuf.size());
        for (std::size_t i = 0; i < 3; ++i)
            for (std::size_t j = 0; j < 4; ++j)
            {
                const auto k = static_cast<std::size_t>(c.mapping()(i, j));
                in_c[k] = true;
                double ab = 0;
                for (std::size_t l = 0; l < 2; ++l) ab += a[i, l] * bv[l, j];
                check_close(c[i, j], 0.5 * cref[k] + 2.0 * ab);
            }
        for (std::size_t k = 0; k < cbuf.size(); ++k)
            if (!in_c[k])
                CHECK(cbuf[k] == sentinel);
    }

    SECTION("level 1")
    {
        // x is every third element from offset 2; y is contiguous from
        // offset 1.
        constexpr std::size_t n = 4;
        std::vector<double> xbuf(2 + 3 * (n - 1) + 1, sentinel);
        const auto x = make_affine<double, 1>(xbuf.data(), {n}, {3}, 2);
        for (std::size_t i = 0; i < n; ++i) x[i] = value<double>(i, 1);
        x[2] = -9; // the largest, but smaller than the sentinel
        std::vector<double> ybuf(n + 2, sentinel);
        const auto y = make_affine<double, 1>(ybuf.data(), {n}, {1}, 1);
        for (std::size_t i = 0; i < n; ++i) y[i] = value<double>(i, 2);
        const auto yref = ybuf;

        const auto xc = affine<const double, 1>(x);
        const auto imax = blis::index_of_max_abs(xc);
        REQUIRE(imax);
        CHECK(*imax == 2);

        const auto norm = blis::norm_f(xc);
        REQUIRE(norm);
        double ss = 0;
        for (std::size_t i = 0; i < n; ++i) ss += x[i] * x[i];
        check_close(*norm, std::sqrt(ss));

        REQUIRE(blis::axpy(3.0, xc, y));
        for (std::size_t i = 0; i < n; ++i)
            check_close(y[i], yref[i + 1] + 3.0 * x[i]);
        CHECK(ybuf.front() == sentinel);
        CHECK(ybuf.back() == sentinel);
    }

    SECTION("level 1 on matrices and diagonals")
    {
        // A is 3 x 2, column-major with a padded leading dimension, from
        // offset 5. B is 2 x 3, row-major with a padded row, from offset 3.
        std::vector<double> abuf(12, sentinel);
        const auto a = make_affine<double, 2>(abuf.data(), {3, 2}, {1, 4}, 5);
        std::vector<double> bbuf(13, sentinel);
        const auto b = make_affine<double, 2>(bbuf.data(), {2, 3}, {5, 1}, 3);
        std::array<double, 6> a0{};
        for (std::size_t i = 0; i < 3; ++i)
            for (std::size_t j = 0; j < 2; ++j)
                a[i, j] = a0[2 * i + j] = value<double>(2 * i + j, 1);
        const auto ac = affine<const double, 2>(a);

        // B := A^T; then diagonal 1 of B, (0, 1) and (1, 2), is doubled, and
        // diagonal -1 of A, (1, 0) and (2, 1), is set to -1.
        REQUIRE(blis::copy(blis::transpose(ac), b));
        REQUIRE(blis::scal(2.0, blis::diagonal(b, 1)));
        REQUIRE(blis::set(-1.0, blis::diagonal(a, -1)));
        for (std::size_t i = 0; i < 2; ++i)
            for (std::size_t j = 0; j < 3; ++j)
                CHECK(b[i, j] == (j == i + 1 ? 2 : 1) * a0[2 * j + i]);
        for (std::size_t i = 0; i < 3; ++i)
            for (std::size_t j = 0; j < 2; ++j)
                CHECK(a[i, j] == (i == j + 1 ? -1 : a0[2 * i + j]));

        // The largest column sum of A is the largest row sum of B.
        double colsum = 0;
        for (std::size_t j = 0; j < 2; ++j)
        {
            double sum = 0;
            for (std::size_t i = 0; i < 3; ++i) sum += std::abs(a[i, j]);
            colsum = std::max(colsum, sum);
        }
        const auto norm = blis::norm_1(ac);
        REQUIRE(norm);
        check_close(*norm, colsum);

        auto outside_untouched = [](const auto& buf, const auto& v)
        {
            std::vector<bool> in(buf.size());
            for (std::ptrdiff_t i = 0; i < v.extent(0); ++i)
                for (std::ptrdiff_t j = 0; j < v.extent(1); ++j)
                    in[static_cast<std::size_t>(v.mapping()(i, j))] = true;
            for (std::size_t k = 0; k < buf.size(); ++k)
                if (!in[k])
                    CHECK(buf[k] == sentinel);
        };
        outside_untouched(abuf, a);
        outside_untouched(bbuf, b);
    }
}

TEST_CASE("strides BLIS cannot use are rejected", "[operand]")
{
    using blis::detail::invalid_stride;
    using famlies::errc;

    // Matrices: rows x cols, row stride, column stride.
    STATIC_CHECK(!invalid_stride("op", "a", 3, 4, 1, 3));  // column-major
    STATIC_CHECK(!invalid_stride("op", "a", 3, 4, 4, 1));  // row-major
    STATIC_CHECK(!invalid_stride("op", "a", 3, 4, 2, 7));  // general
    STATIC_CHECK(!invalid_stride("op", "a", 1, 4, 1, 1));  // one row
    STATIC_CHECK(!invalid_stride("op", "a", 4, 1, 1, 1));  // one column
    STATIC_CHECK(!invalid_stride("op", "a", 0, 4, 0, 0));  // empty
    STATIC_CHECK(!invalid_stride("op", "a", 3, 0, -1, 0)); // empty
    STATIC_CHECK(invalid_stride("op", "a", 3, 4, -1, 3));  // negative
    STATIC_CHECK(invalid_stride("op", "a", 3, 4, 4, -1));  // negative
    STATIC_CHECK(invalid_stride("op", "a", 3, 4, 0, 3));   // zero
    STATIC_CHECK(invalid_stride("op", "a", 1, 1, 1, 0));   // zero
    STATIC_CHECK(invalid_stride("op", "a", 3, 4, 1, 2));   // columns overlap
    STATIC_CHECK(invalid_stride("op", "a", 3, 4, 3, 1));   // rows overlap
    STATIC_CHECK(invalid_stride("op", "a", 2, 2, 1, 1));   // both overlap
    STATIC_CHECK(invalid_stride("op", "a", 1, 4, 5, 3));   // as layout_stride
    // Vectors: size, stride.
    STATIC_CHECK(!invalid_stride("op", "x", 5, 2));
    STATIC_CHECK(!invalid_stride("op", "x", 0, -1));
    STATIC_CHECK(invalid_stride("op", "x", 5, 0));
    STATIC_CHECK(invalid_stride("op", "x", 1, -1));

    constexpr auto e = *invalid_stride("gemm", "c", 2, 2, 1, 1);
    STATIC_CHECK(e.code() == errc::invalid_stride);
    STATIC_CHECK(e.source() == famlies::origin::famlies);
    CHECK(std::format("{}", e) == "gemm: c: invalid_stride, 1, 1");

    // Every operation checks every operand. The buffer is a canary: a
    // rejected call must not reach BLIS.
    std::vector<double> buf(16, 7.0);
    double* p = buf.data();
    const matrix<double> m22(p, 2, 2);
    const vector<double> v2(p, 2);
    const auto reversed = make_affine<double, 2>(p, {2, 2}, {-2, 1}, 2);
    const auto overlapping = make_affine<double, 2>(p, {2, 2}, {1, 1}, 0);
    const auto backwards = make_affine<double, 1>(p, {2}, {-1}, 1);
    const auto repeated = make_affine<double, 1>(p, {2}, {0}, 0);
    const auto lower = [](auto a)
    { return blis::triangular(a, blis::uplo::lower); };

    auto rejects = [](const auto& r, const char* op, const char* subject)
    {
        REQUIRE_FALSE(r.has_value());
        CHECK(r.error().code() == errc::invalid_stride);
        CHECK(r.error().source() == famlies::origin::famlies);
        CHECK(std::string(r.error().operation()) == op);
        CHECK(std::string(r.error().subject()) == subject);
        return r.error();
    };

    const auto gemm =
        rejects(blis::gemm(1.0, reversed, m22, 0.0, m22), "gemm", "a");
    CHECK(std::ranges::equal(gemm.values(), std::array{-2, 1}));
    rejects(blis::gemm(1.0, m22, blis::transpose(overlapping), 0.0, m22),
            "gemm",
            "b");
    rejects(blis::gemm(1.0, m22, m22, 0.0, overlapping), "gemm", "c");
    rejects(blis::gemv(1.0, reversed, v2, 0.0, v2), "gemv", "a");
    rejects(blis::gemv(1.0, m22, repeated, 0.0, v2), "gemv", "x");
    rejects(blis::gemv(1.0, m22, v2, 0.0, backwards), "gemv", "y");
    rejects(blis::trsv(1.0, lower(overlapping), v2), "trsv", "a");
    rejects(blis::trsv(1.0, lower(m22), repeated), "trsv", "x");
    const auto sym = [](auto a)
    { return blis::symmetric(a, blis::uplo::lower); };
    const auto her = [](auto a)
    { return blis::hermitian(a, blis::uplo::upper); };
    rejects(blis::symv(1.0, sym(reversed), v2, 0.0, v2), "symv", "a");
    rejects(blis::symv(1.0, sym(m22), repeated, 0.0, v2), "symv", "x");
    rejects(blis::symv(1.0, sym(m22), v2, 0.0, backwards), "symv", "y");
    rejects(blis::hemv(1.0, her(overlapping), v2, 0.0, v2), "hemv", "a");
    rejects(blis::hemv(1.0, her(m22), backwards, 0.0, v2), "hemv", "x");
    rejects(blis::hemv(1.0, her(m22), v2, 0.0, repeated), "hemv", "y");
    rejects(blis::trmv(1.0, lower(reversed), v2), "trmv", "a");
    rejects(blis::trmv(1.0, lower(m22), backwards), "trmv", "x");
    rejects(blis::ger(1.0, repeated, v2, m22), "ger", "x");
    rejects(blis::ger(1.0, v2, backwards, m22), "ger", "y");
    rejects(blis::ger(1.0, v2, v2, overlapping), "ger", "a");
    rejects(blis::syr(1.0, backwards, sym(m22)), "syr", "x");
    rejects(blis::syr(1.0, v2, sym(overlapping)), "syr", "a");
    rejects(blis::her(1.0, repeated, her(m22)), "her", "x");
    rejects(blis::her(1.0, v2, her(reversed)), "her", "a");
    rejects(blis::syr2(1.0, repeated, v2, sym(m22)), "syr2", "x");
    rejects(blis::syr2(1.0, v2, backwards, sym(m22)), "syr2", "y");
    rejects(blis::syr2(1.0, v2, v2, sym(reversed)), "syr2", "a");
    rejects(blis::her2(1.0, backwards, v2, her(m22)), "her2", "x");
    rejects(blis::her2(1.0, v2, repeated, her(m22)), "her2", "y");
    rejects(blis::her2(1.0, v2, v2, her(overlapping)), "her2", "a");
    rejects(blis::trsm<blis::side::left>(1.0, lower(reversed), m22),
            "trsm",
            "a");
    rejects(blis::trsm<blis::side::right>(1.0, lower(m22), overlapping),
            "trsm",
            "b");
    using blis::side;
    rejects(blis::trmm<side::left>(1.0, lower(overlapping), m22), "trmm", "a");
    rejects(blis::trmm<side::right>(1.0, lower(m22), reversed), "trmm", "b");
    rejects(blis::trmm3<side::left>(1.0, lower(reversed), m22, 0.0, m22),
            "trmm3",
            "a");
    rejects(blis::trmm3<side::right>(1.0,
                                     lower(m22),
                                     blis::transpose(overlapping),
                                     0.0,
                                     m22),
            "trmm3",
            "b");
    rejects(blis::trmm3<side::left>(1.0, lower(m22), m22, 0.0, reversed),
            "trmm3",
            "c");
    rejects(blis::symm<side::left>(1.0, sym(overlapping), m22, 0.0, m22),
            "symm",
            "a");
    rejects(blis::symm<side::right>(1.0, sym(m22), reversed, 0.0, m22),
            "symm",
            "b");
    rejects(blis::symm<side::left>(1.0, sym(m22), m22, 0.0, overlapping),
            "symm",
            "c");
    rejects(blis::hemm<side::right>(1.0, her(reversed), m22, 0.0, m22),
            "hemm",
            "a");
    rejects(blis::hemm<side::left>(1.0, her(m22), overlapping, 0.0, m22),
            "hemm",
            "b");
    rejects(blis::hemm<side::left>(1.0, her(m22), m22, 0.0, reversed),
            "hemm",
            "c");
    rejects(blis::syrk(1.0, blis::adjoint(reversed), 0.0, sym(m22)),
            "syrk",
            "a");
    rejects(blis::syrk(1.0, m22, 0.0, sym(overlapping)), "syrk", "c");
    rejects(blis::herk(1.0, overlapping, 0.0, her(m22)), "herk", "a");
    rejects(blis::herk(1.0, m22, 0.0, her(reversed)), "herk", "c");
    rejects(blis::syr2k(1.0, reversed, m22, 0.0, sym(m22)), "syr2k", "a");
    rejects(blis::syr2k(1.0, m22, overlapping, 0.0, sym(m22)), "syr2k", "b");
    rejects(blis::syr2k(1.0, m22, m22, 0.0, sym(reversed)), "syr2k", "c");
    rejects(blis::her2k(1.0, overlapping, m22, 0.0, her(m22)), "her2k", "a");
    rejects(blis::her2k(1.0, m22, reversed, 0.0, her(m22)), "her2k", "b");
    rejects(blis::her2k(1.0, m22, m22, 0.0, her(overlapping)), "her2k", "c");
    const auto part = [](auto a)
    { return blis::triangle(a, blis::uplo::upper); };
    rejects(blis::gemmt(1.0, reversed, m22, 0.0, part(m22)), "gemmt", "a");
    rejects(blis::gemmt(1.0, m22, blis::transpose(overlapping), 0.0, part(m22)),
            "gemmt",
            "b");
    rejects(blis::gemmt(1.0, m22, m22, 0.0, part(reversed)), "gemmt", "c");
    const auto axpy = rejects(blis::axpy(1.0, backwards, v2), "axpy", "x");
    CHECK(std::ranges::equal(axpy.values(), std::array{-1}));
    rejects(blis::axpy(1.0, v2, repeated), "axpy", "y");
    rejects(blis::dot(blis::conjugate(repeated), v2), "dot", "x");
    rejects(blis::dot(v2, backwards), "dot", "y");
    rejects(blis::norm_f(repeated), "norm_f", "x");
    rejects(blis::index_of_max_abs(backwards), "index_of_max_abs", "x");

    const auto diag = [](auto a) { return blis::diagonal(a); };
    rejects(blis::axpy(1.0, reversed, m22), "axpy", "a");
    rejects(blis::axpy(1.0, m22, overlapping), "axpy", "b");
    rejects(blis::axpy(1.0, diag(blis::transpose(reversed)), diag(m22)),
            "axpy",
            "a");
    rejects(blis::axpy(1.0, diag(m22), diag(overlapping)), "axpy", "b");
    rejects(blis::axpby(1.0, blis::conjugate(backwards), 0.0, v2),
            "axpby",
            "x");
    rejects(blis::axpby(1.0, v2, 0.0, repeated), "axpby", "y");
    rejects(blis::copy(repeated, v2), "copy", "x");
    rejects(blis::copy(v2, backwards), "copy", "y");
    const auto copy =
        rejects(blis::copy(blis::adjoint(overlapping), m22), "copy", "a");
    CHECK(std::ranges::equal(copy.values(), std::array{1, 1}));
    rejects(blis::copy(lower(m22), reversed), "copy", "b");
    rejects(blis::copy(diag(reversed), diag(m22)), "copy", "a");
    rejects(blis::copy(diag(m22), diag(overlapping)), "copy", "b");
    rejects(blis::scal(1.0, backwards), "scal", "x");
    rejects(blis::scal(1.0, reversed), "scal", "a");
    rejects(blis::scal(1.0, diag(overlapping)), "scal", "a");
    rejects(blis::set(1.0, repeated), "set", "x");
    rejects(blis::set(1.0, overlapping), "set", "a");
    rejects(blis::set(1.0, diag(reversed)), "set", "a");
    rejects(blis::swap_elements(backwards, v2), "swap_elements", "x");
    rejects(blis::swap_elements(v2, repeated), "swap_elements", "y");
    rejects(blis::swap_elements(overlapping, m22), "swap_elements", "a");
    rejects(blis::swap_elements(m22, reversed), "swap_elements", "b");
    rejects(blis::axpby(1.0, blis::adjoint(reversed), 0.0, m22), "axpby", "a");
    rejects(blis::axpby(1.0, m22, 0.0, overlapping), "axpby", "b");
    rejects(blis::norm_f(blis::transpose(reversed)), "norm_f", "a");
    rejects(blis::norm_1(repeated), "norm_1", "x");
    rejects(blis::norm_1(lower(overlapping)), "norm_1", "a");
    rejects(blis::norm_inf(backwards), "norm_inf", "x");
    rejects(blis::norm_inf(blis::transpose(reversed)), "norm_inf", "a");
    rejects(blis::abs_sum(repeated), "abs_sum", "x");
    rejects(blis::abs_sum(blis::transpose(overlapping)), "abs_sum", "a");

    rejects(blis::add(blis::conjugate(backwards), v2), "add", "x");
    rejects(blis::add(v2, repeated), "add", "y");
    rejects(blis::add(blis::transpose(reversed), m22), "add", "a");
    rejects(blis::add(lower(m22), overlapping), "add", "b");
    rejects(blis::add(diag(reversed), diag(m22)), "add", "a");
    rejects(blis::add(diag(m22), diag(overlapping)), "add", "b");
    rejects(blis::sub(repeated, v2), "sub", "x");
    rejects(blis::sub(v2, backwards), "sub", "y");
    rejects(blis::sub(overlapping, m22), "sub", "a");
    rejects(blis::sub(m22, reversed), "sub", "b");
    rejects(blis::sub(diag(blis::adjoint(overlapping)), diag(m22)), "sub", "a");
    rejects(blis::sub(diag(m22), diag(reversed)), "sub", "b");
    rejects(blis::xpby(backwards, 0.0, v2), "xpby", "x");
    rejects(blis::xpby(v2, 0.0, repeated), "xpby", "y");
    rejects(blis::xpby(lower(reversed), 0.0, m22), "xpby", "a");
    rejects(blis::xpby(m22, 0.0, overlapping), "xpby", "b");
    rejects(blis::xpby(diag(overlapping), 0.0, diag(m22)), "xpby", "a");
    rejects(blis::xpby(diag(m22), 0.0, diag(reversed)), "xpby", "b");
    rejects(blis::scal(1.0, repeated, v2), "scal", "x");
    rejects(blis::scal(1.0, v2, backwards), "scal", "y");
    rejects(blis::scal(1.0, blis::transpose(lower(overlapping)), m22),
            "scal",
            "a");
    rejects(blis::scal(1.0, m22, reversed), "scal", "b");
    rejects(blis::scal(1.0, diag(reversed), diag(m22)), "scal", "a");
    rejects(blis::scal(1.0, diag(m22), diag(overlapping)), "scal", "b");
    rejects(blis::invscal(2.0, backwards), "invscal", "x");
    rejects(blis::invscal(2.0, overlapping), "invscal", "a");
    rejects(blis::invscal(2.0, diag(reversed)), "invscal", "a");
    rejects(blis::invert(repeated), "invert", "x");
    rejects(blis::invert(diag(overlapping)), "invert", "a");
    rejects(blis::invert(reversed), "invert", "a");
    rejects(blis::shift(1.0, diag(reversed)), "shift", "a");
    rejects(blis::dot(1.0, repeated, v2, 0.0, 0.0), "dot", "x");
    rejects(blis::dot(1.0, v2, blis::conjugate(backwards), 0.0, 0.0),
            "dot",
            "y");
    {
        std::vector<std::complex<double>> zbuf(4, {7.0, 7.0});
        const auto zbuf0 = zbuf;
        rejects(blis::set_imag(
                    1.0,
                    diag(make_affine<std::complex<double>, 2>(zbuf.data(),
                                                              {2, 2},
                                                              {-2, 1},
                                                              2))),
                "set_imag",
                "a");
        CHECK(zbuf == zbuf0);
    }

    CHECK(std::ranges::all_of(buf, [](double v) { return v == 7.0; }));

#if defined(_LIBCPP_HARDENING_MODE) \
    && _LIBCPP_HARDENING_MODE       \
    == _LIBCPP_HARDENING_MODE_NONE
    // std::layout_stride requires positive strides, but without hardening
    // libc++ does not check. With an unsigned index type, -1 arrives as
    // SIZE_MAX and must still read as negative.
    SECTION("layout_stride with a negative stride")
    {
        using V = mdspan<double, dextents<std::size_t, 1>, layout_stride>;
        const V x(p + 1,
                  layout_stride::mapping<dextents<std::size_t, 1>>(
                      dextents<std::size_t, 1>(2),
                      std::array{static_cast<std::size_t>(-1)}));
        const auto r = rejects(blis::norm_f(x), "norm_f", "x");
        CHECK(std::ranges::equal(r.values(), std::array{-1}));
    }
#endif
}

TEST_CASE("operands with elements but no data are rejected", "[operand]")
{
    using blis::detail::invalid_operand;
    using blis::detail::null_buffer;
    using famlies::errc;

    std::array<double, 4> buf{1, 2, 3, 4};
    const auto buf0 = buf;
    const matrix<double> a(buf.data(), 2, 2);
    const vector<double> x(buf.data(), 2);
    const matrix<double> null_a(nullptr, 2, 2);
    const vector<double> null_x(nullptr, 2);

    CHECK_FALSE(null_buffer("op", "a", a));
    CHECK_FALSE(null_buffer("op", "x", x));
    CHECK_FALSE(null_buffer("op", "a", matrix<double>(nullptr, 2, 0)));
    CHECK_FALSE(null_buffer("op", "x", vector<double>{}));
    const auto e = null_buffer("gemm", "c", null_a);
    REQUIRE(e);
    CHECK(e->code() == errc::null_buffer);
    CHECK(e->values().empty());
    CHECK(std::format("{}", *e) == "gemm: c: null_buffer");
    REQUIRE(null_buffer("op", "x", null_x));

    // Strides are checked first.
    const auto null_overlapping =
        make_affine<double, 2>(nullptr, {2, 2}, {1, 1}, 0);
    REQUIRE(invalid_operand("op", "a", null_overlapping));
    CHECK(invalid_operand("op", "a", null_overlapping)->code()
          == errc::invalid_stride);
    CHECK(invalid_operand("op", "a", null_a)->code() == errc::null_buffer);
    CHECK_FALSE(invalid_operand("op", "a", a));

    // Every operation checks every operand through invalid_operand (see the
    // stride test above), so a few operations cover each path.
    auto rejects = [](const auto& r, const char* op, const char* subject)
    {
        REQUIRE_FALSE(r.has_value());
        CHECK(r.error().code() == errc::null_buffer);
        CHECK(r.error().source() == famlies::origin::famlies);
        CHECK(std::string(r.error().operation()) == op);
        CHECK(std::string(r.error().subject()) == subject);
    };
    using blis::side;
    using blis::uplo;
    rejects(blis::gemm(1.0, null_a, a, 0.0, a), "gemm", "a");
    rejects(blis::gemm(1.0, a, blis::transpose(null_a), 0.0, a), "gemm", "b");
    rejects(blis::gemm(1.0, a, a, 0.0, null_a), "gemm", "c");
    rejects(
        blis::trsm<side::left>(1.0, blis::triangular(null_a, uplo::lower), a),
        "trsm",
        "a");
    rejects(blis::gemv(1.0, a, null_x, 0.0, x), "gemv", "x");
    rejects(blis::ger(1.0, x, x, null_a), "ger", "a");
    rejects(blis::dot(x, blis::conjugate(null_x)), "dot", "y");
    rejects(blis::norm_f(null_a), "norm_f", "a");
    rejects(blis::set(1.0, blis::diagonal(null_a)), "set", "a");
    // Matrix forms BLIS has only on vectors.
    rejects(blis::axpby(1.0, null_a, 2.0, a), "axpby", "a");
    rejects(blis::abs_sum(null_a), "abs_sum", "a");
    CHECK(buf == buf0);

    // Without elements, a null data handle is allowed: C := 0.5 C.
    REQUIRE(blis::gemm(1.0,
                       matrix<double>(nullptr, 2, 0),
                       matrix<double>(nullptr, 0, 2),
                       0.5,
                       a));
    CHECK(buf == std::array<double, 4>{0.5, 1, 1.5, 2});
}

TEST_CASE("operands without elements may have any strides", "[operand]")
{
    // C := 0.5 C, from a 2 x 0 times 0 x 2 product with zero strides.
    std::array<double, 4> cbuf{1, 2, 3, 4};
    double unused = 0;
    const auto a = make_affine<double, 2>(&unused, {2, 0}, {0, 0}, 0);
    const auto b = make_affine<double, 2>(&unused, {0, 2}, {0, 0}, 0);
    REQUIRE(blis::gemm(1.0, a, b, 0.5, matrix<double>(cbuf.data(), 2, 2)));
    CHECK(cbuf == std::array<double, 4>{0.5, 1, 1.5, 2});

    // layout_right gives an m x 0 matrix a row stride of 0.
    REQUIRE(blis::gemv(1.0,
                       matrix<double>(cbuf.data(), 2, 0),
                       vector<double>(cbuf.data(), 0),
                       2.0,
                       vector<double>(cbuf.data(), 2)));
    CHECK(cbuf == std::array<double, 4>{1, 2, 1.5, 2});

    // The operations BLIS has on vectors only do nothing, and sum to 0.
    const auto empty = make_affine<double, 2>(&unused, {0, 2}, {0, -1}, 0);
    REQUIRE(blis::axpby(1.0, empty, 2.0, empty));
    REQUIRE(blis::swap_elements(empty, empty));
    REQUIRE(blis::invert(empty));
    const auto sum = blis::abs_sum(empty);
    REQUIRE(sum);
    CHECK(*sum == 0.0);
    CHECK(unused == 0.0);
}
