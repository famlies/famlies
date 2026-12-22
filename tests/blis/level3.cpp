#include <famlies/blis.hpp>

#include "blis/testing.hpp"

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <array>
#include <cstddef>
#include <mdspan>
#include <type_traits>
#include <vector>

using namespace famlies::testing;

TEST_CASE("gemm: the BLIS smoke test, through the C++ interface", "[level3]")
{
    // Row-major 2x2: A = [1 2; 3 4], B = [5 6; 7 8], C = A*B = [19 22; 43 50].
    const std::array<double, 4> a{1, 2, 3, 4};
    const std::array<double, 4> b{5, 6, 7, 8};
    std::array<double, 4> c{};

    using fixed = mdspan<double, extents<std::size_t, 2, 2>>;
    using cfixed = mdspan<const double, extents<std::size_t, 2, 2>>;
    REQUIRE(blis::gemm(1.0,
                       cfixed(a.data()),
                       cfixed(b.data()),
                       0.0,
                       fixed(c.data())));

    CHECK(c == std::array<double, 4>{19, 22, 43, 50});
}

TEMPLATE_TEST_CASE("gemm", "[level3]", float, double, cfloat, cdouble)
{
    using T = TestType;
    using blis::trans;
    constexpr std::size_t m = 5;
    constexpr std::size_t n = 4;
    constexpr std::size_t k = 3;
    const T alpha = value<T>(2, 7);
    const T beta = value<T>(5, 8);

    const auto abuf = values<T>(m * k, 1);
    const auto bbuf = values<T>(k * n, 2);
    // c is the top-left m x n block of a column-major (m + 2) x n matrix.
    auto cbuf = values<T>((m + 2) * n, 3);
    const auto c0buf = cbuf;
    const layout_stride::mapping<dextents<std::size_t, 2>> block(
        dextents<std::size_t, 2>(m, n),
        std::array<std::size_t, 2>{1, m + 2});
    const mdspan<T, dextents<std::size_t, 2>, layout_stride> c(cbuf.data(),
                                                               block);
    const mdspan<const T, dextents<std::size_t, 2>, layout_stride> c0(
        c0buf.data(),
        block);

    auto check = [&](auto a, trans ta, auto b, trans tb)
    {
        for (std::size_t i = 0; i < m; ++i)
        {
            for (std::size_t j = 0; j < n; ++j)
            {
                T ab{};
                for (std::size_t p = 0; p < k; ++p)
                    ab += at(a, ta, i, p) * at(b, tb, p, j);
                check_close(c[i, j], beta * c0[i, j] + alpha * ab);
            }
        }
        // The rows below the block are untouched.
        for (std::size_t j = 0; j < n; ++j)
        {
            CHECK(cbuf[j * (m + 2) + m] == c0buf[j * (m + 2) + m]);
            CHECK(cbuf[j * (m + 2) + m + 1] == c0buf[j * (m + 2) + m + 1]);
        }
    };

    SECTION("as stored, row-major")
    {
        const matrix<const T> a(abuf.data(), m, k);
        const matrix<const T> b(bbuf.data(), k, n);
        REQUIRE(blis::gemm(alpha, a, b, beta, c));
        check(a, trans::none, b, trans::none);
    }

    SECTION("transposed and conjugated")
    {
        const cmatrix<const T> a(abuf.data(), k, m);
        const matrix<const T> b(bbuf.data(), n, k);
        REQUIRE(blis::gemm(alpha,
                           blis::adjoint(a),
                           blis::conjugate(blis::transpose(b)),
                           beta,
                           c));
        check(a, trans::conj_transpose, b, trans::conj_transpose);
    }

    SECTION("conjugated only")
    {
        const matrix<const T> a(abuf.data(), m, k);
        const cmatrix<const T> b(bbuf.data(), k, n);
        REQUIRE(blis::gemm(alpha, blis::conjugate(a), b, beta, c));
        check(a, trans::conjugate, b, trans::none);
    }
}

TEMPLATE_TEST_CASE("trsm", "[level3]", double, cdouble)
{
    using T = TestType;
    using blis::side;
    using blis::trans;
    constexpr std::size_t n = 4;
    constexpr std::size_t r = 3;
    const auto uplo = GENERATE(blis::uplo::lower, blis::uplo::upper);
    const auto diag = GENERATE(blis::diag::non_unit, blis::diag::unit);
    const auto t =
        GENERATE(trans::none, trans::transpose, trans::conj_transpose);

    auto abuf = values<T>(n * n, 1);
    const cmatrix<T> a(abuf.data(), n, n);
    for (std::size_t i = 0; i < n; ++i) a[i, i] += T(8);
    const T alpha = value<T>(4, 2);

    // op(a)[i, j], as BLIS reads the triangle.
    auto opa = [&](std::size_t i, std::size_t j)
    {
        const std::size_t si = blis::is_transposed(t) ? j : i;
        const std::size_t sj = blis::is_transposed(t) ? i : j;
        if (si == sj && diag == blis::diag::unit)
            return T(1);
        const bool in = uplo == blis::uplo::lower ? sj <= si : sj >= si;
        return in ? at(a, t, i, j) : T{};
    };

    const auto tri = blis::triangular(a, uplo, diag);
    auto solve = [&]<side S>(auto b)
    {
        switch (t)
        {
            case trans::none: return blis::trsm<S>(alpha, tri, b);
            case trans::transpose:
                return blis::trsm<S>(alpha, blis::transpose(tri), b);
            default: return blis::trsm<S>(alpha, blis::adjoint(tri), b);
        }
    };

    SECTION("left")
    {
        auto x = values<T>(n * r, 2);
        const auto b = x;
        REQUIRE(
            solve.template operator()<side::left>(matrix<T>(x.data(), n, r)));
        const matrix<const T> xv(x.data(), n, r);
        const matrix<const T> bv(b.data(), n, r);
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < r; ++j)
            {
                T ax{};
                for (std::size_t p = 0; p < n; ++p) ax += opa(i, p) * xv[p, j];
                check_close(ax, alpha * bv[i, j]);
            }
    }

    SECTION("right")
    {
        auto x = values<T>(r * n, 2);
        const auto b = x;
        REQUIRE(
            solve.template operator()<side::right>(matrix<T>(x.data(), r, n)));
        const matrix<const T> xv(x.data(), r, n);
        const matrix<const T> bv(b.data(), r, n);
        for (std::size_t i = 0; i < r; ++i)
            for (std::size_t j = 0; j < n; ++j)
            {
                T xa{};
                for (std::size_t p = 0; p < n; ++p) xa += xv[i, p] * opa(p, j);
                check_close(xa, alpha * bv[i, j]);
            }
    }
}

namespace
{

/// The triangular matrix whose triangle t is stored in a, with diagonal d,
/// as BLIS reads it, applied as op says: element (i, j).
template <class M>
auto triangular_at(M a,
                   blis::uplo t,
                   blis::diag d,
                   blis::trans op,
                   std::size_t i,
                   std::size_t j)
{
    using T = std::remove_const_t<typename M::element_type>;
    const std::size_t si = blis::is_transposed(op) ? j : i;
    const std::size_t sj = blis::is_transposed(op) ? i : j;
    if (si == sj && d == blis::diag::unit)
        return T(1);
    return in_triangle(t, si, sj) ? at(a, op, i, j) : T{};
}

/// `f` applied to `a` as `t` says.
template <class A, class F> auto with_trans(A a, blis::trans t, F f)
{
    switch (t)
    {
        case blis::trans::none:      return f(a);
        case blis::trans::transpose: return f(blis::transpose(a));
        case blis::trans::conjugate: return f(blis::conjugate(a));
        default:                     return f(blis::adjoint(a));
    }
}

} // namespace

TEMPLATE_TEST_CASE("trmm and trmm3", "[level3]", float, double, cfloat, cdouble)
{
    using T = TestType;
    using blis::side;
    using blis::trans;
    constexpr std::size_t n = 11; // the order of A
    constexpr std::size_t r = 6;  // the other dimension of B and C
    const auto uplo = GENERATE(blis::uplo::lower, blis::uplo::upper);
    const auto diag = GENERATE(blis::diag::non_unit, blis::diag::unit);
    const auto t = GENERATE(trans::none,
                            trans::transpose,
                            trans::conjugate,
                            trans::conj_transpose);
    const bool by_columns = GENERATE(false, true);

    // The unreferenced triangle, and the diagonal when it is unit, hold
    // garbage.
    const auto abuf = values<T>(n * n, 1);
    const cmatrix<const T> a(abuf.data(), n, n);
    const auto tri = blis::triangular(a, uplo, diag);
    const T alpha = value<T>(4, 2);
    const T beta = value<T>(5, 8);
    auto opa = [&](std::size_t i, std::size_t j)
    { return triangular_at(a, uplo, diag, t, i, j); };

    SECTION("trmm, left")
    {
        auto bbuf = values<T>(n * r, 2);
        const auto b0buf = bbuf;
        const auto b = strided(bbuf.data(), n, r, by_columns);
        const auto b0 = strided(b0buf.data(), n, r, by_columns);
        REQUIRE(with_trans(tri,
                           t,
                           [&](auto op)
                           { return blis::trmm<side::left>(alpha, op, b); }));
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < r; ++j)
            {
                T ab{};
                for (std::size_t p = 0; p < n; ++p) ab += opa(i, p) * b0[p, j];
                check_close(b[i, j], alpha * ab);
            }
    }

    SECTION("trmm, right")
    {
        auto bbuf = values<T>(r * n, 2);
        const auto b0buf = bbuf;
        const auto b = strided(bbuf.data(), r, n, by_columns);
        const auto b0 = strided(b0buf.data(), r, n, by_columns);
        REQUIRE(with_trans(tri,
                           t,
                           [&](auto op)
                           { return blis::trmm<side::right>(alpha, op, b); }));
        for (std::size_t i = 0; i < r; ++i)
            for (std::size_t j = 0; j < n; ++j)
            {
                T ba{};
                for (std::size_t p = 0; p < n; ++p) ba += b0[i, p] * opa(p, j);
                check_close(b[i, j], alpha * ba);
            }
    }

    SECTION("trmm3, left, B transposed")
    {
        // B is stored r x n and applied as its transpose.
        const auto bbuf = values<T>(r * n, 2);
        const matrix<const T> b(bbuf.data(), r, n);
        auto cbuf = values<T>(n * r, 3);
        const auto c0buf = cbuf;
        const auto c = strided(cbuf.data(), n, r, by_columns);
        const auto c0 = strided(c0buf.data(), n, r, by_columns);
        REQUIRE(with_trans(tri,
                           t,
                           [&](auto op)
                           {
                               return blis::trmm3<side::left>(
                                   alpha,
                                   op,
                                   blis::transpose(b),
                                   beta,
                                   c);
                           }));
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < r; ++j)
            {
                T ab{};
                for (std::size_t p = 0; p < n; ++p)
                    ab += opa(i, p) * at(b, trans::transpose, p, j);
                check_close(c[i, j], beta * c0[i, j] + alpha * ab);
            }
    }

    SECTION("trmm3, right, B conjugate-transposed")
    {
        // B is stored n x r and applied as its adjoint.
        const auto bbuf = values<T>(n * r, 2);
        const matrix<const T> b(bbuf.data(), n, r);
        auto cbuf = values<T>(r * n, 3);
        const auto c0buf = cbuf;
        const auto c = strided(cbuf.data(), r, n, by_columns);
        const auto c0 = strided(c0buf.data(), r, n, by_columns);
        REQUIRE(with_trans(tri,
                           t,
                           [&](auto op)
                           {
                               return blis::trmm3<side::right>(alpha,
                                                               op,
                                                               blis::adjoint(b),
                                                               beta,
                                                               c);
                           }));
        for (std::size_t i = 0; i < r; ++i)
            for (std::size_t j = 0; j < n; ++j)
            {
                T ba{};
                for (std::size_t p = 0; p < n; ++p)
                    ba += at(b, trans::conj_transpose, i, p) * opa(p, j);
                check_close(c[i, j], beta * c0[i, j] + alpha * ba);
            }
    }
}

TEMPLATE_TEST_CASE("symm and hemm", "[level3]", float, double, cfloat, cdouble)
{
    using T = TestType;
    using blis::side;
    using blis::trans;
    constexpr std::size_t n = 11; // the order of A
    constexpr std::size_t r = 6;  // the other dimension of B and C
    const auto uplo = GENERATE(blis::uplo::lower, blis::uplo::upper);
    const bool herm = GENERATE(false, true);
    const bool conj_a = GENERATE(false, true);
    const bool by_columns = GENERATE(false, true);

    // The unreferenced triangle holds garbage, and the diagonal imaginary
    // parts a Hermitian matrix must ignore.
    const auto abuf = values<T>(n * n, 1);
    const matrix<const T> a(abuf.data(), n, n);
    const T alpha = value<T>(1, 5);
    const T beta = value<T>(2, 6);
    auto opa = [&](std::size_t i, std::size_t j)
    {
        const T v = structured_at(a, uplo, herm, i, j);
        return conj_a ? conj_if_complex(v) : v;
    };

    // `a` as the operation reads it, passed to symm or hemm.
    auto multiply = [&]<side S>(auto b, auto c)
    {
        auto call = [&]<class Op>(Op op)
        {
            if constexpr (Op::structure_kind == blis::structure::hermitian)
                return blis::hemm<S>(alpha, op, b, beta, c);
            else
                return blis::symm<S>(alpha, op, b, beta, c);
        };
        if (herm)
            return conj_a ? call(blis::conjugate(blis::hermitian(a, uplo)))
                          : call(blis::hermitian(a, uplo));
        return conj_a ? call(blis::conjugate(blis::symmetric(a, uplo)))
                      : call(blis::symmetric(a, uplo));
    };

    SECTION("left")
    {
        const auto bbuf = values<T>(n * r, 2);
        const cmatrix<const T> b(bbuf.data(), n, r);
        auto cbuf = values<T>(n * r, 3);
        const auto c0buf = cbuf;
        const auto c = strided(cbuf.data(), n, r, by_columns);
        const auto c0 = strided(c0buf.data(), n, r, by_columns);
        REQUIRE(multiply.template operator()<side::left>(b, c));
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < r; ++j)
            {
                T ab{};
                for (std::size_t p = 0; p < n; ++p) ab += opa(i, p) * b[p, j];
                check_close(c[i, j], beta * c0[i, j] + alpha * ab);
            }
    }

    SECTION("right, B conjugate-transposed")
    {
        // B is stored n x r and applied as its adjoint.
        const auto bbuf = values<T>(n * r, 2);
        const matrix<const T> b(bbuf.data(), n, r);
        auto cbuf = values<T>(r * n, 3);
        const auto c0buf = cbuf;
        const auto c = strided(cbuf.data(), r, n, by_columns);
        const auto c0 = strided(c0buf.data(), r, n, by_columns);
        REQUIRE(multiply.template operator()<side::right>(blis::adjoint(b), c));
        for (std::size_t i = 0; i < r; ++i)
            for (std::size_t j = 0; j < n; ++j)
            {
                T ba{};
                for (std::size_t p = 0; p < n; ++p)
                    ba += at(b, trans::conj_transpose, i, p) * opa(p, j);
                check_close(c[i, j], beta * c0[i, j] + alpha * ba);
            }
    }
}

TEMPLATE_TEST_CASE("syrk and herk", "[level3]", float, double, cfloat, cdouble)
{
    using T = TestType;
    using blis::trans;
    constexpr std::size_t n = 12; // the order of C
    constexpr std::size_t k = 5;
    const auto uplo = GENERATE(blis::uplo::lower, blis::uplo::upper);
    const auto t = GENERATE(trans::none,
                            trans::transpose,
                            trans::conjugate,
                            trans::conj_transpose);
    const bool by_columns = GENERATE(false, true);

    // op(a) is n x k.
    const std::size_t am = blis::is_transposed(t) ? k : n;
    const std::size_t an = blis::is_transposed(t) ? n : k;
    const auto abuf = values<T>(n * k, 1);
    const cmatrix<const T> a(abuf.data(), am, an);
    // c's diagonal has imaginary parts, which herk must drop.
    auto cbuf = values<T>(n * n, 3);
    const auto c0buf = cbuf;
    const auto c = strided(cbuf.data(), n, n, by_columns);
    const auto c0 = strided(c0buf.data(), n, n, by_columns);

    // Only the stored triangle changes.
    auto check = [&](auto expected)
    {
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j)
                check_close(c[i, j],
                            in_triangle(uplo, i, j) ? expected(i, j)
                                                    : c0[i, j]);
    };

    SECTION("syrk")
    {
        const T alpha = value<T>(2, 5);
        const T beta = value<T>(2, 6);
        REQUIRE(with_trans(
            a,
            t,
            [&](auto op)
            { return blis::syrk(alpha, op, beta, blis::symmetric(c, uplo)); }));
        check(
            [&](std::size_t i, std::size_t j)
            {
                T aa{};
                for (std::size_t p = 0; p < k; ++p)
                    aa += at(a, t, i, p) * at(a, t, j, p);
                return beta * c0[i, j] + alpha * aa;
            });
    }

    SECTION("herk")
    {
        // Real alpha and beta.
        const blis::real_t<T> alpha = 1.5;
        const blis::real_t<T> beta = -0.75;
        REQUIRE(with_trans(
            a,
            t,
            [&](auto op)
            { return blis::herk(alpha, op, beta, blis::hermitian(c, uplo)); }));
        check(
            [&](std::size_t i, std::size_t j)
            {
                T aa{};
                for (std::size_t p = 0; p < k; ++p)
                    aa += at(a, t, i, p) * conj_if_complex(at(a, t, j, p));
                const T v = T(beta) * c0[i, j] + T(alpha) * aa;
                return i == j ? real_part(v) : v;
            });
    }
}

TEMPLATE_TEST_CASE("syr2k and her2k",
                   "[level3]",
                   float,
                   double,
                   cfloat,
                   cdouble)
{
    using T = TestType;
    using blis::trans;
    constexpr std::size_t n = 12; // the order of C
    constexpr std::size_t k = 5;
    const auto uplo = GENERATE(blis::uplo::lower, blis::uplo::upper);
    const auto ta = GENERATE(trans::none,
                             trans::transpose,
                             trans::conjugate,
                             trans::conj_transpose);
    const auto tb = GENERATE(trans::none, trans::conjugate);
    const bool by_columns = GENERATE(false, true);

    // op(a) and op(b) are n x k; b is stored n x k.
    const std::size_t am = blis::is_transposed(ta) ? k : n;
    const std::size_t an = blis::is_transposed(ta) ? n : k;
    const auto abuf = values<T>(n * k, 1);
    const cmatrix<const T> a(abuf.data(), am, an);
    const auto bbuf = values<T>(n * k, 2);
    const matrix<const T> b(bbuf.data(), n, k);
    // c's diagonal has imaginary parts, which her2k must drop.
    auto cbuf = values<T>(n * n, 3);
    const auto c0buf = cbuf;
    const auto c = strided(cbuf.data(), n, n, by_columns);
    const auto c0 = strided(c0buf.data(), n, n, by_columns);
    // Complex, with a non-zero imaginary part.
    const T alpha = value<T>(2, 5);

    auto check = [&](auto expected)
    {
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j)
                check_close(c[i, j],
                            in_triangle(uplo, i, j) ? expected(i, j)
                                                    : c0[i, j]);
    };
    // `f` applied to op(a) and op(b).
    auto call = [&](auto f)
    {
        return with_trans(a,
                          ta,
                          [&](auto opa)
                          {
                              return tb == trans::none
                                       ? f(opa, b)
                                       : f(opa, blis::conjugate(b));
                          });
    };

    SECTION("syr2k")
    {
        const T beta = value<T>(2, 6);
        REQUIRE(call(
            [&](auto opa, auto opb)
            {
                return blis::syr2k(alpha,
                                   opa,
                                   opb,
                                   beta,
                                   blis::symmetric(c, uplo));
            }));
        check(
            [&](std::size_t i, std::size_t j)
            {
                T ab{};
                for (std::size_t p = 0; p < k; ++p)
                    ab += at(a, ta, i, p)
                        * at(b, tb, j, p)
                        + at(b, tb, i, p)
                        * at(a, ta, j, p);
                return beta * c0[i, j] + alpha * ab;
            });
    }

    SECTION("her2k")
    {
        // A real beta.
        const blis::real_t<T> beta = -0.75;
        REQUIRE(call(
            [&](auto opa, auto opb)
            {
                return blis::her2k(alpha,
                                   opa,
                                   opb,
                                   beta,
                                   blis::hermitian(c, uplo));
            }));
        check(
            [&](std::size_t i, std::size_t j)
            {
                T ab{};
                T ba{};
                for (std::size_t p = 0; p < k; ++p)
                {
                    ab += at(a, ta, i, p) * conj_if_complex(at(b, tb, j, p));
                    ba += at(b, tb, i, p) * conj_if_complex(at(a, ta, j, p));
                }
                const T v = T(beta)
                          * c0[i, j]
                          + alpha
                          * ab
                          + conj_if_complex(alpha)
                          * ba;
                return i == j ? real_part(v) : v;
            });
    }
}

TEMPLATE_TEST_CASE("gemmt", "[level3]", float, double, cfloat, cdouble)
{
    using T = TestType;
    using blis::trans;
    constexpr std::size_t n = 12; // the order of C
    constexpr std::size_t k = 5;
    const auto uplo = GENERATE(blis::uplo::lower, blis::uplo::upper);
    const auto ta = GENERATE(trans::none,
                             trans::transpose,
                             trans::conjugate,
                             trans::conj_transpose);
    const auto tb = GENERATE(trans::none, trans::conj_transpose);
    const bool by_columns = GENERATE(false, true);

    // op(a) is n x k, op(b) is k x n.
    const auto abuf = values<T>(n * k, 1);
    const cmatrix<const T> a(abuf.data(),
                             blis::is_transposed(ta) ? k : n,
                             blis::is_transposed(ta) ? n : k);
    const auto bbuf = values<T>(k * n, 2);
    const matrix<const T> b(bbuf.data(),
                            blis::is_transposed(tb) ? n : k,
                            blis::is_transposed(tb) ? k : n);
    auto cbuf = values<T>(n * n, 3);
    const auto c0buf = cbuf;
    const auto c = strided(cbuf.data(), n, n, by_columns);
    const auto c0 = strided(c0buf.data(), n, n, by_columns);
    const T alpha = value<T>(2, 5);
    const T beta = value<T>(2, 6);

    // Only the named triangle changes, to expected(i, j).
    auto check = [&](auto expected)
    {
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j)
                check_close(c[i, j],
                            in_triangle(uplo, i, j) ? expected(i, j)
                                                    : c0[i, j]);
    };

    SECTION("op(A) op(B)")
    {
        REQUIRE(with_trans(
            a,
            ta,
            [&](auto opa)
            {
                const auto tri = blis::triangle(c, uplo);
                return tb == trans::none
                         ? blis::gemmt(alpha, opa, b, beta, tri)
                         : blis::gemmt(alpha, opa, blis::adjoint(b), beta, tri);
            }));
        check(
            [&](std::size_t i, std::size_t j)
            {
                T ab{};
                for (std::size_t p = 0; p < k; ++p)
                    ab += at(a, ta, i, p) * at(b, tb, p, j);
                return beta * c0[i, j] + alpha * ab;
            });
    }

    // BLIS returns early and scales C by beta, still on the triangle only.
    SECTION("alpha zero, or no inner dimension")
    {
        const cmatrix<const T> a0(abuf.data(), n, k);
        const matrix<const T> b0(bbuf.data(), k, n);
        const bool no_inner = GENERATE(false, true);
        if (no_inner)
            REQUIRE(blis::gemmt(alpha,
                                cmatrix<const T>(abuf.data(), n, 0),
                                matrix<const T>(bbuf.data(), 0, n),
                                beta,
                                blis::triangle(c, uplo)));
        else
            REQUIRE(blis::gemmt(T{}, a0, b0, beta, blis::triangle(c, uplo)));
        check([&](std::size_t i, std::size_t j) { return beta * c0[i, j]; });
    }
}

TEST_CASE("gemm's result does not depend on the runtime", "[level3]")
{
    using blis::runtime;
    // Large enough to divide among threads. The elements are small integers,
    // so every sum is exact whatever order the threads add in.
    constexpr std::size_t n = 300;
    std::vector<double> abuf(n * n);
    std::vector<double> bbuf(n * n);
    for (std::size_t i = 0; i < n * n; ++i)
    {
        abuf[i] = static_cast<double>(i % 7) - 3;
        bbuf[i] = static_cast<double>(i % 5) - 2;
    }
    const matrix<const double> a(abuf.data(), n, n);
    const matrix<const double> b(bbuf.data(), n, n);

    const auto product = [&](const runtime& rt)
    {
        std::vector<double> cbuf(n * n, 1.0);
        REQUIRE(
            blis::gemm(2.0, a, b, 3.0, matrix<double>(cbuf.data(), n, n), rt));
        return cbuf;
    };
    const std::vector<double> expected = product(runtime{});
    CHECK(product(runtime::threads(1)) == expected);
    CHECK(product(runtime::threads(4)) == expected);
    CHECK(product(runtime::ways(2, 2, 1, 1)) == expected);
    CHECK(product(runtime::threads(4, blis::thread_impl::single)) == expected);
    CHECK(product(runtime::threads(4).small_matrix_path(false)) == expected);
    CHECK(product(runtime{}.small_matrix_path(false)) == expected);
}
