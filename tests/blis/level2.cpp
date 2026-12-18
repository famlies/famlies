#include <famlies/blis.hpp>

#include "blis/testing.hpp"

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <complex>
#include <cstddef>

using namespace famlies::testing;

TEMPLATE_TEST_CASE("gemv", "[level2]", float, double, cfloat, cdouble)
{
    using T = TestType;
    constexpr std::size_t m = 4;
    constexpr std::size_t n = 3;
    const auto abuf = values<T>(m * n, 1);
    const T alpha = value<T>(1, 5);
    const T beta = value<T>(2, 6);

    // a is m x n, stored column-major; applied as is and as its adjoint.
    const cmatrix<const T> a(abuf.data(), m, n);

    SECTION("as stored")
    {
        const auto x = values<T>(n, 2);
        auto y = values<T>(m, 3);
        const auto y0 = y;
        REQUIRE(blis::gemv(alpha,
                           a,
                           vector<const T>(x.data(), n),
                           beta,
                           vector<T>(y.data(), m)));
        for (std::size_t i = 0; i < m; ++i)
        {
            T ax{};
            for (std::size_t j = 0; j < n; ++j) ax += a[i, j] * x[j];
            check_close(y[i], beta * y0[i] + alpha * ax);
        }
    }

    SECTION("adjoint")
    {
        const auto x = values<T>(m, 2);
        auto y = values<T>(n, 3);
        const auto y0 = y;
        REQUIRE(blis::gemv(alpha,
                           blis::adjoint(a),
                           vector<const T>(x.data(), m),
                           beta,
                           vector<T>(y.data(), n)));
        for (std::size_t i = 0; i < n; ++i)
        {
            T ax{};
            for (std::size_t j = 0; j < m; ++j)
                ax += conj_if_complex(a[j, i]) * x[j];
            check_close(y[i], beta * y0[i] + alpha * ax);
        }
    }
}

TEMPLATE_TEST_CASE("trsv", "[level2]", double, cdouble)
{
    using T = TestType;
    constexpr std::size_t n = 4;
    const auto uplo = GENERATE(blis::uplo::lower, blis::uplo::upper);
    const auto diag = GENERATE(blis::diag::non_unit, blis::diag::unit);

    // Diagonally dominant, with the unreferenced triangle full of garbage.
    auto abuf = values<T>(n * n, 1);
    const matrix<T> a(abuf.data(), n, n);
    for (std::size_t i = 0; i < n; ++i) a[i, i] += T(8);
    auto x = values<T>(n, 2);
    const auto b = x;
    const T alpha = value<T>(4, 2);

    REQUIRE(blis::trsv(alpha,
                       blis::triangular(a, uplo, diag),
                       vector<T>(x.data(), n)));

    // Check a * x == alpha * b, reading a the way BLIS should have.
    for (std::size_t i = 0; i < n; ++i)
    {
        T ax{};
        for (std::size_t j = 0; j < n; ++j)
        {
            const bool in = uplo == blis::uplo::lower ? j <= i : j >= i;
            if (!in)
                continue;
            ax += (i == j && diag == blis::diag::unit ? T(1) : a[i, j]) * x[j];
        }
        check_close(ax, alpha * b[i]);
    }
}

TEMPLATE_TEST_CASE("symv and hemv", "[level2]", float, double, cfloat, cdouble)
{
    using T = TestType;
    constexpr std::size_t n = 4;
    const auto uplo = GENERATE(blis::uplo::lower, blis::uplo::upper);
    const bool herm = GENERATE(false, true);

    // The unreferenced triangle holds garbage, and the diagonal imaginary
    // parts a Hermitian matrix must ignore.
    const auto abuf = values<T>(n * n, 1);
    const matrix<const T> a(abuf.data(), n, n);
    const auto x = values<T>(n, 2);
    auto y = values<T>(n, 3);
    const auto y0 = y;
    const T alpha = value<T>(1, 5);
    const T beta = value<T>(2, 6);
    const vector<const T> xv(x.data(), n);
    const vector<T> yv(y.data(), n);

    // y = beta y0 + alpha op(A) op(x), op conjugating if conj.
    auto check = [&](bool conj_a, bool conj_x)
    {
        for (std::size_t i = 0; i < n; ++i)
        {
            T ax{};
            for (std::size_t j = 0; j < n; ++j)
            {
                const T aij = structured_at(a, uplo, herm, i, j);
                ax += (conj_a ? conj_if_complex(aij) : aij)
                    * (conj_x ? conj_if_complex(x[j]) : x[j]);
            }
            check_close(y[i], beta * y0[i] + alpha * ax);
        }
    };

    SECTION("as stored")
    {
        if (herm)
            REQUIRE(blis::hemv(alpha, blis::hermitian(a, uplo), xv, beta, yv));
        else
            REQUIRE(blis::symv(alpha, blis::symmetric(a, uplo), xv, beta, yv));
        check(false, false);
    }

    SECTION("conjugated")
    {
        if (herm)
            REQUIRE(blis::hemv(alpha,
                               blis::conjugate(blis::hermitian(a, uplo)),
                               blis::conjugate(xv),
                               beta,
                               yv));
        else
            REQUIRE(blis::symv(alpha,
                               blis::conjugate(blis::symmetric(a, uplo)),
                               blis::conjugate(xv),
                               beta,
                               yv));
        check(true, true);
    }
}

TEMPLATE_TEST_CASE("trmv", "[level2]", double, cdouble)
{
    using T = TestType;
    constexpr std::size_t n = 4;
    const auto uplo = GENERATE(blis::uplo::lower, blis::uplo::upper);
    const auto diag = GENERATE(blis::diag::non_unit, blis::diag::unit);

    // The unreferenced triangle is full of garbage.
    const auto abuf = values<T>(n * n, 1);
    const cmatrix<const T> a(abuf.data(), n, n);
    auto x = values<T>(n, 2);
    const auto x0 = x;
    const T alpha = value<T>(4, 2);
    const auto tri = blis::triangular(a, uplo, diag);

    // Element (i, j) of the triangular matrix as stored.
    auto stored = [&](std::size_t i, std::size_t j)
    {
        if (!in_triangle(uplo, i, j))
            return T{};
        return i == j && diag == blis::diag::unit ? T(1) : a[i, j];
    };
    // x = alpha op(A) x0, op as t says.
    auto check = [&](blis::trans t)
    {
        for (std::size_t i = 0; i < n; ++i)
        {
            T ax{};
            for (std::size_t j = 0; j < n; ++j)
            {
                T aij = blis::is_transposed(t) ? stored(j, i) : stored(i, j);
                if (blis::is_conjugated(t))
                    aij = conj_if_complex(aij);
                ax += aij * x0[j];
            }
            check_close(x[i], alpha * ax);
        }
    };

    SECTION("as stored")
    {
        REQUIRE(blis::trmv(alpha, tri, vector<T>(x.data(), n)));
        check(blis::trans::none);
    }

    SECTION("transposed")
    {
        REQUIRE(
            blis::trmv(alpha, blis::transpose(tri), vector<T>(x.data(), n)));
        check(blis::trans::transpose);
    }

    SECTION("adjoint")
    {
        REQUIRE(blis::trmv(alpha, blis::adjoint(tri), vector<T>(x.data(), n)));
        check(blis::trans::conj_transpose);
    }
}

TEMPLATE_TEST_CASE("ger", "[level2]", float, double, cfloat, cdouble)
{
    using T = TestType;
    constexpr std::size_t m = 4;
    constexpr std::size_t n = 3;
    auto abuf = values<T>(m * n, 1);
    const auto a0 = abuf;
    const cmatrix<T> a(abuf.data(), m, n);
    const cmatrix<const T> a0v(a0.data(), m, n);
    const auto x = values<T>(m, 2);
    const auto y = values<T>(n, 3);
    const vector<const T> xv(x.data(), m);
    const vector<const T> yv(y.data(), n);
    const T alpha = value<T>(1, 5);

    // A = A0 + alpha op(x) op(y)^T, op conjugating if conj_x or conj_y.
    auto check = [&](bool conj_x, bool conj_y)
    {
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t j = 0; j < n; ++j)
                check_close(a[i, j],
                            a0v[i, j]
                                + alpha
                                * (conj_x ? conj_if_complex(x[i]) : x[i])
                                * (conj_y ? conj_if_complex(y[j]) : y[j]));
    };

    SECTION("x y^T")
    {
        REQUIRE(blis::ger(alpha, xv, yv, a));
        check(false, false);
    }

    SECTION("x y^H")
    {
        REQUIRE(blis::ger(alpha, xv, blis::conjugate(yv), a));
        check(false, true);
    }

    SECTION("conjugated x")
    {
        REQUIRE(blis::ger(alpha, blis::conjugate(xv), yv, a));
        check(true, false);
    }
}

TEMPLATE_TEST_CASE("syr and her", "[level2]", float, double, cfloat, cdouble)
{
    using T = TestType;
    constexpr std::size_t n = 4;
    const auto uplo = GENERATE(blis::uplo::lower, blis::uplo::upper);
    const bool conj_x = GENERATE(false, true);

    auto abuf = values<T>(n * n, 1);
    const auto a0 = abuf;
    const matrix<T> a(abuf.data(), n, n);
    const matrix<const T> a0v(a0.data(), n, n);
    auto xbuf = values<T>(n, 2);
    const vector<T> xv(xbuf.data(), n);
    // The vector as BLIS reads it.
    auto x = [&](std::size_t i)
    { return conj_x ? conj_if_complex(xbuf[i]) : xbuf[i]; };

    // Only the stored triangle changes.
    auto check = [&](auto expected)
    {
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j)
                check_close(a[i, j],
                            in_triangle(uplo, i, j) ? expected(i, j)
                                                    : a0v[i, j]);
    };

    SECTION("syr")
    {
        const T alpha = value<T>(1, 5);
        if (conj_x)
            REQUIRE(blis::syr(alpha,
                              blis::conjugate(xv),
                              blis::symmetric(a, uplo)));
        else
            REQUIRE(blis::syr(alpha, xv, blis::symmetric(a, uplo)));
        check([&](std::size_t i, std::size_t j)
              { return a0v[i, j] + alpha * x(i) * x(j); });
    }

    SECTION("her")
    {
        // A real alpha, and a diagonal whose imaginary parts are dropped.
        const blis::real_t<T> alpha = 1.5;
        if (conj_x)
            REQUIRE(blis::her(alpha,
                              blis::conjugate(xv),
                              blis::hermitian(a, uplo)));
        else
            REQUIRE(blis::her(alpha, xv, blis::hermitian(a, uplo)));
        check(
            [&](std::size_t i, std::size_t j)
            {
                const T v = a0v[i, j] + T(alpha) * x(i) * conj_if_complex(x(j));
                return i == j ? real_part(v) : v;
            });
    }
}

TEMPLATE_TEST_CASE("syr2 and her2", "[level2]", float, double, cfloat, cdouble)
{
    using T = TestType;
    constexpr std::size_t n = 4;
    const auto uplo = GENERATE(blis::uplo::lower, blis::uplo::upper);

    auto abuf = values<T>(n * n, 1);
    const auto a0 = abuf;
    const cmatrix<T> a(abuf.data(), n, n);
    const cmatrix<const T> a0v(a0.data(), n, n);
    const auto x = values<T>(n, 2);
    const auto y = values<T>(n, 3);
    const vector<const T> xv(x.data(), n);
    const vector<const T> yv(y.data(), n);
    const T alpha = value<T>(1, 5);

    // Only the stored triangle changes.
    auto check = [&](auto expected)
    {
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j)
                check_close(a[i, j],
                            in_triangle(uplo, i, j) ? expected(i, j)
                                                    : a0v[i, j]);
    };

    SECTION("syr2")
    {
        REQUIRE(blis::syr2(alpha, xv, yv, blis::symmetric(a, uplo)));
        check([&](std::size_t i, std::size_t j)
              { return a0v[i, j] + alpha * (x[i] * y[j] + y[i] * x[j]); });
    }

    SECTION("syr2, conjugated x")
    {
        REQUIRE(blis::syr2(alpha,
                           blis::conjugate(xv),
                           yv,
                           blis::symmetric(a, uplo)));
        check(
            [&](std::size_t i, std::size_t j)
            {
                return a0v[i, j]
                     + alpha
                     * (conj_if_complex(x[i])
                        * y[j]
                        + y[i]
                        * conj_if_complex(x[j]));
            });
    }

    SECTION("her2")
    {
        REQUIRE(blis::her2(alpha, xv, yv, blis::hermitian(a, uplo)));
        check(
            [&](std::size_t i, std::size_t j)
            {
                const T v = a0v[i, j]
                          + alpha
                          * x[i]
                          * conj_if_complex(y[j])
                          + conj_if_complex(alpha)
                          * y[i]
                          * conj_if_complex(x[j]);
                return i == j ? real_part(v) : v;
            });
    }

    SECTION("her2, conjugated")
    {
        REQUIRE(blis::her2(alpha,
                           blis::conjugate(xv),
                           blis::conjugate(yv),
                           blis::hermitian(a, uplo)));
        check(
            [&](std::size_t i, std::size_t j)
            {
                const T v = a0v[i, j]
                          + alpha
                          * conj_if_complex(x[i])
                          * y[j]
                          + conj_if_complex(alpha)
                          * conj_if_complex(y[i])
                          * x[j];
                return i == j ? real_part(v) : v;
            });
    }
}
