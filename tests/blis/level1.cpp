#include <famlies/blis.hpp>

#include "blis/testing.hpp"

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <mdspan>
#include <type_traits>
#include <vector>

using namespace famlies::testing;

TEMPLATE_TEST_CASE("axpy", "[level1]", float, double, cfloat, cdouble)
{
    using T = TestType;
    constexpr std::size_t n = 7;
    const auto x = values<T>(n, 1);
    // y is every other element of a buffer twice as long.
    auto ybuf = values<T>(2 * n, 2);
    const auto yref = ybuf;
    const T alpha = value<T>(3, 4);

    const layout_stride::mapping<dextents<std::size_t, 1>> every_other(
        dextents<std::size_t, 1>(n),
        std::array<std::size_t, 1>{2});
    REQUIRE(blis::axpy(
        alpha,
        vector<const T>(x.data(), n),
        mdspan<T, dextents<std::size_t, 1>, layout_stride>(ybuf.data(),
                                                           every_other)));

    for (std::size_t i = 0; i < n; ++i)
    {
        check_close(ybuf[2 * i], yref[2 * i] + alpha * x[i]);
        CHECK(ybuf[2 * i + 1] == yref[2 * i + 1]);
    }
}

TEMPLATE_TEST_CASE("dot", "[level1]", float, double, cfloat, cdouble)
{
    using T = TestType;
    constexpr std::size_t n = 9;
    const auto x = values<T>(n, 1);
    const auto y = values<T>(n, 2);
    const vector<const T> xv(x.data(), n);
    const vector<const T> yv(y.data(), n);

    T plain{};
    T conjugated{};
    for (std::size_t i = 0; i < n; ++i)
    {
        plain += x[i] * y[i];
        conjugated += conj_if_complex(x[i]) * y[i];
    }

    check_close(blis::dot(xv, yv).value(), plain);
    check_close(blis::dot(blis::conjugate(xv), yv).value(), conjugated);
    check_close(blis::dot(blis::conjugate(blis::conjugate(xv)), yv).value(),
                plain);
}

TEMPLATE_TEST_CASE("norm_f", "[level1]", float, double, cfloat, cdouble)
{
    using T = TestType;
    constexpr std::size_t n = 5;
    const auto x = values<T>(n, 3);

    double sum = 0;
    for (const auto& e : x) sum += static_cast<double>(std::norm(e));

    const auto got = blis::norm_f(vector<const T>(x.data(), n)).value();
    STATIC_CHECK(std::is_same_v<decltype(got), const blis::real_t<T>>);
    CHECK_THAT(got, Catch::Matchers::WithinAbs(std::sqrt(sum), tolerance<T>()));
}

TEST_CASE("index_of_max_abs", "[level1]")
{
    const std::array<double, 6> x{1, -3, 2, 3, -0.5, 0};
    CHECK(
        blis::index_of_max_abs(vector<const double>(x.data(), x.size())).value()
        == 1);
    CHECK(blis::index_of_max_abs(vector<const double>(x.data(), 0)).value()
          == 0);

    const std::array<cdouble, 3> z{cdouble(1, 1),
                                   cdouble(0, -2.5),
                                   cdouble(2, 0)};
    CHECK(blis::index_of_max_abs(vector<const cdouble>(z.data(), z.size()))
              .value()
          == 1);
}

TEMPLATE_TEST_CASE("copy", "[level1]", float, double, cfloat, cdouble)
{
    using T = TestType;
    using blis::trans;
    constexpr std::size_t m = 3;
    constexpr std::size_t n = 5;

    SECTION("vector")
    {
        const auto x = values<T>(n, 1);
        auto y = values<T>(n, 2);
        REQUIRE(blis::copy(blis::conjugate(vector<const T>(x.data(), n)),
                           vector<T>(y.data(), n)));
        for (std::size_t i = 0; i < n; ++i)
            CHECK(y[i] == conj_if_complex(x[i]));
    }

    // a is n x m, stored column-major; b is m x n, row-major.
    const auto abuf = values<T>(n * m, 1);
    const cmatrix<const T> a(abuf.data(), n, m);
    auto bbuf = values<T>(m * n, 2);
    const auto b0buf = bbuf;
    const matrix<T> b(bbuf.data(), m, n);
    const matrix<const T> b0(b0buf.data(), m, n);

    SECTION("matrix")
    {
        REQUIRE(blis::copy(blis::adjoint(a), b));
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t j = 0; j < n; ++j)
                CHECK(b[i, j] == at(a, trans::conj_transpose, i, j));
    }

    SECTION("triangular")
    {
        // A unit lower triangle of the 3 x 3 top of a, transposed: only the
        // strict upper triangle of b's left 3 x 3 block is written.
        const auto sq =
            mdspan<const T, dextents<std::size_t, 2>, layout_stride>(
                abuf.data(),
                layout_stride::mapping<dextents<std::size_t, 2>>(
                    dextents<std::size_t, 2>(m, m),
                    std::array<std::size_t, 2>{1, n}));
        const auto bsq = mdspan<T, dextents<std::size_t, 2>, layout_stride>(
            bbuf.data(),
            layout_stride::mapping<dextents<std::size_t, 2>>(
                dextents<std::size_t, 2>(m, m),
                std::array<std::size_t, 2>{n, 1}));
        REQUIRE(blis::copy(
            blis::transpose(
                blis::triangular(sq, blis::uplo::lower, blis::diag::unit)),
            bsq));
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t j = 0; j < n; ++j)
                CHECK(b[i, j] == (j < m && j > i ? sq[j, i] : b0[i, j]));
    }

    SECTION("diagonal")
    {
        // Diagonal k of b gets diagonal k of a^H; nothing else changes.
        const auto k = GENERATE(as<blis::dim>{}, -2, -1, 0, 1, 4);
        REQUIRE(blis::copy(blis::diagonal(blis::adjoint(a), k),
                           blis::diagonal(b, k)));
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t j = 0; j < n; ++j)
            {
                const bool on =
                    static_cast<blis::dim>(j) == static_cast<blis::dim>(i) + k;
                CHECK(b[i, j]
                      == (on ? at(a, trans::conj_transpose, i, j) : b0[i, j]));
            }
    }

    SECTION("a diagonal outside the matrix")
    {
        const auto k = GENERATE(as<blis::dim>{}, -3, 5, 100);
        REQUIRE(blis::copy(blis::diagonal(blis::adjoint(a), k),
                           blis::diagonal(b, k)));
        CHECK(bbuf == b0buf);
    }
}

TEMPLATE_TEST_CASE("scal and set", "[level1]", float, double, cfloat, cdouble)
{
    using T = TestType;
    constexpr std::size_t m = 4;
    constexpr std::size_t n = 3;
    const T alpha = value<T>(1, 4);

    SECTION("vector")
    {
        // x is every other element.
        auto buf = values<T>(2 * n, 1);
        const auto buf0 = buf;
        const mdspan<T, dextents<std::size_t, 1>, layout_stride> x(
            buf.data(),
            layout_stride::mapping<dextents<std::size_t, 1>>(
                dextents<std::size_t, 1>(n),
                std::array<std::size_t, 1>{2}));
        REQUIRE(blis::scal(alpha, x));
        for (std::size_t i = 0; i < n; ++i)
        {
            check_close(buf[2 * i], alpha * buf0[2 * i]);
            CHECK(buf[2 * i + 1] == buf0[2 * i + 1]);
        }
        REQUIRE(blis::set(alpha, x));
        for (std::size_t i = 0; i < n; ++i)
        {
            CHECK(buf[2 * i] == alpha);
            CHECK(buf[2 * i + 1] == buf0[2 * i + 1]);
        }
    }

    auto abuf = values<T>(m * n, 2);
    const auto a0buf = abuf;
    const cmatrix<T> a(abuf.data(), m, n);
    const cmatrix<const T> a0(a0buf.data(), m, n);

    SECTION("matrix")
    {
        REQUIRE(blis::scal(alpha, a));
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t j = 0; j < n; ++j)
                check_close(a[i, j], alpha * a0[i, j]);
        REQUIRE(blis::set(alpha, a));
        CHECK(std::ranges::all_of(abuf, [&](T v) { return v == alpha; }));
    }

    SECTION("diagonal")
    {
        const auto k = GENERATE(as<blis::dim>{}, -3, -1, 0, 2, 3);
        auto on = [&](std::size_t i, std::size_t j)
        { return static_cast<blis::dim>(j) == static_cast<blis::dim>(i) + k; };

        REQUIRE(blis::scal(alpha, blis::diagonal(a, k)));
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t j = 0; j < n; ++j)
                check_close(a[i, j], on(i, j) ? alpha * a0[i, j] : a0[i, j]);

        const T beta = value<T>(2, 5);
        REQUIRE(blis::set(beta, blis::diagonal(a, k)));
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t j = 0; j < n; ++j)
                if (on(i, j))
                    CHECK(a[i, j] == beta);
                else
                    CHECK(a[i, j] == a0[i, j]);
    }
}

TEMPLATE_TEST_CASE("axpy on matrices and diagonals",
                   "[level1]",
                   float,
                   double,
                   cfloat,
                   cdouble)
{
    using T = TestType;
    using blis::trans;
    constexpr std::size_t m = 4;
    constexpr std::size_t n = 3;
    const T alpha = value<T>(3, 4);

    // a is n x m, row-major; b is m x n, column-major.
    const auto abuf = values<T>(n * m, 1);
    const matrix<const T> a(abuf.data(), n, m);
    auto bbuf = values<T>(m * n, 2);
    const auto b0buf = bbuf;
    const cmatrix<T> b(bbuf.data(), m, n);
    const cmatrix<const T> b0(b0buf.data(), m, n);

    SECTION("matrix")
    {
        REQUIRE(blis::axpy(alpha, blis::adjoint(a), b));
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t j = 0; j < n; ++j)
                check_close(
                    b[i, j],
                    b0[i, j] + alpha * at(a, trans::conj_transpose, i, j));
    }

    SECTION("triangular")
    {
        // The upper triangle of a's left n x n block is added to b's top
        // n x n block, with its diagonal unless it is unit; nothing else
        // changes.
        const auto diag = GENERATE(blis::diag::non_unit, blis::diag::unit);
        const auto sq =
            mdspan<const T, dextents<std::size_t, 2>, layout_stride>(
                abuf.data(),
                layout_stride::mapping<dextents<std::size_t, 2>>(
                    dextents<std::size_t, 2>(n, n),
                    std::array<std::size_t, 2>{m, 1}));
        const auto bsq = mdspan<T, dextents<std::size_t, 2>, layout_stride>(
            bbuf.data(),
            layout_stride::mapping<dextents<std::size_t, 2>>(
                dextents<std::size_t, 2>(n, n),
                std::array<std::size_t, 2>{1, m}));
        REQUIRE(blis::axpy(alpha,
                           blis::triangular(sq, blis::uplo::upper, diag),
                           bsq));
        const std::size_t first = diag == blis::diag::unit ? 1 : 0;
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t j = 0; j < n; ++j)
            {
                if (i < n && j >= i + first)
                    check_close(b[i, j], b0[i, j] + alpha * sq[i, j]);
                else
                    CHECK(b[i, j] == b0[i, j]);
            }
    }

    SECTION("diagonal")
    {
        const auto k = GENERATE(as<blis::dim>{}, -2, 0, 1);
        REQUIRE(blis::axpy(alpha,
                           blis::diagonal(blis::transpose(a), k),
                           blis::diagonal(b, k)));
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t j = 0; j < n; ++j)
            {
                if (static_cast<blis::dim>(j) == static_cast<blis::dim>(i) + k)
                    check_close(b[i, j], b0[i, j] + alpha * a[j, i]);
                else
                    CHECK(b[i, j] == b0[i, j]);
            }
    }
}

TEMPLATE_TEST_CASE("axpby", "[level1]", float, double, cfloat, cdouble)
{
    using T = TestType;
    constexpr std::size_t n = 6;
    const auto x = values<T>(n, 1);
    auto y = values<T>(n, 2);
    const auto y0 = y;
    const T alpha = value<T>(3, 4);
    const T beta = value<T>(1, 5);

    REQUIRE(blis::axpby(alpha,
                        blis::conjugate(vector<const T>(x.data(), n)),
                        beta,
                        vector<T>(y.data(), n)));
    for (std::size_t i = 0; i < n; ++i)
        check_close(y[i], beta * y0[i] + alpha * conj_if_complex(x[i]));
}

TEMPLATE_TEST_CASE("swap_elements", "[level1]", float, double, cfloat, cdouble)
{
    using T = TestType;
    constexpr std::size_t n = 5;
    // y is every third element, from the second.
    auto x = values<T>(n, 1);
    auto ybuf = values<T>(3 * n, 2);
    const auto x0 = x;
    const auto y0buf = ybuf;
    const mdspan<T, dextents<std::size_t, 1>, layout_stride> y(
        ybuf.data() + 1,
        layout_stride::mapping<dextents<std::size_t, 1>>(
            dextents<std::size_t, 1>(n),
            std::array<std::size_t, 1>{3}));

    REQUIRE(blis::swap_elements(vector<T>(x.data(), n), y));
    for (std::size_t i = 0; i < n; ++i)
    {
        CHECK(x[i] == y0buf[3 * i + 1]);
        CHECK(y[i] == x0[i]);
        CHECK(ybuf[3 * i] == y0buf[3 * i]);
        CHECK(ybuf[3 * i + 2] == y0buf[3 * i + 2]);
    }
}

TEMPLATE_TEST_CASE("norms", "[level1]", float, double, cfloat, cdouble)
{
    using T = TestType;
    using R = blis::real_t<T>;
    auto check_norm = [](R got, double expected)
    { CHECK_THAT(got, Catch::Matchers::WithinAbs(expected, tolerance<T>())); };
    auto mag = [](T v) { return static_cast<double>(std::abs(v)); };

    SECTION("vector")
    {
        constexpr std::size_t n = 7;
        const auto x = values<T>(n, 3);
        const vector<const T> xv(x.data(), n);
        double sum = 0;
        double max = 0;
        double asum = 0;
        for (const auto& e : x)
        {
            sum += mag(e);
            max = std::max(max, mag(e));
            if constexpr (blis::complex_scalar<T>)
                asum += std::abs(static_cast<double>(e.real()))
                      + std::abs(static_cast<double>(e.imag()));
            else
                asum += mag(e);
        }

        const auto n1 = blis::norm_1(xv).value();
        STATIC_CHECK(std::is_same_v<decltype(n1), const R>);
        check_norm(n1, sum);
        check_norm(blis::norm_inf(xv).value(), max);
        const auto as = blis::abs_sum(xv).value();
        STATIC_CHECK(std::is_same_v<decltype(as), const R>);
        check_norm(as, asum);
        if constexpr (blis::complex_scalar<T>)
            CHECK(as > n1); // asum is not the 1-norm for complex elements
    }

    SECTION("matrix")
    {
        // a is m x n, column-major; its norms as stored, as its transpose,
        // and as triangular. A non-square a tells the 1-norm from the
        // infinity-norm.
        constexpr std::size_t m = 5;
        constexpr std::size_t n = 3;
        const auto abuf = values<T>(m * n, 4);
        const cmatrix<const T> a(abuf.data(), m, n);

        // The norms of e, an r x c matrix given element by element.
        auto norms = [&](std::size_t r, std::size_t c, auto e)
        {
            double one = 0;
            double inf = 0;
            double ss = 0;
            for (std::size_t j = 0; j < c; ++j)
            {
                double col = 0;
                for (std::size_t i = 0; i < r; ++i) col += mag(e(i, j));
                one = std::max(one, col);
            }
            for (std::size_t i = 0; i < r; ++i)
            {
                double row = 0;
                for (std::size_t j = 0; j < c; ++j)
                {
                    row += mag(e(i, j));
                    ss += mag(e(i, j)) * mag(e(i, j));
                }
                inf = std::max(inf, row);
            }
            return std::array{one, inf, std::sqrt(ss)};
        };
        auto check = [&](auto op, std::array<double, 3> expected)
        {
            const auto n1 = blis::norm_1(op).value();
            STATIC_CHECK(std::is_same_v<decltype(n1), const R>);
            check_norm(n1, expected[0]);
            check_norm(blis::norm_inf(op).value(), expected[1]);
            check_norm(blis::norm_f(op).value(), expected[2]);
        };

        const auto stored =
            norms(m, n, [&](auto i, auto j) { return a[i, j]; });
        REQUIRE(std::abs(stored[0] - stored[1]) > 0.5);
        check(a, stored);
        check(blis::adjoint(a),
              norms(n, m, [&](auto i, auto j) { return a[j, i]; }));

        // The unit lower triangle of a's top n x n block, read through its
        // transpose: an upper triangle with ones on the diagonal.
        const auto sq =
            mdspan<const T, dextents<std::size_t, 2>, layout_stride>(
                abuf.data(),
                layout_stride::mapping<dextents<std::size_t, 2>>(
                    dextents<std::size_t, 2>(n, n),
                    std::array<std::size_t, 2>{1, m}));
        check(blis::transpose(
                  blis::triangular(sq, blis::uplo::lower, blis::diag::unit)),
              norms(n,
                    n,
                    [&](auto i, auto j)
                    {
                        if (i == j)
                            return T(1);
                        return j > i ? sq[j, i] : T{};
                    }));
    }
}

TEMPLATE_TEST_CASE("a diagonal as a vector",
                   "[level1]",
                   float,
                   double,
                   cfloat,
                   cdouble)
{
    using T = TestType;
    using blis::dim;
    using blis::trans;
    using strided = mdspan<T, dextents<std::size_t, 2>, layout_stride>;
    constexpr std::size_t m = 4;
    constexpr std::size_t n = 3;
    const T alpha = value<T>(3, 4);

    // a is m x n, row-major, column-major, or with rows 2 apart and columns
    // 11 apart from element 1 of the buffer.
    auto abuf = values<T>(1 + 11 * n, 1);
    const matrix<T> right(abuf.data(), m, n);
    const cmatrix<T> left(abuf.data(), m, n);
    const strided gaps(abuf.data() + 1,
                       layout_stride::mapping<dextents<std::size_t, 2>>(
                           dextents<std::size_t, 2>(m, n),
                           std::array<std::size_t, 2>{2, 11}));

    // The elements of diagonal k of a as op t applies it.
    auto expected = [](auto a, trans t, dim k)
    {
        const bool tr = blis::is_transposed(t);
        const auto r = static_cast<dim>(a.extent(tr ? 1 : 0));
        const auto c = static_cast<dim>(a.extent(tr ? 0 : 1));
        std::vector<T> e;
        for (dim i = 0; i < r; ++i)
            if (i + k >= 0 && i + k < c)
                e.push_back(at(a,
                               t,
                               static_cast<std::size_t>(i),
                               static_cast<std::size_t>(i + k)));
        return e;
    };

    // The elements of a vector operand, conjugated if it is.
    auto elements = [](auto x)
    {
        const auto r = blis::as_vector_ref(x);
        std::vector<T> e;
        for (std::size_t i = 0; i < r.view().extent(0); ++i)
            e.push_back(r.conjugation == blis::conj::conjugate
                            ? conj_if_complex(r.view()[i])
                            : r.view()[i]);
        return e;
    };

    // Every diagonal of a, inside and just outside it, as op t applies a:
    // its elements, and diagonal axpy through BLIS's own bli_axpyd and
    // through the vector agree.
    auto check_diagonals = [&]<trans t>(auto a)
    {
        const auto op =
            blis::matrix_ref<decltype(a), blis::structure::general, t>(a);
        const dim r = op.rows();
        const dim c = op.cols();
        for (dim k = -r - 1; k <= c + 1; ++k)
        {
            CAPTURE(t, k);
            const auto d = blis::diagonal(op, k);
            CHECK(elements(d.vector()) == expected(a, t, k));

            auto b1 = values<T>(static_cast<std::size_t>(r * c), 2);
            auto b2 = b1;
            const auto b = [&](std::vector<T>& buf)
            {
                return blis::diagonal(cmatrix<T>(buf.data(),
                                                 static_cast<std::size_t>(r),
                                                 static_cast<std::size_t>(c)),
                                      k);
            };
            REQUIRE(blis::axpy(alpha, d, b(b1)));
            REQUIRE(blis::axpy(alpha, d.vector(), b(b2).vector()));
            CHECK(b1 == b2);
        }
    };
    auto check_layout = [&](auto a)
    {
        check_diagonals.template operator()<trans::none>(a);
        check_diagonals.template operator()<trans::transpose>(a);
        check_diagonals.template operator()<trans::conjugate>(a);
        check_diagonals.template operator()<trans::conj_transpose>(a);
    };

    SECTION("elements, as bli_axpyd reads them")
    {
        check_layout(right);
        check_layout(left);
        check_layout(gaps);
    }

    SECTION("offsets far outside the matrix")
    {
        for (const dim k :
             {std::numeric_limits<dim>::min(), std::numeric_limits<dim>::max()})
        {
            CHECK(blis::diagonal(gaps, k).vector().extent(0) == 0);
            CHECK(
                blis::diagonal(blis::adjoint(gaps), k).vector().view().extent(0)
                == 0);
        }
        CHECK(
            blis::norm_1(blis::diagonal(matrix<T>(abuf.data(), m, 0)).vector())
                .value()
            == 0);
    }
}

TEMPLATE_TEST_CASE("operations BLIS lacks, on a diagonal as a vector",
                   "[level1]",
                   float,
                   double,
                   cfloat,
                   cdouble)
{
    using T = TestType;
    using blis::dim;
    using blis::trans;
    using strided = mdspan<T, dextents<std::size_t, 2>, layout_stride>;
    constexpr std::size_t m = 4;
    constexpr std::size_t n = 3;
    const T alpha = value<T>(3, 4);
    const T beta = value<T>(1, 5);

    // Diagonal k of a, m x n with rows 2 apart and columns 11 apart, and of
    // b, an n x m matrix read through its transpose.
    const auto k = GENERATE(as<dim>{}, -2, 0, 1);
    CAPTURE(k);
    auto abuf = values<T>(1 + 11 * n, 1);
    const auto a0buf = abuf;
    const auto mapping = layout_stride::mapping<dextents<std::size_t, 2>>(
        dextents<std::size_t, 2>(m, n),
        std::array<std::size_t, 2>{2, 11});
    const strided gaps(abuf.data() + 1, mapping);
    const mdspan<const T, dextents<std::size_t, 2>, layout_stride> a0(
        a0buf.data() + 1,
        mapping);
    auto bbuf = values<T>(n * m, 2);
    const auto b0buf = bbuf;
    const matrix<T> b(bbuf.data(), n, m);
    const matrix<const T> b0(b0buf.data(), n, m);
    const auto on = [&](std::size_t i, std::size_t j)
    { return static_cast<dim>(j) == static_cast<dim>(i) + k; };

    SECTION("axpby")
    {
        REQUIRE(blis::axpby(alpha,
                            blis::diagonal(blis::conjugate(gaps), k).vector(),
                            beta,
                            blis::diagonal(blis::transpose(b), k).vector()));
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t j = 0; j < n; ++j)
                check_close(
                    b[j, i],
                    on(i, j)
                        ? beta * b0[j, i] + alpha * conj_if_complex(a0[i, j])
                        : b0[j, i]);
    }

    SECTION("swap_elements")
    {
        REQUIRE(blis::swap_elements(
            blis::diagonal(gaps, k).vector(),
            blis::diagonal(blis::transpose(b), k).vector()));
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t j = 0; j < n; ++j)
            {
                CHECK(gaps[i, j] == (on(i, j) ? b0[j, i] : a0[i, j]));
                CHECK(b[j, i] == (on(i, j) ? a0[i, j] : b0[j, i]));
            }
    }

    SECTION("norms, abs_sum, index_of_max_abs")
    {
        const auto d = blis::diagonal(blis::conjugate(gaps), k).vector();
        std::vector<T> e;
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t j = 0; j < n; ++j)
                if (on(i, j))
                    e.push_back(conj_if_complex(a0[i, j]));
        REQUIRE(!e.empty());
        // BLAS's |x|: |Re x| + |Im x| for complex x.
        auto abs1 = [](T v)
        {
            if constexpr (blis::complex_scalar<T>)
                return std::abs(static_cast<double>(v.real()))
                     + std::abs(static_cast<double>(v.imag()));
            else
                return std::abs(static_cast<double>(v));
        };
        double sum = 0;
        double max = 0;
        double ss = 0;
        double asum = 0;
        std::size_t imax = 0;
        for (std::size_t i = 0; i < e.size(); ++i)
        {
            const auto mag = static_cast<double>(std::abs(e[i]));
            sum += mag;
            max = std::max(max, mag);
            ss += mag * mag;
            asum += abs1(e[i]);
            if (abs1(e[i]) > abs1(e[imax]))
                imax = i;
        }
        const double tol = tolerance<T>();
        using Catch::Matchers::WithinAbs;
        CHECK_THAT(blis::norm_1(d).value(), WithinAbs(sum, tol));
        CHECK_THAT(blis::norm_inf(d).value(), WithinAbs(max, tol));
        CHECK_THAT(blis::norm_f(d).value(), WithinAbs(std::sqrt(ss), tol));
        CHECK_THAT(blis::abs_sum(d).value(), WithinAbs(asum, tol));
        CHECK(blis::index_of_max_abs(d).value() == static_cast<dim>(imax));
    }
}

namespace
{

/// Checks an operation `call(a, b)` that sets b to f(a, b) element by
/// element: on vectors, on general and triangular matrices, and on
/// diagonals, with a source conjugated and, for matrices, transposed.
template <class T, class Call, class F> void check_elementwise(Call call, F f)
{
    using blis::dim;
    using blis::trans;

    SECTION("vector")
    {
        // y is every other element of a buffer twice as long.
        constexpr std::size_t n = 7;
        const auto x = values<T>(n, 1);
        auto ybuf = values<T>(2 * n, 2);
        const auto y0buf = ybuf;
        const layout_stride::mapping<dextents<std::size_t, 1>> every_other(
            dextents<std::size_t, 1>(n),
            std::array<std::size_t, 1>{2});
        REQUIRE(call(
            blis::conjugate(vector<const T>(x.data(), n)),
            mdspan<T, dextents<std::size_t, 1>, layout_stride>(ybuf.data(),
                                                               every_other)));
        for (std::size_t i = 0; i < n; ++i)
        {
            check_close(ybuf[2 * i], f(conj_if_complex(x[i]), y0buf[2 * i]));
            CHECK(ybuf[2 * i + 1] == y0buf[2 * i + 1]);
        }
    }

    // a is n x m, row-major; b is m x n, column-major.
    constexpr std::size_t m = 4;
    constexpr std::size_t n = 3;
    const auto abuf = values<T>(n * m, 1);
    const matrix<const T> a(abuf.data(), n, m);
    auto bbuf = values<T>(m * n, 2);
    const auto b0buf = bbuf;
    const cmatrix<T> b(bbuf.data(), m, n);
    const cmatrix<const T> b0(b0buf.data(), m, n);

    SECTION("matrix")
    {
        REQUIRE(call(blis::adjoint(a), b));
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t j = 0; j < n; ++j)
                check_close(b[i, j],
                            f(at(a, trans::conj_transpose, i, j), b0[i, j]));
    }

    SECTION("triangular")
    {
        // The upper triangle of a's left n x n block, transposed: only the
        // lower triangle of b's top n x n block is written, with its
        // diagonal unless it is unit.
        const auto diag = GENERATE(blis::diag::non_unit, blis::diag::unit);
        const auto sq =
            mdspan<const T, dextents<std::size_t, 2>, layout_stride>(
                abuf.data(),
                layout_stride::mapping<dextents<std::size_t, 2>>(
                    dextents<std::size_t, 2>(n, n),
                    std::array<std::size_t, 2>{m, 1}));
        const auto bsq = mdspan<T, dextents<std::size_t, 2>, layout_stride>(
            bbuf.data(),
            layout_stride::mapping<dextents<std::size_t, 2>>(
                dextents<std::size_t, 2>(n, n),
                std::array<std::size_t, 2>{1, m}));
        REQUIRE(
            call(blis::transpose(blis::triangular(sq, blis::uplo::upper, diag)),
                 bsq));
        const std::size_t first = diag == blis::diag::unit ? 1 : 0;
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t j = 0; j < n; ++j)
            {
                if (i < n && i >= j + first)
                    check_close(b[i, j], f(sq[j, i], b0[i, j]));
                else
                    CHECK(b[i, j] == b0[i, j]);
            }
    }

    SECTION("diagonal")
    {
        // Diagonal k of b from diagonal k of a^H, inside the matrices or
        // outside them; nothing else changes.
        const auto k = GENERATE(as<dim>{}, -2, 0, 1, 3);
        REQUIRE(
            call(blis::diagonal(blis::adjoint(a), k), blis::diagonal(b, k)));
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t j = 0; j < n; ++j)
            {
                if (static_cast<dim>(j) == static_cast<dim>(i) + k)
                    check_close(
                        b[i, j],
                        f(at(a, trans::conj_transpose, i, j), b0[i, j]));
                else
                    CHECK(b[i, j] == b0[i, j]);
            }
    }
}

/// values(), with every zero replaced by one.
template <class T> std::vector<T> nonzero_values(std::size_t n, int seed)
{
    auto v = values<T>(n, seed);
    std::ranges::replace(v, T{}, T(1));
    return v;
}

} // namespace

TEMPLATE_TEST_CASE("add", "[level1]", float, double, cfloat, cdouble)
{
    using T = TestType;
    check_elementwise<T>([](auto a, auto b) { return blis::add(a, b); },
                         [](T a, T b) { return b + a; });
}

TEMPLATE_TEST_CASE("sub", "[level1]", float, double, cfloat, cdouble)
{
    using T = TestType;
    check_elementwise<T>([](auto a, auto b) { return blis::sub(a, b); },
                         [](T a, T b) { return b - a; });
}

TEMPLATE_TEST_CASE("xpby", "[level1]", float, double, cfloat, cdouble)
{
    using T = TestType;
    // With a zero beta, BLIS copies the source instead.
    const T beta = GENERATE(false, true) ? value<T>(1, 5) : T{};
    check_elementwise<T>([&](auto a, auto b) { return blis::xpby(a, beta, b); },
                         [&](T a, T b) { return a + beta * b; });
}

TEMPLATE_TEST_CASE("scal into another operand",
                   "[level1]",
                   float,
                   double,
                   cfloat,
                   cdouble)
{
    using T = TestType;
    // With a zero alpha, BLIS sets the output instead, and on a matrix sets
    // the triangle of the source as stored: famlies passes a transposed
    // source as its applied triangle.
    const T alpha = GENERATE(false, true) ? value<T>(3, 4) : T{};
    check_elementwise<T>([&](auto a, auto b)
                         { return blis::scal(alpha, a, b); },
                         [&](T a, T) { return alpha * a; });
}

TEMPLATE_TEST_CASE("invscal", "[level1]", float, double, cfloat, cdouble)
{
    using T = TestType;
    using blis::dim;
    constexpr std::size_t m = 4;
    constexpr std::size_t n = 3;
    // A zero alpha leaves the operand unchanged, as BLIS does.
    const T alpha = GENERATE(false, true) ? value<T>(1, 4) : T{};
    const auto expected = [&](T v) { return alpha == T{} ? v : v / alpha; };

    SECTION("vector")
    {
        // x is every other element.
        auto buf = values<T>(2 * n, 1);
        const auto buf0 = buf;
        REQUIRE(
            blis::invscal(alpha,
                          mdspan<T, dextents<std::size_t, 1>, layout_stride>(
                              buf.data(),
                              layout_stride::mapping<dextents<std::size_t, 1>>(
                                  dextents<std::size_t, 1>(n),
                                  std::array<std::size_t, 1>{2}))));
        for (std::size_t i = 0; i < n; ++i)
        {
            check_close(buf[2 * i], expected(buf0[2 * i]));
            CHECK(buf[2 * i + 1] == buf0[2 * i + 1]);
        }
    }

    auto abuf = values<T>(m * n, 2);
    const auto a0buf = abuf;
    const cmatrix<T> a(abuf.data(), m, n);
    const cmatrix<const T> a0(a0buf.data(), m, n);

    SECTION("matrix")
    {
        REQUIRE(blis::invscal(alpha, a));
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t j = 0; j < n; ++j)
                check_close(a[i, j], expected(a0[i, j]));
    }

    SECTION("diagonal")
    {
        const auto k = GENERATE(as<dim>{}, -3, -1, 0, 2, 3);
        REQUIRE(blis::invscal(alpha, blis::diagonal(a, k)));
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t j = 0; j < n; ++j)
            {
                if (static_cast<dim>(j) == static_cast<dim>(i) + k)
                    check_close(a[i, j], expected(a0[i, j]));
                else
                    CHECK(a[i, j] == a0[i, j]);
            }
    }
}

TEMPLATE_TEST_CASE("invert", "[level1]", float, double, cfloat, cdouble)
{
    using T = TestType;
    using blis::dim;
    constexpr std::size_t m = 3;
    constexpr std::size_t n = 4;

    SECTION("vector")
    {
        // x is every third element, from the second.
        auto buf = nonzero_values<T>(3 * n, 1);
        const auto buf0 = buf;
        REQUIRE(blis::invert(mdspan<T, dextents<std::size_t, 1>, layout_stride>(
            buf.data() + 1,
            layout_stride::mapping<dextents<std::size_t, 1>>(
                dextents<std::size_t, 1>(n),
                std::array<std::size_t, 1>{3}))));
        for (std::size_t i = 0; i < 3 * n; ++i)
        {
            if (i % 3 == 1)
                check_close(buf[i], T(1) / buf0[i]);
            else
                CHECK(buf[i] == buf0[i]);
        }
    }

    SECTION("diagonal")
    {
        auto abuf = nonzero_values<T>(m * n, 2);
        const auto a0buf = abuf;
        const matrix<T> a(abuf.data(), m, n);
        const matrix<const T> a0(a0buf.data(), m, n);
        const auto k = GENERATE(as<dim>{}, -3, -1, 0, 2, 4);
        REQUIRE(blis::invert(blis::diagonal(a, k)));
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t j = 0; j < n; ++j)
            {
                if (static_cast<dim>(j) == static_cast<dim>(i) + k)
                    check_close(a[i, j], T(1) / a0[i, j]);
                else
                    CHECK(a[i, j] == a0[i, j]);
            }
    }
}

TEMPLATE_TEST_CASE("operations BLIS lacks, on a whole matrix",
                   "[level1]",
                   float,
                   double,
                   cfloat,
                   cdouble)
{
    using T = TestType;
    constexpr std::size_t m = 4;
    constexpr std::size_t n = 3;
    const T alpha = value<T>(3, 4);
    const T beta = value<T>(1, 5);

    // Every pairing of storage orders: the operands are walked by rows only
    // if both are stored by rows.
    const bool a_by_columns = GENERATE(true, false);
    const bool b_by_columns = GENERATE(true, false);
    CAPTURE(a_by_columns, b_by_columns);
    auto abuf = nonzero_values<T>(m * n, 1);
    const auto a0buf = abuf;
    auto bbuf = nonzero_values<T>(m * n, 2);
    const auto b0buf = bbuf;
    const auto b = strided(bbuf.data(), m, n, b_by_columns);
    const auto b0 = strided(b0buf.data(), m, n, b_by_columns);

    SECTION("axpby")
    {
        // a holds A^H, n x m.
        const auto a = strided(abuf.data(), n, m, a_by_columns);
        const auto a0 = strided(a0buf.data(), n, m, a_by_columns);
        REQUIRE(blis::axpby(alpha, blis::adjoint(a), beta, b));
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t j = 0; j < n; ++j)
                check_close(
                    b[i, j],
                    beta * b0[i, j] + alpha * conj_if_complex(a0[j, i]));
    }

    SECTION("swap_elements")
    {
        const auto a = strided(abuf.data(), m, n, a_by_columns);
        const auto a0 = strided(a0buf.data(), m, n, a_by_columns);
        REQUIRE(blis::swap_elements(a, b));
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t j = 0; j < n; ++j)
            {
                CHECK(a[i, j] == b0[i, j]);
                CHECK(b[i, j] == a0[i, j]);
            }
    }

    SECTION("invert")
    {
        REQUIRE(blis::invert(b));
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t j = 0; j < n; ++j)
                check_close(b[i, j], T(1) / b0[i, j]);
    }

    SECTION("abs_sum")
    {
        // Transposing or conjugating does not change the sum.
        blis::real_t<T> sum = 0;
        for (const T v : b0buf)
            sum += std::abs(std::real(v)) + std::abs(std::imag(v));
        check_close(blis::abs_sum(b).value(), sum);
        check_close(blis::abs_sum(blis::adjoint(b)).value(), sum);
    }

    SECTION("elements outside the view are left alone")
    {
        // a is m x n with rows 2 apart and columns 11 apart, from the second
        // element.
        auto gbuf = nonzero_values<T>(1 + 11 * n, 3);
        const auto g0buf = gbuf;
        const auto mapping = layout_stride::mapping<dextents<std::size_t, 2>>(
            dextents<std::size_t, 2>(m, n),
            std::array<std::size_t, 2>{2, 11});
        const mdspan<T, dextents<std::size_t, 2>, layout_stride> a(gbuf.data()
                                                                       + 1,
                                                                   mapping);
        REQUIRE(blis::swap_elements(a, b));
        REQUIRE(blis::invert(a));
        for (std::size_t k = 0; k < gbuf.size(); ++k)
        {
            const std::size_t i = (k - 1) % 11 / 2;
            const std::size_t j = (k - 1) / 11;
            if (k >= 1 && (k - 1) % 11 % 2 == 0 && i < m && j < n)
            {
                check_close(gbuf[k], T(1) / b0[i, j]);
                CHECK(b[i, j] == g0buf[k]);
            }
            else
                CHECK(gbuf[k] == g0buf[k]);
        }
    }
}

TEMPLATE_TEST_CASE("shift", "[level1]", float, double, cfloat, cdouble)
{
    using T = TestType;
    using blis::dim;
    constexpr std::size_t m = 4;
    constexpr std::size_t n = 3;
    const T alpha = value<T>(3, 4);

    auto abuf = values<T>(m * n, 1);
    const auto a0buf = abuf;
    const cmatrix<T> a(abuf.data(), m, n);
    const cmatrix<const T> a0(a0buf.data(), m, n);
    const auto k = GENERATE(as<dim>{}, -4, -2, 0, 1, 3);
    REQUIRE(blis::shift(alpha, blis::diagonal(a, k)));
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < n; ++j)
        {
            if (static_cast<dim>(j) == static_cast<dim>(i) + k)
                check_close(a[i, j], a0[i, j] + alpha);
            else
                CHECK(a[i, j] == a0[i, j]);
        }
}

TEMPLATE_TEST_CASE("set_imag", "[level1]", cfloat, cdouble)
{
    using T = TestType;
    using R = blis::real_t<T>;
    using blis::dim;
    constexpr std::size_t m = 3;
    constexpr std::size_t n = 4;
    const R alpha = R(-1.5);

    auto abuf = values<T>(m * n, 1);
    const auto a0buf = abuf;
    const matrix<T> a(abuf.data(), m, n);
    const matrix<const T> a0(a0buf.data(), m, n);
    const auto k = GENERATE(as<dim>{}, -3, -1, 0, 2, 4);
    REQUIRE(blis::set_imag(alpha, blis::diagonal(a, k)));
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < n; ++j)
        {
            if (static_cast<dim>(j) == static_cast<dim>(i) + k)
                CHECK(a[i, j] == T(a0[i, j].real(), alpha));
            else
                CHECK(a[i, j] == a0[i, j]);
        }
}

TEMPLATE_TEST_CASE("dot with scales",
                   "[level1]",
                   float,
                   double,
                   cfloat,
                   cdouble)
{
    using T = TestType;
    constexpr std::size_t n = 9;
    const auto x = values<T>(n, 1);
    const auto y = values<T>(n, 2);
    const vector<const T> xv(x.data(), n);
    const vector<const T> yv(y.data(), n);
    const T alpha = value<T>(3, 4);
    const T beta = GENERATE(false, true) ? value<T>(1, 5) : T{};
    const T rho = value<T>(2, 6);

    T conjugated{};
    for (std::size_t i = 0; i < n; ++i)
        conjugated += x[i] * conj_if_complex(y[i]);

    check_close(blis::dot(alpha, xv, blis::conjugate(yv), beta, rho).value(),
                beta * rho + alpha * conjugated);
    // Empty vectors leave the scaled rho.
    check_close(blis::dot(alpha,
                          vector<const T>(x.data(), 0),
                          vector<const T>(y.data(), 0),
                          beta,
                          rho)
                    .value(),
                beta * rho);
}
