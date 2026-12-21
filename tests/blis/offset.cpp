// Structured operands whose triangle is bounded by a diagonal other than the
// main one: the operations BLIS computes them with, checked against a naive
// loop, and every other operation that takes them, which must reject them.

#include <famlies/blis.hpp>

#include "blis/testing.hpp"

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <functional>
#include <string>
#include <vector>

using namespace famlies::testing;

namespace
{

using blis::diag;
using blis::dim;
using blis::side;
using blis::trans;
using blis::uplo;
using famlies::errc;

/// Whether stored element (i, j) is in triangle t bounded by diagonal k.
bool in(uplo t, dim k, std::size_t i, std::size_t j)
{
    const dim d = static_cast<dim>(j) - static_cast<dim>(i);
    return t == uplo::lower ? d <= k : d >= k;
}

/// Whether stored element (i, j) is on diagonal k.
bool on(dim k, std::size_t i, std::size_t j)
{ return static_cast<dim>(j) - static_cast<dim>(i) == k; }

/// Applies f to op t of a, for t known only at run time.
template <class A, class F> auto with_op(A a, trans t, F f)
{
    switch (t)
    {
        case trans::none:      return f(a);
        case trans::transpose: return f(blis::transpose(a));
        case trans::conjugate: return f(blis::conjugate(a));
        default:               return f(blis::adjoint(a));
    }
}

/// Whether r failed with offset_mismatch on subject `what`.
bool rejected(const famlies::result<>& r, const char* what)
{
    return !r
        && r.error().code()
        == errc::offset_mismatch
        && std::string(r.error().subject())
        == what;
}

} // namespace

TEMPLATE_TEST_CASE("Level 1m operations honour a triangle's diagonal offset",
                   "[offset]",
                   double,
                   cdouble)
{
    using T = TestType;
    // Larger than BLIS's register blocks, and rectangular.
    constexpr std::size_t m = 13; // rows of B, and of A as applied
    constexpr std::size_t n = 10; // columns
    const dim k = GENERATE(as<dim>{}, -14, -3, -1, 0, 1, 2, 5, 11);
    const uplo t = GENERATE(uplo::lower, uplo::upper);
    const diag d = GENERATE(diag::non_unit, diag::unit);
    const trans ta = GENERATE(trans::none, trans::conj_transpose);
    const bool a_by_columns = GENERATE(false, true);
    const bool b_by_columns = GENERATE(false, true);
    CAPTURE(k, t, d, ta, a_by_columns, b_by_columns);

    const bool tr = blis::is_transposed(ta);
    const auto abuf = values<T>(m * n, 1);
    const auto a = tr ? strided(abuf.data(), n, m, a_by_columns)
                      : strided(abuf.data(), m, n, a_by_columns);
    const auto ref = blis::triangular(a, t, d, k);
    const auto b0buf = values<T>(m * n, 2);
    const auto b0 = strided(b0buf.data(), m, n, b_by_columns);
    const T alpha = value<T>(3, 4);
    const T beta = value<T>(5, 6);

    // Element (i, j) of B after the operation: f of B's and op(A)'s elements
    // inside the triangle, minus diagonal k if it is unit; B's elsewhere.
    const auto check = [&](const auto& b, auto f)
    {
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t j = 0; j < n; ++j)
            {
                const std::size_t si = tr ? j : i;
                const std::size_t sj = tr ? i : j;
                const bool written =
                    in(t, k, si, sj) && !(d == diag::unit && on(k, si, sj));
                if (written)
                    check_close(b[i, j], f(b0[i, j], at(a, ta, i, j)));
                else
                    CHECK(b[i, j] == b0[i, j]);
            }
    };
    const auto run = [&](auto op, auto f)
    {
        auto bbuf = b0buf;
        const auto b = strided(bbuf.data(), m, n, b_by_columns);
        REQUIRE(with_op(ref, ta, [&](auto x) { return op(x, b); }));
        check(b, f);
    };

    SECTION("axpy")
    {
        run([&](auto x, auto b) { return blis::axpy(alpha, x, b); },
            [&](T bij, T aij) { return bij + alpha * aij; });
    }
    SECTION("add")
    {
        run([&](auto x, auto b) { return blis::add(x, b); },
            [&](T bij, T aij) { return bij + aij; });
    }
    SECTION("sub")
    {
        run([&](auto x, auto b) { return blis::sub(x, b); },
            [&](T bij, T aij) { return bij - aij; });
    }
    SECTION("xpby")
    {
        run([&](auto x, auto b) { return blis::xpby(x, beta, b); },
            [&](T bij, T aij) { return beta * bij + aij; });
    }
    SECTION("copy")
    {
        run([&](auto x, auto b) { return blis::copy(x, b); },
            [&](T, T aij) { return aij; });
    }
    SECTION("scal")
    {
        run([&](auto x, auto b) { return blis::scal(alpha, x, b); },
            [&](T, T aij) { return alpha * aij; });
    }
    SECTION("scal by zero")
    {
        run([&](auto x, auto b) { return blis::scal(T{}, x, b); },
            [&](T, T) { return T{}; });
    }
}

TEMPLATE_TEST_CASE("matrix norms honour a triangle's diagonal offset",
                   "[offset]",
                   double,
                   cdouble)
{
    using T = TestType;
    using R = blis::real_t<T>;
    constexpr std::size_t m = 13;
    constexpr std::size_t n = 10;
    const dim k = GENERATE(as<dim>{}, -14, -3, -1, 1, 2, 5, 11);
    const uplo t = GENERATE(uplo::lower, uplo::upper);
    const bool tr = GENERATE(false, true);
    CAPTURE(k, t, tr);

    const auto abuf = values<T>(m * n, 1);
    const auto a = tr ? cmatrix<const T>(abuf.data(), n, m)
                      : cmatrix<const T>(abuf.data(), m, n);

    // The m x n matrix as applied, zero outside the triangle.
    std::vector<R> mag(m * n, 0);
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < n; ++j)
        {
            const std::size_t si = tr ? j : i;
            const std::size_t sj = tr ? i : j;
            if (in(t, k, si, sj))
                mag[i * n + j] = std::abs(tr ? a[j, i] : a[i, j]);
        }
    R frob = 0;
    R one = 0;
    R inf = 0;
    for (std::size_t i = 0; i < m; ++i)
    {
        R row = 0;
        for (std::size_t j = 0; j < n; ++j)
        {
            frob += mag[i * n + j] * mag[i * n + j];
            row += mag[i * n + j];
        }
        inf = std::max(inf, row);
    }
    for (std::size_t j = 0; j < n; ++j)
    {
        R col = 0;
        for (std::size_t i = 0; i < m; ++i) col += mag[i * n + j];
        one = std::max(one, col);
    }

    const auto norms = [&](auto x)
    {
        const auto f = blis::norm_f(x);
        const auto o = blis::norm_1(x);
        const auto i = blis::norm_inf(x);
        REQUIRE(f);
        REQUIRE(o);
        REQUIRE(i);
        check_close(*f, std::sqrt(frob));
        check_close(*o, one);
        check_close(*i, inf);
    };
    const auto ref = blis::triangular(a, t, diag::non_unit, k);
    if (tr)
        norms(blis::transpose(ref));
    else
        norms(ref);

    SECTION("a unit diagonal with an offset is rejected")
    {
        const cmatrix<const T> square(abuf.data(), n, n);
        const auto unit = blis::triangular(square, t, diag::unit, k);
        CHECK(rejected(blis::norm_f(unit).transform([](R) {}), "a"));
        CHECK(rejected(blis::norm_1(unit).transform([](R) {}), "a"));
        CHECK(rejected(blis::norm_inf(unit).transform([](R) {}), "a"));
    }
}

TEMPLATE_TEST_CASE("rank-k updates honour the diagonal offset of C",
                   "[offset]",
                   double,
                   cdouble)
{
    using T = TestType;
    constexpr std::size_t n = 13;
    constexpr std::size_t r = 4;
    const dim k = GENERATE(as<dim>{}, -14, -3, -1, 1, 2, 11);
    const uplo t = GENERATE(uplo::lower, uplo::upper);
    // A and B stored as they are applied, or transposed and applied as their
    // transposes; C stored by rows or by columns.
    const bool transposed = GENERATE(false, true);
    const bool by_columns = GENERATE(false, true);
    CAPTURE(k, t, transposed, by_columns);

    const auto abuf = values<T>(n * r, 1);
    const auto bbuf = values<T>(n * r, 2);
    const auto as = transposed ? matrix<const T>(abuf.data(), r, n)
                               : matrix<const T>(abuf.data(), n, r);
    const auto bs = transposed ? matrix<const T>(bbuf.data(), r, n)
                               : matrix<const T>(bbuf.data(), n, r);
    // Element (i, p) of X as applied.
    const auto el = [&](auto x, std::size_t i, std::size_t p)
    { return transposed ? x[p, i] : x[i, p]; };
    // Calls f with A and B as applied.
    const auto with_ab = [&](auto f)
    {
        return transposed ? f(blis::transpose(as), blis::transpose(bs))
                          : f(as, bs);
    };
    const auto c0buf = values<T>(n * n, 3);
    const auto c0 = strided(c0buf.data(), n, n, by_columns);
    const T alpha = value<T>(3, 4);
    const T beta = value<T>(5, 6);

    // Element (i, j) of X Y^T.
    const auto outer = [&](auto x, auto y, std::size_t i, std::size_t j)
    {
        T v{};
        for (std::size_t p = 0; p < r; ++p) v += el(x, i, p) * el(y, j, p);
        return v;
    };
    const auto check = [&](const auto& c, auto f)
    {
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j)
            {
                if (in(t, k, i, j))
                    check_close(c[i, j], f(i, j));
                else
                    CHECK(c[i, j] == c0[i, j]);
            }
    };

    SECTION("syrk")
    {
        auto cbuf = c0buf;
        const auto c = strided(cbuf.data(), n, n, by_columns);
        REQUIRE(with_ab(
            [&](auto a, auto)
            { return blis::syrk(alpha, a, beta, blis::symmetric(c, t, k)); }));
        check(c,
              [&](std::size_t i, std::size_t j)
              { return beta * c0[i, j] + alpha * outer(as, as, i, j); });
    }

    SECTION("syr2k")
    {
        auto cbuf = c0buf;
        const auto c = strided(cbuf.data(), n, n, by_columns);
        REQUIRE(with_ab(
            [&](auto a, auto b)
            {
                return blis::syr2k(alpha, a, b, beta, blis::symmetric(c, t, k));
            }));
        check(c,
              [&](std::size_t i, std::size_t j)
              {
                  return beta
                       * c0[i, j]
                       + alpha
                       * outer(as, bs, i, j)
                       + alpha
                       * outer(bs, as, i, j);
              });
    }

    if constexpr (!blis::complex_scalar<T>)
    {
        SECTION("herk and her2k, real")
        {
            auto cbuf = c0buf;
            const auto c = strided(cbuf.data(), n, n, by_columns);
            REQUIRE(with_ab(
                [&](auto a, auto)
                {
                    return blis::herk(alpha, a, beta, blis::hermitian(c, t, k));
                }));
            check(c,
                  [&](std::size_t i, std::size_t j)
                  { return beta * c0[i, j] + alpha * outer(as, as, i, j); });

            auto c2buf = c0buf;
            const auto c2 = strided(c2buf.data(), n, n, by_columns);
            REQUIRE(with_ab(
                [&](auto a, auto b)
                {
                    return blis::her2k(alpha,
                                       a,
                                       b,
                                       beta,
                                       blis::hermitian(c2, t, k));
                }));
            check(c2,
                  [&](std::size_t i, std::size_t j)
                  {
                      return beta
                           * c0[i, j]
                           + alpha
                           * outer(as, bs, i, j)
                           + alpha
                           * outer(bs, as, i, j);
                  });
        }
    }
}

namespace
{

/// Checks herk and her2k into triangle t of an n x n complex C, bounded by
/// diagonal k, against a loop in complex double. A and B have r columns and
/// are applied with ta and tb.
template <class TA, class TB, class TC> struct hermitian_update
{
    std::size_t n;
    std::size_t r;
    dim k;
    uplo t;
    trans ta;
    trans tb;
    bool by_columns;
    cdouble alpha; // herk takes the real part
    double beta;
    blis::runtime rt = {};

    void check() const
    {
        const auto abuf = values<TA>(n * r, 1);
        const auto bbuf = values<TB>(n * r, 2);
        const auto a = stored(abuf, ta);
        const auto b = stored(bbuf, tb);
        // The product X Y^H.
        const auto outer = [&](auto x, trans tx, auto y, trans ty)
        {
            std::vector<cdouble> v(n * n);
            for (std::size_t i = 0; i < n; ++i)
                for (std::size_t j = 0; j < n; ++j)
                    for (std::size_t p = 0; p < r; ++p)
                        v[i * n + j] += cdouble(at(x, tx, i, p))
                                      * std::conj(cdouble(at(y, ty, j, p)));
            return v;
        };
        using R = blis::real_t<TC>;
        const auto aa = outer(a, ta, a, ta);
        run(
            [&](auto c)
            {
                return with_op(
                    a,
                    ta,
                    [&](auto x)
                    { return blis::herk(R(alpha.real()), x, R(beta), c, rt); });
            },
            [&](std::size_t ij) { return alpha.real() * aa[ij]; });
        const auto ab = outer(a, ta, b, tb);
        const auto ba = outer(b, tb, a, ta);
        run(
            [&](auto c)
            {
                return with_op(a,
                               ta,
                               [&](auto x)
                               {
                                   return with_op(b,
                                                  tb,
                                                  [&](auto y)
                                                  {
                                                      return blis::her2k(
                                                          TC(alpha),
                                                          x,
                                                          y,
                                                          R(beta),
                                                          c,
                                                          rt);
                                                  });
                               });
            },
            [&](std::size_t ij)
            { return alpha * ab[ij] + std::conj(alpha) * ba[ij]; });
    }

  private:
    template <class T> auto stored(const std::vector<T>& buf, trans op) const
    {
        return blis::is_transposed(op) ? matrix<const T>(buf.data(), r, n)
                                       : matrix<const T>(buf.data(), n, r);
    }

    /// Runs op on C and compares with beta C + product, whose main diagonal
    /// is real. C's own has imaginary parts, which must go only if the
    /// triangle holds them.
    template <class Op, class F> void run(Op op, F product) const
    {
        const auto c0buf = values<TC>(n * n, 4);
        auto cbuf = c0buf;
        const auto c0 = strided(c0buf.data(), n, n, by_columns);
        const auto c = strided(cbuf.data(), n, n, by_columns);
        if (n != 0)
            REQUIRE(c0[0, 0].imag() != 0);
        REQUIRE(op(blis::hermitian(c, t, k)));
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j)
            {
                if (!in(t, k, i, j))
                {
                    CHECK(c[i, j] == c0[i, j]);
                    continue;
                }
                const cdouble e = beta * cdouble(c0[i, j]) + product(i * n + j);
                // Relative to the precisions computed in.
                const double tol = tolerance<TC>() * std::max(1.0, std::abs(e));
                CHECK(std::abs(cdouble(c[i, j]).real() - e.real()) <= tol);
                if (i == j)
                    CHECK(c[i, j].imag() == 0);
                else
                    CHECK(std::abs(cdouble(c[i, j]).imag() - e.imag()) <= tol);
            }
    }
};

} // namespace

TEMPLATE_TEST_CASE("herk and her2k honour the diagonal offset of a complex C",
                   "[offset]",
                   (hermitian_update<cfloat, cfloat, cfloat>),
                   (hermitian_update<cdouble, cdouble, cdouble>),
                   (hermitian_update<double, cfloat, cdouble>),
                   (hermitian_update<cdouble, float, cfloat>))
{
    TestType u{
        .n = 13,
        .r = 4,
        .k = GENERATE(as<dim>{},
          -14, -13, -3, -1, 0, 1, 2, 11, 13, 14),
        .t = GENERATE(uplo::lower, uplo::upper),
        .ta = trans::none,
        .tb = trans::none,
        .by_columns = GENERATE(false, true),
        .alpha = {0.75, -0.5},
        .beta = -1.25,
    };
    CAPTURE(u.k, u.t, u.by_columns);

    SECTION("A and B transposed or conjugated")
    {
        for (const trans ta : {trans::none,
                               trans::transpose,
                               trans::conjugate,
                               trans::conj_transpose})
            for (const trans tb : {trans::none,
                                   trans::transpose,
                                   trans::conjugate,
                                   trans::conj_transpose})
            {
                CAPTURE(ta, tb);
                u.ta = ta;
                u.tb = tb;
                u.check();
            }
    }
    SECTION("zero alpha or beta")
    {
        const cdouble alpha = u.alpha;
        u.alpha = 0;
        u.check();
        u.beta = 0;
        u.check();
        u.alpha = alpha;
        u.check();
    }
    SECTION("A and B without columns")
    {
        u.r = 0;
        u.check();
    }
    SECTION("small C")
    {
        for (const std::size_t n : {0uz, 1uz, 2uz})
        {
            CAPTURE(n);
            u.n = n;
            u.check();
        }
    }
}

TEST_CASE("herk and her2k with a diagonal offset take a runtime", "[offset]")
{
    using blis::runtime;
    // Large enough for BLIS to divide among threads.
    hermitian_update<cdouble, cdouble, cdouble> u{
        .n = 150,
        .r = 40,
        .k = GENERATE(as<dim>{},
          -20, 20),
        .t = GENERATE(uplo::lower, uplo::upper),
        .ta = trans::none,
        .tb = trans::conj_transpose,
        .by_columns = false,
        .alpha = {0.75, -0.5},
        .beta = -1.25,
    };
    CAPTURE(u.k, u.t);
    for (const runtime& rt :
         {runtime{}, runtime::threads(4), runtime::ways(2, 2, 1, 1)})
    {
        u.rt = rt;
        u.check();
    }
}

TEMPLATE_TEST_CASE(
    "operations BLIS computes with the main diagonal reject an " "offset",
    "[offset]",
    double,
    cdouble)
{
    using T = TestType;
    using R = blis::real_t<T>;
    constexpr std::size_t n = 6;
    const dim k = GENERATE(as<dim>{}, -7, -1, 1, 3);
    const uplo t = GENERATE(uplo::lower, uplo::upper);
    CAPTURE(k, t);

    // A well-conditioned A, in case a solve went ahead.
    auto abuf = values<T>(n * n, 1);
    for (std::size_t i = 0; i < n; ++i) abuf[i * n + i] += T(8);
    const matrix<const T> a(abuf.data(), n, n);
    const auto xbuf = values<T>(n, 2);
    const vector<const T> x(xbuf.data(), n);
    const auto bbuf = values<T>(n * n, 3);
    const matrix<const T> b(bbuf.data(), n, n);
    const auto tri = blis::triangular(a, t, diag::non_unit, k);
    const auto sym = blis::symmetric(a, t, k);
    const auto her = blis::hermitian(a, t, k);

    struct call
    {
        const char* name;
        const char* what;
        std::function<famlies::result<>(T*)> run; // on a copy of the output
    };

    const auto vec = [](T* p) { return vector<T>(p, n); };
    const auto mat = [](T* p) { return matrix<T>(p, n, n); };
    const std::vector<call> calls{
        { "symv",
         "a",              [&](T* p) { return blis::symv(T(1), sym, x, T(1), vec(p)); }         },
        { "hemv",
         "a",              [&](T* p) { return blis::hemv(T(1), her, x, T(1), vec(p)); }         },
        { "trmv", "a",                       [&](T* p) { return blis::trmv(T(1), tri, vec(p)); }},
        { "trsv", "a",                       [&](T* p) { return blis::trsv(T(1), tri, vec(p)); }},
        {  "syr",
         "a",     [&](T* p)
     { return blis::syr(T(1), x, blis::symmetric(mat(p), t, k)); }                 },
        {  "her",
         "a",     [&](T* p)
     { return blis::her(R(1), x, blis::hermitian(mat(p), t, k)); }                 },
        { "syr2",
         "a", [&](T* p)
 { return blis::syr2(T(1), x, x, blis::symmetric(mat(p), t, k)); }                 },
        { "her2",
         "a", [&](T* p)
 { return blis::her2(T(1), x, x, blis::hermitian(mat(p), t, k)); }                 },
        { "trsm",
         "a",           [&](T* p) { return blis::trsm<side::left>(T(1), tri, mat(p)); }         },
        { "trmm",
         "a",          [&](T* p) { return blis::trmm<side::right>(T(1), tri, mat(p)); }         },
        {"trmm3",
         "a",   [&](T* p)
   { return blis::trmm3<side::left>(T(1), tri, b, T(1), mat(p)); }                 },
        { "symm",
         "a",    [&](T* p)
    { return blis::symm<side::left>(T(1), sym, b, T(1), mat(p)); }                 },
        { "hemm",
         "a",   [&](T* p)
   { return blis::hemm<side::right>(T(1), her, b, T(1), mat(p)); }                 },
    };
    for (const call& c : calls)
    {
        CAPTURE(c.name);
        auto out = values<T>(n * n, 4);
        const auto before = out;
        CHECK(rejected(c.run(out.data()), c.what));
        CHECK(out == before);
    }
}

TEST_CASE("matrix norms reject a unit diagonal that is not square", "[offset]")
{
    // BLIS would take an element of each column or row past the diagonal to
    // be one.
    std::vector<double> buf(18, 2.0);
    for (const uplo t : {uplo::lower, uplo::upper})
        for (const bool wide : {false, true})
        {
            CAPTURE(t, wide);
            const matrix<const double> a(buf.data(),
                                         wide ? 3 : 6,
                                         wide ? 6 : 3);
            const auto u = blis::triangular(a, t, diag::unit);
            const auto check = [](const auto& r)
            {
                REQUIRE_FALSE(r);
                CHECK(r.error().code() == errc::not_square);
            };
            check(blis::norm_f(u));
            check(blis::norm_1(u));
            check(blis::norm_inf(blis::transpose(u)));
            // Non-unit, the shape is fine: 2 in each stored element.
            const auto nu = blis::triangular(a, t);
            const auto f = blis::norm_f(nu);
            REQUIRE(f);
            const double stored =
                t == uplo::lower ? (wide ? 6 : 15) : (wide ? 15 : 6);
            CHECK_THAT(
                *f,
                Catch::Matchers::WithinAbs(2 * std::sqrt(stored), 1e-12));
        }
}

TEST_CASE("transposing or conjugating keeps the diagonal offset", "[offset]")
{
    std::vector<double> buf(9);
    const matrix<double> a(buf.data(), 3, 3);
    const auto t = blis::triangular(a, uplo::lower, diag::unit, -2);
    CHECK(blis::triangular(a, uplo::lower).offset() == 0);
    CHECK(blis::transpose(t).offset() == -2);
    CHECK(blis::conjugate(t).offset() == -2);
    CHECK(blis::adjoint(blis::adjoint(t)).offset() == -2);
    CHECK(blis::symmetric(a, uplo::upper, 3).offset() == 3);
    CHECK(blis::hermitian(a, uplo::upper, -1).offset() == -1);
}
