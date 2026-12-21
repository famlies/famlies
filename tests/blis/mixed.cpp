// Level 3 operations with operands of different element types, against a
// reference computed in complex double and then rounded to C's type, its
// real part if C is real.

#include <famlies/blis.hpp>

#include "blis/testing.hpp"

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <complex>
#include <cstddef>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

using namespace famlies::testing;

namespace
{

using blis::side;
using blis::trans;
using blis::uplo;

/// v as a complex double.
template <class T> cdouble wide(T v)
{
    if constexpr (blis::complex_scalar<T>)
        return cdouble(v.real(), v.imag());
    else
        return cdouble(static_cast<double>(v), 0);
}

/// v rounded to T: its real part if T is real.
template <class T> T narrow(cdouble v)
{
    using R = blis::real_t<T>;
    if constexpr (blis::complex_scalar<T>)
        return T(static_cast<R>(v.real()), static_cast<R>(v.imag()));
    else
        return static_cast<R>(v.real());
}

/// Whether element (i, j) is in triangle t.
bool in(uplo t, std::size_t i, std::size_t j)
{ return t == uplo::lower ? i >= j : i <= j; }

/// Element (i, j) of a, as t applies it, as a complex double.
template <class M> cdouble op(M a, trans t, std::size_t i, std::size_t j)
{ return wide(at(a, t, i, j)); }

/// Element (i, j) of the symmetric (Hermitian if `herm`) matrix stored in
/// triangle t of a, conjugated if `conj`.
template <class M>
cdouble sym(M a, uplo t, bool herm, bool conj, std::size_t i, std::size_t j)
{
    cdouble v = in(t, i, j) ? wide(a[i, j]) : wide(a[j, i]);
    if (herm && !in(t, i, j))
        v = std::conj(v);
    if (herm && i == j)
        v = cdouble(v.real(), 0);
    return conj ? std::conj(v) : v;
}

/// Element (i, j) of the triangular matrix stored in triangle u of a, as t
/// applies it.
template <class M>
cdouble tri(M a, uplo u, trans t, std::size_t i, std::size_t j)
{
    const std::size_t si = blis::is_transposed(t) ? j : i;
    const std::size_t sj = blis::is_transposed(t) ? i : j;
    if (!in(u, si, sj))
        return 0;
    return op(a, t, i, j);
}

/// The lowest of the precisions of T..., as the type to take a tolerance of.
template <class... T>
using lowest =
    std::conditional_t<(std::is_same_v<blis::real_t<T>, float> || ...),
                       float,
                       double>;

template <class T> void check_wide(T got, cdouble expected, double tol)
{
    const T e = narrow<T>(expected);
    if constexpr (blis::complex_scalar<T>)
    {
        CHECK_THAT(got.real(), Catch::Matchers::WithinAbs(e.real(), tol));
        CHECK_THAT(got.imag(), Catch::Matchers::WithinAbs(e.imag(), tol));
    }
    else
        CHECK_THAT(got, Catch::Matchers::WithinAbs(e, tol));
}

/// Applies f to b as stored, or conjugate-transposed.
template <class B, class F> auto with_op_b(B b, trans t, F f)
{
    if (t == trans::none)
        return f(b);
    return f(blis::adjoint(b));
}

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

constexpr std::size_t n = 27; // the order of a square operand
constexpr std::size_t r = 26; // the other dimension
constexpr std::size_t k =
    9; // the inner dimension of gemm, gemmt and rank-k updates

/// Every Level 3 operation that takes mixed types, with A, B and C of
/// element types TA, TB and TC, checked against the reference.
template <class TA, class TB, class TC> void check_mixed()
{
    const double tol = tolerance<lowest<TA, TB, TC>>();
    const TC alpha = value<TC>(4, 2);
    const TC beta = value<TC>(5, 8);
    const cdouble wa = wide(alpha);
    const cdouble wb = wide(beta);
    const auto ta = GENERATE(trans::none,
                             trans::transpose,
                             trans::conjugate,
                             trans::conj_transpose);
    const auto tb = GENERATE(trans::none, trans::conj_transpose);
    const bool by_columns = GENERATE(false, true);
    CAPTURE(ta, tb, by_columns);

    // Square A (n x n), and B and C in each shape an operation needs.
    const auto abuf = values<TA>(n * n, 1);
    const cmatrix<const TA> a(abuf.data(), n, n);
    // A as stored for gemm's left factor: op ta of it is n x k.
    const auto akbuf = values<TA>(n * k, 1);
    const auto ak = blis::is_transposed(ta)
                      ? cmatrix<const TA>(akbuf.data(), k, n)
                      : cmatrix<const TA>(akbuf.data(), n, k);
    const auto bkbuf = values<TB>(k * n, 2);
    const auto bk = blis::is_transposed(tb)
                      ? matrix<const TB>(bkbuf.data(), n, k)
                      : matrix<const TB>(bkbuf.data(), k, n);
    // B for the structured operations: op tb of it is n x r.
    const auto bnbuf = values<TB>(n * r, 2);
    const auto bn = blis::is_transposed(tb)
                      ? matrix<const TB>(bnbuf.data(), r, n)
                      : matrix<const TB>(bnbuf.data(), n, r);
    const auto c0buf = values<TC>(n * n, 3);

    SECTION("gemm")
    {
        auto cbuf = c0buf;
        const auto c = strided(cbuf.data(), n, n, by_columns);
        const auto c0 = strided(std::as_const(c0buf).data(), n, n, by_columns);
        REQUIRE(with_op(ak,
                        ta,
                        [&](auto x)
                        {
                            return with_op_b(
                                bk,
                                tb,
                                [&](auto y)
                                { return blis::gemm(alpha, x, y, beta, c); });
                        }));
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j)
            {
                cdouble ab = 0;
                for (std::size_t p = 0; p < k; ++p)
                    ab += op(ak, ta, i, p) * op(bk, tb, p, j);
                check_wide(c[i, j], wb * wide(c0[i, j]) + wa * ab, tol);
            }
    }

    SECTION("gemmt")
    {
        const uplo t = GENERATE(uplo::lower, uplo::upper);
        auto cbuf = c0buf;
        const auto c = strided(cbuf.data(), n, n, by_columns);
        const auto c0 = strided(std::as_const(c0buf).data(), n, n, by_columns);
        REQUIRE(with_op(ak,
                        ta,
                        [&](auto x)
                        {
                            return with_op_b(bk,
                                             tb,
                                             [&](auto y)
                                             {
                                                 return blis::gemmt(
                                                     alpha,
                                                     x,
                                                     y,
                                                     beta,
                                                     blis::triangle(c, t));
                                             });
                        }));
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j)
            {
                if (!in(t, i, j))
                {
                    CHECK(c[i, j] == c0[i, j]);
                    continue;
                }
                cdouble ab = 0;
                for (std::size_t p = 0; p < k; ++p)
                    ab += op(ak, ta, i, p) * op(bk, tb, p, j);
                check_wide(c[i, j], wb * wide(c0[i, j]) + wa * ab, tol);
            }
    }

    SECTION("symm and hemm")
    {
        const bool herm = GENERATE(false, true);
        const side s = GENERATE(side::left, side::right);
        const bool conj = blis::is_conjugated(ta);
        const uplo u = GENERATE(uplo::lower, uplo::upper);
        CAPTURE(herm, s, u);
        const std::size_t m = s == side::left ? n : r;
        const std::size_t w = s == side::left ? r : n;
        // B as applied is m x w: n x r on the left, r x n on the right.
        const auto bb = s == side::left ? bn
                      : blis::is_transposed(tb)
                          ? matrix<const TB>(bnbuf.data(), n, r)
                          : matrix<const TB>(bnbuf.data(), r, n);
        auto cbuf = values<TC>(m * w, 3);
        const auto cb0 = cbuf;
        const auto c = strided(cbuf.data(), m, w, by_columns);
        const auto c0 = strided(std::as_const(cb0).data(), m, w, by_columns);
        const auto run = [&](auto x)
        {
            return with_op_b(
                bb,
                tb,
                [&](auto y)
                {
                    constexpr bool h =
                        blis::structured_operand<decltype(x),
                                                 blis::structure::hermitian>;
                    if constexpr (h)
                        return s == side::left
                                 ? blis::hemm<side::left>(alpha, x, y, beta, c)
                                 : blis::hemm<side::right>(alpha,
                                                           x,
                                                           y,
                                                           beta,
                                                           c);
                    else
                        return s == side::left
                                 ? blis::symm<side::left>(alpha, x, y, beta, c)
                                 : blis::symm<side::right>(alpha,
                                                           x,
                                                           y,
                                                           beta,
                                                           c);
                });
        };
        famlies::result<> res;
        if (herm)
        {
            const auto h = blis::hermitian(a, u);
            res = conj ? run(blis::conjugate(h)) : run(h);
        }
        else
        {
            const auto y = blis::symmetric(a, u);
            res = conj ? run(blis::conjugate(y)) : run(y);
        }
        REQUIRE(res);
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t j = 0; j < w; ++j)
            {
                cdouble ab = 0;
                for (std::size_t p = 0; p < n; ++p)
                    ab += s == side::left
                            ? sym(a, u, herm, conj, i, p) * op(bb, tb, p, j)
                            : op(bb, tb, i, p) * sym(a, u, herm, conj, p, j);
                check_wide(c[i, j], wb * wide(c0[i, j]) + wa * ab, tol);
            }
    }

    SECTION("trmm and trmm3")
    {
        const side s = GENERATE(side::left, side::right);
        CAPTURE(s);
        const uplo u = GENERATE(uplo::lower, uplo::upper);
        CAPTURE(u);
        const auto lower = blis::triangular(a, u);
        const std::size_t m = s == side::left ? n : r;
        const std::size_t w = s == side::left ? r : n;
        const auto product = [&](auto b, trans t, std::size_t i, std::size_t j)
        {
            cdouble ab = 0;
            for (std::size_t p = 0; p < n; ++p)
                ab += s == side::left ? tri(a, u, ta, i, p) * op(b, t, p, j)
                                      : op(b, t, i, p) * tri(a, u, ta, p, j);
            return ab;
        };

        // trmm overwrites B, so B has C's element type.
        auto bbuf = values<TC>(m * w, 2);
        const auto b0buf = bbuf;
        const auto b = strided(bbuf.data(), m, w, by_columns);
        const auto b0 = strided(std::as_const(b0buf).data(), m, w, by_columns);
        REQUIRE(with_op(lower,
                        ta,
                        [&](auto x)
                        {
                            return s == side::left
                                     ? blis::trmm<side::left>(alpha, x, b)
                                     : blis::trmm<side::right>(alpha, x, b);
                        }));
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t j = 0; j < w; ++j)
                check_wide(b[i, j], wa * product(b0, trans::none, i, j), tol);

        const auto bb = s == side::left ? bn
                      : blis::is_transposed(tb)
                          ? matrix<const TB>(bnbuf.data(), n, r)
                          : matrix<const TB>(bnbuf.data(), r, n);
        auto cbuf = values<TC>(m * w, 3);
        const auto cb0 = cbuf;
        const auto c = strided(cbuf.data(), m, w, by_columns);
        const auto c0 = strided(std::as_const(cb0).data(), m, w, by_columns);
        REQUIRE(with_op(
            lower,
            ta,
            [&](auto x)
            {
                return with_op_b(
                    bb,
                    tb,
                    [&](auto y)
                    {
                        return s == side::left
                                 ? blis::trmm3<side::left>(alpha, x, y, beta, c)
                                 : blis::trmm3<side::right>(alpha,
                                                            x,
                                                            y,
                                                            beta,
                                                            c);
                    });
            }));
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t j = 0; j < w; ++j)
                check_wide(c[i, j],
                           wb * wide(c0[i, j]) + wa * product(bb, tb, i, j),
                           tol);
    }

    SECTION("syrk, herk, syr2k and her2k")
    {
        const uplo t = GENERATE(uplo::lower, uplo::upper);
        const bool herm = GENERATE(false, true);
        CAPTURE(t, herm);
        // The real scales herk and her2k take.
        const blis::real_t<TC> ralpha = std::real(value<TC>(4, 2));
        const blis::real_t<TC> rbeta = std::real(value<TC>(5, 8));
        const cdouble a1 = herm ? cdouble(ralpha) : wa;
        const cdouble b1 = herm ? cdouble(rbeta) : wb;
        // B for syr2k and her2k: like A, op ta of it is n x k.
        const auto bkbuf2 = values<TB>(n * k, 2);
        const auto b2 = blis::is_transposed(ta)
                          ? cmatrix<const TB>(bkbuf2.data(), k, n)
                          : cmatrix<const TB>(bkbuf2.data(), n, k);
        // Element (i, j) of op(X) op(Y)^T, or ^H if herm.
        const auto outer = [&](auto x, auto y, std::size_t i, std::size_t j)
        {
            cdouble v = 0;
            for (std::size_t p = 0; p < k; ++p)
            {
                const cdouble yj = op(y, ta, j, p);
                v += op(x, ta, i, p) * (herm ? std::conj(yj) : yj);
            }
            return v;
        };
        const auto check = [&](const auto& c, const auto& c0, auto expected)
        {
            for (std::size_t i = 0; i < n; ++i)
                for (std::size_t j = 0; j < n; ++j)
                {
                    if (!in(t, i, j))
                    {
                        CHECK(c[i, j] == c0[i, j]);
                        continue;
                    }
                    cdouble e = expected(i, j);
                    if (herm && i == j)
                        e = cdouble(e.real(), 0);
                    check_wide(c[i, j], e, tol);
                }
        };

        {
            auto cbuf = c0buf;
            const auto c = strided(cbuf.data(), n, n, by_columns);
            const auto c0 =
                strided(std::as_const(c0buf).data(), n, n, by_columns);
            REQUIRE(with_op(ak,
                            ta,
                            [&](auto x)
                            {
                                return herm ? blis::herk(ralpha,
                                                         x,
                                                         rbeta,
                                                         blis::hermitian(c, t))
                                            : blis::syrk(alpha,
                                                         x,
                                                         beta,
                                                         blis::symmetric(c, t));
                            }));
            check(c,
                  c0,
                  [&](std::size_t i, std::size_t j)
                  {
                      const cdouble c0ij = herm && i == j
                                             ? cdouble(wide(c0[i, j]).real(), 0)
                                             : wide(c0[i, j]);
                      return b1 * c0ij + a1 * outer(ak, ak, i, j);
                  });
        }
        {
            auto cbuf = c0buf;
            const auto c = strided(cbuf.data(), n, n, by_columns);
            const auto c0 =
                strided(std::as_const(c0buf).data(), n, n, by_columns);
            REQUIRE(with_op(
                ak,
                ta,
                [&](auto x)
                {
                    return with_op(
                        b2,
                        ta,
                        [&](auto y)
                        {
                            return herm ? blis::her2k(alpha,
                                                      x,
                                                      y,
                                                      rbeta,
                                                      blis::hermitian(c, t))
                                        : blis::syr2k(alpha,
                                                      x,
                                                      y,
                                                      beta,
                                                      blis::symmetric(c, t));
                        });
                }));
            check(c,
                  c0,
                  [&](std::size_t i, std::size_t j)
                  {
                      const cdouble c0ij = herm && i == j
                                             ? cdouble(wide(c0[i, j]).real(), 0)
                                             : wide(c0[i, j]);
                      const cdouble a2 = herm ? std::conj(wa) : wa;
                      return b1
                           * c0ij
                           + wa
                           * outer(ak, b2, i, j)
                           + a2
                           * outer(b2, ak, i, j);
                  });
        }
    }
}

template <class TA, class TB>
using with_c = std::tuple<std::tuple<TA, TB, float>,
                          std::tuple<TA, TB, double>,
                          std::tuple<TA, TB, cfloat>,
                          std::tuple<TA, TB, cdouble>>;

template <class TA>
using with_b = decltype(std::tuple_cat(with_c<TA, float>{},
                                       with_c<TA, double>{},
                                       with_c<TA, cfloat>{},
                                       with_c<TA, cdouble>{}));

/// Every combination of element types of A, B and C.
using combinations = decltype(std::tuple_cat(with_b<float>{},
                                             with_b<double>{},
                                             with_b<cfloat>{},
                                             with_b<cdouble>{}));

} // namespace

TEMPLATE_LIST_TEST_CASE("Level 3 with mixed element types",
                        "[level3][mixed]",
                        combinations)
{
    check_mixed<std::tuple_element_t<0, TestType>,
                std::tuple_element_t<1, TestType>,
                std::tuple_element_t<2, TestType>>();
}
