// gemm on BLIS's small-matrix path, checked against a naive loop: the same
// problems with and without the path.

#include <famlies/blis.hpp>

#include "blis/testing.hpp"

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <cstddef>
#include <vector>

using namespace famlies::testing;

TEMPLATE_TEST_CASE("gemm computes the same on either path",
                   "[level3][small_matrix]",
                   float,
                   double,
                   cdouble)
{
    using blis::runtime;
    using T = TestType;
    // Small enough for BLIS's small-matrix path, where it has one for T, in
    // each storage order it takes there.
    const std::size_t m = GENERATE(as<std::size_t>{}, 1, 7, 13);
    const std::size_t n = 5;
    const std::size_t k = GENERATE(as<std::size_t>{}, 3, 8);
    const bool by_columns = GENERATE(false, true);
    CAPTURE(m, k, by_columns);

    const std::vector<T> abuf = values<T>(m * k, 1);
    const std::vector<T> bbuf = values<T>(k * n, 2);
    const std::vector<T> c0 = values<T>(m * n, 3);
    const auto a = strided(abuf.data(), m, k, by_columns);
    const auto b = strided(bbuf.data(), k, n, !by_columns);
    const T alpha = value<T>(4, 5);
    const T beta = value<T>(6, 7);

    std::vector<T> expected = c0;
    const auto e = strided(expected.data(), m, n, by_columns);
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < n; ++j)
        {
            T sum{};
            for (std::size_t p = 0; p < k; ++p) sum += a[i, p] * b[p, j];
            e[i, j] = beta * e[i, j] + alpha * sum;
        }

    for (const bool small : {false, true})
        for (const runtime& base :
             {runtime{}, runtime::threads(2), runtime::ways(1, 2, 1, 1)})
        {
            CAPTURE(small);
            std::vector<T> cbuf = c0;
            const auto c = strided(cbuf.data(), m, n, by_columns);
            REQUIRE(blis::gemm(alpha,
                               a,
                               b,
                               beta,
                               c,
                               base.small_matrix_path(small)));
            for (std::size_t i = 0; i < m * n; ++i)
                check_close(cbuf[i], expected[i]);
        }
}
