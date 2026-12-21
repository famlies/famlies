#include <famlies/blis.hpp>

#include "blis/testing.hpp"

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <cstddef>
#include <optional>
#include <vector>

using namespace famlies::testing;

namespace
{

/// The rntm_t an operation passes BLIS for `rt`, copied out, or nothing if it
/// passes null.
std::optional<::rntm_t> passed(const blis::runtime& rt)
{
    const blis::detail::run_settings settings(rt);
    if (settings.get() == nullptr)
        return std::nullopt;
    return *settings.get();
}

constexpr ::timpl_t timpl(blis::thread_impl ti)
{ return static_cast<::timpl_t>(ti); }

/// Restores the calling thread's number of threads and packing settings.
struct thread_settings_guard
{
    thread_settings_guard()
    {
        ::bli_pack_get_pack_a(&pack_a);
        ::bli_pack_get_pack_b(&pack_b);
    }

    thread_settings_guard(const thread_settings_guard&) = delete;
    thread_settings_guard& operator=(const thread_settings_guard&) = delete;

    ~thread_settings_guard()
    {
        ::bli_thread_set_num_threads(threads);
        ::bli_pack_set_pack_a(pack_a);
        ::bli_pack_set_pack_b(pack_b);
    }

    dim_t threads = ::bli_thread_get_num_threads();
    bool pack_a = false;
    bool pack_b = false;
};

} // namespace

TEST_CASE("a default runtime leaves the calling thread's settings to BLIS",
          "[runtime]")
{ CHECK_FALSE(passed(blis::runtime{})); }

TEST_CASE("runtime::threads", "[runtime]")
{
    using blis::runtime;
    using blis::thread_impl;
    if (::bli_info_get_enable_threading() == 0)
        SKIP("BLIS was built without multithreading");

    // BLIS_RNTM_INITIALIZER then bli_rntm_set_num_threads, BLIS's own recipe,
    // would keep BLIS_SINGLE and one thread.
    const auto four = passed(runtime::threads(4));
    REQUIRE(four);
    CHECK(::bli_rntm_thread_impl(&*four) == timpl(blis::default_thread_impl));
    CHECK(::bli_rntm_num_threads(&*four) == 4);

    const auto single = passed(runtime::threads(4, thread_impl::single));
    CHECK(::bli_rntm_thread_impl(&*single) == BLIS_SINGLE);
    CHECK(::bli_rntm_num_threads(&*single) == 1);

    const auto zero = passed(runtime::threads(0));
    CHECK(::bli_rntm_num_threads(&*zero) == 1);
    const auto negative = passed(runtime::threads(-3));
    CHECK(::bli_rntm_num_threads(&*negative) == 1);
}

TEST_CASE("runtime::ways", "[runtime]")
{
    using blis::runtime;
    using blis::thread_impl;
    if (::bli_info_get_enable_threading() == 0)
        SKIP("BLIS was built without multithreading");

    const auto r = passed(runtime::ways(2, 3, 1, 4));
    REQUIRE(r);
    CHECK(::bli_rntm_thread_impl(&*r) == timpl(blis::default_thread_impl));
    CHECK(::bli_rntm_jc_ways(&*r) == 2);
    CHECK(::bli_rntm_pc_ways(&*r) == 1);
    CHECK(::bli_rntm_ic_ways(&*r) == 3);
    CHECK(::bli_rntm_jr_ways(&*r) == 1);
    CHECK(::bli_rntm_ir_ways(&*r) == 4);
    CHECK(::bli_rntm_num_threads(&*r) == 24);

    const auto single = passed(runtime::ways(2, 3, 1, 4, thread_impl::single));
    CHECK(::bli_rntm_num_threads(&*single) == 1);
}

TEST_CASE("runtime: the small-matrix path", "[runtime]")
{
    using blis::runtime;

    // Set without calling into BLIS, so at compile time too.
    constexpr runtime off = runtime{}.small_matrix_path(false);
    const auto r = passed(off);
    REQUIRE(r);
    CHECK_FALSE(::bli_rntm_l3_sup(&*r));
    const auto on = passed(runtime{}.small_matrix_path(true));
    CHECK(::bli_rntm_l3_sup(&*on));
    // A later setting replaces an earlier one.
    const auto again = passed(off.small_matrix_path(true));
    CHECK(::bli_rntm_l3_sup(&*again));
    const auto threaded = passed(runtime::threads(2).small_matrix_path(false));
    CHECK(::bli_rntm_num_threads(&*threaded)
          == (::bli_info_get_enable_threading() != 0 ? 2 : 1));
    CHECK_FALSE(::bli_rntm_l3_sup(&*threaded));
}

TEST_CASE("runtime: what a runtime does not set is the calling thread's",
          "[runtime]")
{
    using blis::runtime;
    const thread_settings_guard guard;
    // Only read here: no product is computed with packing on.
    ::bli_pack_set_pack_a(true);
    ::bli_pack_set_pack_b(false);

    SECTION("threads from the calling thread")
    {
        if (::bli_info_get_enable_threading() == 0)
            SKIP("BLIS was built without multithreading");
        ::bli_thread_set_num_threads(3);
        const auto r = passed(runtime{}.small_matrix_path(false));
        REQUIRE(r);
        CHECK(::bli_rntm_thread_impl(&*r) == ::bli_thread_get_thread_impl());
        CHECK(::bli_rntm_num_threads(&*r) == 3);
        CHECK(::bli_rntm_pack_a(&*r));
        CHECK_FALSE(::bli_rntm_pack_b(&*r));
    }

    SECTION("packing and the small-matrix path from the calling thread")
    {
        for (const runtime& rt :
             {runtime::threads(2), runtime::ways(1, 2, 1, 1)})
        {
            const auto r = passed(rt);
            REQUIRE(r);
            CHECK(::bli_rntm_pack_a(&*r));
            CHECK_FALSE(::bli_rntm_pack_b(&*r));
            CHECK(::bli_rntm_l3_sup(&*r));
        }
    }

    SECTION("read when the operation runs, not when the runtime is made")
    {
        const runtime rt = runtime::threads(2);
        const auto before = passed(rt);
        ::bli_pack_set_pack_a(false);
        const auto after = passed(rt);
        CHECK(::bli_rntm_pack_a(&*before));
        CHECK_FALSE(::bli_rntm_pack_a(&*after));
    }
}

TEMPLATE_TEST_CASE("gemm computes the same on either path",
                   "[runtime]",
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

TEST_CASE("a Level 3 result does not depend on the runtime", "[runtime]")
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
