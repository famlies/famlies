#include <famlies/blis.hpp>

#include "blis/testing.hpp"

#include <catch2/catch_test_macros.hpp>

#include <cstddef>
#include <vector>

using namespace famlies::testing;

namespace
{

/// The rntm_t an operation passes BLIS for `rt`.
const ::rntm_t* passed(const blis::runtime& rt)
{ return blis::detail::rntm(rt); }

constexpr ::timpl_t timpl(blis::thread_impl ti)
{ return static_cast<::timpl_t>(ti); }

} // namespace

TEST_CASE("a default runtime leaves the calling thread's settings to BLIS",
          "[runtime]")
{ CHECK(passed(blis::runtime{}) == nullptr); }

TEST_CASE("runtime::threads", "[runtime]")
{
    using blis::runtime;
    using blis::thread_impl;
    if (::bli_info_get_enable_threading() == 0)
        SKIP("BLIS was built without multithreading");

    // BLIS_RNTM_INITIALIZER then bli_rntm_set_num_threads, BLIS's own recipe,
    // would keep BLIS_SINGLE and one thread.
    const runtime four = runtime::threads(4);
    REQUIRE(passed(four) != nullptr);
    CHECK(::bli_rntm_thread_impl(passed(four))
          == timpl(blis::default_thread_impl));
    CHECK(::bli_rntm_num_threads(passed(four)) == 4);

    const runtime single = runtime::threads(4, thread_impl::single);
    CHECK(::bli_rntm_thread_impl(passed(single)) == BLIS_SINGLE);
    CHECK(::bli_rntm_num_threads(passed(single)) == 1);

    CHECK(::bli_rntm_num_threads(passed(runtime::threads(0))) == 1);
    CHECK(::bli_rntm_num_threads(passed(runtime::threads(-3))) == 1);
}

TEST_CASE("runtime::ways", "[runtime]")
{
    using blis::runtime;
    using blis::thread_impl;
    if (::bli_info_get_enable_threading() == 0)
        SKIP("BLIS was built without multithreading");

    const runtime rt = runtime::ways(2, 3, 1, 4);
    const ::rntm_t* r = passed(rt);
    REQUIRE(r != nullptr);
    CHECK(::bli_rntm_thread_impl(r) == timpl(blis::default_thread_impl));
    CHECK(::bli_rntm_jc_ways(r) == 2);
    CHECK(::bli_rntm_pc_ways(r) == 1);
    CHECK(::bli_rntm_ic_ways(r) == 3);
    CHECK(::bli_rntm_jr_ways(r) == 1);
    CHECK(::bli_rntm_ir_ways(r) == 4);
    CHECK(::bli_rntm_num_threads(r) == 24);

    const runtime single = runtime::ways(2, 3, 1, 4, thread_impl::single);
    CHECK(::bli_rntm_num_threads(passed(single)) == 1);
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
}
