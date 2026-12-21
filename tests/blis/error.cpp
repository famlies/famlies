#include <famlies/blis.hpp>

#include "blis/testing.hpp"

#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cstddef>
#include <format>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>

using namespace famlies::testing;

TEST_CASE("operations report errors without throwing", "[error]")
{
    using famlies::errc;
    using famlies::error;

    using gemm_t = decltype(blis::gemm(1.0,
                                       std::declval<m23>(),
                                       std::declval<m32>(),
                                       0.0,
                                       std::declval<m22>()));
    using dot_t = decltype(blis::dot(std::declval<v2>(), std::declval<v2>()));
    STATIC_CHECK(noexcept(blis::gemm(1.0,
                                     std::declval<m23>(),
                                     std::declval<m32>(),
                                     0.0,
                                     std::declval<m22>())));
    STATIC_CHECK(noexcept(blis::dot(std::declval<v2>(), std::declval<v2>())));
    STATIC_CHECK((std::is_same_v<gemm_t, famlies::result<>>));
    STATIC_CHECK((std::is_same_v<dot_t, famlies::result<double>>));

    // An error is a small value that never allocates.
    STATIC_CHECK(std::is_trivially_copyable_v<error>);
    STATIC_CHECK(sizeof(error) <= 48);

    // Its context must outlive it, so only string literals name things.
    STATIC_CHECK(std::is_convertible_v<const char (&)[5], famlies::literal>);
    STATIC_CHECK(!std::is_convertible_v<const char*, famlies::literal>);
    STATIC_CHECK(!std::is_convertible_v<std::string, famlies::literal>);

    // Errors can be made, and inspected, at compile time.
    constexpr auto e =
        error::contract(errc::dimension_mismatch, "gemm", "inner", 3, 4);
    STATIC_CHECK(e.code() == errc::dimension_mismatch);
    STATIC_CHECK(e.source() == famlies::origin::famlies);
    STATIC_CHECK(e.values().size() == 2);
    STATIC_CHECK(e.values()[1] == 4);
    STATIC_CHECK(
        error::contract(errc::null_buffer, "gemm", "c").values().empty());
    CHECK(std::format("{}", e) == "gemm: inner: dimension_mismatch, 3 != 4");

    // Codes are appended, so existing values never change.
    STATIC_CHECK(std::to_underlying(errc::dimension_mismatch) == 1);
    STATIC_CHECK(std::to_underlying(errc::unspecified) == 11);
    STATIC_CHECK(std::to_underlying(errc::offset_mismatch) == 12);
    STATIC_CHECK(famlies::name(errc::offset_mismatch) == "offset_mismatch");
}

TEST_CASE("BLIS error codes map onto errc", "[error]")
{
    using famlies::errc;
    STATIC_CHECK(blis::to_errc(BLIS_NONCONFORMAL_DIMENSIONS)
                 == errc::dimension_mismatch);
    STATIC_CHECK(blis::to_errc(BLIS_UNEQUAL_VECTOR_LENGTHS)
                 == errc::dimension_mismatch);
    STATIC_CHECK(blis::to_errc(BLIS_EXPECTED_SQUARE_OBJECT)
                 == errc::not_square);
    STATIC_CHECK(blis::to_errc(BLIS_INVALID_DIM_STRIDE_COMBINATION)
                 == errc::invalid_stride);
    STATIC_CHECK(blis::to_errc(BLIS_EXPECTED_NONNULL_OBJECT_BUFFER)
                 == errc::null_buffer);
    STATIC_CHECK(blis::to_errc(BLIS_INCONSISTENT_DATATYPES)
                 == errc::invalid_datatype);
    STATIC_CHECK(blis::to_errc(BLIS_INVALID_UPLO) == errc::invalid_parameter);
    STATIC_CHECK(blis::to_errc(BLIS_EXPECTED_TRIANGULAR_OBJECT)
                 == errc::invalid_structure);
    STATIC_CHECK(blis::to_errc(BLIS_MALLOC_RETURNED_NULL)
                 == errc::out_of_memory);
    STATIC_CHECK(blis::to_errc(BLIS_INVALID_ARCH_ID) == errc::internal);
    STATIC_CHECK(blis::to_errc(BLIS_FAILURE) == errc::unspecified);
    STATIC_CHECK(blis::to_result(BLIS_SUCCESS, "op").has_value());
}

TEST_CASE("an error BLIS returns keeps its origin and code", "[error]")
{
    // bli_getijv is one of the few BLIS functions that report an error
    // instead of aborting: an index out of range returns BLIS_FAILURE.
    std::array<double, 3> x{1, 2, 3};
    const ::obj_t xo = blis::detail::object(vector<double>(x.data(), 3));
    double re = 0;
    double im = 0;

    REQUIRE(blis::to_result(::bli_getijv(2, &xo, &re, &im), "getijv"));
    CHECK(re == 3);

    const auto r = blis::to_result(::bli_getijv(3, &xo, &re, &im), "getijv");
    REQUIRE_FALSE(r.has_value());
    CHECK(r.error().source() == famlies::origin::blis);
    CHECK(r.error().native_code() == BLIS_FAILURE);
    CHECK(r.error().code() == famlies::errc::unspecified);
    CHECK(std::format("{}", r.error())
          == "getijv: unspecified (blis error -2)");
}

TEST_CASE("operations turn BLIS's argument checks off on the calling thread",
          "[error]")
{
    std::array<double, 2> x{1, 2};
    std::array<double, 2> y{3, 4};
    const auto add = [&]
    {
        return blis::add(vector<double>(x.data(), 2),
                         vector<double>(y.data(), 2))
            .has_value();
    };

    REQUIRE(add());
    CHECK_FALSE(::bli_error_checking_is_enabled());

    // BLIS keeps the setting per thread, so each thread turns it off itself.
    // Catch's assertions are not thread-safe: the thread only records what it
    // sees.
    bool added = false;
    bool after = true;
    std::jthread(
        [&]
        {
            added = add();
            after = ::bli_error_checking_is_enabled();
        })
        .join();
    CHECK(added);
    CHECK_FALSE(after);
}

namespace
{

/// Restores the calling thread's threading implementation when it goes out of
/// scope.
struct thread_impl_guard
{
    thread_impl_guard() = default;
    thread_impl_guard(const thread_impl_guard&) = delete;
    thread_impl_guard& operator=(const thread_impl_guard&) = delete;

    ~thread_impl_guard() { ::bli_thread_set_thread_impl(saved); }

    ::timpl_t saved = ::bli_thread_get_thread_impl();
};

/// A threading implementation the linked BLIS was not built with, as BLIS
/// itself reports; BLIS_SINGLE if it was built with all of them.
::timpl_t unbuilt_thread_impl()
{
    if (::bli_info_get_enable_openmp() == 0)
        return BLIS_OPENMP;
    if (::bli_info_get_enable_pthreads() == 0)
        return BLIS_POSIX;
    if (::bli_info_get_enable_hpx() == 0)
        return BLIS_HPX;
    return BLIS_SINGLE;
}

} // namespace

TEST_CASE("Level 3 operations reject a threading implementation BLIS lacks",
          "[error]")
{
    using blis::diag;
    using blis::side;
    using blis::uplo;
    using famlies::errc;

    const ::timpl_t unbuilt = unbuilt_thread_impl();
    if (unbuilt == BLIS_SINGLE)
        SKIP("BLIS was built with every threading implementation");

    const std::array<double, 4> abuf{4, 1, 2, 3};
    const std::array<double, 4> bbuf{5, 6, 7, 8};
    const std::array<double, 4> c0{1, 2, 3, 4};
    std::array<double, 4> cbuf = c0;
    const matrix<const double> a(abuf.data(), 2, 2);
    const matrix<const double> b(bbuf.data(), 2, 2);
    const matrix<double> c(cbuf.data(), 2, 2);
    const auto tri = blis::triangular(a, uplo::lower, diag::non_unit);

    const thread_impl_guard guard;
    ::bli_thread_set_thread_impl(unbuilt);

    // Without the check, each of these would crash rather than return.
    const auto rejected = [](famlies::result<> r, std::string_view operation)
    {
        return !r
            && r.error().code()
            == errc::internal
            && r.error().operation()
            == operation
            && r.error().subject()
            == "thread_impl";
    };
    const auto r = blis::gemm(1.0, a, b, 0.0, c);
    CHECK(rejected(r, "gemm"));
    CHECK(std::format("{}", r.error()) == "gemm: thread_impl: internal");
    CHECK(rejected(blis::gemmt(1.0, a, b, 0.0, blis::triangle(c, uplo::lower)),
                   "gemmt"));
    CHECK(rejected(blis::trsm<side::left>(1.0, tri, c), "trsm"));
    CHECK(rejected(blis::trmm<side::left>(1.0, tri, c), "trmm"));
    CHECK(rejected(blis::trmm3<side::left>(1.0, tri, b, 0.0, c), "trmm3"));
    CHECK(rejected(
        blis::symm<side::left>(1.0, blis::symmetric(a, uplo::lower), b, 0.0, c),
        "symm"));
    CHECK(rejected(
        blis::hemm<side::left>(1.0, blis::hermitian(a, uplo::lower), b, 0.0, c),
        "hemm"));
    CHECK(rejected(blis::syrk(1.0, a, 0.0, blis::symmetric(c, uplo::lower)),
                   "syrk"));
    CHECK(rejected(blis::herk(1.0, a, 0.0, blis::hermitian(c, uplo::lower)),
                   "herk"));
    CHECK(rejected(blis::syr2k(1.0, a, b, 0.0, blis::symmetric(c, uplo::lower)),
                   "syr2k"));
    CHECK(rejected(blis::her2k(1.0, a, b, 0.0, blis::hermitian(c, uplo::lower)),
                   "her2k"));
    CHECK(cbuf == c0);

    // Level 1 and 2 operations launch no threads, so they still run.
    std::array<double, 2> x{1, 2};
    std::array<double, 2> y{3, 4};
    CHECK(blis::add(vector<double>(x.data(), 2), vector<double>(y.data(), 2)));
    CHECK(blis::gemv(1.0,
                     a,
                     vector<double>(x.data(), 2),
                     0.0,
                     vector<double>(y.data(), 2)));
}

namespace
{

/// Whether each Level 3 operation succeeded, and what it left in its output.
struct level3_outcome
{
    std::array<famlies::result<>, 11> results;
    std::array<std::array<double, 4>, 11> outputs;
};

/// Runs every Level 3 operation with `rt`, each on fresh 2 x 2 operands.
level3_outcome run_level3(const blis::runtime& rt)
{
    using blis::diag;
    using blis::side;
    using blis::uplo;

    static constexpr std::array<double, 4> abuf{4, 1, 2, 3};
    static constexpr std::array<double, 4> bbuf{5, 6, 7, 8};
    const matrix<const double> a(abuf.data(), 2, 2);
    const matrix<const double> b(bbuf.data(), 2, 2);
    const auto tri = blis::triangular(a, uplo::lower, diag::non_unit);

    level3_outcome out;
    out.outputs.fill({1, 2, 3, 4});
    const auto c = [&](std::size_t i)
    { return matrix<double>(out.outputs[i].data(), 2, 2); };
    out.results = {
        blis::gemm(1.0, a, b, 0.5, c(0), rt),
        blis::gemmt(1.0, a, b, 0.5, blis::triangle(c(1), uplo::lower), rt),
        blis::trsm<side::left>(1.0, tri, c(2), rt),
        blis::trmm<side::left>(1.0, tri, c(3), rt),
        blis::trmm3<side::left>(1.0, tri, b, 0.5, c(4), rt),
        blis::symm<side::left>(1.0,
                               blis::symmetric(a, uplo::lower),
                               b,
                               0.5,
                               c(5),
                               rt),
        blis::hemm<side::left>(1.0,
                               blis::hermitian(a, uplo::lower),
                               b,
                               0.5,
                               c(6),
                               rt),
        blis::syrk(1.0, a, 0.5, blis::symmetric(c(7), uplo::lower), rt),
        blis::herk(1.0, a, 0.5, blis::hermitian(c(8), uplo::lower), rt),
        blis::syr2k(1.0, a, b, 0.5, blis::symmetric(c(9), uplo::lower), rt),
        blis::her2k(1.0, a, b, 0.5, blis::hermitian(c(10), uplo::lower), rt),
    };
    return out;
}

} // namespace

TEST_CASE("Level 3 operations use their runtime's threading implementation",
          "[error]")
{
    using blis::runtime;
    using blis::thread_impl;
    using famlies::errc;

    const ::timpl_t unbuilt = unbuilt_thread_impl();
    if (unbuilt == BLIS_SINGLE)
        SKIP("BLIS was built with every threading implementation");
    const level3_outcome expected = run_level3(runtime{});
    for (const auto& r : expected.results) REQUIRE(r);

    SECTION("one BLIS lacks is rejected, whatever the calling thread's is")
    {
        const level3_outcome got =
            run_level3(runtime::threads(1, static_cast<thread_impl>(unbuilt)));
        for (std::size_t i = 0; i < got.results.size(); ++i)
        {
            CAPTURE(i);
            REQUIRE_FALSE(got.results[i]);
            CHECK(got.results[i].error().code() == errc::internal);
            CHECK(std::string(got.results[i].error().subject())
                  == "thread_impl");
            CHECK(got.outputs[i] == std::array<double, 4>{1, 2, 3, 4});
        }
    }

    SECTION("one BLIS has is used, whatever the calling thread's is")
    {
        // Without the runtime reaching BLIS, each of these would crash.
        const thread_impl_guard guard;
        ::bli_thread_set_thread_impl(unbuilt);
        for (const runtime& rt : {runtime::threads(1, thread_impl::single),
                                  runtime::threads(2),
                                  runtime::ways(1, 2, 1, 1)})
        {
            const level3_outcome got = run_level3(rt);
            for (std::size_t i = 0; i < got.results.size(); ++i)
            {
                CAPTURE(i);
                CHECK(got.results[i]);
                CHECK(got.outputs[i] == expected.outputs[i]);
            }
        }
    }
}
