#include <famlies/blis.hpp>

#include "blis/testing.hpp"

#include <catch2/catch_test_macros.hpp>

#include <type_traits>

using namespace famlies::testing;

TEST_CASE("scalar types map to BLIS datatypes", "[types]")
{
    STATIC_CHECK(blis::datatype_v<float> == BLIS_FLOAT);
    STATIC_CHECK(blis::datatype_v<double> == BLIS_DOUBLE);
    STATIC_CHECK(blis::datatype_v<cfloat> == BLIS_SCOMPLEX);
    STATIC_CHECK(blis::datatype_v<cdouble> == BLIS_DCOMPLEX);
    STATIC_CHECK(std::is_same_v<blis::real_t<cdouble>, double>);
    STATIC_CHECK(std::is_same_v<blis::real_t<float>, float>);
    STATIC_CHECK(!blis::scalar<int>);
    STATIC_CHECK(!blis::scalar<long double>);
    STATIC_CHECK(!blis::scalar<const double>);
}

TEST_CASE("transposition parameters compose", "[types]")
{
    using blis::trans;
    STATIC_CHECK(blis::toggle_transpose(trans::none) == trans::transpose);
    STATIC_CHECK(blis::toggle_transpose(trans::transpose) == trans::none);
    STATIC_CHECK(blis::toggle_conjugate(trans::transpose)
                 == trans::conj_transpose);
    STATIC_CHECK(blis::toggle_conjugate(trans::conjugate) == trans::none);
    STATIC_CHECK(blis::is_transposed(trans::conj_transpose));
    STATIC_CHECK(blis::is_conjugated(trans::conj_transpose));
    STATIC_CHECK(!blis::is_conjugated(trans::transpose));
}
