// Calls that do not compile: extents known at compile time, element types,
// structure and constness are all checked before anything runs.

#include <famlies/blis.hpp>

#include <cstddef>
#include <mdspan>
#include <utility>

namespace blis = famlies::blis;

// ANCHOR: example
template <std::size_t M, std::size_t N, class T = double>
using matrix = std::mdspan<T, std::extents<std::size_t, M, N>>;

// Whether C := A B compiles.
template <class A, class B, class C>
concept gemm_compiles =
    requires(A a, B b, C c) { blis::gemm(1.0, a, b, 0.0, c); };

static_assert(gemm_compiles<matrix<2, 3>, matrix<3, 2>, matrix<2, 2>>);

// The inner extents, 3 and 2, differ.
static_assert(!gemm_compiles<matrix<2, 3>, matrix<2, 2>, matrix<2, 2>>);

// Transposing B makes them agree.
using transposed_3x2 = decltype(blis::transpose(std::declval<matrix<2, 3>>()));
static_assert(gemm_compiles<matrix<2, 3>, transposed_3x2, matrix<2, 2>>);

// C is read-only.
static_assert(
    !gemm_compiles<matrix<2, 3>, matrix<3, 2>, matrix<2, 2, const double>>);

// Element types may differ: the product is computed in C's precision.
static_assert(gemm_compiles<matrix<2, 3>, matrix<3, 2, float>, matrix<2, 2>>);

// trsv needs a triangular matrix.
template <class A, class X>
concept trsv_compiles = requires(A a, X x) { blis::trsv(1.0, a, x); };

using vector3 = std::mdspan<double, std::extents<std::size_t, 3>>;
using lower_3x3 =
    decltype(blis::triangular(std::declval<matrix<3, 3>>(), blis::uplo::lower));
static_assert(trsv_compiles<lower_3x3, vector3>);
static_assert(!trsv_compiles<matrix<3, 3>, vector3>);

// trsm needs one element type throughout: BLIS does not solve with mixed ones.
template <class A, class B>
concept trsm_compiles =
    requires(A a, B b) { blis::trsm<blis::side::left>(1.0, a, b); };

using lower_3x3_float =
    decltype(blis::triangular(std::declval<matrix<3, 3, float>>(),
                              blis::uplo::lower));
static_assert(trsm_compiles<lower_3x3, matrix<3, 2>>);
static_assert(!trsm_compiles<lower_3x3_float, matrix<3, 2>>);
// ANCHOR_END: example

int main() {}
