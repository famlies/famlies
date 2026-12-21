#ifndef FAMLIES_BLIS_LEVEL2_HPP
#define FAMLIES_BLIS_LEVEL2_HPP

// Level 2: matrix-vector operations, and rank-1 and rank-2 updates of a
// matrix.

#include "detail/check.hpp"
#include "detail/object.hpp"
#include "operand.hpp"
#include "types.hpp"
#include <famlies/error.hpp>

#include <blis.h>

#include <concepts>
#include <type_traits>

namespace famlies::blis
{

/// $y := β y + α A x$, for a general $A$ (transposed and/or
/// conjugated as its operand says).
/// @param alpha The scale of $A x$.
/// @param a The matrix, rows by columns as applied.
/// @param x The vector multiplied, with as many elements as `a` has columns.
/// @param beta The scale of `y`.
/// @param y The vector updated in place, with as many elements as `a` has
/// rows.
/// @return Nothing, @ref errc::dimension_mismatch if the extents do not
/// conform, @ref errc::invalid_stride if an operand's strides are not ones BLIS
/// can use (see @ref gemm), or @ref errc::null_buffer if an operand has
/// elements but no data.
template <matrix_operand A, vector_operand X, mutable_vector_view Y>
requires structured_operand<A, structure::general>
      && std::same_as<typename matrix_ref_t<A>::value_type,
                      typename Y::element_type>
      && std::same_as<typename vector_ref_t<X>::value_type,
                      typename Y::element_type>
      && (detail::extents_match(matrix_ref_t<A>::static_rows,
                                Y::static_extent(0)))
      && (detail::extents_match(matrix_ref_t<A>::static_cols,
                                vector_ref_t<X>::static_size))
[[nodiscard]] result<>
gemv(std::type_identity_t<typename Y::element_type> alpha,
     A a,
     X x,
     std::type_identity_t<typename Y::element_type> beta,
     Y y) noexcept
{
    const auto ar = as_matrix_ref(a);
    const auto xr = as_vector_ref(x);
    if (auto e = detail::extent_mismatch("gemv",
                                         "rows",
                                         ar.rows(),
                                         detail::to_dim(y.extent(0))))
        return std::unexpected(*e);
    if (auto e =
            detail::extent_mismatch("gemv", "columns", ar.cols(), xr.size()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("gemv", "a", ar.view()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("gemv", "x", xr.view()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("gemv", "y", y))
        return std::unexpected(*e);
    const ::obj_t alphao = detail::scalar_object(&alpha);
    const ::obj_t betao = detail::scalar_object(&beta);
    const ::obj_t ao = detail::object(ar);
    const ::obj_t xo = detail::object(xr);
    const ::obj_t yo = detail::object(y);
    ::bli_gemv(&alphao, &ao, &xo, &betao, &yo);
    return {};
}

/// $y := β y + α A x$, for a symmetric $A$ (conjugated if its operand says
/// so). Only the triangle of $A$ its operand names is read.
/// If `a` has a diagonal offset other than 0, this returns
/// @ref errc::offset_mismatch: BLIS computes it with the main diagonal.
/// @param alpha The scale of $A x$.
/// @param a The symmetric matrix, square and not transposed: transposing it
/// would change nothing.
/// @param x The vector multiplied, conjugated if its operand says so, with as
/// many elements as `a` has columns.
/// @param beta The scale of `y`.
/// @param y The vector updated in place, with as many elements as `a` has
/// rows.
/// @return Nothing, @ref errc::not_square if `a` is not square,
/// @ref errc::dimension_mismatch if a vector's size differs from `a`'s,
/// @ref errc::invalid_stride if an operand's strides are not ones BLIS can use
/// (see @ref gemm), or @ref errc::null_buffer if an operand has elements but no
/// data.
template <matrix_operand A, vector_operand X, mutable_vector_view Y>
requires structured_operand<A, structure::symmetric>
      && (!is_transposed(matrix_ref_t<A>::transposition))
      && square_operand<A>
      && std::same_as<typename matrix_ref_t<A>::value_type,
                      typename Y::element_type>
      && std::same_as<typename vector_ref_t<X>::value_type,
                      typename Y::element_type>
      && (detail::extents_match(matrix_ref_t<A>::static_rows,
                                Y::static_extent(0)))
      && (detail::extents_match(matrix_ref_t<A>::static_cols,
                                vector_ref_t<X>::static_size))
[[nodiscard]] result<>
symv(std::type_identity_t<typename Y::element_type> alpha,
     A a,
     X x,
     std::type_identity_t<typename Y::element_type> beta,
     Y y) noexcept
{
    const auto ar = as_matrix_ref(a);
    const auto xr = as_vector_ref(x);
    if (auto e = detail::not_square("symv", "a", ar.rows(), ar.cols()))
        return std::unexpected(*e);
    if (auto e = detail::extent_mismatch("symv",
                                         "rows",
                                         ar.rows(),
                                         detail::to_dim(y.extent(0))))
        return std::unexpected(*e);
    if (auto e =
            detail::extent_mismatch("symv", "columns", ar.cols(), xr.size()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("symv", "a", ar.view()))
        return std::unexpected(*e);
    if (auto e = detail::nonzero_offset("symv", "a", ar))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("symv", "x", xr.view()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("symv", "y", y))
        return std::unexpected(*e);
    const ::obj_t alphao = detail::scalar_object(&alpha);
    const ::obj_t betao = detail::scalar_object(&beta);
    const ::obj_t ao = detail::object(ar);
    const ::obj_t xo = detail::object(xr);
    const ::obj_t yo = detail::object(y);
    ::bli_symv(&alphao, &ao, &xo, &betao, &yo);
    return {};
}

/// $y := β y + α A x$, for a Hermitian $A$ (conjugated if its operand says
/// so). Only the triangle of $A$ its operand names is read, and the
/// imaginary parts of its diagonal are taken to be zero.
/// If `a` has a diagonal offset other than 0, this returns
/// @ref errc::offset_mismatch: BLIS computes it with the main diagonal.
/// @param alpha The scale of $A x$.
/// @param a The Hermitian matrix, square and not transposed: transposing it
/// is conjugating it.
/// @param x The vector multiplied, conjugated if its operand says so, with as
/// many elements as `a` has columns.
/// @param beta The scale of `y`.
/// @param y The vector updated in place, with as many elements as `a` has
/// rows.
/// @return Nothing, @ref errc::not_square if `a` is not square,
/// @ref errc::dimension_mismatch if a vector's size differs from `a`'s,
/// @ref errc::invalid_stride if an operand's strides are not ones BLIS can use
/// (see @ref gemm), or @ref errc::null_buffer if an operand has elements but no
/// data.
template <matrix_operand A, vector_operand X, mutable_vector_view Y>
requires structured_operand<A, structure::hermitian>
      && (!is_transposed(matrix_ref_t<A>::transposition))
      && square_operand<A>
      && std::same_as<typename matrix_ref_t<A>::value_type,
                      typename Y::element_type>
      && std::same_as<typename vector_ref_t<X>::value_type,
                      typename Y::element_type>
      && (detail::extents_match(matrix_ref_t<A>::static_rows,
                                Y::static_extent(0)))
      && (detail::extents_match(matrix_ref_t<A>::static_cols,
                                vector_ref_t<X>::static_size))
[[nodiscard]] result<>
hemv(std::type_identity_t<typename Y::element_type> alpha,
     A a,
     X x,
     std::type_identity_t<typename Y::element_type> beta,
     Y y) noexcept
{
    const auto ar = as_matrix_ref(a);
    const auto xr = as_vector_ref(x);
    if (auto e = detail::not_square("hemv", "a", ar.rows(), ar.cols()))
        return std::unexpected(*e);
    if (auto e = detail::extent_mismatch("hemv",
                                         "rows",
                                         ar.rows(),
                                         detail::to_dim(y.extent(0))))
        return std::unexpected(*e);
    if (auto e =
            detail::extent_mismatch("hemv", "columns", ar.cols(), xr.size()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("hemv", "a", ar.view()))
        return std::unexpected(*e);
    if (auto e = detail::nonzero_offset("hemv", "a", ar))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("hemv", "x", xr.view()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("hemv", "y", y))
        return std::unexpected(*e);
    const ::obj_t alphao = detail::scalar_object(&alpha);
    const ::obj_t betao = detail::scalar_object(&beta);
    const ::obj_t ao = detail::object(ar);
    const ::obj_t xo = detail::object(xr);
    const ::obj_t yo = detail::object(y);
    ::bli_hemv(&alphao, &ao, &xo, &betao, &yo);
    return {};
}

/// $x := α A x$, for a triangular $A$ (transposed and/or conjugated as its
/// operand says).
/// If `a` has a diagonal offset other than 0, this returns
/// @ref errc::offset_mismatch: BLIS computes it with the main diagonal.
/// @param alpha The scale of $A x$.
/// @param a The triangular matrix, square.
/// @param x The vector multiplied, overwritten by the product.
/// @return Nothing, @ref errc::not_square if `a` is not square,
/// @ref errc::dimension_mismatch if `x`'s size differs from `a`'s columns,
/// @ref errc::invalid_stride if an operand's strides are not ones BLIS can use
/// (see @ref gemm), or @ref errc::null_buffer if an operand has elements but no
/// data.
template <matrix_operand A, mutable_vector_view X>
requires structured_operand<A, structure::triangular>
      && square_operand<A>
      && std::same_as<typename matrix_ref_t<A>::value_type,
                      typename X::element_type>
      && (detail::extents_match(matrix_ref_t<A>::static_cols,
                                X::static_extent(0)))
[[nodiscard]] result<>
trmv(std::type_identity_t<typename X::element_type> alpha, A a, X x) noexcept
{
    const auto ar = as_matrix_ref(a);
    if (auto e = detail::not_square("trmv", "a", ar.rows(), ar.cols()))
        return std::unexpected(*e);
    if (auto e = detail::extent_mismatch("trmv",
                                         "size",
                                         ar.cols(),
                                         detail::to_dim(x.extent(0))))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("trmv", "a", ar.view()))
        return std::unexpected(*e);
    if (auto e = detail::nonzero_offset("trmv", "a", ar))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("trmv", "x", x))
        return std::unexpected(*e);
    const ::obj_t alphao = detail::scalar_object(&alpha);
    const ::obj_t ao = detail::object(ar);
    const ::obj_t xo = detail::object(x);
    ::bli_trmv(&alphao, &ao, &xo);
    return {};
}

/// $x := α A^{-1} x$, for a triangular $A$ (transposed and/or
/// conjugated as its operand says): solves $A z = α x$ and writes $z$
/// into `x`.
/// If `a` has a diagonal offset other than 0, this returns
/// @ref errc::offset_mismatch: BLIS computes it with the main diagonal.
/// @param alpha The scale of the right-hand side `x`.
/// @param a The triangular matrix, square.
/// @param x The right-hand side, overwritten by the solution.
/// @return Nothing, @ref errc::not_square if `a` is not square,
/// @ref errc::dimension_mismatch if `x`'s size differs from `a`'s columns,
/// @ref errc::invalid_stride if an operand's strides are not ones BLIS can use
/// (see @ref gemm), or @ref errc::null_buffer if an operand has elements but no
/// data.
template <matrix_operand A, mutable_vector_view X>
requires structured_operand<A, structure::triangular>
      && square_operand<A>
      && std::same_as<typename matrix_ref_t<A>::value_type,
                      typename X::element_type>
      && (detail::extents_match(matrix_ref_t<A>::static_cols,
                                X::static_extent(0)))
[[nodiscard]] result<>
trsv(std::type_identity_t<typename X::element_type> alpha, A a, X x) noexcept
{
    const auto ar = as_matrix_ref(a);
    if (auto e = detail::not_square("trsv", "a", ar.rows(), ar.cols()))
        return std::unexpected(*e);
    if (auto e = detail::extent_mismatch("trsv",
                                         "size",
                                         ar.cols(),
                                         detail::to_dim(x.extent(0))))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("trsv", "a", ar.view()))
        return std::unexpected(*e);
    if (auto e = detail::nonzero_offset("trsv", "a", ar))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("trsv", "x", x))
        return std::unexpected(*e);
    const ::obj_t alphao = detail::scalar_object(&alpha);
    const ::obj_t ao = detail::object(ar);
    const ::obj_t xo = detail::object(x);
    ::bli_trsv(&alphao, &ao, &xo);
    return {};
}

/// $A := A + α x y^T$, for a general $A$. Conjugating `y` gives
/// $A := A + α x y^H$.
/// @param alpha The scale of $x y^T$.
/// @param x The left vector, conjugated if its operand says so, with as many
/// elements as `a` has rows.
/// @param y The right vector, conjugated if its operand says so, with as many
/// elements as `a` has columns.
/// @param a The matrix updated in place.
/// @return Nothing, @ref errc::dimension_mismatch if the extents do not
/// conform, @ref errc::invalid_stride if an operand's strides are not ones BLIS
/// can use (see @ref gemm), or @ref errc::null_buffer if an operand has
/// elements but no data.
template <vector_operand X, vector_operand Y, mutable_matrix_view A>
requires std::same_as<typename vector_ref_t<X>::value_type,
                      typename A::element_type>
      && std::same_as<typename vector_ref_t<Y>::value_type,
                      typename A::element_type>
      && (detail::extents_match(A::static_extent(0),
                                vector_ref_t<X>::static_size))
      && (detail::extents_match(A::static_extent(1),
                                vector_ref_t<Y>::static_size))
[[nodiscard]] result<> ger(std::type_identity_t<typename A::element_type> alpha,
                           X x,
                           Y y,
                           A a) noexcept
{
    const auto xr = as_vector_ref(x);
    const auto yr = as_vector_ref(y);
    if (auto e = detail::extent_mismatch("ger",
                                         "rows",
                                         detail::to_dim(a.extent(0)),
                                         xr.size()))
        return std::unexpected(*e);
    if (auto e = detail::extent_mismatch("ger",
                                         "columns",
                                         detail::to_dim(a.extent(1)),
                                         yr.size()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("ger", "x", xr.view()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("ger", "y", yr.view()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("ger", "a", a))
        return std::unexpected(*e);
    const ::obj_t alphao = detail::scalar_object(&alpha);
    const ::obj_t xo = detail::object(xr);
    const ::obj_t yo = detail::object(yr);
    const ::obj_t ao = detail::object(a);
    ::bli_ger(&alphao, &xo, &yo, &ao);
    return {};
}

/// $A := A + α x x^T$, for a symmetric $A$. Only the triangle of $A$ its
/// operand names is updated.
/// If `a` has a diagonal offset other than 0, this returns
/// @ref errc::offset_mismatch: BLIS computes it with the main diagonal.
/// @param alpha The scale of $x x^T$.
/// @param x The vector, conjugated if its operand says so, with as many
/// elements as `a` has rows.
/// @param a The symmetric matrix, square, updated in place.
/// @return Nothing, @ref errc::not_square if `a` is not square,
/// @ref errc::dimension_mismatch if `x`'s size differs from `a`'s rows,
/// @ref errc::invalid_stride if an operand's strides are not ones BLIS can use
/// (see @ref gemm), or @ref errc::null_buffer if an operand has elements but no
/// data.
template <vector_operand X, matrix_operand A>
requires mutable_structured_operand<A, structure::symmetric>
      && square_operand<A>
      && std::same_as<typename vector_ref_t<X>::value_type,
                      typename matrix_ref_t<A>::value_type>
      && (detail::extents_match(matrix_ref_t<A>::static_rows,
                                vector_ref_t<X>::static_size))
[[nodiscard]] result<>
syr(std::type_identity_t<typename matrix_ref_t<A>::value_type> alpha,
    X x,
    A a) noexcept
{
    const auto xr = as_vector_ref(x);
    const auto ar = as_matrix_ref(a);
    if (auto e = detail::not_square("syr", "a", ar.rows(), ar.cols()))
        return std::unexpected(*e);
    if (auto e = detail::extent_mismatch("syr", "size", ar.rows(), xr.size()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("syr", "x", xr.view()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("syr", "a", ar.view()))
        return std::unexpected(*e);
    if (auto e = detail::nonzero_offset("syr", "a", ar))
        return std::unexpected(*e);
    const ::obj_t alphao = detail::scalar_object(&alpha);
    const ::obj_t xo = detail::object(xr);
    const ::obj_t ao = detail::object(ar);
    ::bli_syr(&alphao, &xo, &ao);
    return {};
}

/// $A := A + α x x^H$, for a Hermitian $A$ and a real $α$. Only the triangle
/// of $A$ its operand names is updated, and the imaginary parts of its
/// diagonal are set to zero.
/// If `a` has a diagonal offset other than 0, this returns
/// @ref errc::offset_mismatch: BLIS computes it with the main diagonal.
/// @param alpha The scale of $x x^H$, a real number.
/// @param x The vector, conjugated if its operand says so, with as many
/// elements as `a` has rows.
/// @param a The Hermitian matrix, square, updated in place.
/// @return Nothing, @ref errc::not_square if `a` is not square,
/// @ref errc::dimension_mismatch if `x`'s size differs from `a`'s rows,
/// @ref errc::invalid_stride if an operand's strides are not ones BLIS can use
/// (see @ref gemm), or @ref errc::null_buffer if an operand has elements but no
/// data.
template <vector_operand X, matrix_operand A>
requires mutable_structured_operand<A, structure::hermitian>
      && square_operand<A>
      && std::same_as<typename vector_ref_t<X>::value_type,
                      typename matrix_ref_t<A>::value_type>
      && (detail::extents_match(matrix_ref_t<A>::static_rows,
                                vector_ref_t<X>::static_size))
[[nodiscard]] result<>
her(real_t<typename matrix_ref_t<A>::value_type> alpha, X x, A a) noexcept
{
    const auto xr = as_vector_ref(x);
    const auto ar = as_matrix_ref(a);
    if (auto e = detail::not_square("her", "a", ar.rows(), ar.cols()))
        return std::unexpected(*e);
    if (auto e = detail::extent_mismatch("her", "size", ar.rows(), xr.size()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("her", "x", xr.view()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("her", "a", ar.view()))
        return std::unexpected(*e);
    if (auto e = detail::nonzero_offset("her", "a", ar))
        return std::unexpected(*e);
    // BLIS converts the real alpha to the datatype of a.
    const ::obj_t alphao = detail::scalar_object(&alpha);
    const ::obj_t xo = detail::object(xr);
    const ::obj_t ao = detail::object(ar);
    ::bli_her(&alphao, &xo, &ao);
    return {};
}

/// $A := A + α x y^T + α y x^T$, for a symmetric $A$. Only the triangle of
/// $A$ its operand names is updated.
/// If `a` has a diagonal offset other than 0, this returns
/// @ref errc::offset_mismatch: BLIS computes it with the main diagonal.
/// @param alpha The scale of both products.
/// @param x The first vector, conjugated if its operand says so, with as many
/// elements as `a` has rows.
/// @param y The second vector, conjugated if its operand says so, with as
/// many elements as `a` has columns.
/// @param a The symmetric matrix, square, updated in place.
/// @return Nothing, @ref errc::not_square if `a` is not square,
/// @ref errc::dimension_mismatch if a vector's size differs from `a`'s,
/// @ref errc::invalid_stride if an operand's strides are not ones BLIS can use
/// (see @ref gemm), or @ref errc::null_buffer if an operand has elements but no
/// data.
template <vector_operand X, vector_operand Y, matrix_operand A>
requires mutable_structured_operand<A, structure::symmetric>
      && square_operand<A>
      && std::same_as<typename vector_ref_t<X>::value_type,
                      typename matrix_ref_t<A>::value_type>
      && std::same_as<typename vector_ref_t<Y>::value_type,
                      typename matrix_ref_t<A>::value_type>
      && (detail::extents_match(matrix_ref_t<A>::static_rows,
                                vector_ref_t<X>::static_size))
      && (detail::extents_match(matrix_ref_t<A>::static_cols,
                                vector_ref_t<Y>::static_size))
[[nodiscard]] result<>
syr2(std::type_identity_t<typename matrix_ref_t<A>::value_type> alpha,
     X x,
     Y y,
     A a) noexcept
{
    const auto xr = as_vector_ref(x);
    const auto yr = as_vector_ref(y);
    const auto ar = as_matrix_ref(a);
    if (auto e = detail::not_square("syr2", "a", ar.rows(), ar.cols()))
        return std::unexpected(*e);
    if (auto e = detail::extent_mismatch("syr2", "rows", ar.rows(), xr.size()))
        return std::unexpected(*e);
    if (auto e =
            detail::extent_mismatch("syr2", "columns", ar.cols(), yr.size()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("syr2", "x", xr.view()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("syr2", "y", yr.view()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("syr2", "a", ar.view()))
        return std::unexpected(*e);
    if (auto e = detail::nonzero_offset("syr2", "a", ar))
        return std::unexpected(*e);
    const ::obj_t alphao = detail::scalar_object(&alpha);
    const ::obj_t xo = detail::object(xr);
    const ::obj_t yo = detail::object(yr);
    const ::obj_t ao = detail::object(ar);
    ::bli_syr2(&alphao, &xo, &yo, &ao);
    return {};
}

/// $A := A + α x y^H + \bar{α} y x^H$, for a Hermitian $A$. Only the triangle
/// of $A$ its operand names is updated, and the imaginary parts of its
/// diagonal are set to zero.
/// If `a` has a diagonal offset other than 0, this returns
/// @ref errc::offset_mismatch: BLIS computes it with the main diagonal.
/// @param alpha The scale of $x y^H$; its conjugate scales $y x^H$.
/// @param x The first vector, conjugated if its operand says so, with as many
/// elements as `a` has rows.
/// @param y The second vector, conjugated if its operand says so, with as
/// many elements as `a` has columns.
/// @param a The Hermitian matrix, square, updated in place.
/// @return Nothing, @ref errc::not_square if `a` is not square,
/// @ref errc::dimension_mismatch if a vector's size differs from `a`'s,
/// @ref errc::invalid_stride if an operand's strides are not ones BLIS can use
/// (see @ref gemm), or @ref errc::null_buffer if an operand has elements but no
/// data.
template <vector_operand X, vector_operand Y, matrix_operand A>
requires mutable_structured_operand<A, structure::hermitian>
      && square_operand<A>
      && std::same_as<typename vector_ref_t<X>::value_type,
                      typename matrix_ref_t<A>::value_type>
      && std::same_as<typename vector_ref_t<Y>::value_type,
                      typename matrix_ref_t<A>::value_type>
      && (detail::extents_match(matrix_ref_t<A>::static_rows,
                                vector_ref_t<X>::static_size))
      && (detail::extents_match(matrix_ref_t<A>::static_cols,
                                vector_ref_t<Y>::static_size))
[[nodiscard]] result<>
her2(std::type_identity_t<typename matrix_ref_t<A>::value_type> alpha,
     X x,
     Y y,
     A a) noexcept
{
    const auto xr = as_vector_ref(x);
    const auto yr = as_vector_ref(y);
    const auto ar = as_matrix_ref(a);
    if (auto e = detail::not_square("her2", "a", ar.rows(), ar.cols()))
        return std::unexpected(*e);
    if (auto e = detail::extent_mismatch("her2", "rows", ar.rows(), xr.size()))
        return std::unexpected(*e);
    if (auto e =
            detail::extent_mismatch("her2", "columns", ar.cols(), yr.size()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("her2", "x", xr.view()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("her2", "y", yr.view()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("her2", "a", ar.view()))
        return std::unexpected(*e);
    if (auto e = detail::nonzero_offset("her2", "a", ar))
        return std::unexpected(*e);
    const ::obj_t alphao = detail::scalar_object(&alpha);
    const ::obj_t xo = detail::object(xr);
    const ::obj_t yo = detail::object(yr);
    const ::obj_t ao = detail::object(ar);
    ::bli_her2(&alphao, &xo, &yo, &ao);
    return {};
}

} // namespace famlies::blis

#endif // FAMLIES_BLIS_LEVEL2_HPP
