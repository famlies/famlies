#ifndef FAMLIES_BLIS_LEVEL1_HPP
#define FAMLIES_BLIS_LEVEL1_HPP

// Level 1: vector-vector operations, and their versions on whole matrices
// and on one diagonal of a matrix (see diagonal()). An operation has a
// diagonal version only where BLIS has one; set_imag and shift exist only on
// a diagonal. Every vector operation takes a diagonal as a vector, through
// diagonal_ref::vector(). The matrix versions BLIS lacks (axpby,
// swap_elements, invert, abs_sum) run its vector operation on each column or
// row, through detail/vectors.hpp.

#include "detail/check.hpp"
#include "detail/object.hpp"
#include "detail/vectors.hpp"
#include "operand.hpp"
#include "types.hpp"
#include <famlies/error.hpp>

#include <blis.h>

#include <concepts>
#include <type_traits>

namespace famlies::blis
{

namespace detail
{

/// A matrix operand BLIS's level-1 matrix operations read as it says: general,
/// or triangular. Symmetric and Hermitian operands are excluded, since BLIS
/// would read them as one triangle.
template <class A>
concept level1_matrix_operand = structured_operand<A, structure::general>
                             || structured_operand<A, structure::triangular>;

} // namespace detail

// -- axpy --------------------------------------------------------------------

/// $y := y + α x$
/// @param alpha The scale of `x`.
/// @param x The vector added, conjugated if its operand says so.
/// @param y The vector updated in place.
/// @return Nothing, @ref errc::dimension_mismatch if `x` and `y` differ in
/// size, @ref errc::invalid_stride if either's stride is not positive, or
/// @ref errc::null_buffer if either has elements but no data.
template <vector_operand X, mutable_vector_view Y>
requires std::same_as<typename vector_ref_t<X>::value_type,
                      typename Y::element_type>
      && (detail::extents_match(vector_ref_t<X>::static_size,
                                Y::static_extent(0)))
[[nodiscard]] result<>
axpy(std::type_identity_t<typename Y::element_type> alpha, X x, Y y) noexcept
{
    const auto xr = as_vector_ref(x);
    if (auto e = detail::extent_mismatch("axpy",
                                         "size",
                                         xr.size(),
                                         detail::to_dim(y.extent(0))))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("axpy", "x", xr.view()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("axpy", "y", y))
        return std::unexpected(*e);
    const ::obj_t ao = detail::scalar_object(&alpha);
    const ::obj_t xo = detail::object(xr);
    const ::obj_t yo = detail::object(y);
    ::bli_axpyv(&ao, &xo, &yo);
    return {};
}

/// $B := B + α A$, for a general or triangular $A$ (transposed and/or
/// conjugated as its operand says). For a triangular $A$, only its triangle
/// is read and only that triangle of `b` is updated, without the diagonal if
/// it is unit.
/// @param alpha The scale of `a`.
/// @param a The matrix added, rows by columns as applied.
/// @param b The matrix updated in place, of the same shape.
/// @return Nothing, @ref errc::dimension_mismatch if the shapes differ,
/// @ref errc::invalid_stride if an operand's strides are not ones BLIS can use
/// (see @ref gemm), or @ref errc::null_buffer if an operand has elements but no
/// data.
template <matrix_operand A, mutable_matrix_view B>
requires detail::level1_matrix_operand<A>
      && std::same_as<typename matrix_ref_t<A>::value_type,
                      typename B::element_type>
      && (detail::extents_match(matrix_ref_t<A>::static_rows,
                                B::static_extent(0)))
      && (detail::extents_match(matrix_ref_t<A>::static_cols,
                                B::static_extent(1)))
[[nodiscard]] result<>
axpy(std::type_identity_t<typename B::element_type> alpha, A a, B b) noexcept
{
    const auto ar = as_matrix_ref(a);
    if (auto e = detail::extent_mismatch("axpy",
                                         "rows",
                                         ar.rows(),
                                         detail::to_dim(b.extent(0))))
        return std::unexpected(*e);
    if (auto e = detail::extent_mismatch("axpy",
                                         "cols",
                                         ar.cols(),
                                         detail::to_dim(b.extent(1))))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("axpy", "a", ar.view()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("axpy", "b", b))
        return std::unexpected(*e);
    const ::obj_t alphao = detail::scalar_object(&alpha);
    const ::obj_t ao = detail::object(ar);
    const ::obj_t bo = detail::object(b);
    ::bli_axpym(&alphao, &ao, &bo);
    return {};
}

/// $b_{i,i+k} := b_{i,i+k} + α a_{i,i+k}$ for every element of diagonal $k$,
/// for a general $A$ (transposed and/or conjugated as its operand says).
/// Nothing is done if diagonal $k$ lies outside the matrices.
/// @param alpha The scale of `a`'s diagonal.
/// @param a The diagonal added.
/// @param b The diagonal updated in place, of a matrix of the same shape as
/// `a`'s as applied, at the same offset.
/// @return Nothing, @ref errc::dimension_mismatch if the matrices' shapes
/// differ, @ref errc::offset_mismatch if the diagonals' offsets differ,
/// @ref errc::invalid_stride if a matrix's strides are not ones BLIS can use
/// (see @ref gemm), or @ref errc::null_buffer if a matrix has elements but no
/// data.
template <diagonal_operand A, mutable_diagonal_operand B>
requires std::same_as<typename A::value_type, typename B::element_type>
      && (detail::extents_match(A::static_rows, B::static_rows))
      && (detail::extents_match(A::static_cols, B::static_cols))
[[nodiscard]] result<>
axpy(std::type_identity_t<typename B::element_type> alpha, A a, B b) noexcept
{
    if (auto e = detail::extent_mismatch("axpy", "rows", a.rows(), b.rows()))
        return std::unexpected(*e);
    if (auto e = detail::extent_mismatch("axpy", "cols", a.cols(), b.cols()))
        return std::unexpected(*e);
    if (auto e =
            detail::offset_mismatch("axpy", "offset", a.offset(), b.offset()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("axpy", "a", a.view()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("axpy", "b", b.view()))
        return std::unexpected(*e);
    const ::obj_t alphao = detail::scalar_object(&alpha);
    const ::obj_t ao = detail::object(a);
    const ::obj_t bo = detail::object(b);
    ::bli_axpyd(&alphao, &ao, &bo);
    return {};
}

// -- axpby -------------------------------------------------------------------

/// $y := β y + α x$
/// @param alpha The scale of `x`.
/// @param x The vector added, conjugated if its operand says so.
/// @param beta The scale of `y`.
/// @param y The vector updated in place.
/// @return Nothing, @ref errc::dimension_mismatch if `x` and `y` differ in
/// size, @ref errc::invalid_stride if either's stride is not positive, or
/// @ref errc::null_buffer if either has elements but no data.
template <vector_operand X, mutable_vector_view Y>
requires std::same_as<typename vector_ref_t<X>::value_type,
                      typename Y::element_type>
      && (detail::extents_match(vector_ref_t<X>::static_size,
                                Y::static_extent(0)))
[[nodiscard]] result<>
axpby(std::type_identity_t<typename Y::element_type> alpha,
      X x,
      std::type_identity_t<typename Y::element_type> beta,
      Y y) noexcept
{
    const auto xr = as_vector_ref(x);
    if (auto e = detail::extent_mismatch("axpby",
                                         "size",
                                         xr.size(),
                                         detail::to_dim(y.extent(0))))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("axpby", "x", xr.view()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("axpby", "y", y))
        return std::unexpected(*e);
    const ::obj_t alphao = detail::scalar_object(&alpha);
    const ::obj_t betao = detail::scalar_object(&beta);
    const ::obj_t xo = detail::object(xr);
    const ::obj_t yo = detail::object(y);
    ::bli_axpbyv(&alphao, &xo, &betao, &yo);
    return {};
}

/// $B := β B + α A$, for a general $A$ (transposed and/or conjugated as its
/// operand says). BLIS has this on vectors only, so it runs once on each
/// column of the matrices, or on each row if both are stored by rows.
/// @param alpha The scale of `a`.
/// @param a The matrix added, rows by columns as applied.
/// @param beta The scale of `b`.
/// @param b The matrix updated in place, of the same shape.
/// @return Nothing, @ref errc::dimension_mismatch if the shapes differ,
/// @ref errc::invalid_stride if an operand's strides are not ones BLIS can use
/// (see @ref gemm), or @ref errc::null_buffer if an operand has elements but no
/// data.
template <matrix_operand A, mutable_matrix_view B>
requires structured_operand<A, structure::general>
      && std::same_as<typename matrix_ref_t<A>::value_type,
                      typename B::element_type>
      && (detail::extents_match(matrix_ref_t<A>::static_rows,
                                B::static_extent(0)))
      && (detail::extents_match(matrix_ref_t<A>::static_cols,
                                B::static_extent(1)))
[[nodiscard]] result<>
axpby(std::type_identity_t<typename B::element_type> alpha,
      A a,
      std::type_identity_t<typename B::element_type> beta,
      B b) noexcept
{
    using T = typename B::element_type;
    const auto ar = as_matrix_ref(a);
    if (auto e = detail::extent_mismatch("axpby",
                                         "rows",
                                         ar.rows(),
                                         detail::to_dim(b.extent(0))))
        return std::unexpected(*e);
    if (auto e = detail::extent_mismatch("axpby",
                                         "cols",
                                         ar.cols(),
                                         detail::to_dim(b.extent(1))))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("axpby", "a", ar.view()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("axpby", "b", b))
        return std::unexpected(*e);
    const auto f = detail::typed<T>(::bli_saxpbyv_ex,
                                    ::bli_daxpbyv_ex,
                                    ::bli_caxpbyv_ex,
                                    ::bli_zaxpbyv_ex);
    const ::conj_t conja = ::bli_extract_conj(
        static_cast<::trans_t>(matrix_ref_t<A>::transposition));
    detail::for_each_vector(
        ar.rows(),
        ar.cols(),
        [&](const ::cntx_t* cntx, dim n, auto x, auto y)
        {
            f(conja,
              n,
              detail::blis_pointer(&alpha),
              x.data,
              x.inc,
              detail::blis_pointer(&beta),
              y.data,
              y.inc,
              cntx,
              nullptr);
        },
        detail::strided(ar),
        detail::strided(as_matrix_ref(b)));
    return {};
}

// -- add ---------------------------------------------------------------------
/// $y := y + x$
/// @param x The vector added, conjugated if its operand says so.
/// @param y The vector updated in place.
/// @return Nothing, @ref errc::dimension_mismatch if `x` and `y` differ in
/// size, @ref errc::invalid_stride if either's stride is not positive, or
/// @ref errc::null_buffer if either has elements but no data.
template <vector_operand X, mutable_vector_view Y>
requires std::same_as<typename vector_ref_t<X>::value_type,
                      typename Y::element_type>
      && (detail::extents_match(vector_ref_t<X>::static_size,
                                Y::static_extent(0)))
[[nodiscard]] result<> add(X x, Y y) noexcept
{
    const auto xr = as_vector_ref(x);
    if (auto e = detail::extent_mismatch("add",
                                         "size",
                                         xr.size(),
                                         detail::to_dim(y.extent(0))))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("add", "x", xr.view()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("add", "y", y))
        return std::unexpected(*e);
    const ::obj_t xo = detail::object(xr);
    const ::obj_t yo = detail::object(y);
    ::bli_addv(&xo, &yo);
    return {};
}

/// $B := B + A$, for a general or triangular $A$ (transposed and/or conjugated
/// as its operand says). For a triangular $A$, only its triangle is read and
/// only that triangle of `b` is updated, without the diagonal if it is unit.
/// @param a The matrix added, rows by columns as applied.
/// @param b The matrix updated in place, of the same shape.
/// @return Nothing, @ref errc::dimension_mismatch if the shapes differ,
/// @ref errc::invalid_stride if an operand's strides are not ones BLIS can use
/// (see @ref gemm), or @ref errc::null_buffer if an operand has elements but no
/// data.
template <matrix_operand A, mutable_matrix_view B>
requires detail::level1_matrix_operand<A>
      && std::same_as<typename matrix_ref_t<A>::value_type,
                      typename B::element_type>
      && (detail::extents_match(matrix_ref_t<A>::static_rows,
                                B::static_extent(0)))
      && (detail::extents_match(matrix_ref_t<A>::static_cols,
                                B::static_extent(1)))
[[nodiscard]] result<> add(A a, B b) noexcept
{
    const auto ar = as_matrix_ref(a);
    if (auto e = detail::extent_mismatch("add",
                                         "rows",
                                         ar.rows(),
                                         detail::to_dim(b.extent(0))))
        return std::unexpected(*e);
    if (auto e = detail::extent_mismatch("add",
                                         "cols",
                                         ar.cols(),
                                         detail::to_dim(b.extent(1))))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("add", "a", ar.view()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("add", "b", b))
        return std::unexpected(*e);
    const ::obj_t ao = detail::object(ar);
    const ::obj_t bo = detail::object(b);
    ::bli_addm(&ao, &bo);
    return {};
}

/// $b_{i,i+k} := b_{i,i+k} + a_{i,i+k}$ for every element of diagonal $k$,
/// for a general $A$ (transposed and/or conjugated as its operand says).
/// Nothing is done if diagonal $k$ lies outside the matrices.
/// @param a The diagonal added.
/// @param b The diagonal updated in place, of a matrix of the same shape as
/// `a`'s as applied, at the same offset.
/// @return Nothing, @ref errc::dimension_mismatch if the matrices' shapes
/// differ, @ref errc::offset_mismatch if the diagonals' offsets differ,
/// @ref errc::invalid_stride if a matrix's strides are not ones BLIS can use
/// (see @ref gemm), or @ref errc::null_buffer if a matrix has elements but no
/// data.
template <diagonal_operand A, mutable_diagonal_operand B>
requires std::same_as<typename A::value_type, typename B::element_type>
      && (detail::extents_match(A::static_rows, B::static_rows))
      && (detail::extents_match(A::static_cols, B::static_cols))
[[nodiscard]] result<> add(A a, B b) noexcept
{
    if (auto e = detail::extent_mismatch("add", "rows", a.rows(), b.rows()))
        return std::unexpected(*e);
    if (auto e = detail::extent_mismatch("add", "cols", a.cols(), b.cols()))
        return std::unexpected(*e);
    if (auto e =
            detail::offset_mismatch("add", "offset", a.offset(), b.offset()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("add", "a", a.view()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("add", "b", b.view()))
        return std::unexpected(*e);
    const ::obj_t ao = detail::object(a);
    const ::obj_t bo = detail::object(b);
    ::bli_addd(&ao, &bo);
    return {};
}

// -- sub ---------------------------------------------------------------------
/// $y := y - x$
/// @param x The vector subtracted, conjugated if its operand says so.
/// @param y The vector updated in place.
/// @return Nothing, @ref errc::dimension_mismatch if `x` and `y` differ in
/// size, @ref errc::invalid_stride if either's stride is not positive, or
/// @ref errc::null_buffer if either has elements but no data.
template <vector_operand X, mutable_vector_view Y>
requires std::same_as<typename vector_ref_t<X>::value_type,
                      typename Y::element_type>
      && (detail::extents_match(vector_ref_t<X>::static_size,
                                Y::static_extent(0)))
[[nodiscard]] result<> sub(X x, Y y) noexcept
{
    const auto xr = as_vector_ref(x);
    if (auto e = detail::extent_mismatch("sub",
                                         "size",
                                         xr.size(),
                                         detail::to_dim(y.extent(0))))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("sub", "x", xr.view()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("sub", "y", y))
        return std::unexpected(*e);
    const ::obj_t xo = detail::object(xr);
    const ::obj_t yo = detail::object(y);
    ::bli_subv(&xo, &yo);
    return {};
}

/// $B := B - A$, for a general or triangular $A$ (transposed and/or conjugated
/// as its operand says). For a triangular $A$, only its triangle is read and
/// only that triangle of `b` is updated, without the diagonal if it is unit.
/// @param a The matrix subtracted, rows by columns as applied.
/// @param b The matrix updated in place, of the same shape.
/// @return Nothing, @ref errc::dimension_mismatch if the shapes differ,
/// @ref errc::invalid_stride if an operand's strides are not ones BLIS can use
/// (see @ref gemm), or @ref errc::null_buffer if an operand has elements but no
/// data.
template <matrix_operand A, mutable_matrix_view B>
requires detail::level1_matrix_operand<A>
      && std::same_as<typename matrix_ref_t<A>::value_type,
                      typename B::element_type>
      && (detail::extents_match(matrix_ref_t<A>::static_rows,
                                B::static_extent(0)))
      && (detail::extents_match(matrix_ref_t<A>::static_cols,
                                B::static_extent(1)))
[[nodiscard]] result<> sub(A a, B b) noexcept
{
    const auto ar = as_matrix_ref(a);
    if (auto e = detail::extent_mismatch("sub",
                                         "rows",
                                         ar.rows(),
                                         detail::to_dim(b.extent(0))))
        return std::unexpected(*e);
    if (auto e = detail::extent_mismatch("sub",
                                         "cols",
                                         ar.cols(),
                                         detail::to_dim(b.extent(1))))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("sub", "a", ar.view()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("sub", "b", b))
        return std::unexpected(*e);
    const ::obj_t ao = detail::object(ar);
    const ::obj_t bo = detail::object(b);
    ::bli_subm(&ao, &bo);
    return {};
}

/// $b_{i,i+k} := b_{i,i+k} - a_{i,i+k}$ for every element of diagonal $k$,
/// for a general $A$ (transposed and/or conjugated as its operand says).
/// Nothing is done if diagonal $k$ lies outside the matrices.
/// @param a The diagonal subtracted.
/// @param b The diagonal updated in place, of a matrix of the same shape as
/// `a`'s as applied, at the same offset.
/// @return Nothing, @ref errc::dimension_mismatch if the matrices' shapes
/// differ, @ref errc::offset_mismatch if the diagonals' offsets differ,
/// @ref errc::invalid_stride if a matrix's strides are not ones BLIS can use
/// (see @ref gemm), or @ref errc::null_buffer if a matrix has elements but no
/// data.
template <diagonal_operand A, mutable_diagonal_operand B>
requires std::same_as<typename A::value_type, typename B::element_type>
      && (detail::extents_match(A::static_rows, B::static_rows))
      && (detail::extents_match(A::static_cols, B::static_cols))
[[nodiscard]] result<> sub(A a, B b) noexcept
{
    if (auto e = detail::extent_mismatch("sub", "rows", a.rows(), b.rows()))
        return std::unexpected(*e);
    if (auto e = detail::extent_mismatch("sub", "cols", a.cols(), b.cols()))
        return std::unexpected(*e);
    if (auto e =
            detail::offset_mismatch("sub", "offset", a.offset(), b.offset()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("sub", "a", a.view()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("sub", "b", b.view()))
        return std::unexpected(*e);
    const ::obj_t ao = detail::object(a);
    const ::obj_t bo = detail::object(b);
    ::bli_subd(&ao, &bo);
    return {};
}

// -- xpby --------------------------------------------------------------------
/// $y := x + β y$
/// @param x The vector added, conjugated if its operand says so.
/// @param beta The scale of `y`.
/// @param y The vector scaled and updated in place.
/// @return Nothing, @ref errc::dimension_mismatch if `x` and `y` differ in
/// size, @ref errc::invalid_stride if either's stride is not positive, or
/// @ref errc::null_buffer if either has elements but no data.
template <vector_operand X, mutable_vector_view Y>
requires std::same_as<typename vector_ref_t<X>::value_type,
                      typename Y::element_type>
      && (detail::extents_match(vector_ref_t<X>::static_size,
                                Y::static_extent(0)))
[[nodiscard]] result<>
xpby(X x, std::type_identity_t<typename Y::element_type> beta, Y y) noexcept
{
    const auto xr = as_vector_ref(x);
    if (auto e = detail::extent_mismatch("xpby",
                                         "size",
                                         xr.size(),
                                         detail::to_dim(y.extent(0))))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("xpby", "x", xr.view()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("xpby", "y", y))
        return std::unexpected(*e);
    const ::obj_t betao = detail::scalar_object(&beta);
    const ::obj_t xo = detail::object(xr);
    const ::obj_t yo = detail::object(y);
    ::bli_xpbyv(&xo, &betao, &yo);
    return {};
}

/// $B := A + β B$, for a general or triangular $A$ (transposed and/or
/// conjugated as its operand says). For a triangular $A$, only its triangle is
/// read and only that triangle of `b` is updated, without the diagonal if it is
/// unit.
/// @param a The matrix added, rows by columns as applied.
/// @param beta The scale of `b`.
/// @param b The matrix scaled and updated in place, of the same shape.
/// @return Nothing, @ref errc::dimension_mismatch if the shapes differ,
/// @ref errc::invalid_stride if an operand's strides are not ones BLIS can use
/// (see @ref gemm), or @ref errc::null_buffer if an operand has elements but no
/// data.
template <matrix_operand A, mutable_matrix_view B>
requires detail::level1_matrix_operand<A>
      && std::same_as<typename matrix_ref_t<A>::value_type,
                      typename B::element_type>
      && (detail::extents_match(matrix_ref_t<A>::static_rows,
                                B::static_extent(0)))
      && (detail::extents_match(matrix_ref_t<A>::static_cols,
                                B::static_extent(1)))
[[nodiscard]] result<>
xpby(A a, std::type_identity_t<typename B::element_type> beta, B b) noexcept
{
    const auto ar = as_matrix_ref(a);
    if (auto e = detail::extent_mismatch("xpby",
                                         "rows",
                                         ar.rows(),
                                         detail::to_dim(b.extent(0))))
        return std::unexpected(*e);
    if (auto e = detail::extent_mismatch("xpby",
                                         "cols",
                                         ar.cols(),
                                         detail::to_dim(b.extent(1))))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("xpby", "a", ar.view()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("xpby", "b", b))
        return std::unexpected(*e);
    const ::obj_t betao = detail::scalar_object(&beta);
    const ::obj_t ao = detail::object(ar);
    const ::obj_t bo = detail::object(b);
    ::bli_xpbym(&ao, &betao, &bo);
    return {};
}

/// $b_{i,i+k} := a_{i,i+k} + β b_{i,i+k}$ for every element of diagonal $k$,
/// for a general $A$ (transposed and/or conjugated as its operand says).
/// Nothing is done if diagonal $k$ lies outside the matrices.
/// @param a The diagonal added.
/// @param beta The scale of `b`'s diagonal.
/// @param b The diagonal scaled and updated in place, of a matrix of the same
/// shape as `a`'s as applied, at the same offset.
/// @return Nothing, @ref errc::dimension_mismatch if the matrices' shapes
/// differ, @ref errc::offset_mismatch if the diagonals' offsets differ,
/// @ref errc::invalid_stride if a matrix's strides are not ones BLIS can use
/// (see @ref gemm), or @ref errc::null_buffer if a matrix has elements but no
/// data.
template <diagonal_operand A, mutable_diagonal_operand B>
requires std::same_as<typename A::value_type, typename B::element_type>
      && (detail::extents_match(A::static_rows, B::static_rows))
      && (detail::extents_match(A::static_cols, B::static_cols))
[[nodiscard]] result<>
xpby(A a, std::type_identity_t<typename B::element_type> beta, B b) noexcept
{
    if (auto e = detail::extent_mismatch("xpby", "rows", a.rows(), b.rows()))
        return std::unexpected(*e);
    if (auto e = detail::extent_mismatch("xpby", "cols", a.cols(), b.cols()))
        return std::unexpected(*e);
    if (auto e =
            detail::offset_mismatch("xpby", "offset", a.offset(), b.offset()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("xpby", "a", a.view()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("xpby", "b", b.view()))
        return std::unexpected(*e);
    const ::obj_t betao = detail::scalar_object(&beta);
    const ::obj_t ao = detail::object(a);
    const ::obj_t bo = detail::object(b);
    ::bli_xpbyd(&ao, &betao, &bo);
    return {};
}

// -- copy --------------------------------------------------------------------

/// $y := x$
/// @param x The vector copied, conjugated if its operand says so.
/// @param y The vector overwritten.
/// @return Nothing, @ref errc::dimension_mismatch if `x` and `y` differ in
/// size, @ref errc::invalid_stride if either's stride is not positive, or
/// @ref errc::null_buffer if either has elements but no data.
template <vector_operand X, mutable_vector_view Y>
requires std::same_as<typename vector_ref_t<X>::value_type,
                      typename Y::element_type>
      && (detail::extents_match(vector_ref_t<X>::static_size,
                                Y::static_extent(0)))
[[nodiscard]] result<> copy(X x, Y y) noexcept
{
    const auto xr = as_vector_ref(x);
    if (auto e = detail::extent_mismatch("copy",
                                         "size",
                                         xr.size(),
                                         detail::to_dim(y.extent(0))))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("copy", "x", xr.view()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("copy", "y", y))
        return std::unexpected(*e);
    const ::obj_t xo = detail::object(xr);
    const ::obj_t yo = detail::object(y);
    ::bli_copyv(&xo, &yo);
    return {};
}

/// $B := A$, for a general or triangular $A$ (transposed and/or conjugated as
/// its operand says). For a triangular $A$, only its triangle is read and only
/// that triangle of `b` is written, without the diagonal if it is unit.
/// @param a The matrix copied, rows by columns as applied.
/// @param b The matrix overwritten, of the same shape.
/// @return Nothing, @ref errc::dimension_mismatch if the shapes differ,
/// @ref errc::invalid_stride if an operand's strides are not ones BLIS can use
/// (see @ref gemm), or @ref errc::null_buffer if an operand has elements but no
/// data.
template <matrix_operand A, mutable_matrix_view B>
requires detail::level1_matrix_operand<A>
      && std::same_as<typename matrix_ref_t<A>::value_type,
                      typename B::element_type>
      && (detail::extents_match(matrix_ref_t<A>::static_rows,
                                B::static_extent(0)))
      && (detail::extents_match(matrix_ref_t<A>::static_cols,
                                B::static_extent(1)))
[[nodiscard]] result<> copy(A a, B b) noexcept
{
    const auto ar = as_matrix_ref(a);
    if (auto e = detail::extent_mismatch("copy",
                                         "rows",
                                         ar.rows(),
                                         detail::to_dim(b.extent(0))))
        return std::unexpected(*e);
    if (auto e = detail::extent_mismatch("copy",
                                         "cols",
                                         ar.cols(),
                                         detail::to_dim(b.extent(1))))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("copy", "a", ar.view()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("copy", "b", b))
        return std::unexpected(*e);
    const ::obj_t ao = detail::object(ar);
    const ::obj_t bo = detail::object(b);
    ::bli_copym(&ao, &bo);
    return {};
}

/// $b_{i,i+k} := a_{i,i+k}$ for every element of diagonal $k$, for a general
/// $A$ (transposed and/or conjugated as its operand says). Nothing is done if
/// diagonal $k$ lies outside the matrices.
/// @param a The diagonal copied.
/// @param b The diagonal overwritten, of a matrix of the same shape as `a`'s
/// as applied, at the same offset.
/// @return Nothing, @ref errc::dimension_mismatch if the matrices' shapes
/// differ, @ref errc::offset_mismatch if the diagonals' offsets differ,
/// @ref errc::invalid_stride if a matrix's strides are not ones BLIS can use
/// (see @ref gemm), or @ref errc::null_buffer if a matrix has elements but no
/// data.
template <diagonal_operand A, mutable_diagonal_operand B>
requires std::same_as<typename A::value_type, typename B::element_type>
      && (detail::extents_match(A::static_rows, B::static_rows))
      && (detail::extents_match(A::static_cols, B::static_cols))
[[nodiscard]] result<> copy(A a, B b) noexcept
{
    if (auto e = detail::extent_mismatch("copy", "rows", a.rows(), b.rows()))
        return std::unexpected(*e);
    if (auto e = detail::extent_mismatch("copy", "cols", a.cols(), b.cols()))
        return std::unexpected(*e);
    if (auto e =
            detail::offset_mismatch("copy", "offset", a.offset(), b.offset()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("copy", "a", a.view()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("copy", "b", b.view()))
        return std::unexpected(*e);
    const ::obj_t ao = detail::object(a);
    const ::obj_t bo = detail::object(b);
    ::bli_copyd(&ao, &bo);
    return {};
}

// -- scal --------------------------------------------------------------------

/// $x := α x$
/// @param alpha The scale.
/// @param x The vector scaled in place.
/// @return Nothing, @ref errc::invalid_stride if `x`'s stride is not positive,
/// or @ref errc::null_buffer if `x` has elements but no data.
template <mutable_vector_view X>
[[nodiscard]] result<>
scal(std::type_identity_t<typename X::element_type> alpha, X x) noexcept
{
    if (auto e = detail::invalid_operand("scal", "x", x))
        return std::unexpected(*e);
    const ::obj_t alphao = detail::scalar_object(&alpha);
    const ::obj_t xo = detail::object(x);
    ::bli_scalv(&alphao, &xo);
    return {};
}

/// $A := α A$
/// @param alpha The scale.
/// @param a The matrix scaled in place.
/// @return Nothing, @ref errc::invalid_stride if `a`'s strides are not ones
/// BLIS can use (see @ref gemm), or @ref errc::null_buffer if `a` has elements
/// but no data.
template <mutable_matrix_view A>
[[nodiscard]] result<>
scal(std::type_identity_t<typename A::element_type> alpha, A a) noexcept
{
    if (auto e = detail::invalid_operand("scal", "a", a))
        return std::unexpected(*e);
    const ::obj_t alphao = detail::scalar_object(&alpha);
    const ::obj_t ao = detail::object(a);
    ::bli_scalm(&alphao, &ao);
    return {};
}

/// $a_{i,i+k} := α a_{i,i+k}$ for every element of diagonal $k$. Nothing is
/// done if diagonal $k$ lies outside the matrix.
/// @param alpha The scale.
/// @param a The diagonal scaled in place.
/// @return Nothing, @ref errc::invalid_stride if the matrix's strides are not
/// ones BLIS can use (see @ref gemm), or @ref errc::null_buffer if the matrix
/// has elements but no data.
template <mutable_diagonal_operand A>
[[nodiscard]] result<>
scal(std::type_identity_t<typename A::element_type> alpha, A a) noexcept
{
    if (auto e = detail::invalid_operand("scal", "a", a.view()))
        return std::unexpected(*e);
    const ::obj_t alphao = detail::scalar_object(&alpha);
    const ::obj_t ao = detail::object(a);
    ::bli_scald(&alphao, &ao);
    return {};
}

/// $y := α x$
/// @param alpha The scale.
/// @param x The vector scaled, conjugated if its operand says so.
/// @param y The vector overwritten.
/// @return Nothing, @ref errc::dimension_mismatch if `x` and `y` differ in
/// size, @ref errc::invalid_stride if either's stride is not positive, or
/// @ref errc::null_buffer if either has elements but no data.
template <vector_operand X, mutable_vector_view Y>
requires std::same_as<typename vector_ref_t<X>::value_type,
                      typename Y::element_type>
      && (detail::extents_match(vector_ref_t<X>::static_size,
                                Y::static_extent(0)))
[[nodiscard]] result<>
scal(std::type_identity_t<typename Y::element_type> alpha, X x, Y y) noexcept
{
    const auto xr = as_vector_ref(x);
    if (auto e = detail::extent_mismatch("scal",
                                         "size",
                                         xr.size(),
                                         detail::to_dim(y.extent(0))))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("scal", "x", xr.view()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("scal", "y", y))
        return std::unexpected(*e);
    const ::obj_t alphao = detail::scalar_object(&alpha);
    const ::obj_t xo = detail::object(xr);
    const ::obj_t yo = detail::object(y);
    ::bli_scal2v(&alphao, &xo, &yo);
    return {};
}

/// $B := α A$, for a general or triangular $A$ (transposed and/or conjugated
/// as its operand says). For a triangular $A$, only its triangle is read and
/// only that triangle of `b` is written, without the diagonal if it is unit.
/// @param alpha The scale.
/// @param a The matrix scaled, rows by columns as applied.
/// @param b The matrix overwritten, of the same shape.
/// @return Nothing, @ref errc::dimension_mismatch if the shapes differ,
/// @ref errc::invalid_stride if an operand's strides are not ones BLIS can use
/// (see @ref gemm), or @ref errc::null_buffer if an operand has elements but no
/// data.
template <matrix_operand A, mutable_matrix_view B>
requires detail::level1_matrix_operand<A>
      && std::same_as<typename matrix_ref_t<A>::value_type,
                      typename B::element_type>
      && (detail::extents_match(matrix_ref_t<A>::static_rows,
                                B::static_extent(0)))
      && (detail::extents_match(matrix_ref_t<A>::static_cols,
                                B::static_extent(1)))
[[nodiscard]] result<>
scal(std::type_identity_t<typename B::element_type> alpha, A a, B b) noexcept
{
    const auto ar = as_matrix_ref(a);
    if (auto e = detail::extent_mismatch("scal",
                                         "rows",
                                         ar.rows(),
                                         detail::to_dim(b.extent(0))))
        return std::unexpected(*e);
    if (auto e = detail::extent_mismatch("scal",
                                         "cols",
                                         ar.cols(),
                                         detail::to_dim(b.extent(1))))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("scal", "a", ar.view()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("scal", "b", b))
        return std::unexpected(*e);
    const ::obj_t alphao = detail::scalar_object(&alpha);
    // With a zero alpha, bli_scal2m sets the triangle of a as stored, so a
    // transposed triangle is passed as the triangle it applies.
    const ::obj_t ao = detail::untransposed_object(ar);
    const ::obj_t bo = detail::object(b);
    ::bli_scal2m(&alphao, &ao, &bo);
    return {};
}

/// $b_{i,i+k} := α a_{i,i+k}$ for every element of diagonal $k$, for a
/// general $A$ (transposed and/or conjugated as its operand says). Nothing is
/// done if diagonal $k$ lies outside the matrices.
/// @param alpha The scale.
/// @param a The diagonal scaled.
/// @param b The diagonal overwritten, of a matrix of the same shape as `a`'s
/// as applied, at the same offset.
/// @return Nothing, @ref errc::dimension_mismatch if the matrices' shapes
/// differ, @ref errc::offset_mismatch if the diagonals' offsets differ,
/// @ref errc::invalid_stride if a matrix's strides are not ones BLIS can use
/// (see @ref gemm), or @ref errc::null_buffer if a matrix has elements but no
/// data.
template <diagonal_operand A, mutable_diagonal_operand B>
requires std::same_as<typename A::value_type, typename B::element_type>
      && (detail::extents_match(A::static_rows, B::static_rows))
      && (detail::extents_match(A::static_cols, B::static_cols))
[[nodiscard]] result<>
scal(std::type_identity_t<typename B::element_type> alpha, A a, B b) noexcept
{
    if (auto e = detail::extent_mismatch("scal", "rows", a.rows(), b.rows()))
        return std::unexpected(*e);
    if (auto e = detail::extent_mismatch("scal", "cols", a.cols(), b.cols()))
        return std::unexpected(*e);
    if (auto e =
            detail::offset_mismatch("scal", "offset", a.offset(), b.offset()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("scal", "a", a.view()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("scal", "b", b.view()))
        return std::unexpected(*e);
    const ::obj_t alphao = detail::scalar_object(&alpha);
    const ::obj_t ao = detail::object(a);
    const ::obj_t bo = detail::object(b);
    ::bli_scal2d(&alphao, &ao, &bo);
    return {};
}

// -- invscal -----------------------------------------------------------------

/// $x := x / α$. If $α$ is zero, `x` is left unchanged, as BLIS leaves it.
/// @param alpha The divisor.
/// @param x The vector divided in place.
/// @return Nothing, @ref errc::invalid_stride if `x`'s stride is not positive,
/// or @ref errc::null_buffer if `x` has elements but no data.
template <mutable_vector_view X>
[[nodiscard]] result<>
invscal(std::type_identity_t<typename X::element_type> alpha, X x) noexcept
{
    if (auto e = detail::invalid_operand("invscal", "x", x))
        return std::unexpected(*e);
    const ::obj_t alphao = detail::scalar_object(&alpha);
    const ::obj_t xo = detail::object(x);
    ::bli_invscalv(&alphao, &xo);
    return {};
}

/// $A := A / α$. If $α$ is zero, `a` is left unchanged, as BLIS leaves it.
/// @param alpha The divisor.
/// @param a The matrix divided in place.
/// @return Nothing, @ref errc::invalid_stride if `a`'s strides are not ones
/// BLIS can use (see @ref gemm), or @ref errc::null_buffer if `a` has elements
/// but no data.
template <mutable_matrix_view A>
[[nodiscard]] result<>
invscal(std::type_identity_t<typename A::element_type> alpha, A a) noexcept
{
    if (auto e = detail::invalid_operand("invscal", "a", a))
        return std::unexpected(*e);
    const ::obj_t alphao = detail::scalar_object(&alpha);
    const ::obj_t ao = detail::object(a);
    ::bli_invscalm(&alphao, &ao);
    return {};
}

/// $a_{i,i+k} := a_{i,i+k} / α$ for every element of diagonal $k$. Nothing is
/// done if diagonal $k$ lies outside the matrix, or if $α$ is zero, as BLIS
/// does.
/// @param alpha The divisor.
/// @param a The diagonal divided in place.
/// @return Nothing, @ref errc::invalid_stride if the matrix's strides are not
/// ones BLIS can use (see @ref gemm), or @ref errc::null_buffer if the matrix
/// has elements but no data.
template <mutable_diagonal_operand A>
[[nodiscard]] result<>
invscal(std::type_identity_t<typename A::element_type> alpha, A a) noexcept
{
    if (auto e = detail::invalid_operand("invscal", "a", a.view()))
        return std::unexpected(*e);
    const ::obj_t alphao = detail::scalar_object(&alpha);
    const ::obj_t ao = detail::object(a);
    ::bli_invscald(&alphao, &ao);
    return {};
}

// -- invert ------------------------------------------------------------------

/// $x_i := 1 / x_i$ for every $i$.
/// @param x The vector inverted in place.
/// @return Nothing, @ref errc::invalid_stride if `x`'s stride is not positive,
/// or @ref errc::null_buffer if `x` has elements but no data.
template <mutable_vector_view X> [[nodiscard]] result<> invert(X x) noexcept
{
    if (auto e = detail::invalid_operand("invert", "x", x))
        return std::unexpected(*e);
    const ::obj_t xo = detail::object(x);
    ::bli_invertv(&xo);
    return {};
}

/// $a_{i,i+k} := 1 / a_{i,i+k}$ for every element of diagonal $k$. Nothing is
/// done if diagonal $k$ lies outside the matrix.
/// @param a The diagonal inverted in place.
/// @return Nothing, @ref errc::invalid_stride if the matrix's strides are not
/// ones BLIS can use (see @ref gemm), or @ref errc::null_buffer if the matrix
/// has elements but no data.
template <mutable_diagonal_operand A>
[[nodiscard]] result<> invert(A a) noexcept
{
    if (auto e = detail::invalid_operand("invert", "a", a.view()))
        return std::unexpected(*e);
    const ::obj_t ao = detail::object(a);
    ::bli_invertd(&ao);
    return {};
}

/// $a_{ij} := 1 / a_{ij}$ for every $i$, $j$: the reciprocal of each element,
/// not the inverse of $A$. BLIS has this on vectors only, so it runs once on
/// each column, or on each row if `a` is stored by rows.
/// @param a The matrix inverted in place.
/// @return Nothing, @ref errc::invalid_stride if `a`'s strides are not ones
/// BLIS can use (see @ref gemm), or @ref errc::null_buffer if `a` has elements
/// but no data.
template <mutable_matrix_view A> [[nodiscard]] result<> invert(A a) noexcept
{
    using T = typename A::element_type;
    if (auto e = detail::invalid_operand("invert", "a", a))
        return std::unexpected(*e);
    const auto f = detail::typed<T>(::bli_sinvertv_ex,
                                    ::bli_dinvertv_ex,
                                    ::bli_cinvertv_ex,
                                    ::bli_zinvertv_ex);
    detail::for_each_vector(
        detail::to_dim(a.extent(0)),
        detail::to_dim(a.extent(1)),
        [&](const ::cntx_t* cntx, dim n, auto x)
        { f(n, x.data, x.inc, cntx, nullptr); },
        detail::strided(as_matrix_ref(a)));
    return {};
}

// -- set ---------------------------------------------------------------------

/// $x_i := α$ for every $i$.
/// @param alpha The value.
/// @param x The vector overwritten.
/// @return Nothing, @ref errc::invalid_stride if `x`'s stride is not positive,
/// or @ref errc::null_buffer if `x` has elements but no data.
template <mutable_vector_view X>
[[nodiscard]] result<> set(std::type_identity_t<typename X::element_type> alpha,
                           X x) noexcept
{
    if (auto e = detail::invalid_operand("set", "x", x))
        return std::unexpected(*e);
    const ::obj_t alphao = detail::scalar_object(&alpha);
    const ::obj_t xo = detail::object(x);
    ::bli_setv(&alphao, &xo);
    return {};
}

/// $a_{ij} := α$ for every $i$, $j$.
/// @param alpha The value.
/// @param a The matrix overwritten.
/// @return Nothing, @ref errc::invalid_stride if `a`'s strides are not ones
/// BLIS can use (see @ref gemm), or @ref errc::null_buffer if `a` has elements
/// but no data.
template <mutable_matrix_view A>
[[nodiscard]] result<> set(std::type_identity_t<typename A::element_type> alpha,
                           A a) noexcept
{
    if (auto e = detail::invalid_operand("set", "a", a))
        return std::unexpected(*e);
    const ::obj_t alphao = detail::scalar_object(&alpha);
    const ::obj_t ao = detail::object(a);
    ::bli_setm(&alphao, &ao);
    return {};
}

/// $a_{i,i+k} := α$ for every element of diagonal $k$. Nothing is done if
/// diagonal $k$ lies outside the matrix.
/// @param alpha The value.
/// @param a The diagonal overwritten.
/// @return Nothing, @ref errc::invalid_stride if the matrix's strides are not
/// ones BLIS can use (see @ref gemm), or @ref errc::null_buffer if the matrix
/// has elements but no data.
template <mutable_diagonal_operand A>
[[nodiscard]] result<> set(std::type_identity_t<typename A::element_type> alpha,
                           A a) noexcept
{
    if (auto e = detail::invalid_operand("set", "a", a.view()))
        return std::unexpected(*e);
    const ::obj_t alphao = detail::scalar_object(&alpha);
    const ::obj_t ao = detail::object(a);
    ::bli_setd(&alphao, &ao);
    return {};
}

// -- set_imag ----------------------------------------------------------------

/// $\operatorname{Im} a_{i,i+k} := α$ for every element of diagonal $k$, for
/// a complex $A$; real parts are kept. Nothing is done if diagonal $k$ lies
/// outside the matrix.
/// @param alpha The imaginary part, a real number.
/// @param a The diagonal overwritten.
/// @return Nothing, @ref errc::invalid_stride if the matrix's strides are not
/// ones BLIS can use (see @ref gemm), or @ref errc::null_buffer if the matrix
/// has elements but no data.
template <mutable_diagonal_operand A>
requires complex_scalar<typename A::value_type>
[[nodiscard]] result<> set_imag(real_t<typename A::value_type> alpha,
                                A a) noexcept
{
    if (auto e = detail::invalid_operand("set_imag", "a", a.view()))
        return std::unexpected(*e);
    // BLIS reads alpha as a real number, without converting it.
    const ::obj_t alphao = detail::scalar_object(&alpha);
    const ::obj_t ao = detail::object(a);
    ::bli_setid(&alphao, &ao);
    return {};
}

// -- shift -------------------------------------------------------------------

/// $a_{i,i+k} := a_{i,i+k} + α$ for every element of diagonal $k$: on the
/// main diagonal, $A := A + α I$. Nothing is done if diagonal $k$ lies outside
/// the matrix.
/// @param alpha The value added.
/// @param a The diagonal updated in place.
/// @return Nothing, @ref errc::invalid_stride if the matrix's strides are not
/// ones BLIS can use (see @ref gemm), or @ref errc::null_buffer if the matrix
/// has elements but no data.
template <mutable_diagonal_operand A>
[[nodiscard]] result<>
shift(std::type_identity_t<typename A::element_type> alpha, A a) noexcept
{
    if (auto e = detail::invalid_operand("shift", "a", a.view()))
        return std::unexpected(*e);
    const ::obj_t alphao = detail::scalar_object(&alpha);
    const ::obj_t ao = detail::object(a);
    ::bli_shiftd(&alphao, &ao);
    return {};
}

// -- swap_elements -----------------------------------------------------------

/// Exchanges the elements of $x$ and $y$. Not named `swap`: after a
/// using-directive, an unqualified `swap(x, y)` on two views of the same type
/// would call `std::mdspan`'s own `swap`, which exchanges the views.
/// @param x The first vector.
/// @param y The second vector, of the same size.
/// @return Nothing, @ref errc::dimension_mismatch if `x` and `y` differ in
/// size, @ref errc::invalid_stride if either's stride is not positive, or
/// @ref errc::null_buffer if either has elements but no data.
template <mutable_vector_view X, mutable_vector_view Y>
requires std::same_as<typename X::element_type, typename Y::element_type>
      && (detail::extents_match(X::static_extent(0), Y::static_extent(0)))
[[nodiscard]] result<> swap_elements(X x, Y y) noexcept
{
    if (auto e = detail::extent_mismatch("swap_elements",
                                         "size",
                                         detail::to_dim(x.extent(0)),
                                         detail::to_dim(y.extent(0))))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("swap_elements", "x", x))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("swap_elements", "y", y))
        return std::unexpected(*e);
    const ::obj_t xo = detail::object(x);
    const ::obj_t yo = detail::object(y);
    ::bli_swapv(&xo, &yo);
    return {};
}

/// Exchanges the elements of $A$ and $B$. BLIS has this on vectors only, so it
/// runs once on each column of the matrices, or on each row if both are
/// stored by rows.
/// @param a The first matrix.
/// @param b The second matrix, of the same shape.
/// @return Nothing, @ref errc::dimension_mismatch if the shapes differ,
/// @ref errc::invalid_stride if an operand's strides are not ones BLIS can use
/// (see @ref gemm), or @ref errc::null_buffer if an operand has elements but no
/// data.
template <mutable_matrix_view A, mutable_matrix_view B>
requires std::same_as<typename A::element_type, typename B::element_type>
      && (detail::extents_match(A::static_extent(0), B::static_extent(0)))
      && (detail::extents_match(A::static_extent(1), B::static_extent(1)))
[[nodiscard]] result<> swap_elements(A a, B b) noexcept
{
    using T = typename A::element_type;
    if (auto e = detail::extent_mismatch("swap_elements",
                                         "rows",
                                         detail::to_dim(a.extent(0)),
                                         detail::to_dim(b.extent(0))))
        return std::unexpected(*e);
    if (auto e = detail::extent_mismatch("swap_elements",
                                         "cols",
                                         detail::to_dim(a.extent(1)),
                                         detail::to_dim(b.extent(1))))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("swap_elements", "a", a))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("swap_elements", "b", b))
        return std::unexpected(*e);
    const auto f = detail::typed<T>(::bli_sswapv_ex,
                                    ::bli_dswapv_ex,
                                    ::bli_cswapv_ex,
                                    ::bli_zswapv_ex);
    detail::for_each_vector(
        detail::to_dim(a.extent(0)),
        detail::to_dim(a.extent(1)),
        [&](const ::cntx_t* cntx, dim n, auto x, auto y)
        { f(n, x.data, x.inc, y.data, y.inc, cntx, nullptr); },
        detail::strided(as_matrix_ref(a)),
        detail::strided(as_matrix_ref(b)));
    return {};
}

// -- dot ---------------------------------------------------------------------

/// The dot product of `x` and `y`: $\sum_i x_i y_i$. Conjugate `x` or `y`
/// for the complex inner product.
/// @param x The first vector.
/// @param y The second vector, of the same size.
/// @return The dot product, @ref errc::dimension_mismatch if `x` and `y` differ
/// in size, @ref errc::invalid_stride if either's stride is not positive, or
/// @ref errc::null_buffer if either has elements but no data.
template <vector_operand X, vector_operand Y>
requires std::same_as<typename vector_ref_t<X>::value_type,
                      typename vector_ref_t<Y>::value_type>
      && (detail::extents_match(vector_ref_t<X>::static_size,
                                vector_ref_t<Y>::static_size))
[[nodiscard]] auto dot(X x, Y y) noexcept
    -> result<typename vector_ref_t<X>::value_type>
{
    const auto xr = as_vector_ref(x);
    const auto yr = as_vector_ref(y);
    if (auto e = detail::extent_mismatch("dot", "size", xr.size(), yr.size()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("dot", "x", xr.view()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("dot", "y", yr.view()))
        return std::unexpected(*e);
    typename vector_ref_t<X>::value_type rho{};
    const ::obj_t xo = detail::object(xr);
    const ::obj_t yo = detail::object(yr);
    const ::obj_t ro = detail::scalar_object(&rho);
    ::bli_dotv(&xo, &yo, &ro);
    return rho;
}

/// $β ρ + α \sum_i x_i y_i$. Conjugate `x` or `y` for the complex inner
/// product.
/// @param alpha The scale of the dot product.
/// @param x The first vector.
/// @param y The second vector, of the same size.
/// @param beta The scale of `rho`.
/// @param rho The value the scaled dot product is added to.
/// @return The sum, @ref errc::dimension_mismatch if `x` and `y` differ in
/// size, @ref errc::invalid_stride if either's stride is not positive, or
/// @ref errc::null_buffer if either has elements but no data.
template <vector_operand X, vector_operand Y>
requires std::same_as<typename vector_ref_t<X>::value_type,
                      typename vector_ref_t<Y>::value_type>
      && (detail::extents_match(vector_ref_t<X>::static_size,
                                vector_ref_t<Y>::static_size))
[[nodiscard]] auto
dot(std::type_identity_t<typename vector_ref_t<X>::value_type> alpha,
    X x,
    Y y,
    std::type_identity_t<typename vector_ref_t<X>::value_type> beta,
    std::type_identity_t<typename vector_ref_t<X>::value_type> rho) noexcept
    -> result<typename vector_ref_t<X>::value_type>
{
    const auto xr = as_vector_ref(x);
    const auto yr = as_vector_ref(y);
    if (auto e = detail::extent_mismatch("dot", "size", xr.size(), yr.size()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("dot", "x", xr.view()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("dot", "y", yr.view()))
        return std::unexpected(*e);
    const ::obj_t alphao = detail::scalar_object(&alpha);
    const ::obj_t betao = detail::scalar_object(&beta);
    const ::obj_t xo = detail::object(xr);
    const ::obj_t yo = detail::object(yr);
    const ::obj_t ro = detail::scalar_object(&rho);
    ::bli_dotxv(&alphao, &xo, &yo, &betao, &ro);
    return rho;
}

// -- Norms -------------------------------------------------------------------

/// The Euclidean (Frobenius) norm of `x`, $\lVert x \rVert_2$.
/// @param x The vector, conjugated or not.
/// @return The norm, in the @ref real_t of `x`'s elements,
/// @ref errc::invalid_stride if `x`'s stride is not positive, or
/// @ref errc::null_buffer if `x` has elements but no data.
template <vector_operand X>
[[nodiscard]] auto norm_f(X x) noexcept
    -> result<real_t<std::remove_const_t<typename X::element_type>>>
{
    const auto v = as_vector_ref(x).view();
    if (auto e = detail::invalid_operand("norm_f", "x", v))
        return std::unexpected(*e);
    real_t<std::remove_const_t<typename X::element_type>> norm{};
    const ::obj_t xo = detail::object(v);
    const ::obj_t no = detail::scalar_object(&norm);
    ::bli_normfv(&xo, &no);
    return norm;
}

/// The Frobenius norm of `a`,
/// $\lVert A \rVert_F = \sqrt{\sum_{ij} |a_{ij}|^2}$, for a general or
/// triangular $A$ (only its triangle, with ones on the diagonal if it is
/// unit).
/// If `a` is unit triangular, it must be square and its offset 0, or this
/// returns @ref errc::not_square or @ref errc::offset_mismatch: otherwise BLIS
/// takes the wrong elements to be ones.
/// @param a The matrix, transposed and/or conjugated or not.
/// @return The norm, in the @ref real_t of `a`'s elements,
/// @ref errc::invalid_stride if `a`'s strides are not ones BLIS can use (see
/// @ref gemm), or @ref errc::null_buffer if `a` has elements but no data.
template <matrix_operand A>
requires detail::level1_matrix_operand<A>
[[nodiscard]] auto norm_f(A a) noexcept
    -> result<real_t<typename matrix_ref_t<A>::value_type>>
{
    const auto ar = as_matrix_ref(a);
    if (auto e = detail::invalid_operand("norm_f", "a", ar.view()))
        return std::unexpected(*e);
    // With a unit diagonal, BLIS takes the first or last element of each
    // column (or row) to be the one on the diagonal, which an offset or a
    // shape that is not square breaks (frame/util/bli_util_unb_var1.c).
    if (ar.diagonal() == diag::unit)
    {
        if (auto e = detail::not_square("norm_f", "a", ar.rows(), ar.cols()))
            return std::unexpected(*e);
        if (auto e = detail::nonzero_offset("norm_f", "a", ar))
            return std::unexpected(*e);
    }
    real_t<typename matrix_ref_t<A>::value_type> norm{};
    const ::obj_t ao = detail::object(ar);
    const ::obj_t no = detail::scalar_object(&norm);
    ::bli_normfm(&ao, &no);
    return norm;
}

/// The 1-norm of `x`, $\lVert x \rVert_1 = \sum_i |x_i|$ (for complex
/// elements, the sum of magnitudes; see @ref abs_sum for BLAS's `asum`).
/// @param x The vector, conjugated or not.
/// @return The norm, in the @ref real_t of `x`'s elements,
/// @ref errc::invalid_stride if `x`'s stride is not positive, or
/// @ref errc::null_buffer if `x` has elements but no data.
template <vector_operand X>
[[nodiscard]] auto norm_1(X x) noexcept
    -> result<real_t<std::remove_const_t<typename X::element_type>>>
{
    const auto v = as_vector_ref(x).view();
    if (auto e = detail::invalid_operand("norm_1", "x", v))
        return std::unexpected(*e);
    real_t<std::remove_const_t<typename X::element_type>> norm{};
    const ::obj_t xo = detail::object(v);
    const ::obj_t no = detail::scalar_object(&norm);
    ::bli_norm1v(&xo, &no);
    return norm;
}

/// The 1-norm of `a`, its largest column sum
/// $\lVert A \rVert_1 = \max_j \sum_i |a_{ij}|$, for a general or triangular
/// $A$ (only its triangle, with ones on the diagonal if it is unit).
/// If `a` is unit triangular, it must be square and its offset 0, or this
/// returns @ref errc::not_square or @ref errc::offset_mismatch: otherwise BLIS
/// takes the wrong elements to be ones.
/// @param a The matrix, as applied: the 1-norm of a transposed operand is the
/// infinity-norm of its storage.
/// @return The norm, in the @ref real_t of `a`'s elements,
/// @ref errc::invalid_stride if `a`'s strides are not ones BLIS can use (see
/// @ref gemm), or @ref errc::null_buffer if `a` has elements but no data.
template <matrix_operand A>
requires detail::level1_matrix_operand<A>
[[nodiscard]] auto norm_1(A a) noexcept
    -> result<real_t<typename matrix_ref_t<A>::value_type>>
{
    const auto ar = as_matrix_ref(a);
    if (auto e = detail::invalid_operand("norm_1", "a", ar.view()))
        return std::unexpected(*e);
    // With a unit diagonal, BLIS takes the first or last element of each
    // column (or row) to be the one on the diagonal, which an offset or a
    // shape that is not square breaks (frame/util/bli_util_unb_var1.c).
    if (ar.diagonal() == diag::unit)
    {
        if (auto e = detail::not_square("norm_1", "a", ar.rows(), ar.cols()))
            return std::unexpected(*e);
        if (auto e = detail::nonzero_offset("norm_1", "a", ar))
            return std::unexpected(*e);
    }
    real_t<typename matrix_ref_t<A>::value_type> norm{};
    const ::obj_t ao = detail::object(ar);
    const ::obj_t no = detail::scalar_object(&norm);
    // BLIS's matrix norms read the matrix as stored.
    if constexpr (is_transposed(matrix_ref_t<A>::transposition))
        ::bli_normim(&ao, &no);
    else
        ::bli_norm1m(&ao, &no);
    return norm;
}

/// The infinity-norm of `x`, $\lVert x \rVert_\infty = \max_i |x_i|$ (for
/// complex elements, the largest magnitude).
/// @param x The vector, conjugated or not.
/// @return The norm, in the @ref real_t of `x`'s elements,
/// @ref errc::invalid_stride if `x`'s stride is not positive, or
/// @ref errc::null_buffer if `x` has elements but no data.
template <vector_operand X>
[[nodiscard]] auto norm_inf(X x) noexcept
    -> result<real_t<std::remove_const_t<typename X::element_type>>>
{
    const auto v = as_vector_ref(x).view();
    if (auto e = detail::invalid_operand("norm_inf", "x", v))
        return std::unexpected(*e);
    real_t<std::remove_const_t<typename X::element_type>> norm{};
    const ::obj_t xo = detail::object(v);
    const ::obj_t no = detail::scalar_object(&norm);
    ::bli_normiv(&xo, &no);
    return norm;
}

/// The infinity-norm of `a`, its largest row sum
/// $\lVert A \rVert_\infty = \max_i \sum_j |a_{ij}|$, for a general or
/// triangular $A$ (only its triangle, with ones on the diagonal if it is
/// unit).
/// If `a` is unit triangular, it must be square and its offset 0, or this
/// returns @ref errc::not_square or @ref errc::offset_mismatch: otherwise BLIS
/// takes the wrong elements to be ones.
/// @param a The matrix, as applied: the infinity-norm of a transposed operand
/// is the 1-norm of its storage.
/// @return The norm, in the @ref real_t of `a`'s elements,
/// @ref errc::invalid_stride if `a`'s strides are not ones BLIS can use (see
/// @ref gemm), or @ref errc::null_buffer if `a` has elements but no data.
template <matrix_operand A>
requires detail::level1_matrix_operand<A>
[[nodiscard]] auto norm_inf(A a) noexcept
    -> result<real_t<typename matrix_ref_t<A>::value_type>>
{
    const auto ar = as_matrix_ref(a);
    if (auto e = detail::invalid_operand("norm_inf", "a", ar.view()))
        return std::unexpected(*e);
    // With a unit diagonal, BLIS takes the first or last element of each
    // column (or row) to be the one on the diagonal, which an offset or a
    // shape that is not square breaks (frame/util/bli_util_unb_var1.c).
    if (ar.diagonal() == diag::unit)
    {
        if (auto e = detail::not_square("norm_inf", "a", ar.rows(), ar.cols()))
            return std::unexpected(*e);
        if (auto e = detail::nonzero_offset("norm_inf", "a", ar))
            return std::unexpected(*e);
    }
    real_t<typename matrix_ref_t<A>::value_type> norm{};
    const ::obj_t ao = detail::object(ar);
    const ::obj_t no = detail::scalar_object(&norm);
    // BLIS's matrix norms read the matrix as stored.
    if constexpr (is_transposed(matrix_ref_t<A>::transposition))
        ::bli_norm1m(&ao, &no);
    else
        ::bli_normim(&ao, &no);
    return norm;
}

/// The sum of the absolute values of `x`'s components,
/// $\sum_i |\operatorname{Re} x_i| + |\operatorname{Im} x_i|$: BLAS's `asum`.
/// For real elements it is @ref norm_1.
/// @param x The vector, conjugated or not.
/// @return The sum, in the @ref real_t of `x`'s elements,
/// @ref errc::invalid_stride if `x`'s stride is not positive, or
/// @ref errc::null_buffer if `x` has elements but no data.
template <vector_operand X>
[[nodiscard]] auto abs_sum(X x) noexcept
    -> result<real_t<std::remove_const_t<typename X::element_type>>>
{
    const auto v = as_vector_ref(x).view();
    if (auto e = detail::invalid_operand("abs_sum", "x", v))
        return std::unexpected(*e);
    real_t<std::remove_const_t<typename X::element_type>> sum{};
    const ::obj_t xo = detail::object(v);
    const ::obj_t so = detail::scalar_object(&sum);
    ::bli_asumv(&xo, &so);
    return sum;
}

/// The sum of the absolute values of the components of every element of $A$,
/// $\sum_{i,j} |\operatorname{Re} a_{ij}| + |\operatorname{Im} a_{ij}|$, for a
/// general $A$; not the matrix's @ref norm_1. BLIS has this on vectors only,
/// so it is summed over each column, or each row if `a` is stored by rows.
/// @param a The matrix, transposed and/or conjugated or not.
/// @return The sum, in the @ref real_t of `a`'s elements,
/// @ref errc::invalid_stride if `a`'s strides are not ones BLIS can use (see
/// @ref gemm), or @ref errc::null_buffer if `a` has elements but no data.
template <matrix_operand A>
requires structured_operand<A, structure::general>
[[nodiscard]] auto abs_sum(A a) noexcept
    -> result<real_t<typename matrix_ref_t<A>::value_type>>
{
    using T = typename matrix_ref_t<A>::value_type;
    // Transposing or conjugating a matrix does not change the sum.
    const auto v = as_matrix_ref(a).view();
    if (auto e = detail::invalid_operand("abs_sum", "a", v))
        return std::unexpected(*e);
    const auto f = detail::typed<T>(::bli_sasumv_ex,
                                    ::bli_dasumv_ex,
                                    ::bli_casumv_ex,
                                    ::bli_zasumv_ex);
    real_t<T> sum{};
    detail::for_each_vector(
        detail::to_dim(v.extent(0)),
        detail::to_dim(v.extent(1)),
        [&](const ::cntx_t* cntx, dim n, auto x)
        {
            real_t<T> s{};
            f(n, x.data, x.inc, &s, cntx, nullptr);
            sum += s;
        },
        detail::strided(as_matrix_ref(v)));
    return sum;
}

// -- index_of_max_abs --------------------------------------------------------

/// The index of the first element of `x` with the largest absolute value
/// (for complex elements, $|\operatorname{Re} x_i| + |\operatorname{Im} x_i|$).
/// 0 if `x` is empty.
/// @param x The vector, conjugated or not.
/// @return The zero-based index, @ref errc::invalid_stride if `x`'s stride is
/// not positive, or @ref errc::null_buffer if `x` has elements but no data.
template <vector_operand X>
[[nodiscard]] result<dim> index_of_max_abs(X x) noexcept
{
    const auto v = as_vector_ref(x).view();
    if (auto e = detail::invalid_operand("index_of_max_abs", "x", v))
        return std::unexpected(*e);
    dim index = 0;
    const ::obj_t xo = detail::object(v);
    const ::obj_t io = detail::index_object(&index);
    ::bli_amaxv(&xo, &io);
    return index;
}

} // namespace famlies::blis

#endif // FAMLIES_BLIS_LEVEL1_HPP
