#ifndef FAMLIES_BLIS_LEVEL3_HPP
#define FAMLIES_BLIS_LEVEL3_HPP

// Level 3: matrix-matrix operations.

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

/// $C := β C + α A B$, for general $A$ and $B$ (each transposed
/// and/or conjugated as its operand says).
/// @param alpha The scale of $A B$.
/// @param a The left factor, as applied.
/// @param b The right factor, as applied.
/// @param beta The scale of `c`.
/// @param c The matrix updated in place.
/// @return Nothing, @ref errc::dimension_mismatch if the extents do not
/// conform, @ref errc::invalid_stride if an operand's strides are not ones BLIS
/// can use, @ref errc::null_buffer if an operand has elements but no data, or
/// @ref errc::internal if BLIS was not built with the threading implementation
/// requested of it on the calling thread (`BLIS_THREAD_IMPL`,
/// `bli_thread_set_thread_impl`). A vector's strides must be positive; a
/// matrix's must be positive, and its rows or its columns must not overlap.
/// Operands without elements are exempt from the stride checks, but not from
/// the threading one.
template <matrix_operand A, matrix_operand B, mutable_matrix_view C>
requires structured_operand<A, structure::general>
      && structured_operand<B, structure::general>
      && std::same_as<typename matrix_ref_t<A>::value_type,
                      typename C::element_type>
      && std::same_as<typename matrix_ref_t<B>::value_type,
                      typename C::element_type>
      && (detail::extents_match(matrix_ref_t<A>::static_rows,
                                C::static_extent(0)))
      && (detail::extents_match(matrix_ref_t<B>::static_cols,
                                C::static_extent(1)))
      && (detail::extents_match(matrix_ref_t<A>::static_cols,
                                matrix_ref_t<B>::static_rows))
[[nodiscard]] result<>
gemm(std::type_identity_t<typename C::element_type> alpha,
     A a,
     B b,
     std::type_identity_t<typename C::element_type> beta,
     C c) noexcept
{
    const auto ar = as_matrix_ref(a);
    const auto br = as_matrix_ref(b);
    if (auto e = detail::extent_mismatch("gemm",
                                         "rows",
                                         ar.rows(),
                                         detail::to_dim(c.extent(0))))
        return std::unexpected(*e);
    if (auto e = detail::extent_mismatch("gemm",
                                         "cols",
                                         br.cols(),
                                         detail::to_dim(c.extent(1))))
        return std::unexpected(*e);
    if (auto e = detail::extent_mismatch("gemm", "inner", ar.cols(), br.rows()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("gemm", "a", ar.view()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("gemm", "b", br.view()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("gemm", "c", c))
        return std::unexpected(*e);
    if (auto e = detail::unbuilt_thread_impl("gemm"))
        return std::unexpected(*e);
    const ::obj_t alphao = detail::scalar_object(&alpha);
    const ::obj_t betao = detail::scalar_object(&beta);
    const ::obj_t ao = detail::object(ar);
    const ::obj_t bo = detail::object(br);
    const ::obj_t co = detail::object(c);
    ::bli_gemm(&alphao, &ao, &bo, &betao, &co);
    return {};
}

/// $C := β C + α A B$ on one triangle of $C$, for general $A$ and $B$ (each
/// transposed and/or conjugated as its operand says). Only the triangle of
/// $C$ its operand names is read and updated; the other is left untouched.
/// @param alpha The scale of $A B$.
/// @param a The left factor, as applied, with as many rows as `c`.
/// @param b The right factor, as applied, with as many columns as `c`.
/// @param beta The scale of `c`.
/// @param c The triangle of a square matrix, updated in place.
/// @return Nothing, @ref errc::not_square if `c` is not square,
/// @ref errc::dimension_mismatch if the extents do not conform,
/// @ref errc::invalid_stride if an operand's strides are not ones BLIS can use,
/// @ref errc::null_buffer if an operand has elements but no data, or
/// @ref errc::internal if BLIS was not built with the threading implementation
/// requested of it (see @ref gemm).
template <matrix_operand A, matrix_operand B, mutable_triangle_operand C>
requires structured_operand<A, structure::general>
      && structured_operand<B, structure::general>
      && (detail::extents_match(C::static_rows, C::static_cols))
      && std::same_as<typename matrix_ref_t<A>::value_type,
                      typename C::value_type>
      && std::same_as<typename matrix_ref_t<B>::value_type,
                      typename C::value_type>
      && (detail::extents_match(matrix_ref_t<A>::static_rows, C::static_rows))
      && (detail::extents_match(matrix_ref_t<B>::static_cols, C::static_cols))
      && (detail::extents_match(matrix_ref_t<A>::static_cols,
                                matrix_ref_t<B>::static_rows))
[[nodiscard]] result<> gemmt(std::type_identity_t<typename C::value_type> alpha,
                             A a,
                             B b,
                             std::type_identity_t<typename C::value_type> beta,
                             C c) noexcept
{
    const auto ar = as_matrix_ref(a);
    const auto br = as_matrix_ref(b);
    if (auto e = detail::not_square("gemmt", "c", c.rows(), c.cols()))
        return std::unexpected(*e);
    if (auto e = detail::extent_mismatch("gemmt", "rows", ar.rows(), c.rows()))
        return std::unexpected(*e);
    if (auto e = detail::extent_mismatch("gemmt", "cols", br.cols(), c.cols()))
        return std::unexpected(*e);
    if (auto e =
            detail::extent_mismatch("gemmt", "inner", ar.cols(), br.rows()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("gemmt", "a", ar.view()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("gemmt", "b", br.view()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("gemmt", "c", c.view()))
        return std::unexpected(*e);
    if (auto e = detail::unbuilt_thread_impl("gemmt"))
        return std::unexpected(*e);
    const ::obj_t alphao = detail::scalar_object(&alpha);
    const ::obj_t betao = detail::scalar_object(&beta);
    const ::obj_t ao = detail::object(ar);
    const ::obj_t bo = detail::object(br);
    const ::obj_t co = detail::object(c);
    ::bli_gemmt(&alphao, &ao, &bo, &betao, &co);
    return {};
}

/// With @ref side::left, $B := α A^{-1} B$: solves $A X = α B$.
/// With @ref side::right, $B := α B A^{-1}$: solves $X A = α B$.
/// $A$ is triangular (transposed and/or conjugated as its operand says); $X$
/// is written into `b`.
/// @tparam Side The side $A$ is on.
/// @param alpha The scale of the right-hand side `b`.
/// @param a The triangular matrix, square.
/// @param b The right-hand side, overwritten by the solution.
/// @return Nothing, @ref errc::not_square if `a` is not square,
/// @ref errc::dimension_mismatch if `b`'s rows (@ref side::left) or columns
/// (@ref side::right) differ in number from `a`'s, @ref errc::invalid_stride if
/// an operand's strides are not ones BLIS can use, @ref errc::null_buffer if an
/// operand has elements but no data, or @ref errc::internal if BLIS was not
/// built with the threading implementation requested of it (see @ref gemm).
template <side Side, matrix_operand A, mutable_matrix_view B>
requires structured_operand<A, structure::triangular>
      && square_operand<A>
      && std::same_as<typename matrix_ref_t<A>::value_type,
                      typename B::element_type>
      && (detail::extents_match(matrix_ref_t<A>::static_cols,
                                B::static_extent(Side == side::left ? 0 : 1)))
[[nodiscard]] result<>
trsm(std::type_identity_t<typename B::element_type> alpha, A a, B b) noexcept
{
    const auto ar = as_matrix_ref(a);
    if (auto e = detail::not_square("trsm", "a", ar.rows(), ar.cols()))
        return std::unexpected(*e);
    if (auto e = detail::extent_mismatch(
            "trsm",
            "size",
            ar.cols(),
            detail::to_dim(b.extent(Side == side::left ? 0 : 1))))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("trsm", "a", ar.view()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("trsm", "b", b))
        return std::unexpected(*e);
    if (auto e = detail::unbuilt_thread_impl("trsm"))
        return std::unexpected(*e);
    const ::obj_t alphao = detail::scalar_object(&alpha);
    const ::obj_t ao = detail::object(ar);
    const ::obj_t bo = detail::object(b);
    ::bli_trsm(static_cast<::side_t>(Side), &alphao, &ao, &bo);
    return {};
}

/// With @ref side::left, $B := α A B$; with @ref side::right, $B := α B A$.
/// $A$ is triangular (transposed and/or conjugated as its operand says).
/// @tparam Side The side $A$ is on.
/// @param alpha The scale of the product.
/// @param a The triangular matrix, square.
/// @param b The general matrix, overwritten by the product.
/// @return Nothing, @ref errc::not_square if `a` is not square,
/// @ref errc::dimension_mismatch if `b`'s rows (@ref side::left) or columns
/// (@ref side::right) differ in number from `a`'s, @ref errc::invalid_stride if
/// an operand's strides are not ones BLIS can use, @ref errc::null_buffer if an
/// operand has elements but no data, or @ref errc::internal if BLIS was not
/// built with the threading implementation requested of it (see @ref gemm).
template <side Side, matrix_operand A, mutable_matrix_view B>
requires structured_operand<A, structure::triangular>
      && square_operand<A>
      && std::same_as<typename matrix_ref_t<A>::value_type,
                      typename B::element_type>
      && (detail::extents_match(matrix_ref_t<A>::static_cols,
                                B::static_extent(Side == side::left ? 0 : 1)))
[[nodiscard]] result<>
trmm(std::type_identity_t<typename B::element_type> alpha, A a, B b) noexcept
{
    const auto ar = as_matrix_ref(a);
    if (auto e = detail::not_square("trmm", "a", ar.rows(), ar.cols()))
        return std::unexpected(*e);
    if (auto e = detail::extent_mismatch(
            "trmm",
            "size",
            ar.cols(),
            detail::to_dim(b.extent(Side == side::left ? 0 : 1))))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("trmm", "a", ar.view()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("trmm", "b", b))
        return std::unexpected(*e);
    if (auto e = detail::unbuilt_thread_impl("trmm"))
        return std::unexpected(*e);
    const ::obj_t alphao = detail::scalar_object(&alpha);
    const ::obj_t ao = detail::object(ar);
    const ::obj_t bo = detail::object(b);
    ::bli_trmm(static_cast<::side_t>(Side), &alphao, &ao, &bo);
    return {};
}

/// With @ref side::left, $C := β C + α A B$; with @ref side::right,
/// $C := β C + α B A$. $A$ is triangular and $B$ general, each transposed
/// and/or conjugated as its operand says.
/// @tparam Side The side $A$ is on.
/// @param alpha The scale of the product.
/// @param a The triangular matrix, square.
/// @param b The general matrix, as applied, of the shape of `c`.
/// @param beta The scale of `c`.
/// @param c The matrix updated in place.
/// @return Nothing, @ref errc::not_square if `a` is not square,
/// @ref errc::dimension_mismatch if `c`'s rows (@ref side::left) or columns
/// (@ref side::right) differ in number from `a`'s, or `b`'s shape differs from
/// `c`'s, @ref errc::invalid_stride if an operand's strides are not ones BLIS
/// can use, @ref errc::null_buffer if an operand has elements but no data, or
/// @ref errc::internal if BLIS was not built with the threading implementation
/// requested of it (see @ref gemm).
template <side Side, matrix_operand A, matrix_operand B, mutable_matrix_view C>
requires structured_operand<A, structure::triangular>
      && square_operand<A>
      && structured_operand<B, structure::general>
      && std::same_as<typename matrix_ref_t<A>::value_type,
                      typename C::element_type>
      && std::same_as<typename matrix_ref_t<B>::value_type,
                      typename C::element_type>
      && (detail::extents_match(matrix_ref_t<A>::static_cols,
                                C::static_extent(Side == side::left ? 0 : 1)))
      && (detail::extents_match(matrix_ref_t<B>::static_rows,
                                C::static_extent(0)))
      && (detail::extents_match(matrix_ref_t<B>::static_cols,
                                C::static_extent(1)))
[[nodiscard]] result<>
trmm3(std::type_identity_t<typename C::element_type> alpha,
      A a,
      B b,
      std::type_identity_t<typename C::element_type> beta,
      C c) noexcept
{
    const auto ar = as_matrix_ref(a);
    const auto br = as_matrix_ref(b);
    if (auto e = detail::not_square("trmm3", "a", ar.rows(), ar.cols()))
        return std::unexpected(*e);
    if (auto e = detail::extent_mismatch(
            "trmm3",
            "size",
            ar.cols(),
            detail::to_dim(c.extent(Side == side::left ? 0 : 1))))
        return std::unexpected(*e);
    if (auto e = detail::extent_mismatch("trmm3",
                                         "rows",
                                         br.rows(),
                                         detail::to_dim(c.extent(0))))
        return std::unexpected(*e);
    if (auto e = detail::extent_mismatch("trmm3",
                                         "cols",
                                         br.cols(),
                                         detail::to_dim(c.extent(1))))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("trmm3", "a", ar.view()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("trmm3", "b", br.view()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("trmm3", "c", c))
        return std::unexpected(*e);
    if (auto e = detail::unbuilt_thread_impl("trmm3"))
        return std::unexpected(*e);
    const ::obj_t alphao = detail::scalar_object(&alpha);
    const ::obj_t betao = detail::scalar_object(&beta);
    const ::obj_t ao = detail::object(ar);
    const ::obj_t bo = detail::object(br);
    const ::obj_t co = detail::object(c);
    ::bli_trmm3(static_cast<::side_t>(Side), &alphao, &ao, &bo, &betao, &co);
    return {};
}

/// With @ref side::left, $C := β C + α A B$; with @ref side::right,
/// $C := β C + α B A$. $A$ is symmetric (conjugated if its operand says so)
/// and only the triangle its operand names is read; $B$ is general
/// (transposed and/or conjugated as its operand says).
/// @tparam Side The side $A$ is on.
/// @param alpha The scale of the product.
/// @param a The symmetric matrix, square and not transposed: transposing it
/// would change nothing.
/// @param b The general matrix, as applied, of the shape of `c`.
/// @param beta The scale of `c`.
/// @param c The matrix updated in place.
/// @return Nothing, @ref errc::not_square if `a` is not square,
/// @ref errc::dimension_mismatch if `c`'s rows (@ref side::left) or columns
/// (@ref side::right) differ in number from `a`'s, or `b`'s shape differs from
/// `c`'s, @ref errc::invalid_stride if an operand's strides are not ones BLIS
/// can use, @ref errc::null_buffer if an operand has elements but no data, or
/// @ref errc::internal if BLIS was not built with the threading implementation
/// requested of it (see @ref gemm).
template <side Side, matrix_operand A, matrix_operand B, mutable_matrix_view C>
requires structured_operand<A, structure::symmetric>
      && (!is_transposed(matrix_ref_t<A>::transposition))
      && square_operand<A>
      && structured_operand<B, structure::general>
      && std::same_as<typename matrix_ref_t<A>::value_type,
                      typename C::element_type>
      && std::same_as<typename matrix_ref_t<B>::value_type,
                      typename C::element_type>
      && (detail::extents_match(matrix_ref_t<A>::static_cols,
                                C::static_extent(Side == side::left ? 0 : 1)))
      && (detail::extents_match(matrix_ref_t<B>::static_rows,
                                C::static_extent(0)))
      && (detail::extents_match(matrix_ref_t<B>::static_cols,
                                C::static_extent(1)))
[[nodiscard]] result<>
symm(std::type_identity_t<typename C::element_type> alpha,
     A a,
     B b,
     std::type_identity_t<typename C::element_type> beta,
     C c) noexcept
{
    const auto ar = as_matrix_ref(a);
    const auto br = as_matrix_ref(b);
    if (auto e = detail::not_square("symm", "a", ar.rows(), ar.cols()))
        return std::unexpected(*e);
    if (auto e = detail::extent_mismatch(
            "symm",
            "size",
            ar.cols(),
            detail::to_dim(c.extent(Side == side::left ? 0 : 1))))
        return std::unexpected(*e);
    if (auto e = detail::extent_mismatch("symm",
                                         "rows",
                                         br.rows(),
                                         detail::to_dim(c.extent(0))))
        return std::unexpected(*e);
    if (auto e = detail::extent_mismatch("symm",
                                         "cols",
                                         br.cols(),
                                         detail::to_dim(c.extent(1))))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("symm", "a", ar.view()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("symm", "b", br.view()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("symm", "c", c))
        return std::unexpected(*e);
    if (auto e = detail::unbuilt_thread_impl("symm"))
        return std::unexpected(*e);
    const ::obj_t alphao = detail::scalar_object(&alpha);
    const ::obj_t betao = detail::scalar_object(&beta);
    const ::obj_t ao = detail::object(ar);
    const ::obj_t bo = detail::object(br);
    const ::obj_t co = detail::object(c);
    ::bli_symm(static_cast<::side_t>(Side), &alphao, &ao, &bo, &betao, &co);
    return {};
}

/// With @ref side::left, $C := β C + α A B$; with @ref side::right,
/// $C := β C + α B A$. $A$ is Hermitian (conjugated if its operand says so):
/// only the triangle its operand names is read, and the imaginary parts of
/// its diagonal are taken to be zero. $B$ is general (transposed and/or
/// conjugated as its operand says).
/// @tparam Side The side $A$ is on.
/// @param alpha The scale of the product.
/// @param a The Hermitian matrix, square and not transposed: transposing it
/// is conjugating it.
/// @param b The general matrix, as applied, of the shape of `c`.
/// @param beta The scale of `c`.
/// @param c The matrix updated in place.
/// @return Nothing, @ref errc::not_square if `a` is not square,
/// @ref errc::dimension_mismatch if `c`'s rows (@ref side::left) or columns
/// (@ref side::right) differ in number from `a`'s, or `b`'s shape differs from
/// `c`'s, @ref errc::invalid_stride if an operand's strides are not ones BLIS
/// can use, @ref errc::null_buffer if an operand has elements but no data, or
/// @ref errc::internal if BLIS was not built with the threading implementation
/// requested of it (see @ref gemm).
template <side Side, matrix_operand A, matrix_operand B, mutable_matrix_view C>
requires structured_operand<A, structure::hermitian>
      && (!is_transposed(matrix_ref_t<A>::transposition))
      && square_operand<A>
      && structured_operand<B, structure::general>
      && std::same_as<typename matrix_ref_t<A>::value_type,
                      typename C::element_type>
      && std::same_as<typename matrix_ref_t<B>::value_type,
                      typename C::element_type>
      && (detail::extents_match(matrix_ref_t<A>::static_cols,
                                C::static_extent(Side == side::left ? 0 : 1)))
      && (detail::extents_match(matrix_ref_t<B>::static_rows,
                                C::static_extent(0)))
      && (detail::extents_match(matrix_ref_t<B>::static_cols,
                                C::static_extent(1)))
[[nodiscard]] result<>
hemm(std::type_identity_t<typename C::element_type> alpha,
     A a,
     B b,
     std::type_identity_t<typename C::element_type> beta,
     C c) noexcept
{
    const auto ar = as_matrix_ref(a);
    const auto br = as_matrix_ref(b);
    if (auto e = detail::not_square("hemm", "a", ar.rows(), ar.cols()))
        return std::unexpected(*e);
    if (auto e = detail::extent_mismatch(
            "hemm",
            "size",
            ar.cols(),
            detail::to_dim(c.extent(Side == side::left ? 0 : 1))))
        return std::unexpected(*e);
    if (auto e = detail::extent_mismatch("hemm",
                                         "rows",
                                         br.rows(),
                                         detail::to_dim(c.extent(0))))
        return std::unexpected(*e);
    if (auto e = detail::extent_mismatch("hemm",
                                         "cols",
                                         br.cols(),
                                         detail::to_dim(c.extent(1))))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("hemm", "a", ar.view()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("hemm", "b", br.view()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("hemm", "c", c))
        return std::unexpected(*e);
    if (auto e = detail::unbuilt_thread_impl("hemm"))
        return std::unexpected(*e);
    const ::obj_t alphao = detail::scalar_object(&alpha);
    const ::obj_t betao = detail::scalar_object(&beta);
    const ::obj_t ao = detail::object(ar);
    const ::obj_t bo = detail::object(br);
    const ::obj_t co = detail::object(c);
    ::bli_hemm(static_cast<::side_t>(Side), &alphao, &ao, &bo, &betao, &co);
    return {};
}

/// $C := β C + α A A^T$, for a symmetric $C$ and a general $A$ (transposed
/// and/or conjugated as its operand says). Only the triangle of $C$ its
/// operand names is updated.
/// @param alpha The scale of $A A^T$.
/// @param a The general matrix, as applied, with as many rows as `c`.
/// @param beta The scale of `c`.
/// @param c The symmetric matrix, square, updated in place.
/// @return Nothing, @ref errc::not_square if `c` is not square,
/// @ref errc::dimension_mismatch if `a`'s rows differ in number from `c`'s,
/// @ref errc::invalid_stride if an operand's strides are not ones BLIS can use,
/// @ref errc::null_buffer if an operand has elements but no data, or
/// @ref errc::internal if BLIS was not built with the threading implementation
/// requested of it (see @ref gemm).
template <matrix_operand A, matrix_operand C>
requires structured_operand<A, structure::general>
      && mutable_structured_operand<C, structure::symmetric>
      && square_operand<C>
      && std::same_as<typename matrix_ref_t<A>::value_type,
                      typename matrix_ref_t<C>::value_type>
      && (detail::extents_match(matrix_ref_t<A>::static_rows,
                                matrix_ref_t<C>::static_rows))
[[nodiscard]] result<>
syrk(std::type_identity_t<typename matrix_ref_t<C>::value_type> alpha,
     A a,
     std::type_identity_t<typename matrix_ref_t<C>::value_type> beta,
     C c) noexcept
{
    const auto ar = as_matrix_ref(a);
    const auto cr = as_matrix_ref(c);
    if (auto e = detail::not_square("syrk", "c", cr.rows(), cr.cols()))
        return std::unexpected(*e);
    if (auto e = detail::extent_mismatch("syrk", "rows", ar.rows(), cr.rows()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("syrk", "a", ar.view()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("syrk", "c", cr.view()))
        return std::unexpected(*e);
    if (auto e = detail::unbuilt_thread_impl("syrk"))
        return std::unexpected(*e);
    const ::obj_t alphao = detail::scalar_object(&alpha);
    const ::obj_t betao = detail::scalar_object(&beta);
    const ::obj_t ao = detail::object(ar);
    const ::obj_t co = detail::object(cr);
    ::bli_syrk(&alphao, &ao, &betao, &co);
    return {};
}

/// $C := β C + α A A^H$, for a Hermitian $C$, a general $A$ (transposed
/// and/or conjugated as its operand says), and real $α$ and $β$. Only the
/// triangle of $C$ its operand names is updated, and the imaginary parts of
/// its diagonal are set to zero.
/// @param alpha The scale of $A A^H$, a real number.
/// @param a The general matrix, as applied, with as many rows as `c`.
/// @param beta The scale of `c`, a real number.
/// @param c The Hermitian matrix, square, updated in place.
/// @return Nothing, @ref errc::not_square if `c` is not square,
/// @ref errc::dimension_mismatch if `a`'s rows differ in number from `c`'s,
/// @ref errc::invalid_stride if an operand's strides are not ones BLIS can use,
/// @ref errc::null_buffer if an operand has elements but no data, or
/// @ref errc::internal if BLIS was not built with the threading implementation
/// requested of it (see @ref gemm).
template <matrix_operand A, matrix_operand C>
requires structured_operand<A, structure::general>
      && mutable_structured_operand<C, structure::hermitian>
      && square_operand<C>
      && std::same_as<typename matrix_ref_t<A>::value_type,
                      typename matrix_ref_t<C>::value_type>
      && (detail::extents_match(matrix_ref_t<A>::static_rows,
                                matrix_ref_t<C>::static_rows))
[[nodiscard]] result<> herk(real_t<typename matrix_ref_t<C>::value_type> alpha,
                            A a,
                            real_t<typename matrix_ref_t<C>::value_type> beta,
                            C c) noexcept
{
    const auto ar = as_matrix_ref(a);
    const auto cr = as_matrix_ref(c);
    if (auto e = detail::not_square("herk", "c", cr.rows(), cr.cols()))
        return std::unexpected(*e);
    if (auto e = detail::extent_mismatch("herk", "rows", ar.rows(), cr.rows()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("herk", "a", ar.view()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("herk", "c", cr.view()))
        return std::unexpected(*e);
    if (auto e = detail::unbuilt_thread_impl("herk"))
        return std::unexpected(*e);
    // BLIS converts the real alpha and beta to the datatype of c.
    const ::obj_t alphao = detail::scalar_object(&alpha);
    const ::obj_t betao = detail::scalar_object(&beta);
    const ::obj_t ao = detail::object(ar);
    const ::obj_t co = detail::object(cr);
    ::bli_herk(&alphao, &ao, &betao, &co);
    return {};
}

/// $C := β C + α A B^T + α B A^T$, for a symmetric $C$ and general $A$ and
/// $B$ (each transposed and/or conjugated as its operand says). Only the
/// triangle of $C$ its operand names is updated.
/// @param alpha The scale of both products.
/// @param a The first general matrix, as applied, with as many rows as `c`.
/// @param b The second general matrix, as applied, of the shape of `a`.
/// @param beta The scale of `c`.
/// @param c The symmetric matrix, square, updated in place.
/// @return Nothing, @ref errc::not_square if `c` is not square,
/// @ref errc::dimension_mismatch if `a`'s or `b`'s rows differ in number from
/// `c`'s or their columns from each other's, @ref errc::invalid_stride if an
/// operand's strides are not ones BLIS can use, @ref errc::null_buffer if an
/// operand has elements but no data, or @ref errc::internal if BLIS was not
/// built with the threading implementation requested of it (see @ref gemm).
template <matrix_operand A, matrix_operand B, matrix_operand C>
requires structured_operand<A, structure::general>
      && structured_operand<B, structure::general>
      && mutable_structured_operand<C, structure::symmetric>
      && square_operand<C>
      && std::same_as<typename matrix_ref_t<A>::value_type,
                      typename matrix_ref_t<C>::value_type>
      && std::same_as<typename matrix_ref_t<B>::value_type,
                      typename matrix_ref_t<C>::value_type>
      && (detail::extents_match(matrix_ref_t<A>::static_rows,
                                matrix_ref_t<C>::static_rows))
      && (detail::extents_match(matrix_ref_t<B>::static_rows,
                                matrix_ref_t<C>::static_cols))
      && (detail::extents_match(matrix_ref_t<A>::static_cols,
                                matrix_ref_t<B>::static_cols))
[[nodiscard]] result<>
syr2k(std::type_identity_t<typename matrix_ref_t<C>::value_type> alpha,
      A a,
      B b,
      std::type_identity_t<typename matrix_ref_t<C>::value_type> beta,
      C c) noexcept
{
    const auto ar = as_matrix_ref(a);
    const auto br = as_matrix_ref(b);
    const auto cr = as_matrix_ref(c);
    if (auto e = detail::not_square("syr2k", "c", cr.rows(), cr.cols()))
        return std::unexpected(*e);
    if (auto e = detail::extent_mismatch("syr2k", "rows", ar.rows(), cr.rows()))
        return std::unexpected(*e);
    if (auto e = detail::extent_mismatch("syr2k", "cols", br.rows(), cr.cols()))
        return std::unexpected(*e);
    if (auto e =
            detail::extent_mismatch("syr2k", "inner", ar.cols(), br.cols()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("syr2k", "a", ar.view()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("syr2k", "b", br.view()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("syr2k", "c", cr.view()))
        return std::unexpected(*e);
    if (auto e = detail::unbuilt_thread_impl("syr2k"))
        return std::unexpected(*e);
    const ::obj_t alphao = detail::scalar_object(&alpha);
    const ::obj_t betao = detail::scalar_object(&beta);
    const ::obj_t ao = detail::object(ar);
    const ::obj_t bo = detail::object(br);
    const ::obj_t co = detail::object(cr);
    ::bli_syr2k(&alphao, &ao, &bo, &betao, &co);
    return {};
}

/// $C := β C + α A B^H + \bar{α} B A^H$, for a Hermitian $C$, general $A$ and
/// $B$ (each transposed and/or conjugated as its operand says), and a real
/// $β$. Only the triangle of $C$ its operand names is updated, and the
/// imaginary parts of its diagonal are set to zero.
/// @param alpha The scale of $A B^H$; its conjugate scales $B A^H$.
/// @param a The first general matrix, as applied, with as many rows as `c`.
/// @param b The second general matrix, as applied, of the shape of `a`.
/// @param beta The scale of `c`, a real number.
/// @param c The Hermitian matrix, square, updated in place.
/// @return Nothing, @ref errc::not_square if `c` is not square,
/// @ref errc::dimension_mismatch if `a`'s or `b`'s rows differ in number from
/// `c`'s or their columns from each other's, @ref errc::invalid_stride if an
/// operand's strides are not ones BLIS can use, @ref errc::null_buffer if an
/// operand has elements but no data, or @ref errc::internal if BLIS was not
/// built with the threading implementation requested of it (see @ref gemm).
template <matrix_operand A, matrix_operand B, matrix_operand C>
requires structured_operand<A, structure::general>
      && structured_operand<B, structure::general>
      && mutable_structured_operand<C, structure::hermitian>
      && square_operand<C>
      && std::same_as<typename matrix_ref_t<A>::value_type,
                      typename matrix_ref_t<C>::value_type>
      && std::same_as<typename matrix_ref_t<B>::value_type,
                      typename matrix_ref_t<C>::value_type>
      && (detail::extents_match(matrix_ref_t<A>::static_rows,
                                matrix_ref_t<C>::static_rows))
      && (detail::extents_match(matrix_ref_t<B>::static_rows,
                                matrix_ref_t<C>::static_cols))
      && (detail::extents_match(matrix_ref_t<A>::static_cols,
                                matrix_ref_t<B>::static_cols))
[[nodiscard]] result<>
her2k(std::type_identity_t<typename matrix_ref_t<C>::value_type> alpha,
      A a,
      B b,
      real_t<typename matrix_ref_t<C>::value_type> beta,
      C c) noexcept
{
    const auto ar = as_matrix_ref(a);
    const auto br = as_matrix_ref(b);
    const auto cr = as_matrix_ref(c);
    if (auto e = detail::not_square("her2k", "c", cr.rows(), cr.cols()))
        return std::unexpected(*e);
    if (auto e = detail::extent_mismatch("her2k", "rows", ar.rows(), cr.rows()))
        return std::unexpected(*e);
    if (auto e = detail::extent_mismatch("her2k", "cols", br.rows(), cr.cols()))
        return std::unexpected(*e);
    if (auto e =
            detail::extent_mismatch("her2k", "inner", ar.cols(), br.cols()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("her2k", "a", ar.view()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("her2k", "b", br.view()))
        return std::unexpected(*e);
    if (auto e = detail::invalid_operand("her2k", "c", cr.view()))
        return std::unexpected(*e);
    if (auto e = detail::unbuilt_thread_impl("her2k"))
        return std::unexpected(*e);
    // BLIS converts the real beta to the datatype of c.
    const ::obj_t alphao = detail::scalar_object(&alpha);
    const ::obj_t betao = detail::scalar_object(&beta);
    const ::obj_t ao = detail::object(ar);
    const ::obj_t bo = detail::object(br);
    const ::obj_t co = detail::object(cr);
    ::bli_her2k(&alphao, &ao, &bo, &betao, &co);
    return {};
}

} // namespace famlies::blis

#endif // FAMLIES_BLIS_LEVEL3_HPP
