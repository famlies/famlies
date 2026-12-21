#ifndef FAMLIES_BLIS_OPERAND_HPP
#define FAMLIES_BLIS_OPERAND_HPP

// Operands of BLIS operations. Storage is described by std::mdspan: rank 1 for
// a vector, rank 2 for a matrix, in any strided layout. Whatever offset the
// layout gives element (0, 0) is honoured. Strides are checked when an
// operation runs: they must be positive, and a matrix's rows or columns must
// not overlap; otherwise the operation returns errc::invalid_stride. A view
// with elements must also have data, a non-null data handle; otherwise the
// operation returns errc::null_buffer.
//
// How an operation reads the storage (transposed, conjugated, as a triangle,
// ...) is described by wrapping the mdspan with the functions below. Those
// attributes are part of the operand's type, so extents known at compile time
// are checked at compile time, through the transposition.
//
//   gemm(1.0, transpose(a), b, 0.0, c);
//   trsm<side::left>(1.0, triangular(l, uplo::lower), b);
//   gemmt(1.0, a, transpose(a), 0.0, triangle(c, uplo::lower));
//   double d = dot(conjugate(x), y);
//   scal(2.0, diagonal(a, 1));
//   axpby(2.0, diagonal(a, 1).vector(), 0.5, diagonal(b, 1).vector());

#include "types.hpp"

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <mdspan>
#include <type_traits>
#include <utility>

namespace famlies::blis
{

namespace detail
{

template <class T> inline constexpr bool is_mdspan_v = false;

template <class E, class X, class L, class A>
inline constexpr bool is_mdspan_v<std::mdspan<E, X, L, A>> = true;

/// An mdspan BLIS can read directly: a raw pointer over a strided, unique
/// mapping of a BLIS scalar.
template <class V>
concept blis_mdspan =
    is_mdspan_v<V>
    && scalar<std::remove_const_t<typename V::element_type>>
    && std::same_as<typename V::accessor_type,
                    std::default_accessor<typename V::element_type>>
    && V::is_always_strided()
    && V::is_always_unique();

/// True if extents a and b may be equal: they are, or one is dynamic.
constexpr bool extents_match(std::size_t a, std::size_t b) noexcept
{ return a == std::dynamic_extent || b == std::dynamic_extent || a == b; }

template <class I> constexpr dim to_dim(I i) noexcept
{ return static_cast<dim>(i); }

/// A standard layout, which requires the strides of a view with elements to
/// be positive.
template <class L>
concept standard_layout = std::same_as<L, std::layout_left>
                       || std::same_as<L, std::layout_right>
                       || std::same_as<L, std::layout_stride>;

} // namespace detail

/// A `std::mdspan` of rank 1 that BLIS can read as a vector.
template <class V>
concept vector_view = detail::blis_mdspan<V> && V::rank() == 1;

/// A `std::mdspan` of rank 2 that BLIS can read as a matrix.
template <class V>
concept matrix_view = detail::blis_mdspan<V> && V::rank() == 2;

/// A vector BLIS may write to.
template <class V>
concept mutable_vector_view =
    vector_view<V> && !std::is_const_v<typename V::element_type>;

/// A matrix BLIS may write to.
template <class V>
concept mutable_matrix_view =
    matrix_view<V> && !std::is_const_v<typename V::element_type>;

// -- Vector operands ---------------------------------------------------------

/// A vector together with whether it is conjugated.
template <vector_view View, conj C = conj::none> class vector_ref
{
  public:
    /// The vector's storage.
    using view_type = View;
    /// The type of the stored elements, const if read-only.
    using element_type = typename View::element_type;
    /// `element_type` without `const`.
    using value_type = std::remove_const_t<element_type>;

    /// Whether the vector is conjugated.
    static constexpr conj conjugation = C;
    /// The number of elements, or `std::dynamic_extent` if known only at run
    /// time.
    static constexpr std::size_t static_size = View::static_extent(0);

    constexpr explicit vector_ref(View v) noexcept : view_(v) {}

    /// The vector's storage.
    /// @return The wrapped `std::mdspan`.
    constexpr const View& view() const noexcept { return view_; }

    /// The number of elements.
    /// @return The vector's extent.
    constexpr dim size() const noexcept
    { return detail::to_dim(view_.extent(0)); }

  private:
    View view_;
};

namespace detail
{

template <class T> inline constexpr bool is_vector_ref_v = false;

template <class V, conj C>
inline constexpr bool is_vector_ref_v<vector_ref<V, C>> = true;

} // namespace detail

/// A vector operand: a @ref vector_view, or one wrapped in a
/// @ref vector_ref.
template <class X>
concept vector_operand = vector_view<X> || detail::is_vector_ref_v<X>;

/// `x` as a @ref vector_ref.
/// @param x A vector operand.
/// @return `x` itself if it is a @ref vector_ref; otherwise `x`, not
/// conjugated.
template <vector_operand X> constexpr auto as_vector_ref(X x) noexcept
{
    if constexpr (vector_view<X>)
        return vector_ref<X>(x);
    else
        return x;
}

/// The vector type of a vector operand.
template <vector_operand X>
using vector_ref_t = decltype(as_vector_ref(std::declval<X>()));

// -- Matrix operands ---------------------------------------------------------

/// A matrix together with the structure it is read with and how it is applied
/// (transposed, conjugated). @ref uplo and the diagonal offset are used by
/// every structure but @ref structure::general, @ref diag only by
/// @ref structure::triangular.
template <matrix_view View,
          structure S = structure::general,
          trans T = trans::none>
class matrix_ref
{
  public:
    /// The matrix's storage.
    using view_type = View;
    /// The type of the stored elements, const if read-only.
    using element_type = typename View::element_type;
    /// `element_type` without `const`.
    using value_type = std::remove_const_t<element_type>;

    /// The structure the matrix is read with.
    static constexpr structure structure_kind = S;
    /// How the matrix is applied: transposed, conjugated, both, or as stored.
    static constexpr trans transposition = T;

    /// The number of rows of the operand as applied: of the stored matrix, its
    /// columns if transposed. `std::dynamic_extent` if known only at run time.
    static constexpr std::size_t static_rows =
        View::static_extent(is_transposed(T) ? 1 : 0);
    /// The number of columns of the operand as applied: of the stored matrix,
    /// its rows if transposed. `std::dynamic_extent` if known only at run
    /// time.
    static constexpr std::size_t static_cols =
        View::static_extent(is_transposed(T) ? 0 : 1);

    constexpr explicit matrix_ref(View v,
                                  uplo u = uplo::lower,
                                  diag d = diag::non_unit,
                                  dim offset = 0) noexcept
    : view_(v),
      uplo_(u),
      diag_(d),
      offset_(offset)
    {
    }

    /// The matrix's storage.
    /// @return The wrapped `std::mdspan`, as stored (not transposed).
    constexpr const View& view() const noexcept { return view_; }

    /// The triangle that is referenced, for a structure other than
    /// @ref structure::general.
    /// @return The stored triangle.
    constexpr uplo triangle() const noexcept { return uplo_; }

    /// Whether the diagonal is implicit, for a triangular structure.
    /// @return @ref diag::unit if the diagonal is taken to be ones.
    constexpr diag diagonal() const noexcept { return diag_; }

    /// The diagonal that bounds the referenced triangle, for a structure
    /// other than @ref structure::general, in the matrix as stored.
    /// @return The offset: 0 for the main diagonal, positive above it,
    /// negative below.
    constexpr dim offset() const noexcept { return offset_; }

    /// The number of rows of the operand as applied.
    /// @return The stored matrix's rows, or its columns if transposed.
    constexpr dim rows() const noexcept
    { return detail::to_dim(view_.extent(is_transposed(T) ? 1 : 0)); }

    /// The number of columns of the operand as applied.
    /// @return The stored matrix's columns, or its rows if transposed.
    constexpr dim cols() const noexcept
    { return detail::to_dim(view_.extent(is_transposed(T) ? 0 : 1)); }

  private:
    View view_;
    uplo uplo_;
    diag diag_;
    dim offset_;
};

namespace detail
{

template <class T> inline constexpr bool is_matrix_ref_v = false;

template <class V, structure S, trans T>
inline constexpr bool is_matrix_ref_v<matrix_ref<V, S, T>> = true;

} // namespace detail

/// A matrix operand: a @ref matrix_view, or one wrapped in a
/// @ref matrix_ref.
template <class A>
concept matrix_operand = matrix_view<A> || detail::is_matrix_ref_v<A>;

/// `a` as a @ref matrix_ref.
/// @param a A matrix operand.
/// @return `a` itself if it is a @ref matrix_ref; otherwise `a`, general and
/// not transposed.
template <matrix_operand A> constexpr auto as_matrix_ref(A a) noexcept
{
    if constexpr (matrix_view<A>)
        return matrix_ref<A>(a);
    else
        return a;
}

/// The @ref matrix_ref type of a matrix operand.
template <matrix_operand A>
using matrix_ref_t = decltype(as_matrix_ref(std::declval<A>()));

/// A matrix operand read with structure `S`.
template <class A, structure S>
concept structured_operand =
    matrix_operand<A> && matrix_ref_t<A>::structure_kind == S;

/// A matrix operand whose shape may be square.
template <class A>
concept square_operand = matrix_operand<A>
                      && detail::extents_match(matrix_ref_t<A>::static_rows,
                                               matrix_ref_t<A>::static_cols);

/// A matrix operand BLIS may write to, read with structure `S`: of a matrix
/// that is mutable and neither transposed nor conjugated. With a structure
/// other than @ref structure::general, only the referenced triangle is
/// written.
template <class A, structure S>
concept mutable_structured_operand =
    structured_operand<A, S>
    && matrix_ref_t<A>::transposition
    == trans::none
    && !std::is_const_v<typename matrix_ref_t<A>::element_type>;

// -- Diagonal operands -------------------------------------------------------

/// One diagonal of a general matrix (transposed and/or conjugated), by its
/// offset in the matrix as applied: 0 is the main diagonal, `k > 0` the one
/// through element (0, k), `k < 0` the one through element (-k, 0). The
/// matrix's shape is kept, because BLIS's diagonal operations require the
/// shapes of their operands to match.
template <matrix_view View, trans T = trans::none> class diagonal_ref
{
  public:
    /// The matrix's storage.
    using view_type = View;
    /// The type of the stored elements, const if read-only.
    using element_type = typename View::element_type;
    /// `element_type` without `const`.
    using value_type = std::remove_const_t<element_type>;

    /// How the matrix is applied: transposed, conjugated, both, or as stored.
    static constexpr trans transposition = T;
    /// The number of rows of the matrix as applied, or `std::dynamic_extent`
    /// if known only at run time.
    static constexpr std::size_t static_rows =
        View::static_extent(is_transposed(T) ? 1 : 0);
    /// The number of columns of the matrix as applied, or
    /// `std::dynamic_extent` if known only at run time.
    static constexpr std::size_t static_cols =
        View::static_extent(is_transposed(T) ? 0 : 1);

    constexpr diagonal_ref(View v, dim offset) noexcept
    : view_(v),
      offset_(offset)
    {
    }

    /// The matrix's storage.
    /// @return The wrapped `std::mdspan`, as stored (not transposed).
    constexpr const View& view() const noexcept { return view_; }

    /// Which diagonal, in the matrix as applied.
    /// @return The offset: 0 for the main diagonal, positive above it,
    /// negative below.
    constexpr dim offset() const noexcept { return offset_; }

    /// The number of rows of the matrix as applied.
    /// @return The stored matrix's rows, or its columns if transposed.
    constexpr dim rows() const noexcept
    { return detail::to_dim(view_.extent(is_transposed(T) ? 1 : 0)); }

    /// The number of columns of the matrix as applied.
    /// @return The stored matrix's columns, or its rows if transposed.
    constexpr dim cols() const noexcept
    { return detail::to_dim(view_.extent(is_transposed(T) ? 0 : 1)); }

    /// The diagonal's elements as a vector, so that any vector operation
    /// takes them. Diagonal $k$ of an $m \times n$ matrix with strides
    /// $r$ and $c$ is a vector of $\min(m, n - k)$ elements from $a_{0,k}$
    /// if $k \geq 0$, otherwise of $\min(m + k, n)$ elements from
    /// $a_{-k,0}$, with stride $r + c$ either way; transposition only moves the
    /// diagonal to offset $-k$ of the matrix as stored. A vector operation
    /// checks the vectors' sizes only, not the matrices' shapes or offsets.
    /// For the diagonal as a vector $d$, `norm_1` gives $\sum_i |d_i|$, not
    /// the 1-norm of the matrix holding only that diagonal, $\max_i |d_i|$.
    /// Only for the standard layouts, which require positive strides.
    /// @return A rank-1 `std::layout_stride` view of the elements, empty if
    /// the diagonal lies outside the matrix. If the matrix is conjugated, the
    /// view is wrapped in a conjugated @ref vector_ref.
    constexpr auto vector() const noexcept
    requires detail::standard_layout<typename View::layout_type>
    {
        using index_type = typename View::index_type;
        using extents_type = std::dextents<index_type, 1>;
        using strides_type = std::array<index_type, 1>;
        using vector_type =
            std::mdspan<element_type, extents_type, std::layout_stride>;
        using mapping_type = typename vector_type::mapping_type;

        // The first element (i, j) in the matrix as applied, and the
        // diagonal's length, computed without negating an offset that lies
        // outside the matrix.
        const dim m = rows();
        const dim n = cols();
        const dim k = offset_;
        dim i = 0;
        dim j = 0;
        dim size = 0;
        if (k >= 0 && k < n)
        {
            j = k;
            size = std::min(m, n - k);
        }
        else if (k < 0 && k > -m)
        {
            i = -k;
            size = std::min(m + k, n);
        }

        const vector_type v = [&]
        {
            if (size <= 0)
                return vector_type(
                    view_.data_handle(),
                    mapping_type(extents_type(0), strides_type{1}));
            if constexpr (is_transposed(T))
                std::swap(i, j);
            const auto first = view_.mapping()(static_cast<index_type>(i),
                                               static_cast<index_type>(j));
            return vector_type(
                view_.accessor().offset(view_.data_handle(),
                                        static_cast<std::size_t>(first)),
                mapping_type(extents_type(static_cast<index_type>(size)),
                             strides_type{static_cast<index_type>(
                                 view_.stride(0) + view_.stride(1))}));
        }();
        if constexpr (is_conjugated(T))
            return vector_ref<vector_type, conj::conjugate>(v);
        else
            return v;
    }

  private:
    View view_;
    dim offset_;
};

namespace detail
{

template <class T> inline constexpr bool is_diagonal_ref_v = false;

template <class V, trans T>
inline constexpr bool is_diagonal_ref_v<diagonal_ref<V, T>> = true;

} // namespace detail

/// A diagonal operand: a @ref diagonal_ref.
template <class D> concept diagonal_operand = detail::is_diagonal_ref_v<D>;

/// A diagonal BLIS may write to: of a matrix that is mutable and neither
/// transposed nor conjugated.
template <class D>
concept mutable_diagonal_operand = diagonal_operand<D>
                                && D::transposition
                                == trans::none
                                && !std::is_const_v<typename D::element_type>;

// -- Triangle operands -------------------------------------------------------

/// One triangle of a general matrix, diagonal included: an operation reads
/// and writes that triangle only. Unlike a triangular matrix, nothing is
/// assumed of the other triangle.
template <matrix_view View> class triangle_ref
{
  public:
    /// The matrix's storage.
    using view_type = View;
    /// The type of the stored elements, const if read-only.
    using element_type = typename View::element_type;
    /// `element_type` without `const`.
    using value_type = std::remove_const_t<element_type>;

    /// The number of rows, or `std::dynamic_extent` if known only at run
    /// time.
    static constexpr std::size_t static_rows = View::static_extent(0);
    /// The number of columns, or `std::dynamic_extent` if known only at run
    /// time.
    static constexpr std::size_t static_cols = View::static_extent(1);

    constexpr triangle_ref(View v, uplo t) noexcept : view_(v), uplo_(t) {}

    /// The matrix's storage.
    /// @return The wrapped `std::mdspan`.
    constexpr const View& view() const noexcept { return view_; }

    /// Which triangle.
    /// @return The triangle that is read and written.
    constexpr uplo triangle() const noexcept { return uplo_; }

    /// The number of rows.
    /// @return The matrix's rows.
    constexpr dim rows() const noexcept
    { return detail::to_dim(view_.extent(0)); }

    /// The number of columns.
    /// @return The matrix's columns.
    constexpr dim cols() const noexcept
    { return detail::to_dim(view_.extent(1)); }

  private:
    View view_;
    uplo uplo_;
};

namespace detail
{

template <class T> inline constexpr bool is_triangle_ref_v = false;

template <class V>
inline constexpr bool is_triangle_ref_v<triangle_ref<V>> = true;

} // namespace detail

/// A triangle operand: a @ref triangle_ref.
template <class C> concept triangle_operand = detail::is_triangle_ref_v<C>;

/// A triangle BLIS may write to: of a matrix that is mutable.
template <class C>
concept mutable_triangle_operand =
    triangle_operand<C> && !std::is_const_v<typename C::element_type>;

// -- Wrapping functions ------------------------------------------------------

/// `a` transposed.
/// @param a A matrix operand.
/// @return A @ref matrix_ref to `a`'s storage, keeping `a`'s structure, with
/// its transposition toggled: transposing twice gives `a` back.
template <matrix_operand A> constexpr auto transpose(A a) noexcept
{
    using R = matrix_ref_t<A>;
    auto r = as_matrix_ref(a);
    return matrix_ref<typename R::view_type,
                      R::structure_kind,
                      toggle_transpose(R::transposition)>(r.view(),
                                                          r.triangle(),
                                                          r.diagonal(),
                                                          r.offset());
}

/// `a` conjugated.
/// @param a A matrix operand.
/// @return A @ref matrix_ref to `a`'s storage, keeping `a`'s structure, with
/// its conjugation toggled: conjugating twice gives `a` back.
template <matrix_operand A> constexpr auto conjugate(A a) noexcept
{
    using R = matrix_ref_t<A>;
    auto r = as_matrix_ref(a);
    return matrix_ref<typename R::view_type,
                      R::structure_kind,
                      toggle_conjugate(R::transposition)>(r.view(),
                                                          r.triangle(),
                                                          r.diagonal(),
                                                          r.offset());
}

/// `x` conjugated.
/// @param x A vector operand.
/// @return A @ref vector_ref to `x`'s storage, with its conjugation toggled.
template <vector_operand X> constexpr auto conjugate(X x) noexcept
{
    using R = vector_ref_t<X>;
    return vector_ref<typename R::view_type, toggle_conjugate(R::conjugation)>(
        as_vector_ref(x).view());
}

/// `a` conjugate-transposed.
/// @param a A matrix operand.
/// @return `conjugate(transpose(a))`.
template <matrix_operand A> constexpr auto adjoint(A a) noexcept
{ return conjugate(transpose(a)); }

/// `a` read as triangular: only triangle `t` is referenced, and with
/// @ref diag::unit its diagonal is taken to be ones. The triangle is bounded
/// by diagonal `offset`, numbered as for @ref diagonal: the lower triangle
/// holds the elements on and below that diagonal, the upper one those on and
/// above it, and with @ref diag::unit that diagonal is the one taken to be
/// ones. Only some operations take an offset other than 0; the others return
/// @ref errc::offset_mismatch.
/// @param a The stored matrix.
/// @param t The triangle to reference.
/// @param d Whether the diagonal is stored or taken to be ones.
/// @param offset The diagonal that bounds the triangle, in `a` as stored: 0
/// for the main diagonal, positive above it, negative below.
/// @return A @ref matrix_ref to `a`, triangular and not transposed.
template <matrix_view A>
constexpr auto
triangular(A a, uplo t, diag d = diag::non_unit, dim offset = 0) noexcept
{ return matrix_ref<A, structure::triangular>(a, t, d, offset); }

/// `a` read as symmetric: only triangle `t` is referenced, bounded by
/// diagonal `offset` as for @ref triangular. Only some operations take an
/// offset other than 0; the others return @ref errc::offset_mismatch.
/// @param a The stored matrix.
/// @param t The triangle to reference.
/// @param offset The diagonal that bounds the triangle, in `a` as stored: 0
/// for the main diagonal, positive above it, negative below.
/// @return A @ref matrix_ref to `a`, symmetric and not transposed.
template <matrix_view A>
constexpr auto symmetric(A a, uplo t, dim offset = 0) noexcept
{ return matrix_ref<A, structure::symmetric>(a, t, diag::non_unit, offset); }

/// `a` read as Hermitian: only triangle `t` is referenced, bounded by
/// diagonal `offset` as for @ref triangular. Only some operations take an
/// offset other than 0; the others return @ref errc::offset_mismatch.
/// @param a The stored matrix.
/// @param t The triangle to reference.
/// @param offset The diagonal that bounds the triangle, in `a` as stored: 0
/// for the main diagonal, positive above it, negative below.
/// @return A @ref matrix_ref to `a`, Hermitian and not transposed.
template <matrix_view A>
constexpr auto hermitian(A a, uplo t, dim offset = 0) noexcept
{ return matrix_ref<A, structure::hermitian>(a, t, diag::non_unit, offset); }

/// Triangle `t` of `a`, a general matrix: an operation reads and writes only
/// that triangle and leaves the other untouched. Unlike @ref triangular, the
/// other triangle is not taken to be zero.
/// @param a The stored matrix.
/// @param t The triangle to read and write.
/// @return A @ref triangle_ref to `a`.
template <matrix_view A> constexpr auto triangle(A a, uplo t) noexcept
{ return triangle_ref<A>(a, t); }

/// Diagonal `offset` of `a`, as applied.
/// @param a A general matrix operand, transposed and/or conjugated or not.
/// @param offset Which diagonal of `a` as applied: 0 for the main diagonal,
/// positive above it, negative below.
/// @return A @ref diagonal_ref to `a`'s storage, keeping `a`'s transposition.
template <matrix_operand A>
requires structured_operand<A, structure::general>
constexpr auto diagonal(A a, dim offset = 0) noexcept
{
    using R = matrix_ref_t<A>;
    return diagonal_ref<typename R::view_type, R::transposition>(
        as_matrix_ref(a).view(),
        offset);
}

} // namespace famlies::blis

#endif // FAMLIES_BLIS_OPERAND_HPP
