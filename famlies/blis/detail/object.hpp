#ifndef FAMLIES_BLIS_DETAIL_OBJECT_HPP
#define FAMLIES_BLIS_DETAIL_OBJECT_HPP

// Operands to BLIS obj_t. Objects are built the way BLIS's own typed API builds
// them: from static initializers finished inline, with no allocation and no
// call into the library. An obj_t only points at its buffer, which must
// outlive it. Nothing here checks strides or data: operations check them
// first, with detail::invalid_operand.
//
// Operations check all their arguments before they build an object, so
// BLIS's own argument checks could only repeat them, or abort the process if
// one failed. Building a vector or matrix object therefore turns them off on
// the calling thread, before the object reaches BLIS. Every object-API
// operation has such an operand.

#include <famlies/blis/operand.hpp>
#include <famlies/blis/types.hpp>

#include <blis.h>

// BLIS keeps its error-checking level per thread only when built with
// thread-local storage. Without it the level is one unguarded global, which
// disable_blis_checks writes from every thread, and turning checks off on one
// thread would turn them off on all of them. This sees only how BLIS was
// configured; BLIS also leaves out TLS under compilers other than GCC, Clang,
// ICC and XL C, which FindBLIS rejects.
#ifndef BLIS_ENABLE_TLS
#error "famlies needs BLIS built with thread-local storage (TLS)"
#endif

#include <cstddef>
#include <type_traits>
#include <utility>

namespace famlies::blis::detail
{

/// BLIS takes buffers as void* whether or not it writes them. This is the
/// only place the interface casts constness away; operations take their
/// outputs as mutable views, so BLIS never writes through a const buffer.
template <class T> void* buffer(T* p) noexcept
{ return const_cast<void*>(static_cast<const void*>(p)); }

/// A 1x1 object over the scalar at p.
template <class T>
requires scalar<std::remove_const_t<T>>
obj_t scalar_object(T* p) noexcept
{
    ::obj_t o = BLIS_OBJECT_INITIALIZER_1X1;
    ::bli_obj_init_finish_1x1(datatype_v<std::remove_const_t<T>>,
                              buffer(p),
                              &o);
    return o;
}

/// A 1x1 integer object over the index at p.
inline ::obj_t index_object(dim* p) noexcept
{
    ::obj_t o = BLIS_OBJECT_INITIALIZER_1X1;
    ::bli_obj_init_finish_1x1(BLIS_INT, buffer(p), &o);
    return o;
}

/// Turns BLIS's argument checks off on the calling thread, the first time it
/// is called there. The same setting also gates BLIS's check that the
/// threading implementation requested at run time was built in, so Level 3
/// operations make that check themselves (`unbuilt_thread_impl`). BLIS keeps
/// the setting per thread, so it also holds for any later call to BLIS on that
/// thread made directly rather than through famlies.
inline void disable_blis_checks() noexcept
{
    thread_local const bool disabled = []
    {
        ::bli_error_checking_level_set(BLIS_NO_ERROR_CHECKING);
        return true;
    }();
    static_cast<void>(disabled);
}

/// An m x n object over the strided buffer at p. Turns BLIS's argument checks
/// off on the calling thread.
template <class T>
obj_t general_object(T* p, dim m, dim n, dim rs, dim cs) noexcept
{
    disable_blis_checks();
    ::obj_t o = BLIS_OBJECT_INITIALIZER;
    ::bli_obj_init_finish(datatype_v<std::remove_const_t<T>>,
                          m,
                          n,
                          buffer(p),
                          rs,
                          cs,
                          &o);
    return o;
}

/// The address of the view's first element, index (0, ..., 0), which BLIS
/// takes as the operand's origin. A strided mapping puts element i at
/// `mapping()(0, ..., 0)` plus the sum of `i_r * stride(r)`, so this address
/// and the strides describe the whole view, whatever offset the layout adds.
/// An empty view has no element 0 and BLIS reads nothing, so it gets
/// `data_handle()`.
template <class View>
requires vector_view<View> || matrix_view<View>
typename View::data_handle_type first_element(const View& v) noexcept
{
    if (v.empty())
        return v.data_handle();
    const auto first = [&]
    {
        if constexpr (View::rank() == 1)
            return v.mapping()(0);
        else
            return v.mapping()(0, 0);
    }();
    // An element's offset is never negative, so this cast keeps its value.
    return v.accessor().offset(v.data_handle(),
                               static_cast<std::size_t>(first));
}

/// An n x 1 object over the vector x, conjugated as x says.
template <class View, conj C>
obj_t object(const vector_ref<View, C>& x) noexcept
{
    const auto& v = x.view();
    const dim inc = to_dim(v.stride(0));
    ::obj_t o = general_object(first_element(v), x.size(), 1, inc, inc);
    ::bli_obj_set_conj(static_cast<::conj_t>(C), &o);
    return o;
}

/// An object over the matrix a, carrying its structure, diagonal offset and
/// transposition. BLIS keeps the offset of the matrix as stored, as famlies
/// does, and negates it with the triangle when it applies a transposition.
template <class View, structure S, trans T>
obj_t object(const matrix_ref<View, S, T>& a) noexcept
{
    const auto& v = a.view();
    ::obj_t o = general_object(first_element(v),
                               to_dim(v.extent(0)),
                               to_dim(v.extent(1)),
                               to_dim(v.stride(0)),
                               to_dim(v.stride(1)));
    ::bli_obj_set_conjtrans(static_cast<::trans_t>(T), &o);
    if constexpr (S != structure::general)
    {
        ::bli_obj_set_struc(static_cast<::struc_t>(S), &o);
        ::bli_obj_set_uplo(static_cast<::uplo_t>(a.triangle()), &o);
        ::bli_obj_set_diag_offset(a.offset(), &o);
    }
    if constexpr (S == structure::triangular)
        ::bli_obj_set_diag(static_cast<::diag_t>(a.diagonal()), &o);
    return o;
}

/// An object over the matrix a as applied, not transposed: if a is
/// transposed, its dimensions, strides, and triangle are swapped instead.
/// For operations that do not apply an object's transposition on every
/// path: bli_scal2m with a zero alpha writes the triangle of the matrix as
/// stored.
template <class View, structure S, trans T>
obj_t untransposed_object(const matrix_ref<View, S, T>& a) noexcept
{
    ::obj_t o = object(a);
    if constexpr (is_transposed(T))
    {
        ::bli_obj_induce_trans(&o);
        ::bli_obj_set_onlytrans(BLIS_NO_TRANSPOSE, &o);
    }
    return o;
}

/// An object over the matrix of the diagonal d, carrying its transposition
/// and its offset. BLIS keeps the offset of the matrix as stored, and reads
/// it as the opposite diagonal when the matrix is transposed.
template <class View, trans T>
obj_t object(const diagonal_ref<View, T>& d) noexcept
{
    ::obj_t o = object(matrix_ref<View, structure::general, T>(d.view()));
    ::bli_obj_set_diag_offset(is_transposed(T) ? -d.offset() : d.offset(), &o);
    return o;
}

/// An object over the matrix of the triangle c: general, with c's triangle
/// as its uplo, which is how BLIS's typed gemmt builds its output.
template <class View> obj_t object(const triangle_ref<View>& c) noexcept
{
    ::obj_t o = object(matrix_ref<View>(c.view()));
    ::bli_obj_set_uplo(static_cast<::uplo_t>(c.triangle()), &o);
    return o;
}

/// An object over a plain vector or matrix view.
template <class X>
requires vector_view<X> || matrix_view<X>
obj_t object(const X& x) noexcept
{
    if constexpr (vector_operand<X>)
        return object(as_vector_ref(x));
    else
        return object(as_matrix_ref(x));
}

} // namespace famlies::blis::detail

#endif // FAMLIES_BLIS_DETAIL_OBJECT_HPP
