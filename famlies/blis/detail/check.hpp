#ifndef FAMLIES_BLIS_DETAIL_CHECK_HPP
#define FAMLIES_BLIS_DETAIL_CHECK_HPP

// Runtime contract checks. Each returns the error it found, or nothing, so an
// operation reads as a list of checks followed by one BLIS call:
//
//   if (auto e = detail::extent_mismatch("gemm", "inner", k1, k2))
//       return std::unexpected(*e);
//
// Extents fixed at compile time are equal by the operation's requires-clause,
// so their comparison folds away and so does the error path.
//
// Each operand gets one invalid_operand() check, which runs every check of an
// operand on its own (strides, then data), so none can be left out.
//
// One check is about the runtime rather than the operands:
// unbuilt_thread_impl() checks the threading implementation a Level 3
// operation will use, its runtime's or else the calling thread's.

#include <famlies/blis/operand.hpp>
#include <famlies/blis/runtime.hpp>
#include <famlies/blis/types.hpp>
#include <famlies/error.hpp>

#include <blis.h>

#include <concepts>
#include <mdspan>
#include <optional>

namespace famlies::blis::detail
{

/// A dimension_mismatch error unless a == b.
constexpr std::optional<error>
extent_mismatch(literal operation, literal what, dim a, dim b) noexcept
{
    if (a == b)
        return std::nullopt;
    return error::contract(errc::dimension_mismatch, operation, what, a, b);
}

/// An offset_mismatch error unless a == b.
constexpr std::optional<error>
offset_mismatch(literal operation, literal what, dim a, dim b) noexcept
{
    if (a == b)
        return std::nullopt;
    return error::contract(errc::offset_mismatch, operation, what, a, b);
}

/// An offset_mismatch error unless the structured operand a has the main
/// diagonal as its offset: for operations BLIS computes with the main
/// diagonal whatever the object's offset says.
template <class View, structure S, trans T>
constexpr std::optional<error>
nonzero_offset(literal operation,
               literal what,
               const matrix_ref<View, S, T>& a) noexcept
{ return offset_mismatch(operation, what, a.offset(), 0); }

/// A not_square error unless rows == cols.
constexpr std::optional<error>
not_square(literal operation, literal what, dim rows, dim cols) noexcept
{
    if (rows == cols)
        return std::nullopt;
    return error::contract(errc::not_square, operation, what, rows, cols);
}

/// An invalid_stride error unless an m x n matrix with strides rs and cs is
/// laid out the way BLIS can use it: if it has elements, both strides are
/// positive and either its columns or its rows do not overlap
/// (cs >= m * rs or rs >= n * cs). This is BLIS's own
/// `bli_check_matrix_strides` without negative strides, and the precondition
/// of `std::layout_stride`. An empty matrix may have any strides.
constexpr std::optional<error> invalid_stride(literal operation,
                                              literal what,
                                              dim m,
                                              dim n,
                                              dim rs,
                                              dim cs) noexcept
{
    if (m == 0 || n == 0)
        return std::nullopt;
    // rs <= cs / m is rs * m <= cs, without overflow.
    if (rs > 0 && cs > 0 && (rs <= cs / m || cs <= rs / n))
        return std::nullopt;
    return error::contract(errc::invalid_stride, operation, what, rs, cs);
}

/// An invalid_stride error unless a vector of n elements with increment inc
/// is laid out the way BLIS can use it: if it has elements, inc is positive.
constexpr std::optional<error>
invalid_stride(literal operation, literal what, dim n, dim inc) noexcept
{
    if (n == 0 || inc > 0)
        return std::nullopt;
    return error::contract(errc::invalid_stride, operation, what, inc);
}

/// An invalid_stride error unless the view's strides are ones BLIS can use, as
/// above. `std::layout_left` and `std::layout_right` always are, so for them
/// nothing is checked.
template <class View>
requires vector_view<View> || matrix_view<View>
constexpr std::optional<error>
invalid_stride(literal operation, literal what, const View& v) noexcept
{
    using L = typename View::layout_type;
    if constexpr (std::same_as<L, std::layout_left>
                  || std::same_as<L, std::layout_right>)
        return std::nullopt;
    else if constexpr (View::rank() == 1)
        return invalid_stride(operation,
                              what,
                              to_dim(v.extent(0)),
                              to_dim(v.stride(0)));
    else
        return invalid_stride(operation,
                              what,
                              to_dim(v.extent(0)),
                              to_dim(v.extent(1)),
                              to_dim(v.stride(0)),
                              to_dim(v.stride(1)));
}

/// A null_buffer error unless the view has data or no elements. A view with
/// elements over a null pointer already breaks `std::mdspan`'s precondition,
/// but nothing checks that, and BLIS's own check is off (see
/// detail/object.hpp).
template <class View>
requires vector_view<View> || matrix_view<View>
constexpr std::optional<error>
null_buffer(literal operation, literal what, const View& v) noexcept
{
    if (v.data_handle() != nullptr || v.empty())
        return std::nullopt;
    return error::contract(errc::null_buffer, operation, what);
}

/// The first error invalid_stride() or null_buffer() finds in the view, in that
/// order: every check an operation makes of one operand on its own.
template <class View>
requires vector_view<View> || matrix_view<View>
constexpr std::optional<error>
invalid_operand(literal operation, literal what, const View& v) noexcept
{
    if (auto e = invalid_stride(operation, what, v))
        return e;
    return null_buffer(operation, what, v);
}

/// Whether BLIS was built with the threading implementation `ti`.
constexpr bool thread_impl_built(::timpl_t ti) noexcept
{
    switch (ti)
    {
        case BLIS_SINGLE: return true;
#ifdef BLIS_ENABLE_OPENMP
        case BLIS_OPENMP: return true;
#endif
#ifdef BLIS_ENABLE_PTHREADS
        case BLIS_POSIX: return true;
#endif
#ifdef BLIS_ENABLE_HPX
        case BLIS_HPX: return true;
#endif
        default: return false;
    }
}

/// An internal error unless BLIS was built with the threading implementation
/// a Level 3 operation will use: the runtime's, or if it sets none the one
/// requested on the calling thread, through `BLIS_THREAD_IMPL` or
/// `bli_thread_set_thread_impl`. The operation launches its threads with that
/// implementation, even for one thread. BLIS's own check of it is off with
/// its argument checks (see detail/object.hpp), and without it an
/// implementation BLIS was not built with crashes the process.
inline std::optional<error>
unbuilt_thread_impl(literal operation, const run_settings& settings) noexcept
{
    if (thread_impl_built(settings.thread_impl()))
        return std::nullopt;
    return error::contract(errc::internal, operation, "thread_impl");
}

} // namespace famlies::blis::detail

#endif // FAMLIES_BLIS_DETAIL_CHECK_HPP
