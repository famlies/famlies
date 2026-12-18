#ifndef FAMLIES_BLIS_ERROR_HPP
#define FAMLIES_BLIS_ERROR_HPP

// BLIS's error codes (err_t) as famlies errors.
//
// BLIS operations never report an error: they return void, and a failed check
// aborts the process. So famlies validates operands itself and turns BLIS's
// checks off (see detail/object.hpp), and the errors its operations return
// come from origin::famlies. An err_t reaches famlies only
// from the few public BLIS functions that return one (bli_getijv, bli_setijv,
// bli_getijm, bli_setijm). to_result() turns such a return value into a
// result, with origin::blis and the err_t kept as native_code().
//
// BLIS's check predicates (bli_check_*) and its message table
// (bli_error_string_for_code) also produce err_t, but they are not exported
// from a shared libblis, so nothing here calls them.

#include <famlies/error.hpp>

#include <blis.h>

#include <cstdint>

namespace famlies::blis
{

static_assert(sizeof(::err_t) <= sizeof(std::int32_t));

/// What a BLIS error code means, as an @ref errc. BLIS groups its codes in
/// decades (parameters in the -20s, datatypes in the -30s, ...); this follows
/// the grouping. `BLIS_SUCCESS` is not an error and maps to
/// @ref errc::unspecified.
/// @param code A BLIS error code.
/// @return The @ref errc for `code`; @ref errc::internal for a code outside
/// the groups.
constexpr errc to_errc(::err_t code) noexcept
{
    const auto in = [code](::err_t first, ::err_t last)
    { return code <= first && code >= last; };

    switch (code)
    {
        case BLIS_FAILURE:                        return errc::unspecified;
        case BLIS_NULL_POINTER:
        case BLIS_EXPECTED_NONNULL_OBJECT_BUFFER: return errc::null_buffer;
        case BLIS_OUT_OF_BOUNDS:                  return errc::out_of_bounds;
        case BLIS_EXPECTED_SQUARE_OBJECT:         return errc::not_square;
        case BLIS_MALLOC_RETURNED_NULL:
        case BLIS_EXHAUSTED_CONTIG_MEMORY_POOL:
        case BLIS_INSUFFICIENT_STACK_BUF_SIZE:    return errc::out_of_memory;
        default:                                  break;
    }
    if (in(BLIS_INVALID_SIDE, BLIS_EXPECTED_NONUNIT_DIAG))
        return errc::invalid_parameter;
    if (in(BLIS_INVALID_DATATYPE, BLIS_INCONSISTENT_PRECISIONS))
        return errc::invalid_datatype;
    if (in(BLIS_NONCONFORMAL_DIMENSIONS, BLIS_NEGATIVE_DIMENSION))
        return errc::dimension_mismatch;
    if (in(BLIS_INVALID_ROW_STRIDE, BLIS_INVALID_DIM_STRIDE_COMBINATION))
        return errc::invalid_stride;
    if (in(BLIS_EXPECTED_GENERAL_OBJECT, BLIS_EXPECTED_UPPER_OR_LOWER_OBJECT))
        return errc::invalid_structure;
    if (code == BLIS_SUCCESS)
        return errc::unspecified;
    return errc::internal;
}

/// The return value of a BLIS function that returns `err_t`, as the result
/// of `operation`: success, or an error from @ref origin::blis.
/// @param code The value the BLIS function returned.
/// @param operation The name of the BLIS operation: `"getijv"`, ...
/// @return Nothing on `BLIS_SUCCESS`; otherwise the error, with `code` kept as
/// its @ref error::native_code.
constexpr result<> to_result(::err_t code, literal operation) noexcept
{
    if (code == BLIS_SUCCESS)
        return {};
    return std::unexpected(
        error::reported(origin::blis, to_errc(code), code, operation));
}

} // namespace famlies::blis

#endif // FAMLIES_BLIS_ERROR_HPP
