#ifndef FAMLIES_BLIS_TYPES_HPP
#define FAMLIES_BLIS_TYPES_HPP

// Vocabulary of the BLIS interface: the scalar types it accepts, their BLIS
// datatype ids, and scoped versions of BLIS's operation parameters. Everything
// here is constexpr; the enumerators carry BLIS's own bit values, so they reach
// BLIS by static_cast with no translation.

#include <blis.h>

#include <complex>
#include <concepts>
#include <type_traits>
#include <utility>

namespace famlies::blis
{

/// BLIS's signed index type, used for dimensions and strides.
using dim = ::dim_t;

// -- Scalars -----------------------------------------------------------------

/// The element types BLIS computes with: single and double precision, real
/// and complex.
template <class T>
concept scalar = std::same_as<T, float>
              || std::same_as<T, double>
              || std::same_as<T, std::complex<float>>
              || std::same_as<T, std::complex<double>>;

/// Complex scalars.
template <class T>
concept complex_scalar = scalar<T> && !std::floating_point<T>;

// BLIS reads std::complex buffers as its own scomplex/dcomplex.
static_assert(sizeof(std::complex<float>) == sizeof(::scomplex));
static_assert(alignof(std::complex<float>) == alignof(::scomplex));
static_assert(sizeof(std::complex<double>) == sizeof(::dcomplex));
static_assert(alignof(std::complex<double>) == alignof(::dcomplex));

namespace detail
{

template <class T> struct real_type
{
    using type = T;
};

template <class T> struct real_type<std::complex<T>>
{
    using type = T;
};

} // namespace detail

/// The real type underlying a scalar: `T` itself, or the component type of a
/// `std::complex<T>`. Norms are returned in this type.
template <scalar T> using real_t = typename detail::real_type<T>::type;

/// The BLIS datatype id of a scalar type.
template <scalar T>
inline constexpr ::num_t datatype_v = []
{
    if constexpr (std::same_as<T, float>)
        return BLIS_FLOAT;
    else if constexpr (std::same_as<T, double>)
        return BLIS_DOUBLE;
    else if constexpr (std::same_as<T, std::complex<float>>)
        return BLIS_SCOMPLEX;
    else
        return BLIS_DCOMPLEX;
}();

// -- Operation parameters ----------------------------------------------------

/// How an operand is applied: as stored, transposed, conjugated, or both.
enum class trans : std::underlying_type_t<::trans_t>
{
    none = BLIS_NO_TRANSPOSE,             ///< as stored
    transpose = BLIS_TRANSPOSE,           ///< transposed
    conjugate = BLIS_CONJ_NO_TRANSPOSE,   ///< conjugated, not transposed
    conj_transpose = BLIS_CONJ_TRANSPOSE, ///< conjugated and transposed
};

/// Whether a vector operand is conjugated.
enum class conj : std::underlying_type_t<::conj_t>
{
    none = BLIS_NO_CONJUGATE,   ///< as stored
    conjugate = BLIS_CONJUGATE, ///< conjugated
};

/// Which triangle of a structured matrix is stored and referenced.
enum class uplo : std::underlying_type_t<::uplo_t>
{
    lower = BLIS_LOWER, ///< the lower triangle
    upper = BLIS_UPPER, ///< the upper triangle
};

/// Whether a triangular matrix has an implicit unit diagonal.
enum class diag : std::underlying_type_t<::diag_t>
{
    non_unit = BLIS_NONUNIT_DIAG, ///< the diagonal is stored and read
    unit = BLIS_UNIT_DIAG,        ///< the diagonal is taken to be ones
};

/// Which side of the product a structured matrix appears on.
enum class side : std::underlying_type_t<::side_t>
{
    left = BLIS_LEFT,   ///< on the left: $A B$
    right = BLIS_RIGHT, ///< on the right: $B A$
};

/// The algebraic structure a matrix operand is read with.
enum class structure : std::underlying_type_t<::struc_t>
{
    general = BLIS_GENERAL,       ///< every element is read
    hermitian = BLIS_HERMITIAN,   ///< one triangle is read; the other is its
                                  ///< conjugate transpose
    symmetric = BLIS_SYMMETRIC,   ///< one triangle is read; the other is its
                                  ///< transpose
    triangular = BLIS_TRIANGULAR, ///< one triangle is read; the other is zero
};

/// Whether `t` transposes its operand.
/// @param t The transposition to test.
/// @return True for @ref trans::transpose and @ref trans::conj_transpose.
constexpr bool is_transposed(trans t) noexcept
{ return (std::to_underlying(t) & BLIS_TRANS_BIT) != 0; }

/// Whether `t` conjugates its operand.
/// @param t The transposition to test.
/// @return True for @ref trans::conjugate and @ref trans::conj_transpose.
constexpr bool is_conjugated(trans t) noexcept
{ return (std::to_underlying(t) & BLIS_CONJ_BIT) != 0; }

/// `t` followed by a transposition.
constexpr trans toggle_transpose(trans t) noexcept
{ return static_cast<trans>(std::to_underlying(t) ^ BLIS_TRANS_BIT); }

/// `t` followed by a conjugation.
constexpr trans toggle_conjugate(trans t) noexcept
{ return static_cast<trans>(std::to_underlying(t) ^ BLIS_CONJ_BIT); }

/// `c` followed by a conjugation.
constexpr conj toggle_conjugate(conj c) noexcept
{ return static_cast<conj>(std::to_underlying(c) ^ BLIS_CONJ_BIT); }

} // namespace famlies::blis

#endif // FAMLIES_BLIS_TYPES_HPP
