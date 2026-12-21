#ifndef FAMLIES_ERROR_HPP
#define FAMLIES_ERROR_HPP

// Errors famlies reports. No famlies operation throws: one that can fail
// returns result<T>, a std::expected<T, error>.
//
// An error answers three questions:
//   - what went wrong: code(), an errc. Handle errors by this; it does not
//     depend on who noticed.
//   - who noticed: source(), an origin. famlies' own contract checks, or a
//     library (BLIS) through its error codes, kept in native_code().
//   - where: operation() and subject() name the call and the operand or check
//     ("gemm", "inner"); values() holds the offending numbers.
//
// An error is a small trivially copyable value. Making, copying, and returning
// one never allocates or throws; text is produced only when it is formatted:
//
//   if (auto r = blis::gemm(1.0, a, b, 0.0, c); !r)
//       std::println(stderr, "{}", r.error());
//       // prints: gemm: inner: dimension_mismatch, 3 != 4
//
// This header is independent of BLIS; famlies/blis/error.hpp maps BLIS's
// error codes onto it.

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <span>
#include <string_view>
#include <type_traits>

namespace famlies
{

/// A string with static storage duration. Only a string literal (or another
/// constant expression) converts to it, so an error can keep the pointer
/// without it dangling; a runtime `const char*` does not compile.
class literal
{
  public:
    template <std::size_t N>
    consteval literal(const char (&s)[N]) noexcept // NOLINT: implicit by design
    : str_(s)
    {
    }

    /// The string.
    /// @return A view of the whole string, without the terminating null.
    constexpr std::string_view view() const noexcept { return str_; }

  private:
    const char* str_;
};

/// Who detected an error.
enum class origin : std::uint8_t
{
    famlies, ///< famlies' check of an operation's contract, before any library
             ///< call
    blis,    ///< BLIS, through one of its error codes (`err_t`)
};

/// What went wrong, whoever detected it.
enum class errc : std::uint8_t
{
    dimension_mismatch = 1, ///< operand extents do not conform
    not_square,             ///< a matrix that must be square is not
    invalid_stride,         ///< a stride the operation cannot use
    null_buffer,            ///< a non-empty operand has no data
    invalid_datatype,       ///< an element type the operation cannot use
    invalid_parameter,      ///< an invalid `side`, `uplo`, `trans`, `conj`, or
                            ///< `diag`
    invalid_structure,      ///< an operand of the wrong structure
    out_of_bounds,          ///< an index outside its operand
    out_of_memory,          ///< an allocation failed
    internal,               ///< the library's own state or configuration
    unspecified,            ///< failure reported without a reason
    offset_mismatch,        ///< operand diagonal offsets differ, or one is
                            ///< not the main diagonal where it must be
};

/// The enumerator's name.
/// @param c The code to name.
/// @return `"dimension_mismatch"`, ..., or `"unknown"` for a value that is not
/// an enumerator.
constexpr std::string_view name(errc c) noexcept
{
    switch (c)
    {
        case errc::dimension_mismatch: return "dimension_mismatch";
        case errc::not_square:         return "not_square";
        case errc::invalid_stride:     return "invalid_stride";
        case errc::null_buffer:        return "null_buffer";
        case errc::invalid_datatype:   return "invalid_datatype";
        case errc::invalid_parameter:  return "invalid_parameter";
        case errc::invalid_structure:  return "invalid_structure";
        case errc::out_of_bounds:      return "out_of_bounds";
        case errc::out_of_memory:      return "out_of_memory";
        case errc::internal:           return "internal";
        case errc::unspecified:        return "unspecified";
        case errc::offset_mismatch:    return "offset_mismatch";
    }
    return "unknown";
}

/// The enumerator's name.
/// @param o The origin to name.
/// @return `"famlies"` or `"blis"`, or `"unknown"` for a value that is not an
/// enumerator.
constexpr std::string_view name(origin o) noexcept
{
    switch (o)
    {
        case origin::famlies: return "famlies";
        case origin::blis:    return "blis";
    }
    return "unknown";
}

/// An error: what went wrong, who detected it, and where. Made only through
/// the named constructors @ref error::contract and @ref error::reported, so
/// every error has a code and an origin.
class error
{
  public:
    /// The type of the offending numbers in @ref error::values.
    using value_type = std::int64_t;

    /// A violation of `operation`'s contract, detected by famlies.
    ///
    /// `values` are the offending numbers, as `code` defines them:
    /// - for @ref errc::dimension_mismatch, the two extents that differ;
    /// - for @ref errc::not_square, the rows and columns;
    /// - for @ref errc::invalid_stride, the operand's strides as stored: row
    ///   and column for a matrix, the one stride for a vector;
    /// - for @ref errc::offset_mismatch, the two diagonal offsets that differ,
    ///   or an operand's offset and the 0 the operation needs.
    /// @param code What went wrong.
    /// @param operation The operation whose contract was violated: `"gemm"`,
    /// ...
    /// @param subject The operand or check that failed: `"inner"`, `"a"`, ...
    /// @param values Up to two offending numbers, as above.
    /// @return The error, with @ref origin::famlies.
    template <std::convertible_to<value_type>... V>
    requires(sizeof...(V) <= 2)
    static constexpr error contract(errc code,
                                    literal operation,
                                    literal subject,
                                    V... values) noexcept
    {
        return error(code,
                     origin::famlies,
                     0,
                     operation,
                     subject,
                     {static_cast<value_type>(values)...},
                     sizeof...(V));
    }

    /// An error reported by a library through its own error code.
    /// @param source The library that reported it.
    /// @param code What went wrong, as the library's code maps to an
    /// @ref errc.
    /// @param native The library's own code, kept as
    /// @ref error::native_code.
    /// @param operation The operation that failed: `"getijv"`, ...
    /// @param subject The operand or check that failed; may be empty.
    /// @return The error.
    static constexpr error reported(origin source,
                                    errc code,
                                    std::int32_t native,
                                    literal operation,
                                    literal subject = "") noexcept
    { return error(code, source, native, operation, subject, {}, 0); }

    /// What went wrong.
    constexpr errc code() const noexcept { return code_; }

    /// Who detected it.
    constexpr origin source() const noexcept { return source_; }

    /// The detecting library's own code.
    /// @return A BLIS `err_t`, or 0 when famlies detected the error.
    constexpr std::int32_t native_code() const noexcept { return native_; }

    /// The operation that failed.
    /// @return Its name: `"gemm"`, ...
    constexpr std::string_view operation() const noexcept
    { return operation_.view(); }

    /// The operand or check that failed.
    /// @return Its name: `"inner"`, `"a"`, ...; empty if none was given.
    constexpr std::string_view subject() const noexcept
    { return subject_.view(); }

    /// The offending numbers.
    /// @return Up to two numbers; @ref error::contract says what they are for
    /// each code. Empty for an error a library reported.
    constexpr std::span<const value_type> values() const noexcept
    { return {values_, count_}; }

  private:
    constexpr error(errc code,
                    origin source,
                    std::int32_t native,
                    literal operation,
                    literal subject,
                    std::array<value_type, 2> values,
                    std::size_t count) noexcept
    : operation_(operation),
      subject_(subject),
      values_{values[0], values[1]},
      native_(native),
      code_(code),
      source_(source),
      count_(static_cast<std::uint8_t>(count))
    {
    }

    literal operation_;
    literal subject_;
    value_type values_[2];
    std::int32_t native_;
    errc code_;
    origin source_;
    std::uint8_t count_;
};

static_assert(std::is_trivially_copyable_v<error>);

/// The result of an operation that can fail: a `T` (nothing, for `void`), or
/// the @ref error that stopped it.
template <class T = void> using result = std::expected<T, error>;

} // namespace famlies

/// Formats an error as `operation: subject: code, values`, followed by the
/// library's own code when a library detected it:
/// @code
/// gemm: inner: dimension_mismatch, 3 != 4
/// trsv: a: not_square, 3 x 4
/// gemm: c: invalid_stride, 1, 1
/// copy: offset: offset_mismatch, 1 != 0
/// getijv: unspecified (blis error -2)
/// @endcode
template <> struct std::formatter<famlies::error>
{
    /// Takes no format spec. Any spec is left unconsumed, so `std::format`
    /// rejects it (at compile time, for a constant format string).
    constexpr auto parse(std::format_parse_context& ctx) noexcept
    { return ctx.begin(); }

    auto format(const famlies::error& e, std::format_context& ctx) const
    {
        auto out = std::format_to(ctx.out(), "{}: ", e.operation());
        if (!e.subject().empty())
            out = std::format_to(out, "{}: ", e.subject());
        out = std::format_to(out, "{}", name(e.code()));
        const auto v = e.values();
        if (v.size() == 2)
        {
            const char* sep = " != ";
            if (e.code() == famlies::errc::not_square)
                sep = " x ";
            else if (e.code() == famlies::errc::invalid_stride)
                sep = ", ";
            out = std::format_to(out, ", {}{}{}", v[0], sep, v[1]);
        }
        else if (v.size() == 1)
            out = std::format_to(out, ", {}", v[0]);
        if (e.source() != famlies::origin::famlies)
            out = std::format_to(out,
                                 " ({} error {})",
                                 name(e.source()),
                                 e.native_code());
        return out;
    }
};

#endif // FAMLIES_ERROR_HPP
