#ifndef FAMLIES_BLIS_DETAIL_VECTORS_HPP
#define FAMLIES_BLIS_DETAIL_VECTORS_HPP

// Operations on a whole matrix that BLIS has only on vectors. BLIS computes
// its own matrix operations, such as bli_axpym, by running the vector kernel
// on each column, or on each row when the matrices are stored by rows
// (frame/1m/bli_l1m_unb_var1.c). for_each_vector does the same through BLIS's
// typed API, with the context queried once for the whole matrix.

#include <famlies/blis/detail/object.hpp>
#include <famlies/blis/operand.hpp>
#include <famlies/blis/types.hpp>

#include <blis.h>

#include <complex>
#include <concepts>
#include <type_traits>

namespace famlies::blis::detail
{

template <class T> struct blis_type
{
    using type = T;
};

template <> struct blis_type<std::complex<float>>
{
    using type = ::scomplex;
};

template <> struct blis_type<std::complex<double>>
{
    using type = ::dcomplex;
};

template <class T> struct blis_type<const T>
{
    using type = const typename blis_type<T>::type;
};

/// The type BLIS's typed API reads a scalar `T` as: `T` itself, or BLIS's own
/// `scomplex` or `dcomplex` for a complex `T`, const if `T` is.
template <class T>
requires scalar<std::remove_const_t<T>>
using blis_type_t = typename blis_type<T>::type;

/// `p` as BLIS's typed API takes it. The complex types have the same layout,
/// see types.hpp.
template <class T>
requires scalar<std::remove_const_t<T>>
blis_type_t<T>* blis_pointer(T* p) noexcept
{ return reinterpret_cast<blis_type_t<T>*>(p); }

/// Whichever of BLIS's typed functions `s`, `d`, `c`, and `z` computes with
/// scalars of type `T`.
template <scalar T, class S, class D, class C, class Z>
constexpr auto typed(S s, D d, C c, Z z) noexcept
{
    if constexpr (std::same_as<T, float>)
        return s;
    else if constexpr (std::same_as<T, double>)
        return d;
    else if constexpr (std::same_as<T, std::complex<float>>)
        return c;
    else
        return z;
}

/// A matrix as BLIS's typed API takes it: its first element, and how far
/// apart the elements of a column (`rs`) and of a row (`cs`) are.
template <class T> struct strided_matrix
{
    T* data;
    dim rs;
    dim cs;
};

/// A vector as BLIS's typed API takes it: its first element, and how far
/// apart its elements are.
template <class T> struct strided_vector
{
    T* data;
    dim inc;
};

/// The matrix `a` as applied: its rows and columns are swapped if `a` is
/// transposed. A conjugation is left to the caller.
template <class View, structure S, trans T>
auto strided(const matrix_ref<View, S, T>& a) noexcept
{
    const auto& v = a.view();
    const dim rs = to_dim(v.stride(0));
    const dim cs = to_dim(v.stride(1));
    const auto p = blis_pointer(first_element(v));
    using M = strided_matrix<std::remove_pointer_t<decltype(p)>>;
    if constexpr (is_transposed(T))
        return M{p, cs, rs};
    else
        return M{p, rs, cs};
}

/// Calls `f(cntx, n, x...)` on the columns of the `m` x `n` matrices `a...`,
/// as `x...`, one strided vector of `m` elements from each matrix, or on
/// their rows (of `n` elements) if every one of them is stored by rows, the
/// order BLIS's own matrix operations use. `cntx` is BLIS's context, queried
/// once. Nothing is called if the matrices are empty. The strides of `a...`
/// must be positive.
template <class F, class... T>
void for_each_vector(dim m, dim n, F f, const strided_matrix<T>&... a)
{
    if (m == 0 || n == 0)
        return;
    const bool by_rows = (::bli_is_row_tilted(m, n, a.rs, a.cs) && ...);
    const dim count = by_rows ? m : n;
    const dim size = by_rows ? n : m;
    const ::cntx_t* const cntx = ::bli_gks_query_cntx();
    for (dim j = 0; j < count; ++j)
        f(cntx,
          size,
          strided_vector<T>{a.data + j * (by_rows ? a.rs : a.cs),
                            by_rows ? a.cs : a.rs}...);
}

} // namespace famlies::blis::detail

#endif // FAMLIES_BLIS_DETAIL_VECTORS_HPP
