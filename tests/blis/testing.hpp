#pragma once

#include <famlies/blis.hpp>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <array>
#include <complex>
#include <cstddef>
#include <format>
#include <mdspan>
#include <string>
#include <type_traits>
#include <vector>

namespace blis = famlies::blis;

// A failed REQUIRE(result) prints the error.
template <class T> struct Catch::StringMaker<famlies::result<T>>
{
    static std::string convert(const famlies::result<T>& r)
    { return r ? std::string("success") : std::format("{}", r.error()); }
};

namespace famlies::testing
{

using std::dextents;
using std::extents;
using std::layout_left;
using std::layout_right;
using std::layout_stride;
using std::mdspan;

using cfloat = std::complex<float>;
using cdouble = std::complex<double>;

template <class T>
using matrix = mdspan<T, dextents<std::size_t, 2>, layout_right>;

template <class T>
using cmatrix = mdspan<T, dextents<std::size_t, 2>, layout_left>;

template <class T> using vector = mdspan<T, dextents<std::size_t, 1>>;

template <class T> T conj_if_complex(T v)
{
    if constexpr (blis::complex_scalar<T>)
        return std::conj(v);
    else
        return v;
}

/// A deterministic, non-trivial value for element i of a test operand.
template <class T> T value(std::size_t i, int seed = 0)
{
    const auto k = static_cast<int>(i) + 3 * seed;
    const auto re = static_cast<blis::real_t<T>>((k * 7 % 11) - 5) / 4;
    if constexpr (blis::complex_scalar<T>)
    {
        const auto im = static_cast<blis::real_t<T>>((k * 5 % 7) - 3) / 4;
        return T(re, im);
    }
    else
        return re;
}

template <class T> std::vector<T> values(std::size_t n, int seed)
{
    std::vector<T> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = value<T>(i, seed);
    return v;
}

template <class T> auto tolerance()
{ return std::is_same_v<blis::real_t<T>, float> ? 1e-4 : 1e-12; }

template <class T> void check_close(T got, T expected)
{
    const double tol = tolerance<T>();
    if constexpr (blis::complex_scalar<T>)
    {
        CHECK_THAT(got.real(),
                   Catch::Matchers::WithinAbs(expected.real(), tol));
        CHECK_THAT(got.imag(),
                   Catch::Matchers::WithinAbs(expected.imag(), tol));
    }
    else
        CHECK_THAT(got, Catch::Matchers::WithinAbs(expected, tol));
}

/// Element (i, j) of a as op t applies it.
template <class M> auto at(M a, blis::trans t, std::size_t i, std::size_t j)
{
    auto v = blis::is_transposed(t) ? a[j, i] : a[i, j];
    return blis::is_conjugated(t) ? conj_if_complex(v) : v;
}

/// The real part of v, as a T.
template <class T> T real_part(T v)
{ return T(std::real(v)); }

/// Whether element (i, j) lies in triangle t.
inline bool in_triangle(blis::uplo t, std::size_t i, std::size_t j)
{ return t == blis::uplo::lower ? i >= j : i <= j; }

/// Element (i, j) of the symmetric (Hermitian if `herm`) matrix whose
/// triangle t is stored in a, read the way BLIS reads it: a Hermitian
/// matrix's diagonal is taken to be real.
template <class M>
auto structured_at(M a, blis::uplo t, bool herm, std::size_t i, std::size_t j)
{
    if (!in_triangle(t, i, j))
        return herm ? conj_if_complex(a[j, i]) : a[j, i];
    return herm && i == j ? real_part(a[i, j]) : a[i, j];
}

template <class T>
using strided_matrix = mdspan<T, dextents<std::size_t, 2>, layout_stride>;

/// An m x n view of p, stored by columns if `by_columns`, otherwise by rows.
/// One type for both, so a test can generate the storage order.
template <class T>
strided_matrix<T> strided(T* p, std::size_t m, std::size_t n, bool by_columns)
{
    using E = dextents<std::size_t, 2>;
    const auto strides = by_columns ? std::array<std::size_t, 2>{1, m}
                                    : std::array<std::size_t, 2>{n, 1};
    return strided_matrix<T>(p, layout_stride::mapping<E>(E(m, n), strides));
}

/// A strided layout with any signed strides and an offset: element (i, j) is
/// at offset + i * s0 + j * s1. It claims to be unique whatever its strides,
/// so it satisfies the view concepts with strides famlies must reject, and,
/// unlike std::layout_stride, it can be built with them in any libc++
/// hardening mode.
struct layout_affine
{
    template <class Extents> class mapping
    {
      public:
        using extents_type = Extents;
        using index_type = typename Extents::index_type;
        using size_type = typename Extents::size_type;
        using rank_type = typename Extents::rank_type;
        using layout_type = layout_affine;
        using strides_type = std::array<index_type, Extents::rank()>;

        constexpr mapping(const Extents& e,
                          strides_type s,
                          index_type offset = 0) noexcept
        : extents_(e),
          strides_(s),
          offset_(offset)
        {
        }

        constexpr const extents_type& extents() const noexcept
        { return extents_; }

        /// One past the largest offset of an element, for an offset that
        /// keeps every element at a non-negative offset.
        constexpr index_type required_span_size() const noexcept
        {
            index_type last = offset_;
            for (rank_type r = 0; r < Extents::rank(); ++r)
            {
                if (extents_.extent(r) == 0)
                    return 0;
                if (strides_[r] > 0)
                    last += (extents_.extent(r) - 1) * strides_[r];
            }
            return last + 1;
        }

        template <class... I>
        constexpr index_type operator()(I... i) const noexcept
        {
            const std::array<index_type, sizeof...(I)> idx{
                static_cast<index_type>(i)...};
            index_type k = offset_;
            for (rank_type r = 0; r < Extents::rank(); ++r)
                k += idx[r] * strides_[r];
            return k;
        }

        static constexpr bool is_always_unique() noexcept { return true; }

        static constexpr bool is_always_exhaustive() noexcept { return false; }

        static constexpr bool is_always_strided() noexcept { return true; }

        static constexpr bool is_unique() noexcept { return true; }

        static constexpr bool is_exhaustive() noexcept { return false; }

        static constexpr bool is_strided() noexcept { return true; }

        constexpr index_type stride(rank_type r) const noexcept
        { return strides_[r]; }

        friend constexpr bool operator==(const mapping&,
                                         const mapping&) = default;

      private:
        Extents extents_;
        strides_type strides_;
        index_type offset_;
    };
};

template <class T, std::size_t R>
using affine = mdspan<T, dextents<std::ptrdiff_t, R>, layout_affine>;

/// A view of p in layout_affine.
template <class T, std::size_t R>
affine<T, R> make_affine(T* p,
                         const std::array<std::ptrdiff_t, R>& extents,
                         const std::array<std::ptrdiff_t, R>& strides,
                         std::ptrdiff_t offset)
{
    using M = typename layout_affine::mapping<dextents<std::ptrdiff_t, R>>;
    return affine<T, R>(
        p,
        M(dextents<std::ptrdiff_t, R>(extents), strides, offset));
}

/// Restores the calling thread's number of threads and packing settings.
struct thread_settings_guard
{
    thread_settings_guard()
    {
        ::bli_pack_get_pack_a(&pack_a);
        ::bli_pack_get_pack_b(&pack_b);
    }

    thread_settings_guard(const thread_settings_guard&) = delete;
    thread_settings_guard& operator=(const thread_settings_guard&) = delete;

    ~thread_settings_guard()
    {
        ::bli_thread_set_num_threads(threads);
        ::bli_pack_set_pack_a(pack_a);
        ::bli_pack_set_pack_b(pack_b);
    }

    dim_t threads = ::bli_thread_get_num_threads();
    bool pack_a = false;
    bool pack_b = false;
};

using m23 = mdspan<double, extents<std::size_t, 2, 3>>;
using m32 = mdspan<double, extents<std::size_t, 3, 2>>;
using m22 = mdspan<double, extents<std::size_t, 2, 2>>;
using v2 = mdspan<double, extents<std::size_t, 2>>;

} // namespace famlies::testing
