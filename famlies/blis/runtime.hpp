#ifndef FAMLIES_BLIS_RUNTIME_HPP
#define FAMLIES_BLIS_RUNTIME_HPP

// How a Level 3 operation is parallelized: BLIS's rntm_t, passed per call.
// Only Level 3 operations launch threads, so only they take a runtime.
//
// Without one, an operation uses the calling thread's settings, from BLIS's
// environment variables (BLIS_NUM_THREADS, BLIS_THREAD_IMPL, ...) or
// bli_thread_set_*. famlies requires BLIS built with thread-local storage, so
// those settings belong to each thread, and a new thread starts from the
// environment, not from the thread that created it.
//
// A runtime is built the way BLIS needs it: threading implementation first,
// then threads. BLIS's own recipe, BLIS_RNTM_INITIALIZER followed by
// bli_rntm_set_num_threads, keeps the initializer's BLIS_SINGLE and so runs
// on one thread.

#include <famlies/blis/types.hpp>

#include <blis.h>

#include <type_traits>

namespace famlies::blis
{

/// How BLIS launches the threads of a Level 3 operation.
enum class thread_impl : std::underlying_type_t<::timpl_t>
{
    single = BLIS_SINGLE, ///< no threads: the calling thread does the work
    openmp = BLIS_OPENMP, ///< OpenMP
    posix = BLIS_POSIX,   ///< POSIX threads
    hpx = BLIS_HPX,       ///< HPX
};

/// The threading implementation BLIS was configured to use by default: the
/// one it uses when `BLIS_THREAD_IMPL` is unset.
inline constexpr thread_impl default_thread_impl = []
{
#if defined(BLIS_ENABLE_HPX_AS_DEFAULT)
    return thread_impl::hpx;
#elif defined(BLIS_ENABLE_PTHREADS_AS_DEFAULT)
    return thread_impl::posix;
#elif defined(BLIS_ENABLE_OPENMP_AS_DEFAULT)
    return thread_impl::openmp;
#else
    return thread_impl::single;
#endif
}();

class runtime;

namespace detail
{

const ::rntm_t* rntm(const runtime& rt) noexcept;

} // namespace detail

/// How a Level 3 operation is parallelized. A default-constructed runtime
/// uses the calling thread's settings, as an operation called without one
/// does; @ref threads and @ref ways ignore them. Neither changes packing or
/// BLIS's handling of small matrices, which keep BLIS's defaults.
///
/// Counts below 1 are taken as 1, as BLIS does. Under
/// @ref thread_impl::single, or if BLIS was built without multithreading,
/// every operation runs on one thread. An implementation BLIS was not built
/// with is accepted here and rejected by the operation.
class runtime
{
  public:
    /// The calling thread's settings, read when the operation runs.
    constexpr runtime() noexcept = default;

    /// `n` threads in all, which BLIS divides among its loops for each
    /// problem.
    /// @param n The number of threads.
    /// @param impl How BLIS launches them.
    /// @return The runtime.
    static runtime threads(dim n,
                           thread_impl impl = default_thread_impl) noexcept
    {
        runtime rt(impl);
        ::bli_rntm_set_num_threads(n, &rt.rntm_);
        return rt;
    }

    /// The given number of threads in each loop BLIS parallelizes, named as
    /// in BLIS: `jc` over columns of $C$, `ic` over its rows, and `jr` and
    /// `ir` over the columns and rows inside a block. The operation runs
    /// `jc * ic * jr * ir` threads.
    /// @param jc The threads in the `jc` loop.
    /// @param ic The threads in the `ic` loop.
    /// @param jr The threads in the `jr` loop.
    /// @param ir The threads in the `ir` loop.
    /// @param impl How BLIS launches them.
    /// @return The runtime.
    static runtime ways(dim jc,
                        dim ic,
                        dim jr,
                        dim ir,
                        thread_impl impl = default_thread_impl) noexcept
    {
        runtime rt(impl);
        // The 1 is the pc loop, which BLIS does not parallelize.
        ::bli_rntm_set_ways(jc, 1, ic, jr, ir, &rt.rntm_);
        return rt;
    }

  private:
    explicit runtime(thread_impl impl) noexcept : own_(true)
    { ::bli_rntm_set_thread_impl(static_cast<::timpl_t>(impl), &rntm_); }

    friend const ::rntm_t* detail::rntm(const runtime& rt) noexcept;

    ::rntm_t rntm_ = BLIS_RNTM_INITIALIZER;
    bool own_ = false;
};

namespace detail
{

/// The rntm_t to pass BLIS: the runtime's own, or null for the calling
/// thread's settings.
inline const ::rntm_t* rntm(const runtime& rt) noexcept
{ return rt.own_ ? &rt.rntm_ : nullptr; }

} // namespace detail

} // namespace famlies::blis

#endif // FAMLIES_BLIS_RUNTIME_HPP
