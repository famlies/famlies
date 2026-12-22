#ifndef FAMLIES_BLIS_RUNTIME_HPP
#define FAMLIES_BLIS_RUNTIME_HPP

// How a Level 3 operation runs: BLIS's rntm_t, passed per call. Only Level 3
// operations launch threads, so only they take a runtime.
//
// A runtime sets some of BLIS's run-time settings (threads, the small-matrix
// path) and leaves the others to the calling thread's settings, from BLIS's
// environment variables (BLIS_NUM_THREADS, BLIS_PACK_A, ...) or
// bli_thread_set_* and bli_pack_set_*. famlies requires BLIS built with
// thread-local storage, so those settings belong to each thread, and a new
// thread starts from the environment, not from the thread that created it.
//
// The rntm_t is put together when the operation runs. With nothing set, it is
// null, and BLIS reads the calling thread's settings itself. Otherwise it
// starts from the calling thread's (bli_rntm_init_from_global, which is what
// BLIS does with a null one) and takes what the runtime sets. Starting from
// BLIS_RNTM_INITIALIZER instead would run on one thread: it holds BLIS_SINGLE.
// Threads are set the way BLIS needs them, implementation first: BLIS's own
// recipe, BLIS_RNTM_INITIALIZER followed by bli_rntm_set_num_threads, keeps
// the initializer's BLIS_SINGLE.
//
// BLIS's rntm_t also says whether gemm's small-matrix path packs A and B
// (bli_rntm_set_pack_a, bli_rntm_set_pack_b). A runtime does not set them:
// they are left to the calling thread, whose default is off. With either on,
// BLIS 2.1 computes wrong products on that path unless it is patched, as
// FindBLIS.cmake does by default (BLIS_PATCH_SUP_PACKING).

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

class run_settings;

} // namespace detail

/// How a Level 3 operation runs: on how many threads, and whether @ref gemm
/// may take BLIS's small-matrix path. Whatever a runtime does not set is the
/// calling thread's setting, read when the operation runs, so a
/// default-constructed runtime is the same as passing none. Build one with
/// @ref threads or @ref ways, or from a default one, and refine it with
/// @ref small_matrix_path:
///
///     runtime::threads(4).small_matrix_path(false)
///     runtime{}.small_matrix_path(false)
///
/// Counts below 1 are taken as 1, as BLIS does. Under
/// @ref thread_impl::single, or if BLIS was built without multithreading,
/// every operation runs on one thread. An implementation BLIS was not built
/// with is accepted here and rejected by the operation.
///
/// Whether $A$ and $B$ are packed on the small-matrix path is always the
/// calling thread's setting (`BLIS_PACK_A`, `BLIS_PACK_B`), off unless set.
class runtime
{
  public:
    /// The calling thread's settings, read when the operation runs.
    constexpr runtime() noexcept = default;

    /// `n` threads in all, which BLIS divides among its loops for each
    /// problem. The small-matrix path stays the calling thread's.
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
    /// `jc * ic * jr * ir` threads. The small-matrix path stays the calling
    /// thread's.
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

    /// This runtime, with @ref gemm allowed to take BLIS's small-matrix path
    /// or not. That path (small/unpacked, "sup") serves problems with a small
    /// dimension without the packing the other path does; without it, every
    /// problem takes the path large ones do. BLIS allows it by default. Which
    /// problems count as small depends on the hardware and the element type,
    /// and the path never takes an operand with neither stride 1. BLIS 2.1
    /// takes it from `bli_gemm_ex` only, so no other operation reads this.
    /// @param enabled Whether small problems may take the path.
    /// @return A copy of this runtime with the setting changed.
    [[nodiscard]] constexpr runtime
    small_matrix_path(bool enabled) const noexcept
    {
        runtime rt = *this;
        rt.small_ = to_setting(enabled);
        return rt;
    }

  private:
    /// A setting of the runtime, or the calling thread's.
    enum class setting : unsigned char
    {
        thread,
        off,
        on,
    };

    static constexpr setting to_setting(bool on) noexcept
    { return on ? setting::on : setting::off; }

    explicit runtime(thread_impl impl) noexcept : threading_(true)
    { ::bli_rntm_set_thread_impl(static_cast<::timpl_t>(impl), &rntm_); }

    friend class detail::run_settings;

    // Threading, when threading_ is set; the rest is not read.
    ::rntm_t rntm_ = BLIS_RNTM_INITIALIZER;
    bool threading_ = false;
    setting small_ = setting::thread;
};

namespace detail
{

/// The rntm_t an operation passes BLIS for a runtime, put together when the
/// operation runs: null if the runtime sets nothing, so that BLIS reads the
/// calling thread's settings itself; otherwise the calling thread's settings
/// with the runtime's in their place.
class run_settings
{
  public:
    explicit run_settings(const runtime& rt) noexcept
    : null_(!rt.threading_ && rt.small_ == runtime::setting::thread)
    {
        if (null_)
            return;
        ::bli_rntm_init_from_global(&rntm_);
        if (rt.threading_)
        {
            // The runtime's threads, the calling thread's packing.
            const bool pack_a = ::bli_rntm_pack_a(&rntm_);
            const bool pack_b = ::bli_rntm_pack_b(&rntm_);
            const bool small = ::bli_rntm_l3_sup(&rntm_);
            rntm_ = rt.rntm_;
            ::bli_rntm_set_pack_a(pack_a, &rntm_);
            ::bli_rntm_set_pack_b(pack_b, &rntm_);
            ::bli_rntm_set_l3_sup(small, &rntm_);
        }
        if (rt.small_ != runtime::setting::thread)
            ::bli_rntm_set_l3_sup(rt.small_ == runtime::setting::on, &rntm_);
    }

    run_settings(const run_settings&) = delete;
    run_settings& operator=(const run_settings&) = delete;

    /// The rntm_t to pass BLIS.
    /// @return Null for the calling thread's settings, or this object's own.
    const ::rntm_t* get() const noexcept { return null_ ? nullptr : &rntm_; }

    /// The threading implementation the operation will use.
    /// @return The runtime's, or the calling thread's.
    ::timpl_t thread_impl() const noexcept
    {
        return null_ ? ::bli_thread_get_thread_impl()
                     : ::bli_rntm_thread_impl(&rntm_);
    }

  private:
    ::rntm_t rntm_ = BLIS_RNTM_INITIALIZER;
    bool null_;
};

} // namespace detail

} // namespace famlies::blis

#endif // FAMLIES_BLIS_RUNTIME_HPP
