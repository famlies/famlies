// What a failed call returns.

#include <famlies/blis.hpp>

#include <array>
#include <mdspan>
#include <print>

namespace blis = famlies::blis;

// ANCHOR: example
int main()
{
    std::array<double, 6> a_data{};
    std::array<double, 4> b_data{};
    std::array<double, 4> c_data{};

    // Extents known only at run time are checked when the call runs: here the
    // inner extents, 3 and 2, differ.
    const std::mdspan a(a_data.data(), 2, 3);
    const std::mdspan b(b_data.data(), 2, 2);
    const std::mdspan c(c_data.data(), 2, 2);

    const famlies::result<> r = blis::gemm(1.0, a, b, 0.0, c);
    if (!r)
    {
        const famlies::error& e = r.error();
        std::println("{}",
                     e); // prints: gemm: inner: dimension_mismatch, 3 != 2

        // Handle an error by its code; operation(), subject() and values()
        // say where it happened.
        if (e.code() == famlies::errc::dimension_mismatch)
            std::println("{} of {}: {} and {}",
                         e.subject(),
                         e.operation(),
                         e.values()[0],
                         e.values()[1]); // prints: inner of gemm: 3 and 2
    }
    return r ? 1 : 0; // the call is meant to fail
}

// ANCHOR_END: example
