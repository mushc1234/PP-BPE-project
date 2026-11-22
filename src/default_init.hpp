// std::allocator that default-initializes instead of value-initializing: `vector<T, A> v(n)` and
// `v.resize(n)` leave trivial types (int, Span) uninitialized instead of zero-filling them.
// Used for the large per-word arrays of the OpenMP version: a value-initialized vector is
// zero-filled by ONE thread (1.66 GB of Spans on train took ~450 ms), whereas here the pages are
// first touched by the parallel loops that write them (REVIEW.md D24).
#pragma once

#include <memory>
#include <vector>

#include "bpe.hpp"

template <class T, class A = std::allocator<T>>
struct DefaultInitAlloc : A
{
    using A::A;
    template <class U>
    struct rebind
    {
        using other = DefaultInitAlloc<U, typename std::allocator_traits<A>::template rebind_alloc<U>>;
    };
    template <class U>
    void construct(U *p) noexcept(std::is_nothrow_default_constructible<U>::value)
    {
        ::new (static_cast<void *>(p)) U; // default-init: no zeroing for trivial types
    }
    template <class U, class... Args>
    void construct(U *p, Args &&...args)
    {
        std::allocator_traits<A>::construct(static_cast<A &>(*this), p, std::forward<Args>(args)...);
    }
};

template <class T>
using UninitVec = std::vector<T, DefaultInitAlloc<T>>;
using SpanVec = UninitVec<Span>;
