#pragma once
#include <cstdlib>
#define ASTRA_ASSERT(x) ((x) ? void(0) : std::abort())
#ifdef NDEBUG
#define ASTRA_DCHECK(x) ((void)0)
#else
#define ASTRA_DCHECK(x) ASTRA_ASSERT(x)
#endif
