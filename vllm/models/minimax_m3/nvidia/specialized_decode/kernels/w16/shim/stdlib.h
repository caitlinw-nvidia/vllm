// NVRTC shim: cuda.h pulls in <stdlib.h> for size_t only.
#pragma once
#include <cuda/std/cstddef>
using cuda::std::size_t;
