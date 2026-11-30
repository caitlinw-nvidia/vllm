// NVRTC prelude for μLLM hand-written kernels: what nvcc's implicit host math header provides.
#pragma once
#ifndef INFINITY
#define INFINITY __int_as_float(0x7f800000)
#endif
#ifndef NAN
#define NAN __int_as_float(0x7fc00000)
#endif
