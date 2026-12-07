// Measurement-only shim: compile the CUDA catalogue sources with hipcc (tenferro-rs#2973).
#include <hip/hip_runtime.h>
#define __shfl_xor_sync(mask, v, o) __shfl_xor((v), (o))
