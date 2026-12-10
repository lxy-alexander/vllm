#include <torch/library.h>
#include <ATen/ATen.h>

__global__ void scale_kernel(const float* x, float* y, float s, int64_t n) {
  int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  if (i < n) y[i] = x[i] * s;
}

at::Tensor scale(const at::Tensor& x, double s) {
  auto y = at::empty_like(x);
  int64_t n = x.numel();
  scale_kernel<<<(n + 255) / 256, 256>>>(x.data_ptr<float>(), y.data_ptr<float>(), (float)s, n);
  return y;
}

TORCH_LIBRARY(HOTSWAP_NS, m) { m.def("scale(Tensor x, float s) -> Tensor"); }
TORCH_LIBRARY_IMPL(HOTSWAP_NS, CUDA, m) { m.impl("scale", &scale); }
