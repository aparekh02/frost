// CUDA C — SAXPY: y = a*x + y.
// fb-compute 1D ABI for a saxpy-shaped kernel: (float a, const float* x, float* y, uint n).
// Compiled to PTX at runtime by nvrtc (cudarc). The OpenCL twin is kernels/saxpy.cl.
extern "C" __global__ void saxpy(float a, const float* x, float* y, unsigned int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = a * x[i] + y[i];
    }
}
