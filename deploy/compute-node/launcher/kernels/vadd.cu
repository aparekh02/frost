// CUDA C — vector add: c = a + b.
// fb-compute 1D ABI for a vadd-shaped kernel: (const float* a, const float* b, float* c, uint n).
extern "C" __global__ void vadd(const float* a, const float* b, float* c, unsigned int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        c[i] = a[i] + b[i];
    }
}
