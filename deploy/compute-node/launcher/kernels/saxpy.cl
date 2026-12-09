// OpenCL C — SAXPY: y = a*x + y.
// fb-compute 1D ABI for a saxpy-shaped kernel: (float a, const float* x, float* y, uint n).
// This is the "Mac hardware / portable GPU" twin of kernels/saxpy.cu — same math, same
// launch shape; you choose which to run with --backend.
__kernel void saxpy(const float a,
                    __global const float* x,
                    __global float* y,
                    const uint n) {
    uint i = get_global_id(0);
    if (i < n) {
        y[i] = a * x[i] + y[i];
    }
}
