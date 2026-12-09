// OpenCL C — vector add: c = a + b.
// fb-compute 1D ABI for a vadd-shaped kernel: (const float* a, const float* b, float* c, uint n).
__kernel void vadd(__global const float* a,
                   __global const float* b,
                   __global float* c,
                   const uint n) {
    uint i = get_global_id(0);
    if (i < n) {
        c[i] = a[i] + b[i];
    }
}
