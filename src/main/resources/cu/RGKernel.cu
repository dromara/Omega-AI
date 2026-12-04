extern "C"
__global__ void apply_rg_target_kernel(int n, int once_size,
        const float* timestep, const float* with_representation,
        const float* without_representation, float* target,
        float threshold, float weight) {
    int i = (blockIdx.x + blockIdx.y * gridDim.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        int batch = i / once_size;
        if (timestep[batch] > threshold) {
            target[i] += weight * (with_representation[i] - without_representation[i]);
        }
    }
}
