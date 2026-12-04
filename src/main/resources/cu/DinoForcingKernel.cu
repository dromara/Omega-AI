extern "C"
__global__ void sample_replace(const size_t size, const float *input,
        const float *replacement, const float *mask, float *output,
        const int sample_size, const float prob)
{
    for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x;
            pos < size; pos += blockDim.x * gridDim.x) {
        const size_t batch = pos / sample_size;
        output[pos] = mask[batch] < prob ? replacement[pos] : input[pos];
    }
}
