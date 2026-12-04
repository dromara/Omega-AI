extern "C"
__global__ void minisora_scale_timestep(
    const float* input,
    float* output,
    int elements,
    float scale
) {
    for (int index = blockIdx.x * blockDim.x + threadIdx.x;
         index < elements;
         index += blockDim.x * gridDim.x) {
        output[index] = input[index] * scale;
    }
}

extern "C"
__global__ void minisora_flow_forward(
    const float* x0,
    const float* noise,
    const float* t,
    float* xt,
    float* target,
    long long elements,
    int sample_elements
) {
    for (long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         index < elements;
         index += (long long)blockDim.x * gridDim.x) {
        int batch = (int)(index / sample_elements);
        float time = t[batch];
        float clean = x0[index];
        float eps = noise[index];
        xt[index] = (1.0f - time) * clean + time * eps;
        target[index] = eps - clean;
    }
}

extern "C"
__global__ void minisora_condition_forward(
    const float* input,
    const float* table,
    float* output,
    int elements,
    int groups,
    int hidden_size
) {
    for (int index = blockIdx.x * blockDim.x + threadIdx.x;
         index < elements;
         index += blockDim.x * gridDim.x) {
        int hidden = index % hidden_size;
        int row = index / hidden_size;
        int group = row % groups;
        int batch = row / groups;
        output[index] = input[batch * hidden_size + hidden]
            + table[group * hidden_size + hidden];
    }
}

extern "C"
__global__ void minisora_condition_backward(
    const float* delta,
    float* diff_input,
    float* diff_table,
    int work_items,
    int batch,
    int groups,
    int hidden_size
) {
    for (int index = blockIdx.x * blockDim.x + threadIdx.x;
         index < work_items;
         index += blockDim.x * gridDim.x) {
        int input_elements = batch * hidden_size;
        int table_elements = groups * hidden_size;
        if (index < input_elements) {
            int b = index / hidden_size;
            int hidden = index % hidden_size;
            float sum = 0.0f;
            for (int group = 0; group < groups; group++) {
                sum += delta[(b * groups + group) * hidden_size + hidden];
            }
            diff_input[index] = sum;
        }
        if (index < table_elements) {
            int group = index / hidden_size;
            int hidden = index % hidden_size;
            float sum = 0.0f;
            for (int b = 0; b < batch; b++) {
                sum += delta[(b * groups + group) * hidden_size + hidden];
            }
            diff_table[index] = sum;
        }
    }
}
