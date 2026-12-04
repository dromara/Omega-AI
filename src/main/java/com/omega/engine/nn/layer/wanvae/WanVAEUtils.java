package com.omega.engine.nn.layer.wanvae;

import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.Set;

import com.omega.engine.gpu.CUDAMemoryManager;
import com.omega.engine.tensor.Tensor;

public final class WanVAEUtils {

    private static final String CACHE_PREFIX = "wan22_vae_";
    private static final Set<Tensor> WORKSPACE_TENSORS = Collections.newSetFromMap(
            new IdentityHashMap<Tensor, Boolean>());

    private WanVAEUtils() { }

    public static Tensor cache(String key, int[] shape) {
        Tensor tensor = CUDAMemoryManager.getCache(CACHE_PREFIX + key, shape);
        WORKSPACE_TENSORS.add(tensor);
        return tensor;
    }

    public static Tensor cache(String key, int number, int channel, int height, int width) {
        Tensor tensor = CUDAMemoryManager.getCache(CACHE_PREFIX + key, number, channel,
                height, width);
        WORKSPACE_TENSORS.add(tensor);
        return tensor;
    }

    public static boolean isCache(Tensor tensor, String key) {
        return CUDAMemoryManager.caches.get(CACHE_PREFIX + key) == tensor;
    }

    public static Tensor nextStage(Tensor input, int[] shape) {
        String key = isCache(input, "stage_a") ? "stage_b" : "stage_a";
        return cache(key, shape);
    }

    public static Tensor nextStage(Tensor input, int number, int channel, int height,
            int width) {
        String key = isCache(input, "stage_a") ? "stage_b" : "stage_a";
        return cache(key, number, channel, height, width);
    }

    public static Tensor reuse(Tensor tensor, int[] shape) {
        return reuse(tensor, shape[0], shape[1], shape[2], shape[3]);
    }

    public static Tensor reuse(Tensor tensor, int number, int channel, int height,
            int width) {
        int required = number * channel * height * width;
        if (tensor == null || tensor.getGpuData() == null || tensor.gpuLength < required) {
            return Tensor.createGPUTensor(tensor, number, channel, height, width, true);
        }
        return tensor.viewOrg(number, channel, height, width);
    }

    public static void release(Tensor tensor) {
        if (tensor != null && !WORKSPACE_TENSORS.contains(tensor)
                && tensor.getGpuData() != null) {
            CUDAMemoryManager.free(tensor.getGpuData());
            tensor.setGpuData(null);
        }
    }
}
