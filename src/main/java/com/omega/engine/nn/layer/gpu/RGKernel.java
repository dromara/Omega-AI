package com.omega.engine.nn.layer.gpu;

import static jcuda.driver.JCudaDriver.cuLaunchKernel;

import com.omega.engine.gpu.BaseKernel;
import com.omega.engine.gpu.CUDAManager;
import com.omega.engine.tensor.Tensor;

import jcuda.Pointer;
import jcuda.driver.CUfunction;

/** GPU helper for the stop-gradient representation-guidance target. */
public class RGKernel extends BaseKernel {

    private CUfunction applyFunction;

    public RGKernel(CUDAManager cudaManager) {
        super(cudaManager);
        applyFunction = getCudaManager().getLocalFunctionByModule(
                "RGKernel.cu", "apply_rg_target_kernel");
    }

    public void apply(Tensor target, Tensor withRepresentation,
            Tensor withoutRepresentation, Tensor timestep,
            float threshold, float weight) {
        int n = target.getDataLength();
        int onceSize = target.getOnceSize();
        Pointer params = Pointer.to(
                Pointer.to(new int[] {n}),
                Pointer.to(new int[] {onceSize}),
                Pointer.to(timestep.getGpuData()),
                Pointer.to(withRepresentation.getGpuData()),
                Pointer.to(withoutRepresentation.getGpuData()),
                Pointer.to(target.getGpuData()),
                Pointer.to(new float[] {threshold}),
                Pointer.to(new float[] {weight}));
        checkCUDA(cuLaunchKernel(applyFunction, CAFFE_GET_BLOCKS(n), 1, 1,
                1024, 1, 1, 0, null, params, null));
    }
}
