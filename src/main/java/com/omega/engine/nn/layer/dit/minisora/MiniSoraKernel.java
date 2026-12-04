package com.omega.engine.nn.layer.dit.minisora;

import static jcuda.driver.JCudaDriver.cuLaunchKernel;

import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.StandardCopyOption;

import com.omega.common.lib.LibPaths;
import com.omega.engine.gpu.CUDAKernel;
import com.omega.engine.gpu.CUDAManager;
import com.omega.engine.tensor.Tensor;

import jcuda.Pointer;
import jcuda.driver.CUfunction;

/** CUDA helpers shared by MiniSora training and attention. */
public class MiniSoraKernel extends CUDAKernel {

    private static final int THREADS = 256;
    private static volatile boolean sourceInstalled;

    private final CUfunction scaleTimestepFunction;
    private final CUfunction flowForwardFunction;
    private final CUfunction conditionForwardFunction;
    private final CUfunction conditionBackwardFunction;

    public MiniSoraKernel(CUDAManager cudaManager) {
        super(cudaManager);
        ensureCudaSource();
        scaleTimestepFunction = cudaManager.getLocalFunctionByModule(
                "MiniSoraKernel.cu", "minisora_scale_timestep");
        flowForwardFunction = cudaManager.getLocalFunctionByModule(
                "MiniSoraKernel.cu", "minisora_flow_forward");
        conditionForwardFunction = cudaManager.getLocalFunctionByModule(
                "MiniSoraKernel.cu", "minisora_condition_forward");
        conditionBackwardFunction = cudaManager.getLocalFunctionByModule(
                "MiniSoraKernel.cu", "minisora_condition_backward");
    }

    private static synchronized void ensureCudaSource() {
        if (sourceInstalled) {
            return;
        }
        Path target = Paths.get(LibPaths.getLibPath(), "MiniSoraKernel.cu");
        try {
            Files.createDirectories(target.getParent());
            try (InputStream input = MiniSoraKernel.class.getResourceAsStream(
                    "/cu/MiniSoraKernel.cu")) {
                if (input == null) {
                    throw new IllegalStateException("Missing /cu/MiniSoraKernel.cu resource.");
                }
                Files.copy(input, target, StandardCopyOption.REPLACE_EXISTING);
            }
            sourceInstalled = true;
        } catch (IOException e) {
            throw new IllegalStateException("Unable to install MiniSora CUDA source: " + target, e);
        }
    }

    public void scaleTimestep(Tensor input, Tensor output, float scale) {
        if (input.dataLength != output.dataLength) {
            throw new IllegalArgumentException("input and output sizes must match.");
        }
        Pointer parameters = Pointer.to(
                Pointer.to(input.getGpuData()),
                Pointer.to(output.getGpuData()),
                Pointer.to(new int[]{input.dataLength}),
                Pointer.to(new float[]{scale})
        );
        CUDAManager.checkCUDA(cuLaunchKernel(scaleTimestepFunction,
                blocks(input.dataLength), 1, 1, THREADS, 1, 1, 0, null, parameters, null));
    }

    /** xt=(1-t)*x0+t*noise and target=noise-x0. */
    public void flowForward(Tensor x0, Tensor noise, Tensor t, Tensor xt, Tensor target) {
        int elements = x0.dataLength;
        if (noise.dataLength != elements || xt.dataLength != elements
                || target.dataLength != elements || t.dataLength <= 0
                || elements % t.dataLength != 0) {
            throw new IllegalArgumentException("Invalid MiniSora flow tensor shapes.");
        }
        int sampleElements = elements / t.dataLength;
        Pointer parameters = Pointer.to(
                Pointer.to(x0.getGpuData()),
                Pointer.to(noise.getGpuData()),
                Pointer.to(t.getGpuData()),
                Pointer.to(xt.getGpuData()),
                Pointer.to(target.getGpuData()),
                Pointer.to(new long[]{elements}),
                Pointer.to(new int[]{sampleElements})
        );
        CUDAManager.checkCUDA(cuLaunchKernel(flowForwardFunction,
                blocks(elements), 1, 1, THREADS, 1, 1, 0, null, parameters, null));
    }

    public void conditionForward(Tensor input, Tensor table, Tensor output,
                                 int batch, int groups, int hiddenSize) {
        int elements = batch * groups * hiddenSize;
        if (input.dataLength != batch * hiddenSize
                || table.dataLength != groups * hiddenSize
                || output.dataLength != elements) {
            throw new IllegalArgumentException("Invalid MiniSora condition tensor shapes.");
        }
        Pointer parameters = Pointer.to(
                Pointer.to(input.getGpuData()),
                Pointer.to(table.getGpuData()),
                Pointer.to(output.getGpuData()),
                Pointer.to(new int[]{elements}),
                Pointer.to(new int[]{groups}),
                Pointer.to(new int[]{hiddenSize})
        );
        CUDAManager.checkCUDA(cuLaunchKernel(conditionForwardFunction,
                blocks(elements), 1, 1, THREADS, 1, 1, 0, null, parameters, null));
    }

    public void conditionBackward(Tensor delta, Tensor diffInput, Tensor diffTable,
                                  int batch, int groups, int hiddenSize) {
        int workItems = Math.max(batch * hiddenSize, groups * hiddenSize);
        Pointer parameters = Pointer.to(
                Pointer.to(delta.getGpuData()),
                Pointer.to(diffInput.getGpuData()),
                Pointer.to(diffTable.getGpuData()),
                Pointer.to(new int[]{workItems}),
                Pointer.to(new int[]{batch}),
                Pointer.to(new int[]{groups}),
                Pointer.to(new int[]{hiddenSize})
        );
        CUDAManager.checkCUDA(cuLaunchKernel(conditionBackwardFunction,
                blocks(workItems), 1, 1, THREADS, 1, 1, 0, null, parameters, null));
    }

    private int blocks(long elements) {
        long count = (elements + THREADS - 1L) / THREADS;
        return (int) Math.min(count, Integer.MAX_VALUE);
    }
}
