package com.omega.engine.nn.layer.dit.minisora;

import com.omega.engine.gpu.CUDAManager;
import com.omega.engine.gpu.CUDAMemoryManager;
import com.omega.engine.gpu.CUDAModules;

/** Verifies that every MiniSora CUDA entry point compiles and can be loaded. */
public class MiniSoraKernelLoadTest {
    public static void main(String[] args) {
        try {
            CUDAModules.initContext();
            new MiniSoraKernel(new CUDAManager(0));
            System.out.println("MiniSora CUDA kernel load test passed.");
        } finally {
            CUDAMemoryManager.free();
        }
    }
}
