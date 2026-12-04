package com.omega.example.dit.models;

import com.omega.common.utils.MatrixUtils;
import com.omega.engine.nn.network.dit.OmegaDiT_DINO_FORCING_SPRINT;
import com.omega.engine.tensor.Tensor;

/** Sampling helpers kept separate from the existing ICPlan implementation. */
public class DinoForcingSprintSampler {

    private final int count;
    private Tensor tmp;

    public DinoForcingSprintSampler(int count) {
        if (count < 2) {
            throw new IllegalArgumentException("count must be at least 2.");
        }
        this.count = count;
    }

    public Tensor sampleEuler(OmegaDiT_DINO_FORCING_SPRINT dit, Tensor state,
            Tensor t, Tensor context, Tensor nullContext,
            Tensor condDinoCondition, Tensor nullDinoCondition,
            Tensor cos, Tensor sin, Tensor eps, float cfgScale) {
        float[] timesteps = MatrixUtils.linspace(0, 1, count);
        condDinoCondition.clearGPU();
        nullDinoCondition.clearGPU();

        ensureTmp(state);
        for (int i = 0; i < count - 1; i++) {
            setTime(t, timesteps[i]);
            Tensor velocity = dit.forwardDinoForcingWithCfg(state, t,
                    context, nullContext, condDinoCondition,
                    nullDinoCondition, cos, sin, eps, cfgScale);
            float dt = timesteps[i + 1] - timesteps[i];
            dit.tensorOP.mul(velocity, dt, tmp);
            dit.tensorOP.add(state, tmp, tmp);
            dit.tensorOP.copyGPU(tmp, state);
        }
        return state;
    }

    public Tensor sampleHeun(OmegaDiT_DINO_FORCING_SPRINT dit, Tensor state,
            Tensor t, Tensor context, Tensor nullContext,
            Tensor condDinoCondition, Tensor nullDinoCondition,
            Tensor cos, Tensor sin, Tensor eps, Tensor eps2,
            float cfgScale) {
        float[] timesteps = MatrixUtils.linspace(0, 1, count);
        condDinoCondition.clearGPU();
        nullDinoCondition.clearGPU();

        ensureTmp(state);
        for (int i = 0; i < count - 2; i++) {
            float t0 = timesteps[i];
            float t1 = timesteps[i + 1];
            setTime(t, t0);
            Tensor v0 = dit.forwardDinoForcingWithCfg(state, t, context,
                    nullContext, condDinoCondition, nullDinoCondition,
                    cos, sin, eps, cfgScale);

            float dt = t1 - t0;
            dit.tensorOP.mul(v0, dt, tmp);
            dit.tensorOP.add(state, tmp, tmp);

            setTime(t, t1);
            Tensor v1 = dit.forwardDinoForcingWithCfg(tmp, t, context,
                    nullContext, condDinoCondition, nullDinoCondition,
                    cos, sin, eps2, cfgScale);
            dit.tensorOP.add(v0, v1, eps2);
            dit.tensorOP.mul(eps2, 0.5f * dt, eps2);
            dit.tensorOP.add(state, eps2, eps2);
            dit.tensorOP.copyGPU(eps2, state);
        }

        int last = count - 2;
        setTime(t, timesteps[last]);
        Tensor velocity = dit.forwardDinoForcingWithCfg(state, t, context,
                nullContext, condDinoCondition, nullDinoCondition,
                cos, sin, eps, cfgScale);
        float dt = timesteps[last + 1] - timesteps[last];
        dit.tensorOP.mul(velocity, dt, tmp);
        dit.tensorOP.add(state, tmp, tmp);
        dit.tensorOP.copyGPU(tmp, state);
        return state;
    }

    private void ensureTmp(Tensor state) {
        if (tmp == null || tmp.dataLength != state.dataLength) {
            tmp = Tensor.createGPUTensor(tmp, state.shape(), true);
        }
    }

    private static void setTime(Tensor t, float value) {
        MatrixUtils.val(t.data, value);
        t.hostToDevice();
    }
}
