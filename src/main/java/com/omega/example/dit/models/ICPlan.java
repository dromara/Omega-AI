package com.omega.example.dit.models;

import java.util.Map;

import com.omega.common.utils.MatrixUtils;
import com.omega.common.utils.RandomUtils;
import com.omega.engine.ad.op.TensorOP;
import com.omega.engine.gpu.CUDAManager;
import com.omega.engine.loss.gpu.MSELossKernel;
import com.omega.engine.nn.network.CNN;
import com.omega.engine.nn.network.Transformer;
import com.omega.engine.nn.network.dit.DiT_ORG;
import com.omega.engine.nn.network.dit.DiT_TXT;
import com.omega.engine.nn.network.dit.FluxDiT;
import com.omega.engine.nn.network.dit.FluxDiT2;
import com.omega.engine.nn.network.dit.FluxDiT3;
import com.omega.engine.nn.network.dit.FluxDiT_REPA;
import com.omega.engine.nn.network.dit.FluxDiT_SPRINT;
import com.omega.engine.nn.network.dit.FluxDiT_SPRINT3;
import com.omega.engine.nn.network.dit.JiT;
import com.omega.engine.nn.network.dit.JiT_REPA;
import com.omega.engine.nn.network.dit.JiT_Sprint;
import com.omega.engine.nn.network.dit.JiT_Sprint2;
import com.omega.engine.nn.network.dit.MMDiT_RoPE;
import com.omega.engine.nn.network.dit.MMJiT;
import com.omega.engine.nn.network.dit.MMJiT_REPA;
import com.omega.engine.nn.network.dit.MMJiT_Sprint;
import com.omega.engine.nn.network.dit.OmegaDiT;
import com.omega.engine.nn.network.dit.OmegaDiT2;
import com.omega.engine.nn.network.dit.OmegaDiTFullLabel;
import com.omega.engine.nn.network.dit.OmegaDiT_Self_Flow;
import com.omega.engine.nn.network.dit.OmegaDiT_T5;
import com.omega.engine.nn.network.dit.OmegaDiT_T5_VAE_REPA;
import com.omega.engine.nn.network.dit.OmegaDiT_DINO_FORCING;
import com.omega.engine.nn.network.dit.SanaDiT;
import com.omega.engine.nn.network.video.OmegaVideo;
import com.omega.engine.nn.network.video.OmegaVideo2;
import com.omega.engine.nn.network.video.OmegaVideoI2V;
import com.omega.engine.nn.network.video.OmegaVideoI2V2;
import com.omega.engine.tensor.Tensor;
import com.omega.example.common.ModeLoaderlUtils;
import com.omega.example.transformer.utils.LagJsonReader;

public class ICPlan {
	
//	private float sigma = 0.0f;
	
	private TensorOP op;
	
	private ICPlanKernel kernel;
	
	private Tensor norm1;
	private Tensor norm2;
	
	private float[] T;
	
	private float timestep_shift = 0.3f;
	
//	private float atol = 1e-6f;
//	private float rtol = 1e-3f;
	
	private int count = 250;
	
	private Tensor tmp;
	
	private Tensor t_input;
	private Tensor t_next_input;
	private Tensor z_next_euler;
	private Tensor z_next;
	
    private Tensor cfm_loss;
    private Tensor cfm_delta;
    
    private MSELossKernel mse_kernel;
	
	public ICPlan(TensorOP op) {
		this.op = op;
		init();
	}
	
	public ICPlan(TensorOP op, int sample_count, float timestep_shift) {
		this.op = op;
		this.count = sample_count;
		this.setTimestep_shift(timestep_shift);
		init();
	}
	
	public void init() {
		if(kernel == null) {
			kernel = new ICPlanKernel(op.cudaManager);
		}
	}
	
	public void ininT(int start,int end,int count) {
		if(T == null || count != T.length) {
			T = MatrixUtils.linspace(start, end, count);
//			System.err.println(timestep_shift);
			if(timestep_shift > 0) {
				for(int i = 0;i<T.length;i++) {
					float numerator = timestep_shift * T[i];
					float denominator = 1 + (timestep_shift - 1) * T[i];
					T[i] = numerator / denominator;
				}
				
			}
		}
	}
	
	/**
	 * sample
	 * @param y0 is noise
	 */
	public Tensor sample(MMDiT_RoPE dit,Tensor y0, Tensor t, Tensor context, Tensor cos, Tensor sin, Tensor y1) {
		ininT(0, 1, count);//250
		int j = 1;
		Tensor out = null;
		Tensor f0 = null;
		for(int i = 0;i<count - 1;i++) {
			float t0 = T[i];
			float t1 = T[i + 1];
			float dt = t1 - t0;
			MatrixUtils.val(t.data, t0);
			t.hostToDevice();
			f0 = dit.forward(y0, t, context, cos, sin);
//			f0 = dit.tensorOP.copyTensorGPU(y0, f0);
			
			dit.tensorOP.mul(f0, dt, f0);
			
			dit.tensorOP.add(y0, f0, y1);
			float tj = T[j];
			if(j < T.length && t1 >= tj) {
				out = linear_interp(dit.tensorOP, t0, t1, y0, y1, tj);
				j++;
			}
			dit.tensorOP.copyGPU(y1, y0);
//			y0.showDM();
		}
		return out;
	}
	
	/**
	 * sample
	 * @param y0 is noise
	 */
	public Tensor sample(FluxDiT3 dit,Tensor y0, Tensor t, Tensor context, Tensor cos, Tensor sin, Tensor y1) {
		ininT(0, 1, count);
		int j = 1;
		Tensor out = null;
		Tensor f0 = null;
		for(int i = 0;i<count - 1;i++) {
			float t0 = T[i];
			float t1 = T[i + 1];
			float dt = t1 - t0;
			MatrixUtils.val(t.data, t0);
			t.hostToDevice();
			f0 = dit.forward(y0, t, context, cos, sin);
//			f0 = dit.tensorOP.copyTensorGPU(y0, f0);
			
			dit.tensorOP.mul(f0, dt, f0);
			
			dit.tensorOP.add(y0, f0, y1);
			float tj = T[j];
			if(j < T.length && t1 >= tj) {
				out = linear_interp(dit.tensorOP, t0, t1, y0, y1, tj);
				j++;
			}
			dit.tensorOP.copyGPU(y1, y0);
//			y0.showDM();
		}
		return out;
	}
	
	/**
	 * sample
	 * @param y0 is noise
	 */
	public Tensor sample(DiT_TXT dit,Tensor y0, Tensor t, Tensor context, Tensor cos, Tensor sin, Tensor y1) {
		ininT(0, 1, count);
		int j = 1;
		Tensor out = null;
		Tensor f0 = null;
		for(int i = 0;i<count - 1;i++) {
			float t0 = T[i];
			float t1 = T[i + 1];
			float dt = t1 - t0;
			MatrixUtils.val(t.data, t0);
			t.hostToDevice();
			f0 = dit.forward(y0, t, context, cos, sin);
//			f0 = dit.tensorOP.copyTensorGPU(y0, f0);
			
			dit.tensorOP.mul(f0, dt, f0);
			
			dit.tensorOP.add(y0, f0, y1);
			float tj = T[j];
			if(j < T.length && t1 >= tj) {
				out = linear_interp(dit.tensorOP, t0, t1, y0, y1, tj);
				j++;
			}
			dit.tensorOP.copyGPU(y1, y0);
//			y0.showDM();
		}
		return out;
	}
	
	public Tensor forward_with_cfg(MMDiT_RoPE dit, Tensor y0, Tensor t, Tensor context, Tensor cos, Tensor sin, Tensor y1, Tensor eps, float cfg_scale) {
		ininT(0, 1, count);
		int j = 1;
		Tensor out = null;
		Tensor f0 = null;
		for(int i = 0;i<count - 1;i++) {
			float t0 = T[i];
			float t1 = T[i + 1];
			float dt = t1 - t0;
			MatrixUtils.val(t.data, t0);
			t.hostToDevice();
			f0 = dit.forward_with_cfg(y0, t, context, cos, sin, eps, cfg_scale, 3);
//			f0.showDM("f0");
			dit.tensorOP.mul(f0, dt, f0);
			
			dit.tensorOP.add(y0, f0, y1);
			float tj = T[j];
			if(j < T.length && t1 >= tj) {
				out = linear_interp(dit.tensorOP, t0, t1, y0, y1, tj);
				j++;
			}
			dit.tensorOP.copyGPU(y1, y0);

		}
		return out;
	}
	
	public Tensor forward_with_cfg(DiT_TXT dit, Tensor y0, Tensor t, Tensor context, Tensor cos, Tensor sin, Tensor y1, Tensor eps, float cfg_scale) {
		ininT(0, 1, count);
		int j = 1;
		Tensor out = null;
		Tensor f0 = null;
		for(int i = 0;i<count - 1;i++) {
			float t0 = T[i];
			float t1 = T[i + 1];
			float dt = t1 - t0;
			MatrixUtils.val(t.data, t0);
			t.hostToDevice();
			f0 = dit.forward_with_cfg(y0, t, context, cos, sin, eps, cfg_scale, 3);
//			f0.showDM("f0");
			dit.tensorOP.mul(f0, dt, f0);
			
			dit.tensorOP.add(y0, f0, y1);
			float tj = T[j];
			if(j < T.length && t1 >= tj) {
				out = linear_interp(dit.tensorOP, t0, t1, y0, y1, tj);
				j++;
			}
			dit.tensorOP.copyGPU(y1, y0);

		}
		return out;
	}
	
	public Tensor forward_with_cfg(FluxDiT dit, Tensor y0, Tensor t, Tensor context, Tensor cos, Tensor sin, Tensor y1, Tensor eps, float cfg_scale) {
		ininT(0, 1, count);
		int j = 1;
		Tensor out = null;
		Tensor f0 = null;
		for(int i = 0;i<count - 1;i++) {
			float t0 = T[i];
			float t1 = T[i + 1];
			float dt = t1 - t0;
			MatrixUtils.val(t.data, t0);
			t.hostToDevice();
			f0 = dit.forward_with_cfg(y0, t, context, cos, sin, eps, cfg_scale);
//			f0 = dit.forward_with_cfg(y0, t, context, cos, sin, eps, cfg_scale, 3);
//			f0.showDM("f0");
			dit.tensorOP.mul(f0, dt, f0);
			
			dit.tensorOP.add(y0, f0, y1);
			float tj = T[j];
			if(j < T.length && t1 >= tj) {
				out = linear_interp(dit.tensorOP, t0, t1, y0, y1, tj);
				j++;
			}
			dit.tensorOP.copyGPU(y1, y0);

		}
		return out;
	}
	
	public Tensor forward_with_cfg(FluxDiT_REPA dit, Tensor y0, Tensor t, Tensor context, Tensor cos, Tensor sin, Tensor y1, Tensor eps, float cfg_scale) {
		ininT(0, 1, count);
		int j = 1;
		Tensor out = null;
		Tensor f0 = null;
		for(int i = 0;i<count - 1;i++) {
			float t0 = T[i];
			float t1 = T[i + 1];
			float dt = t1 - t0;
			MatrixUtils.val(t.data, t0);
			t.hostToDevice();
			f0 = dit.forward_with_cfg(y0, t, context, cos, sin, eps, cfg_scale);
//			f0.showDM("f0");
			dit.tensorOP.mul(f0, dt, f0);
			
			dit.tensorOP.add(y0, f0, y1);
			float tj = T[j];
			if(j < T.length && t1 >= tj) {
				out = linear_interp(dit.tensorOP, t0, t1, y0, y1, tj);
				j++;
			}
			dit.tensorOP.copyGPU(y1, y0);

		}
		return out;
	}
	
	public Tensor forward_with_path_drop_cfg(FluxDiT_SPRINT dit, Tensor y0, Tensor t, Tensor context, Tensor null_context, Tensor cos, Tensor sin, Tensor y1, Tensor eps, float cfg_scale) {
		ininT(0, 1, count);
		int j = 1;
		Tensor out = null;
		Tensor f0 = null;
		for(int i = 0;i<count - 1;i++) {
			float t0 = T[i];
			float t1 = T[i + 1];
			float dt = t1 - t0;
			MatrixUtils.val(t.data, t0);
			t.hostToDevice();
			f0 = dit.forward_with_path_drop_cfg(y0, t, context, null_context, cos, sin, eps, cfg_scale);
			dit.tensorOP.mul(f0, dt, f0);
			dit.tensorOP.add(y0, f0, y1);
			float tj = T[j];
			if(j < T.length && t1 >= tj) {
				out = linear_interp(dit.tensorOP, t0, t1, y0, y1, tj);
				j++;
			}
			dit.tensorOP.copyGPU(y1, y0);
		}
		return out;
	}
	
	public Tensor forward_with_path_drop_cfg(OmegaDiT_Self_Flow dit, Tensor y0, Tensor t, Tensor context, Tensor null_context, Tensor cos, Tensor sin, Tensor y1, Tensor eps, float cfg_scale) {
		ininT(0, 1, count);
		int j = 1;
		Tensor out = null;
		Tensor f0 = null;
		for(int i = 0;i<count - 1;i++) {
			float t0 = T[i];
			float t1 = T[i + 1];
			float dt = t1 - t0;
			MatrixUtils.val(t.data, t0);
			t.hostToDevice();
			f0 = dit.forward_with_path_drop_cfg(y0, t, context, null_context, cos, sin, eps, cfg_scale);
			dit.tensorOP.mul(f0, dt, f0);
			dit.tensorOP.add(y0, f0, y1);
			float tj = T[j];
			if(j < T.length && t1 >= tj) {
				out = linear_interp(dit.tensorOP, t0, t1, y0, y1, tj);
				j++;
			}
			dit.tensorOP.copyGPU(y1, y0);
		}
		return out;
	}
	
	public Tensor forward_with_path_drop_cfg(OmegaDiT dit, Tensor y0, Tensor t, Tensor context, Tensor null_context, Tensor cos, Tensor sin, Tensor y1, Tensor eps, float cfg_scale) {
		ininT(0, 1, count);
		int j = 1;
		Tensor out = null;
		Tensor f0 = null;
		for(int i = 0;i<count - 1;i++) {
			float t0 = T[i];
			float t1 = T[i + 1];
			float dt = t1 - t0;
			MatrixUtils.val(t.data, t0);
			t.hostToDevice();
			f0 = dit.forward_with_path_drop_cfg(y0, t, context, null_context, cos, sin, eps, cfg_scale);
			dit.tensorOP.mul(f0, dt, f0);
			dit.tensorOP.add(y0, f0, y1);
			float tj = T[j];
			if(j < T.length && t1 >= tj) {
				out = linear_interp(dit.tensorOP, t0, t1, y0, y1, tj);
				j++;
			}
			dit.tensorOP.copyGPU(y1, y0);
		}
		return out;
	}
	
	public Tensor forward_with_path_drop_cfg(OmegaDiT_T5 dit, Tensor y0, Tensor t, Tensor t5, Tensor t5_null, Tensor mask, Tensor nullMask, Tensor cos1d, Tensor sin1d, Tensor cos2d, Tensor sin2d, Tensor y1, Tensor eps, float cfg_scale) {
		ininT(0, 1, count);
		int j = 1;
		Tensor out = null;
		Tensor f0 = null;
		for(int i = 0;i<count - 1;i++) {
			float t0 = T[i];
			float t1 = T[i + 1];
			float dt = t1 - t0;
			MatrixUtils.val(t.data, t0);
			t.hostToDevice();
			f0 = dit.forward_with_path_drop_cfg(y0, t, t5, t5_null, mask, nullMask, cos1d, sin1d, cos2d, sin2d, eps, cfg_scale);
			dit.tensorOP.mul(f0, dt, f0);
			dit.tensorOP.add(y0, f0, y1);
			float tj = T[j];
			if(j < T.length && t1 >= tj) {
				out = linear_interp(dit.tensorOP, t0, t1, y0, y1, tj);
				j++;
			}
			dit.tensorOP.copyGPU(y1, y0);
		}
		return out;
	}
	
	public Tensor forward_with_path_drop_cfg_heun_step(OmegaDiT2 dit, Tensor y0, Tensor t, Tensor context, Tensor null_context, Tensor cos, Tensor sin, Tensor eps, Tensor eps2, float cfg_scale) {
		ininT(0, 1, count);
		Tensor out = null;
		for(int i = 0;i<count - 2;i++) {
			float t0 = T[i];
			float t1 = T[i + 1];
			MatrixUtils.val(t.data, t0);
			t.hostToDevice();
			Tensor z = heun_step(dit, y0, t, context, null_context, cos, sin, eps, eps2, t0, t1, cfg_scale);
			dit.tensorOP.copyGPU(z, y0);
		}
		//last step euler
        //z = self._euler_step(z, timesteps[-2], timesteps[-1], labels)
		float t0 = T[count-2];
		float t1 = T[count-1];
		MatrixUtils.val(t.data, t0);
		out = euler_step(dit, y0, t, context, null_context, cos, sin, eps, t0, t1, cfg_scale);
		return out;
	}
	
	public Tensor forward_with_path_drop_cfg_heun_step(OmegaDiT dit, Tensor y0, Tensor t, Tensor context, Tensor null_context, Tensor cos, Tensor sin, Tensor eps, Tensor eps2, float cfg_scale) {
		ininT(0, 1, count);
		Tensor out = null;
		for(int i = 0;i<count - 2;i++) {
			float t0 = T[i];
			float t1 = T[i + 1];
			MatrixUtils.val(t.data, t0);
			t.hostToDevice();
			Tensor z = heun_step(dit, y0, t, context, null_context, cos, sin, eps, eps2, t0, t1, cfg_scale);
			dit.tensorOP.copyGPU(z, y0);
		}
		//last step euler
        //z = self._euler_step(z, timesteps[-2], timesteps[-1], labels)
		float t0 = T[count-2];
		float t1 = T[count-1];
		MatrixUtils.val(t.data, t0);
		out = euler_step(dit, y0, t, context, null_context, cos, sin, eps, t0, t1, cfg_scale);
		return out;
	}
	
	public Tensor forward_with_path_drop_cfg_heun_step(OmegaDiT_Self_Flow dit, Tensor y0, Tensor t, Tensor context, Tensor null_context, Tensor cos, Tensor sin, Tensor eps, Tensor eps2, float cfg_scale) {
		ininT(0, 1, count);
		Tensor out = null;
		for(int i = 0;i<count - 2;i++) {
			float t0 = T[i];
			float t1 = T[i + 1];
			MatrixUtils.val(t.data, t0);
			t.hostToDevice();
			Tensor z = heun_step(dit, y0, t, context, null_context, cos, sin, eps, eps2, t0, t1, cfg_scale);
			dit.tensorOP.copyGPU(z, y0);
		}
		//last step euler
        //z = self._euler_step(z, timesteps[-2], timesteps[-1], labels)
		float t0 = T[count-2];
		float t1 = T[count-1];
		MatrixUtils.val(t.data, t0);
		out = euler_step(dit, y0, t, context, null_context, cos, sin, eps, t0, t1, cfg_scale);
		return out;
	}
	
	public Tensor euler_step(OmegaDiT_Self_Flow dit, Tensor z, Tensor t, Tensor context, Tensor null_context, Tensor cos, Tensor sin, Tensor eps, float t0, float t1, float cfg_scale) {
		float t_ = t1 - t0;
		Tensor v_pred = dit.forward_with_path_drop_cfg(this, z, t, context, null_context, cos, sin, eps, cfg_scale);
		dit.tensorOP.mul(v_pred, t_, v_pred);
		dit.tensorOP.add(z, v_pred, v_pred);
		return v_pred;
	}
	
	public Tensor heun_step(OmegaDiT_Self_Flow dit, Tensor z, Tensor t, Tensor context, Tensor null_context, Tensor cos, Tensor sin, Tensor eps, Tensor eps2, float t0, float t1, float cfg_scale) {
		Tensor v_pred_t = dit.forward_with_path_drop_cfg(this, z, t, context, null_context, cos, sin, eps, cfg_scale);
		
		if(tmp == null) {
			tmp = Tensor.createGPUTensor(tmp, z.shape(), true);
		}
		float t_ = t1 - t0;
		
		//z_next_euler = z + (t_next - t) * v_pred_t
		Tensor z_next_euler = tmp;
		dit.tensorOP.mul(v_pred_t, t_, z_next_euler);
		dit.tensorOP.add(z, z_next_euler, z_next_euler);
		
		//set t_next
		MatrixUtils.val(t.data, t1);
		t.hostToDevice();
		Tensor v_pred_t_next = dit.forward_with_path_drop_cfg(this, z_next_euler, t, context, null_context, cos, sin, eps2, cfg_scale);
		
		//v_pred = 0.5 * (v_pred_t + v_pred_t_next)
		dit.tensorOP.add(v_pred_t, v_pred_t_next, v_pred_t_next);
		dit.tensorOP.mul(v_pred_t_next, 0.5f, v_pred_t_next);
		Tensor z_next = v_pred_t_next;
		//z_next = z + (t_next - t) * v_pred
		dit.tensorOP.mul(v_pred_t_next, t_, z_next);
		dit.tensorOP.add(z, z_next, z_next);
		
		return z_next;
	}
	
	public Tensor euler_step(OmegaDiT dit, Tensor z, Tensor t, Tensor context, Tensor null_context, Tensor cos, Tensor sin, Tensor eps, float t0, float t1, float cfg_scale) {
		float t_ = t1 - t0;
		Tensor v_pred = dit.forward_with_path_drop_cfg(this, z, t, context, null_context, cos, sin, eps, cfg_scale);
		dit.tensorOP.mul(v_pred, t_, v_pred);
		dit.tensorOP.add(z, v_pred, v_pred);
		return v_pred;
	}
	
	public Tensor heun_step(OmegaDiT dit, Tensor z, Tensor t, Tensor context, Tensor null_context, Tensor cos, Tensor sin, Tensor eps, Tensor eps2, float t0, float t1, float cfg_scale) {
		Tensor v_pred_t = dit.forward_with_path_drop_cfg(this, z, t, context, null_context, cos, sin, eps, cfg_scale);
		
		if(tmp == null) {
			tmp = Tensor.createGPUTensor(tmp, z.shape(), true);
		}
		float t_ = t1 - t0;
		
		//z_next_euler = z + (t_next - t) * v_pred_t
		Tensor z_next_euler = tmp;
		dit.tensorOP.mul(v_pred_t, t_, z_next_euler);
		dit.tensorOP.add(z, z_next_euler, z_next_euler);
		
		//set t_next
		MatrixUtils.val(t.data, t1);
		t.hostToDevice();
		Tensor v_pred_t_next = dit.forward_with_path_drop_cfg(this, z_next_euler, t, context, null_context, cos, sin, eps2, cfg_scale);
		
		//v_pred = 0.5 * (v_pred_t + v_pred_t_next)
		dit.tensorOP.add(v_pred_t, v_pred_t_next, v_pred_t_next);
		dit.tensorOP.mul(v_pred_t_next, 0.5f, v_pred_t_next);
		Tensor z_next = v_pred_t_next;
		//z_next = z + (t_next - t) * v_pred
		dit.tensorOP.mul(v_pred_t_next, t_, z_next);
		dit.tensorOP.add(z, z_next, z_next);
		
		return z_next;
	}
	
	public Tensor euler_step(OmegaDiT2 dit, Tensor z, Tensor t, Tensor context, Tensor null_context, Tensor cos, Tensor sin, Tensor eps, float t0, float t1, float cfg_scale) {
		float t_ = t1 - t0;
		Tensor v_pred = dit.forward_with_path_drop_cfg(this, z, t, context, null_context, cos, sin, eps, cfg_scale);
		dit.tensorOP.mul(v_pred, t_, v_pred);
		dit.tensorOP.add(z, v_pred, v_pred);
		return v_pred;
	}
	
	public Tensor heun_step(OmegaDiT2 dit, Tensor z, Tensor t, Tensor context, Tensor null_context, Tensor cos, Tensor sin, Tensor eps, Tensor eps2, float t0, float t1, float cfg_scale) {
		Tensor v_pred_t = dit.forward_with_path_drop_cfg(this, z, t, context, null_context, cos, sin, eps, cfg_scale);
		
		if(tmp == null) {
			tmp = Tensor.createGPUTensor(tmp, z.shape(), true);
		}
		float t_ = t1 - t0;
		
		//z_next_euler = z + (t_next - t) * v_pred_t
		Tensor z_next_euler = tmp;
		dit.tensorOP.mul(v_pred_t, t_, z_next_euler);
		dit.tensorOP.add(z, z_next_euler, z_next_euler);
		
		//set t_next
		MatrixUtils.val(t.data, t1);
		t.hostToDevice();
		Tensor v_pred_t_next = dit.forward_with_path_drop_cfg(this, z_next_euler, t, context, null_context, cos, sin, eps2, cfg_scale);
		
		//v_pred = 0.5 * (v_pred_t + v_pred_t_next)
		dit.tensorOP.add(v_pred_t, v_pred_t_next, v_pred_t_next);
		dit.tensorOP.mul(v_pred_t_next, 0.5f, v_pred_t_next);
		Tensor z_next = v_pred_t_next;
		//z_next = z + (t_next - t) * v_pred
		dit.tensorOP.mul(v_pred_t_next, t_, z_next);
		dit.tensorOP.add(z, z_next, z_next);
		
		return z_next;
	}
	
	public Tensor forward_with_path_drop_cfg(OmegaDiTFullLabel dit, Tensor y0, Tensor t, Tensor clip, Tensor null_clip, Tensor t5, Tensor null_t5, Tensor cos, Tensor sin, Tensor y1, Tensor eps, float cfg_scale) {
		ininT(0, 1, count);
		int j = 1;
		Tensor out = null;
		Tensor f0 = null;
		for(int i = 0;i<count - 1;i++) {
			float t0 = T[i];
			float t1 = T[i + 1];
			float dt = t1 - t0;
			MatrixUtils.val(t.data, t0);
			t.hostToDevice();
			f0 = dit.forward_with_path_drop_cfg(y0, t, clip, null_clip, t5, null_t5, cos, sin, eps, cfg_scale);
			dit.tensorOP.mul(f0, dt, f0);
			dit.tensorOP.add(y0, f0, y1);
			float tj = T[j];
			if(j < T.length && t1 >= tj) {
				out = linear_interp(dit.tensorOP, t0, t1, y0, y1, tj);
				j++;
			}
			dit.tensorOP.copyGPU(y1, y0);
		}
		return out;
	}
	
	public Tensor forward_with_path_drop_cfg(FluxDiT_SPRINT3 dit, Tensor y0, Tensor t, Tensor context, Tensor null_context, Tensor cos, Tensor sin, Tensor y1, Tensor eps, float cfg_scale) {
		ininT(0, 1, count);
		int j = 1;
		Tensor out = null;
		Tensor f0 = null;
		for(int i = 0;i<count - 1;i++) {
			float t0 = T[i];
			float t1 = T[i + 1];
			float dt = t1 - t0;
			MatrixUtils.val(t.data, t0);
			t.hostToDevice();
			f0 = dit.forward_with_path_drop_cfg(y0, t, context, null_context, cos, sin, eps, cfg_scale);
			dit.tensorOP.mul(f0, dt, f0);
			dit.tensorOP.add(y0, f0, y1);
			float tj = T[j];
			if(j < T.length && t1 >= tj) {
				out = linear_interp(dit.tensorOP, t0, t1, y0, y1, tj);
				j++;
			}
			dit.tensorOP.copyGPU(y1, y0);
		}
		return out;
	}
	
	public Tensor forward_with_path_drop_cfg(OmegaVideo dit, Tensor y0, Tensor t, Tensor context, Tensor null_context, Tensor[] cos, Tensor[] sin, Tensor y1, Tensor eps, float cfg_scale) {
		ininT(0, 1, count);
		int j = 1;
		Tensor out = null;
		Tensor f0 = null;
		for(int i = 0;i<count - 1;i++) {
			float t0 = T[i];
			float t1 = T[i + 1];
			float dt = t1 - t0;
			MatrixUtils.val(t.data, t0);
			t.hostToDevice();
			f0 = dit.forward_with_path_drop_cfg(y0, t, context, null_context, cos, sin, eps, cfg_scale);
			dit.tensorOP.mul(f0, dt, f0);
			dit.tensorOP.add(y0, f0, y1);
			float tj = T[j];
			if(j < T.length && t1 >= tj) {
				out = linear_interp(dit.tensorOP, t0, t1, y0, y1, tj);
				j++;
			}
			dit.tensorOP.copyGPU(y1, y0);
		}
		return out;
	}
	
	public Tensor forward_with_path_drop_cfg(OmegaVideo2 dit, Tensor y0, Tensor t, Tensor context, Tensor null_context, Tensor[] cos, Tensor[] sin, Tensor y1, Tensor eps, float cfg_scale) {
		ininT(0, 1, count);
		int j = 1;
		Tensor out = null;
		Tensor f0 = null;
		for(int i = 0;i<count - 1;i++) {
			float t0 = T[i];
			float t1 = T[i + 1];
			float dt = t1 - t0;
			MatrixUtils.val(t.data, t0);
			t.hostToDevice();
			f0 = dit.forward_with_path_drop_cfg(y0, t, context, null_context, cos, sin, eps, cfg_scale);
			dit.tensorOP.mul(f0, dt, f0);
			dit.tensorOP.add(y0, f0, y1);
			float tj = T[j];
			if(j < T.length && t1 >= tj) {
				out = linear_interp(dit.tensorOP, t0, t1, y0, y1, tj);
				j++;
			}
			dit.tensorOP.copyGPU(y1, y0);
		}
		return out;
	}
	
	public Tensor forward_with_path_drop_cfg_heun_step(OmegaVideo2 dit, Tensor y0, Tensor t, Tensor context, Tensor null_context, Tensor[] cos, Tensor[] sin, Tensor eps, Tensor eps2, float cfg_scale) {
		ininT(0, 1, count);
		Tensor out = null;
		for(int i = 0;i<count - 2;i++) {
			float t0 = T[i];
			float t1 = T[i + 1];
			MatrixUtils.val(t.data, t0);
			t.hostToDevice();
			Tensor z = heun_step(dit, y0, t, context, null_context, cos, sin, eps, eps2, t0, t1, cfg_scale);
			dit.tensorOP.copyGPU(z, y0);
		}
		//last step euler
        //z = self._euler_step(z, timesteps[-2], timesteps[-1], labels)
		float t0 = T[count-2];
		float t1 = T[count-1];
		MatrixUtils.val(t.data, t0);
		out = euler_step(dit, y0, t, context, null_context, cos, sin, eps, t0, t1, cfg_scale);
		return out;
	}
	
	public Tensor heun_step(OmegaVideo2 dit, Tensor z, Tensor t, Tensor context, Tensor null_context, Tensor[] cos, Tensor[] sin, Tensor eps, Tensor eps2, float t0, float t1, float cfg_scale) {
		//Tensor input, Tensor t, Tensor context, Tensor null_context, Tensor[] cos, Tensor[] sin, Tensor eps, float cfg_scale
		Tensor v_pred_t = dit.forward_with_path_drop_cfg(z, t, context, null_context, cos, sin, eps, cfg_scale);
		
		if(tmp == null) {
			tmp = Tensor.createGPUTensor(tmp, z.shape(), true);
		}
		float t_ = t1 - t0;
		
		//z_next_euler = z + (t_next - t) * v_pred_t
		Tensor z_next_euler = tmp;
		dit.tensorOP.mul(v_pred_t, t_, z_next_euler);
		dit.tensorOP.add(z, z_next_euler, z_next_euler);
		
		//set t_next
		MatrixUtils.val(t.data, t1);
		t.hostToDevice();
		Tensor v_pred_t_next = dit.forward_with_path_drop_cfg(z_next_euler, t, context, null_context, cos, sin, eps2, cfg_scale);
		
		//v_pred = 0.5 * (v_pred_t + v_pred_t_next)
		dit.tensorOP.add(v_pred_t, v_pred_t_next, v_pred_t_next);
		dit.tensorOP.mul(v_pred_t_next, 0.5f, v_pred_t_next);
		Tensor z_next = v_pred_t_next;
		//z_next = z + (t_next - t) * v_pred
		dit.tensorOP.mul(v_pred_t_next, t_, z_next);
		dit.tensorOP.add(z, z_next, z_next);
		
		return z_next;
	}
	
	public Tensor euler_step(OmegaVideo2 dit, Tensor z, Tensor t, Tensor context, Tensor null_context, Tensor[] cos, Tensor[] sin, Tensor eps, float t0, float t1, float cfg_scale) {
		float t_ = t1 - t0;
		Tensor v_pred = dit.forward_with_path_drop_cfg(z, t, context, null_context, cos, sin, eps, cfg_scale);
		dit.tensorOP.mul(v_pred, t_, v_pred);
		dit.tensorOP.add(z, v_pred, v_pred);
		return v_pred;
	}
	
	public Tensor forward_with_path_drop_cfg(OmegaVideoI2V dit, int[] shape, Tensor y0, Tensor imgs, Tensor t, Tensor[] cos, Tensor[] sin, Tensor y1, Tensor eps, float cfg_scale) {
		ininT(0, 1, count);
		int j = 1;
		Tensor out = null;
		Tensor f0 = null;
//		System.err.println(JsonUtils.toJson(new int[] {shape[0] * shape[1], shape[2], shape[3], shape[4]}));
        dit.tensorOP.getByChannel_back(y0, imgs, new int[] {shape[0] * shape[1], shape[2], shape[3], shape[4]}, 0, 1);

		for(int i = 0;i<count - 1;i++) {
			float t0 = T[i];
			float t1 = T[i + 1];
			float dt = t1 - t0;
			MatrixUtils.val(t.data, t0);
			t.hostToDevice();
			f0 = dit.forward_with_path_drop_cfg(y0, t, cos, sin, eps, cfg_scale);
			dit.tensorOP.mul(f0, dt, f0);
			dit.tensorOP.add(y0, f0, y1);
			float tj = T[j];
			if(j < T.length && t1 >= tj) {
				out = linear_interp(dit.tensorOP, t0, t1, y0, y1, tj);
				j++;
			}
			dit.tensorOP.copyGPU(y1, y0);
			dit.tensorOP.getByChannel_back(y0, imgs, new int[] {shape[0] * shape[1], shape[2], shape[3], shape[4]}, 0, 1);
		}
		dit.tensorOP.getByChannel_back(out, imgs, new int[] {shape[0] * shape[1], shape[2], shape[3], shape[4]}, 0, 1);
		return out;
	}
	
	public Tensor forward_with_path_drop_cfg(OmegaVideoI2V2 dit, int[] shape, Tensor y0, Tensor imgs, Tensor t, Tensor[] cos, Tensor[] sin, Tensor y1, Tensor eps, float cfg_scale) {
		ininT(0, 1, count);
		int j = 1;
		Tensor out = null;
		Tensor f0 = null;
		for(int i = 0;i<count - 1;i++) {
			float t0 = T[i];
			float t1 = T[i + 1];
			float dt = t1 - t0;
			MatrixUtils.val(t.data, t0);
			t.hostToDevice();
			f0 = dit.forward_with_path_drop_cfg(y0, imgs, t, cos, sin, eps, cfg_scale);
			dit.tensorOP.mul(f0, dt, f0);
			dit.tensorOP.add(y0, f0, y1);
			float tj = T[j];
			if(j < T.length && t1 >= tj) {
				out = linear_interp(dit.tensorOP, t0, t1, y0, y1, tj);
				j++;
			}
			dit.tensorOP.copyGPU(y1, y0);
		}
		return out;
	}
	
	public Tensor forward_with_cfg(FluxDiT_SPRINT dit, Tensor y0, Tensor t, Tensor context, Tensor cos, Tensor sin, Tensor y1, Tensor eps, float cfg_scale) {
		ininT(0, 1, count);
		int j = 1;
		Tensor out = null;
		Tensor f0 = null;
		for(int i = 0;i<count - 1;i++) {
			float t0 = T[i];
			float t1 = T[i + 1];
			float dt = t1 - t0;
			MatrixUtils.val(t.data, t0);
			t.hostToDevice();
			f0 = dit.forward_with_cfg(y0, t, context, cos, sin, eps, cfg_scale);
//			f0.showDM("f0");
			dit.tensorOP.mul(f0, dt, f0);
			
			dit.tensorOP.add(y0, f0, y1);
			float tj = T[j];
			if(j < T.length && t1 >= tj) {
				out = linear_interp(dit.tensorOP, t0, t1, y0, y1, tj);
				j++;
			}
			dit.tensorOP.copyGPU(y1, y0);

		}
		return out;
	}
	
	public Tensor forward_with_cfg(FluxDiT2 dit, Tensor y0, Tensor t, Tensor context, Tensor cos, Tensor sin, Tensor y1, Tensor eps, float cfg_scale) {
		ininT(0, 1, count);
		int j = 1;
		Tensor out = null;
		Tensor f0 = null;
		for(int i = 0;i<count - 1;i++) {
			float t0 = T[i];
			float t1 = T[i + 1];
			float dt = t1 - t0;
			MatrixUtils.val(t.data, t0);
			t.hostToDevice();
			f0 = dit.forward_with_cfg(y0, t, context, cos, sin, eps, cfg_scale, 3);
//			f0.showDM("f0");
			dit.tensorOP.mul(f0, dt, f0);
			
			dit.tensorOP.add(y0, f0, y1);
			float tj = T[j];
			if(j < T.length && t1 >= tj) {
				out = linear_interp(dit.tensorOP, t0, t1, y0, y1, tj);
				j++;
			}
			dit.tensorOP.copyGPU(y1, y0);

		}
		return out;
	}
	
	public Tensor forward_with_cfg(FluxDiT3 dit, Tensor y0, Tensor t, Tensor context, Tensor cos, Tensor sin, Tensor y1, Tensor eps, float cfg_scale) {
		ininT(0, 1, count);
		int j = 1;
		Tensor out = null;
		Tensor f0 = null;
		for(int i = 0;i<count - 1;i++) {
			float t0 = T[i];
			float t1 = T[i + 1];
			float dt = t1 - t0;
			MatrixUtils.val(t.data, t0);
			t.hostToDevice();
			f0 = dit.forward_with_cfg(y0, t, context, cos, sin, eps, cfg_scale, 3);
//			f0.showDM("f0");
			dit.tensorOP.mul(f0, dt, f0);
			
			dit.tensorOP.add(y0, f0, y1);
			float tj = T[j];
			if(j < T.length && t1 >= tj) {
				out = linear_interp(dit.tensorOP, t0, t1, y0, y1, tj);
				j++;
			}
			dit.tensorOP.copyGPU(y1, y0);

		}
		return out;
	}
	
	public Tensor forward_with_cfg(SanaDiT dit, Tensor y0, Tensor t, Tensor context, Tensor y1, Tensor eps, float cfg_scale) {
		ininT(0, 1, count);
		int j = 1;
		Tensor out = null;
		Tensor f0 = null;
		for(int i = 0;i<count - 1;i++) {
			float t0 = T[i];
			float t1 = T[i + 1];
			float dt = t1 - t0;
			MatrixUtils.val(t.data, t0);
			t.hostToDevice();
			f0 = dit.forward_with_cfg(y0, t, context, eps, cfg_scale);
//			f0.showDM("f0");
			dit.tensorOP.mul(f0, dt, f0);
			
			dit.tensorOP.add(y0, f0, y1);
			float tj = T[j];
			if(j < T.length && t1 >= tj) {
				out = linear_interp(dit.tensorOP, t0, t1, y0, y1, tj);
				j++;
			}
			dit.tensorOP.copyGPU(y1, y0);

		}
		return out;
	}
	
	public Tensor forward_with_cfg(MMJiT jit, Tensor x, Tensor t, Tensor context, Tensor null_context, Tensor cos1d, Tensor sin1d, Tensor cos2d, Tensor sin2d, Tensor eps, float cfg_scale) {
		ininT(0, 1, count+1);
		Tensor v = null;
		for(int i = 0;i<count;i++) {
			float t0 = T[i];
			float t1 = T[i + 1];
			float dt = t1 - t0;
			MatrixUtils.val(t.data, t0);
			t.hostToDevice();
			v = jit.forward_with_cfg(this, x, t, context, null_context, cos1d, sin1d, cos2d, sin2d, eps, cfg_scale);
			jit.tensorOP.mul(v, dt, v);
			jit.tensorOP.add(x, v, x);
		}
		return x;
	}
	
	public Tensor forward_with_cfg(MMJiT_REPA jit, Tensor x, Tensor t, Tensor context, Tensor null_context, Tensor cos1d, Tensor sin1d, Tensor cos2d, Tensor sin2d, Tensor eps, float cfg_scale) {
		ininT(0, 1, count+1);
		Tensor v = null;
		for(int i = 0;i<count;i++) {
			float t0 = T[i];
			float t1 = T[i + 1];
			float dt = t1 - t0;
			MatrixUtils.val(t.data, t0);
			t.hostToDevice();
			v = jit.forward_with_cfg(this, x, t, context, null_context, cos1d, sin1d, cos2d, sin2d, eps, cfg_scale);
			jit.tensorOP.mul(v, dt, v);
			jit.tensorOP.add(x, v, x);
		}
		return x;
	}
	
	public Tensor forward_with_path_drop_cfg(MMJiT_Sprint dit, Tensor y0, Tensor t, Tensor context, Tensor null_context, Tensor cos1d, Tensor sin1d, Tensor cos2d, Tensor sin2d, Tensor y1, Tensor eps, float cfg_scale) {
		ininT(0, 1, count);
		int j = 1;
		Tensor out = null;
		Tensor f0 = null;
		for(int i = 0;i<count - 1;i++) {
			float t0 = T[i];
			float t1 = T[i + 1];
			float dt = t1 - t0;
			MatrixUtils.val(t.data, t0);
			t.hostToDevice();
			f0 = dit.forward_with_path_drop_cfg(this, y0, t, context, null_context, cos1d, sin1d, cos2d, sin2d, eps, cfg_scale);
			dit.tensorOP.mul(f0, dt, f0);
			dit.tensorOP.add(y0, f0, y1);
			float tj = T[j];
			if(j < T.length && t1 >= tj) {
				out = linear_interp(dit.tensorOP, t0, t1, y0, y1, tj);
				j++;
			}
			dit.tensorOP.copyGPU(y1, y0);
		}
		return out;
	}
	
	public Tensor forward_with_path_drop_cfg(JiT_Sprint2 dit, Tensor y0, Tensor t, Tensor context, Tensor null_context, Tensor cos, Tensor sin, Tensor y1, Tensor eps, float cfg_scale) {
		ininT(0, 1, count);
		int j = 1;
		Tensor out = null;
		Tensor f0 = null;
		for(int i = 0;i<count - 1;i++) {
			float t0 = T[i];
			float t1 = T[i + 1];
			float dt = t1 - t0;
			MatrixUtils.val(t.data, t0);
			t.hostToDevice();
			f0 = dit.forward_with_path_drop_cfg(this, y0, t, context, null_context, cos, sin, eps, cfg_scale);
			dit.tensorOP.mul(f0, dt, f0);
			dit.tensorOP.add(y0, f0, y1);
			float tj = T[j];
			if(j < T.length && t1 >= tj) {
				out = linear_interp(dit.tensorOP, t0, t1, y0, y1, tj);
				j++;
			}
			dit.tensorOP.copyGPU(y1, y0);
		}
		return out;
	}
	
	public Tensor forward_with_path_drop_cfg(JiT_Sprint dit, Tensor y0, Tensor t, Tensor context, Tensor null_context, Tensor cos1d, Tensor sin1d, Tensor cos2d, Tensor sin2d, Tensor y1, Tensor eps, float cfg_scale) {
		ininT(0, 1, count);
		int j = 1;
		Tensor out = null;
		Tensor f0 = null;
		for(int i = 0;i<count - 1;i++) {
			float t0 = T[i];
			float t1 = T[i + 1];
			float dt = t1 - t0;
			MatrixUtils.val(t.data, t0);
			t.hostToDevice();
			f0 = dit.forward_with_path_drop_cfg(this, y0, t, context, null_context, cos1d, sin1d, cos2d, sin2d, eps, cfg_scale);
			dit.tensorOP.mul(f0, dt, f0);
			dit.tensorOP.add(y0, f0, y1);
			float tj = T[j];
			if(j < T.length && t1 >= tj) {
				out = linear_interp(dit.tensorOP, t0, t1, y0, y1, tj);
				j++;
			}
			dit.tensorOP.copyGPU(y1, y0);
		}
		return out;
	}
	
	public Tensor forward_with_cfg(JiT jit, Tensor noise, Tensor context, Tensor cos, Tensor sin, float cfg_scale) {
		
		if(t_input == null || t_input.number != noise.number) {
			t_input = new Tensor(noise.number * 2, 1, 1, 1, true);
			t_next_input = new Tensor(noise.number * 2, 1, 1, 1, true);
			z_next_euler = Tensor.createGPUTensor(z_next_euler, noise.number, noise.channel, noise.height, noise.width, true);
			z_next = Tensor.createGPUTensor(z_next, noise.number, noise.channel, noise.height, noise.width, true);
		}
		
		ininT(0, 1, count + 1);
		Tensor x_next = null;
		for(int i = 0;i<count - 1;i++) {
			float t_ = T[i];
			float t_next_ = T[i + 1];
			MatrixUtils.val(t_input.data, t_);
			MatrixUtils.val(t_next_input.data, t_next_);
			t_input.hostToDevice();
			t_next_input.hostToDevice();
			x_next = heun_step(jit, noise, t_input, t_next_input, t_, t_next_, context, cos, sin, z_next_euler, z_next, cfg_scale);
			jit.tensorOP.copyGPU(x_next, noise);
		}
		
		float t_ = T[count - 2];
		float t_next_ = T[count - 1];
		MatrixUtils.val(t_input.data, t_);
		t_input.hostToDevice();
		x_next = euler_step(jit, noise, t_input, t_, t_next_, context, cos, sin, z_next, cfg_scale);
		
		return x_next;
	}
	
	public Tensor forward_with_cfg(JiT_REPA jit, Tensor noise, Tensor context, Tensor cos, Tensor sin, float cfg_scale) {
		
		if(t_input == null || t_input.number != noise.number) {
			t_input = new Tensor(noise.number * 2, 1, 1, 1, true);
			t_next_input = new Tensor(noise.number * 2, 1, 1, 1, true);
			z_next_euler = Tensor.createGPUTensor(z_next_euler, noise.number, noise.channel, noise.height, noise.width, true);
			z_next = Tensor.createGPUTensor(z_next, noise.number, noise.channel, noise.height, noise.width, true);
		}
		
		ininT(0, 1, count + 1);
		Tensor x_next = null;
		for(int i = 0;i<count - 1;i++) {
			float t_ = T[i];
			float t_next_ = T[i + 1];
			MatrixUtils.val(t_input.data, t_);
			MatrixUtils.val(t_next_input.data, t_next_);
			t_input.hostToDevice();
			t_next_input.hostToDevice();
			x_next = heun_step(jit, noise, t_input, t_next_input, t_, t_next_, context, cos, sin, z_next_euler, z_next, cfg_scale);
			jit.tensorOP.copyGPU(x_next, noise);
		}
		
		float t_ = T[count - 2];
		float t_next_ = T[count - 1];
		MatrixUtils.val(t_input.data, t_);
		t_input.hostToDevice();
		x_next = euler_step(jit, noise, t_input, t_, t_next_, context, cos, sin, z_next, cfg_scale);
		
		return x_next;
	}
	
	public Tensor forward_with_cfg(Tensor noise, float cfg_scale) {
		
		if(t_input == null || t_input.number != noise.number) {
			t_input = new Tensor(noise.number * 2, 1, 1, 1, true);
			t_next_input = new Tensor(noise.number * 2, 1, 1, 1, true);
			z_next_euler = Tensor.createGPUTensor(z_next_euler, noise.number, noise.channel, noise.height, noise.width, true);
			z_next = Tensor.createGPUTensor(z_next, noise.number, noise.channel, noise.height, noise.width, true);
		}
		
		ininT(0, 1, count + 1);
		Tensor x_next = null;
		for(int i = 0;i<count - 1;i++) {
			float t_ = T[i];
			float t_next_ = T[i + 1];
			MatrixUtils.val(t_input.data, t_);
			MatrixUtils.val(t_next_input.data, t_next_);
			t_input.hostToDevice();
			t_next_input.hostToDevice();
			x_next = heun_step(noise, t_input, t_next_input, t_, t_next_, z_next_euler, z_next, cfg_scale);

			op.copyGPU(x_next, noise);
		}
		
		float t_ = T[count - 2];
		float t_next_ = T[count - 1];
		MatrixUtils.val(t_input.data, t_);
		t_input.hostToDevice();
		x_next = euler_step(noise, t_input, t_, t_next_, z_next, cfg_scale);
		
		return x_next;
	}
	
	public Tensor forward_with_path_drop_cfg_heun_step_v(OmegaDiT dit, Tensor y0, Tensor t, Tensor context, Tensor null_context, Tensor cos, Tensor sin, Tensor eps, Tensor eps2, float cfg_scale) {
		ininT(0, 1, count);
		Tensor out = null;
		for(int i = 0;i<count - 2;i++) {
			float t0 = T[i];
			float t1 = T[i + 1];
			MatrixUtils.val(t.data, t0);
			t.hostToDevice();
			Tensor z = heun_step_v(dit, y0, t, context, null_context, cos, sin, eps, eps2, t0, t1, cfg_scale);
			dit.tensorOP.copyGPU(z, y0);
		}
		//last step euler
        //z = self._euler_step(z, timesteps[-2], timesteps[-1], labels)
		float t0 = T[count-2];
		float t1 = T[count-1];
		MatrixUtils.val(t.data, t0);
		out = euler_step_v(dit, y0, t, context, null_context, cos, sin, eps, t0, t1, cfg_scale);
		return out;
	}

	public Tensor forward_with_path_drop_cfg_heun_step_v(OmegaDiT_DINO_FORCING dit,
			Tensor y0, Tensor t, Tensor context, Tensor null_context,
			Tensor condDinoCondition, Tensor nullDinoCondition,
			Tensor cos, Tensor sin, Tensor eps, Tensor eps2, float cfg_scale) {
		ininT(0, 1, count);
		condDinoCondition.clearGPU();
		nullDinoCondition.clearGPU();

		for (int i = 0; i < count - 2; i++) {
			float t0 = T[i];
			float t1 = T[i + 1];
			MatrixUtils.val(t.data, t0);
			t.hostToDevice();
			Tensor z = heun_step_v(dit, y0, t, context, null_context,
					condDinoCondition, nullDinoCondition, cos, sin,
					eps, eps2, t0, t1, cfg_scale);
			dit.tensorOP.copyGPU(z, y0);
		}

		// The final interval uses Euler, matching the existing OmegaDiT sampler.
		float t0 = T[count - 2];
		float t1 = T[count - 1];
		MatrixUtils.val(t.data, t0);
		t.hostToDevice();
		return euler_step_v(dit, y0, t, context, null_context,
				condDinoCondition, nullDinoCondition, cos, sin,
				eps, t0, t1, cfg_scale);
	}
	
	public Tensor forward_with_path_drop_cfg_heun_step_v(OmegaDiT_T5 dit, Tensor y0, Tensor t, Tensor context, Tensor null_context, Tensor mask, Tensor nullMask, Tensor cos1d, Tensor sin1d, Tensor cos2d, Tensor sin2d, Tensor eps, Tensor eps2, float cfg_scale) {
		ininT(0, 1, count);
		Tensor out = null;
		for(int i = 0;i<count - 2;i++) {
			float t0 = T[i];
			float t1 = T[i + 1];
			MatrixUtils.val(t.data, t0);
			t.hostToDevice();
			Tensor z = heun_step_v(dit, y0, t, context, null_context, mask, nullMask, cos1d, sin1d, cos2d, sin2d, eps, eps2, t0, t1, cfg_scale);
			dit.tensorOP.copyGPU(z, y0);
		}
		//last step euler
        //z = self._euler_step(z, timesteps[-2], timesteps[-1], labels)
		float t0 = T[count-2];
		float t1 = T[count-1];
		MatrixUtils.val(t.data, t0);
		out = euler_step_v(dit, y0, t, context, null_context, mask, nullMask, cos1d, sin1d, cos2d, sin2d, eps, t0, t1, cfg_scale);
		return out;
	}
	
	public Tensor forward_with_path_drop_cfg_heun_step_v(OmegaDiT_T5_VAE_REPA dit, Tensor y0, Tensor t, Tensor context, Tensor null_context, Tensor mask, Tensor nullMask, Tensor cos1d, Tensor sin1d, Tensor cos2d, Tensor sin2d, Tensor eps, Tensor eps2, float cfg_scale) {
		ininT(0, 1, count);
		Tensor out = null;
		for(int i = 0;i<count - 2;i++) {
			float t0 = T[i];
			float t1 = T[i + 1];
			MatrixUtils.val(t.data, t0);
			t.hostToDevice();
			Tensor z = heun_step_v(dit, y0, t, context, null_context, mask, nullMask, cos1d, sin1d, cos2d, sin2d, eps, eps2, t0, t1, cfg_scale);
			dit.tensorOP.copyGPU(z, y0);
		}
		//last step euler
        //z = self._euler_step(z, timesteps[-2], timesteps[-1], labels)
		float t0 = T[count-2];
		float t1 = T[count-1];
		MatrixUtils.val(t.data, t0);
		out = euler_step_v(dit, y0, t, context, null_context, mask, nullMask, cos1d, sin1d, cos2d, sin2d, eps, t0, t1, cfg_scale);
		return out;
	}
	
	public Tensor heun_step_v(OmegaDiT dit, Tensor z, Tensor t, Tensor context, Tensor null_context, Tensor cos, Tensor sin, Tensor eps, Tensor eps2, float t0, float t1, float cfg_scale) {
		Tensor v_pred_t = dit.forward_with_path_drop_cfg(z, t, context, null_context, cos, sin, eps, cfg_scale);
		
		if(tmp == null) {
			tmp = Tensor.createGPUTensor(tmp, z.shape(), true);
		}
		float t_ = t1 - t0;
		
		//z_next_euler = z + (t_next - t) * v_pred_t
		Tensor z_next_euler = tmp;
		dit.tensorOP.mul(v_pred_t, t_, z_next_euler);
		dit.tensorOP.add(z, z_next_euler, z_next_euler);
		
		//set t_next
		MatrixUtils.val(t.data, t1);
		t.hostToDevice();
		Tensor v_pred_t_next = dit.forward_with_path_drop_cfg(z_next_euler, t, context, null_context, cos, sin, eps2, cfg_scale);
		
		//v_pred = 0.5 * (v_pred_t + v_pred_t_next)
		dit.tensorOP.add(v_pred_t, v_pred_t_next, v_pred_t_next);
		dit.tensorOP.mul(v_pred_t_next, 0.5f, v_pred_t_next);
		Tensor z_next = v_pred_t_next;
		//z_next = z + (t_next - t) * v_pred
		dit.tensorOP.mul(v_pred_t_next, t_, z_next);
		dit.tensorOP.add(z, z_next, z_next);
		
		return z_next;
	}

	public Tensor heun_step_v(OmegaDiT_DINO_FORCING dit, Tensor z, Tensor t,
			Tensor context, Tensor null_context,
			Tensor condDinoCondition, Tensor nullDinoCondition,
			Tensor cos, Tensor sin, Tensor eps, Tensor eps2,
			float t0, float t1, float cfg_scale) {
		Tensor vPredT = dit.forwardDinoForcingWithCfg(z, t, context, null_context,
				condDinoCondition, nullDinoCondition, cos, sin, eps, cfg_scale);

		if (tmp == null || tmp.dataLength != z.dataLength) {
			tmp = Tensor.createGPUTensor(tmp, z.shape(), true);
		}
		float dt = t1 - t0;

		Tensor zNextEuler = tmp;
		dit.tensorOP.mul(vPredT, dt, zNextEuler);
		dit.tensorOP.add(z, zNextEuler, zNextEuler);

		MatrixUtils.val(t.data, t1);
		t.hostToDevice();
		Tensor vPredTNext = dit.forwardDinoForcingWithCfg(zNextEuler, t, context,
				null_context, condDinoCondition, nullDinoCondition,
				cos, sin, eps2, cfg_scale);

		dit.tensorOP.add(vPredT, vPredTNext, vPredTNext);
		dit.tensorOP.mul(vPredTNext, 0.5f * dt, vPredTNext);
		dit.tensorOP.add(z, vPredTNext, vPredTNext);
		return vPredTNext;
	}
	
	public Tensor heun_step_v(OmegaDiT_T5 dit, Tensor z, Tensor t, Tensor context, Tensor null_context, Tensor mask, Tensor nullMask, Tensor cos1d, Tensor sin1d, Tensor cos2d, Tensor sin2d, Tensor eps, Tensor eps2, float t0, float t1, float cfg_scale) {
		Tensor v_pred_t = dit.forward_with_path_drop_cfg(z, t, context, null_context, mask, nullMask, cos1d, sin1d, cos2d, sin2d, eps, cfg_scale);
		
		if(tmp == null) {
			tmp = Tensor.createGPUTensor(tmp, z.shape(), true);
		}
		float t_ = t1 - t0;
		
		//z_next_euler = z + (t_next - t) * v_pred_t
		Tensor z_next_euler = tmp;
		dit.tensorOP.mul(v_pred_t, t_, z_next_euler);
		dit.tensorOP.add(z, z_next_euler, z_next_euler);
		
		//set t_next
		MatrixUtils.val(t.data, t1);
		t.hostToDevice();
		Tensor v_pred_t_next = dit.forward_with_path_drop_cfg(z_next_euler, t, context, null_context, mask, nullMask, cos1d, sin1d, cos2d, sin2d, eps2, cfg_scale);
		
		//v_pred = 0.5 * (v_pred_t + v_pred_t_next)
		dit.tensorOP.add(v_pred_t, v_pred_t_next, v_pred_t_next);
		dit.tensorOP.mul(v_pred_t_next, 0.5f, v_pred_t_next);
		Tensor z_next = v_pred_t_next;
		//z_next = z + (t_next - t) * v_pred
		dit.tensorOP.mul(v_pred_t_next, t_, z_next);
		dit.tensorOP.add(z, z_next, z_next);
		
		return z_next;
	}
	
	public Tensor heun_step_v(OmegaDiT_T5_VAE_REPA dit, Tensor z, Tensor t, Tensor context, Tensor null_context, Tensor mask, Tensor nullMask, Tensor cos1d, Tensor sin1d, Tensor cos2d, Tensor sin2d, Tensor eps, Tensor eps2, float t0, float t1, float cfg_scale) {
		Tensor v_pred_t = dit.forward_with_path_drop_cfg(z, t, context, null_context, mask, nullMask, cos1d, sin1d, cos2d, sin2d, eps, cfg_scale);
		
		if(tmp == null) {
			tmp = Tensor.createGPUTensor(tmp, z.shape(), true);
		}
		float t_ = t1 - t0;
		
		//z_next_euler = z + (t_next - t) * v_pred_t
		Tensor z_next_euler = tmp;
		dit.tensorOP.mul(v_pred_t, t_, z_next_euler);
		dit.tensorOP.add(z, z_next_euler, z_next_euler);
		
		//set t_next
		MatrixUtils.val(t.data, t1);
		t.hostToDevice();
		Tensor v_pred_t_next = dit.forward_with_path_drop_cfg(z_next_euler, t, context, null_context, mask, nullMask, cos1d, sin1d, cos2d, sin2d, eps2, cfg_scale);
		
		//v_pred = 0.5 * (v_pred_t + v_pred_t_next)
		dit.tensorOP.add(v_pred_t, v_pred_t_next, v_pred_t_next);
		dit.tensorOP.mul(v_pred_t_next, 0.5f, v_pred_t_next);
		Tensor z_next = v_pred_t_next;
		//z_next = z + (t_next - t) * v_pred
		dit.tensorOP.mul(v_pred_t_next, t_, z_next);
		dit.tensorOP.add(z, z_next, z_next);
		
		return z_next;
	}
	
	public Tensor euler_step_v(OmegaDiT dit, Tensor z, Tensor t, Tensor context, Tensor null_context, Tensor cos, Tensor sin, Tensor eps, float t0, float t1, float cfg_scale) {
		float t_ = t1 - t0;
		Tensor v_pred = dit.forward_with_path_drop_cfg(z, t, context, null_context, cos, sin, eps, cfg_scale);
		dit.tensorOP.mul(v_pred, t_, v_pred);
		dit.tensorOP.add(z, v_pred, v_pred);
		return v_pred;
	}

	public Tensor euler_step_v(OmegaDiT_DINO_FORCING dit, Tensor z, Tensor t,
			Tensor context, Tensor null_context,
			Tensor condDinoCondition, Tensor nullDinoCondition,
			Tensor cos, Tensor sin, Tensor eps,
			float t0, float t1, float cfg_scale) {
		float dt = t1 - t0;
		Tensor vPred = dit.forwardDinoForcingWithCfg(z, t, context, null_context,
				condDinoCondition, nullDinoCondition, cos, sin, eps, cfg_scale);
		dit.tensorOP.mul(vPred, dt, vPred);
		dit.tensorOP.add(z, vPred, vPred);
		return vPred;
	}
	
	public Tensor euler_step_v(OmegaDiT_T5 dit, Tensor z, Tensor t, Tensor context, Tensor null_context, Tensor mask, Tensor nullMask, Tensor cos1d, Tensor sin1d, Tensor cos2d, Tensor sin2d, Tensor eps, float t0, float t1, float cfg_scale) {
		float t_ = t1 - t0;
		Tensor v_pred = dit.forward_with_path_drop_cfg(z, t, context, null_context, mask, nullMask, cos1d, sin1d, cos2d, sin2d, eps, cfg_scale);
		dit.tensorOP.mul(v_pred, t_, v_pred);
		dit.tensorOP.add(z, v_pred, v_pred);
		return v_pred;
	}
	
	public Tensor euler_step_v(OmegaDiT_T5_VAE_REPA dit, Tensor z, Tensor t, Tensor context, Tensor null_context, Tensor mask, Tensor nullMask, Tensor cos1d, Tensor sin1d, Tensor cos2d, Tensor sin2d, Tensor eps, float t0, float t1, float cfg_scale) {
		float t_ = t1 - t0;
		Tensor v_pred = dit.forward_with_path_drop_cfg(z, t, context, null_context, mask, nullMask, cos1d, sin1d, cos2d, sin2d, eps, cfg_scale);
		dit.tensorOP.mul(v_pred, t_, v_pred);
		dit.tensorOP.add(z, v_pred, v_pred);
		return v_pred;
	}
	
	/**
	 * sample
	 * @param y0 is noise
	 */
	public Tensor sample(DiT_ORG dit,Tensor y0, Tensor t, Tensor context, Tensor cos, Tensor sin, Tensor y1) {
		ininT(0, 1, count);
		int j = 1;
		Tensor out = null;
		Tensor f0 = null;
		for(int i = 0;i<count - 1;i++) {
			float t0 = T[i];
			float t1 = T[i + 1];
			float dt = t1 - t0;
			MatrixUtils.val(t.data, t0);
			t.hostToDevice();
			f0 = dit.forward(y0, t, context, cos, sin);

			dit.tensorOP.mul(f0, dt, f0);
			
			dit.tensorOP.add(y0, f0, y1);
			
			float tj = T[j];
			if(j < T.length && t1 >= tj) {
				out = linear_interp(dit.tensorOP, t0, t1, y0, y1, tj);
				j++;
			}
			dit.tensorOP.copyGPU(y1, y0);
		}
		return out;
	}
	
	public Tensor linear_interp(TensorOP tensorOP,float t0, float t1, Tensor y0, Tensor y1, float t) {
		if(t == t0) {
			return y0;
		}
		if(t == t1) {
			return y1;
		}
		float slope = (t - t0) / (t1 - t0);
		if(tmp == null) {
			tmp = Tensor.createGPUTensor(tmp, y0.shape(), true);
		}
		tensorOP.sub(y1, y0, tmp);
		tensorOP.mul(tmp, slope, tmp);
		tensorOP.add(y0, tmp, tmp);
		return tmp;
	}
	
	public static void cos_f() {
		
		int N = 2;
		int C = 4;
		int H = 32;
		int W = 32;
		
		String inputPath = "D:\\models\\x.json";
	    Map<String, Object> datas = LagJsonReader.readJsonFileSmallWeight(inputPath);
	    Tensor input = new Tensor(N, C, H, W, true);
	    ModeLoaderlUtils.loadData(input, datas, "x");
		
	    String input2Path = "D:\\models\\x2.json";
	    Map<String, Object> datas2 = LagJsonReader.readJsonFileSmallWeight(input2Path);
	    Tensor input2 = new Tensor(N, C, H, W, true);
	    ModeLoaderlUtils.loadData(input2, datas2, "x2");
	    
	    Tensor loss = new Tensor(N, C, H, W, true);
	    
	    CNN nn = new CNN(null);
        nn.CUDNN = true;
        nn.number = N;
	    
	    ICPlan k = new ICPlan(nn.tensorOP);
	    
	    k.cosine_similarity_loss(input, input2, loss);
	    
	    loss.showDM();
	    
	    k.cosine_similarity_loss_back(input, input2, loss);
	    
	    loss.showDM();
	}
	
	public static void plan() {
		
		int N = 2;
		int C = 4;
		int H = 32;
		int W = 32;
		
		String inputPath = "D:\\models\\x.json";
	    Map<String, Object> datas = LagJsonReader.readJsonFileSmallWeight(inputPath);
	    Tensor input = new Tensor(N, C, H, W, true);
	    ModeLoaderlUtils.loadData(input, datas, "x");
		
	    String input2Path = "D:\\models\\noise.json";
	    Map<String, Object> datas2 = LagJsonReader.readJsonFileSmallWeight(input2Path);
	    Tensor noise = new Tensor(N, C, H, W, true);
	    ModeLoaderlUtils.loadData(noise, datas2, "noise");
	    
	    String tPath = "D:\\models\\t.json";
	    Map<String, Object> tdata = LagJsonReader.readJsonFileSmallWeight(tPath);
	    Tensor t = new Tensor(N, 1, 1, 1, true);
	    ModeLoaderlUtils.loadData(t, tdata, "t");
	    
	    CNN nn = new CNN(null);
        nn.CUDNN = true;
        nn.number = N;
	    
	    ICPlan k = new ICPlan(nn.tensorOP);
	    
	    Tensor xt = new Tensor(N, C, H, W, true);
	    Tensor ut = new Tensor(N, C, H, W, true);
	    
	    k.compute_xt(t, noise, input, xt);
	    
	    k.compute_ut(t, noise, input, ut);
	    t.showDM();
	    xt.showDM();
	    ut.showDM();
	}
	
	public void latend_norm(Tensor x,Tensor mean,Tensor std) {
		kernel.latend_norm(x, mean, std);
	}
	 
	public void latend_un_norm(Tensor x,Tensor mean,Tensor std) {
		kernel.latend_un_norm(x, mean, std);
	}
	
	public void latend_norm(Tensor x,Tensor mean,Tensor std, int thw) {
		kernel.latend3d_norm(x, mean, std, thw);
	}
	 
	public void latend_un_norm(Tensor x,Tensor mean,Tensor std, int thw) {
		kernel.latend3d_un_norm(x, mean, std, thw);
	}
	
	public static void main(String[] args) {
		
//		cos_f();
		
//		plan();
		
		int N = 2;
		int C = 3;
		int H = 16;
		int W = 16;
		
		Transformer tf = new Transformer();
		
		ICPlan icplan = new ICPlan(tf.tensorOP, 50, 0);
		
		String xPath = "D:\\models\\he_x.json";
	    Map<String, Object> xDatas = LagJsonReader.readJsonFileSmallWeight(xPath);
	    Tensor x = new Tensor(N, C, H, W, true);
	    ModeLoaderlUtils.loadData(x, xDatas, "x");
		
	    x.showDM("x");
	    
	    Tensor img = icplan.forward_with_cfg(x, C);

	    img.showDM("img");
	    
//		String xPath = "D:\\models\\cos_x.json";
//	    Map<String, Object> xDatas = LagJsonReader.readJsonFileSmallWeight(xPath);
//	    Tensor x = new Tensor(N, C, H, W, true);
//	    ModeLoaderlUtils.loadData(x, xDatas, "x");
//		
//		String utPath = "D:\\models\\cos_ut.json";
//	    Map<String, Object> utDatas = LagJsonReader.readJsonFileSmallWeight(utPath);
//	    Tensor ut = new Tensor(N, C, H, W, true);
//	    ModeLoaderlUtils.loadData(ut, utDatas, "ut");
//	    
//	    Tensor loss = new Tensor(N, 1, H, W, true);
//		
//	    Tensor dx = new Tensor(N, C, H, W, true);
//	    for(int i = 0;i<10;i++) {
//	    	icplan.cosine_similarity_loss_dim1(x, ut, loss);
//			loss.showDM("loss");
//			icplan.cosine_similarity_loss_back(x, ut, dx);
//			dx.showDM("dx");
//	    }
//		
//	    Tensor w12 = new Tensor(2, 1, 1, 8, true);
//	    Tensor w1 = new Tensor(2, 1, 1, 4, true);
//	    Tensor w2 = new Tensor(2, 1, 1, 4, true);
//	    
//	    RandomUtils.xavier_uniform(w12, 1, 4, 2 * 2);
//	    
//	    int[] shape = new int[] {2, 2, 1, 4};
//	    
//	    tf.tensorOP.getByChannel(w12, w1, shape, 0);
//	    tf.tensorOP.getByChannel(w12, w2, shape, 1);
////	    tf.tensorOP.cat_width_back(w12, w1, w2);
//	    
//	    w12.showDM("w12");
//	    w1.showDM("w1");
//	    w2.showDM("w2");
	}
	
	public void cosine_similarity_loss(Tensor x1,Tensor x2,Tensor loss) {
		if(norm1 == null || norm1.number != x1.number) {
			norm1 = Tensor.createGPUTensor(norm1, x1.number, 1, x1.height, x1.width, true);
			norm2 = Tensor.createGPUTensor(norm2, x1.number, 1, x1.height, x1.width, true);
		}
		op.normalizeKernel.l2norm1Dim2(x1, norm1);
//		norm1.showDM();
		op.normalizeKernel.l2norm1Dim2(x2, norm2);
//		x2.showDM();
		kernel.cosine_similarity_loss(x1, norm1, x2, norm2, loss);
//		loss.showDM();
	}
	
	public void cosine_similarity_loss_dim1(Tensor x1,Tensor x2,Tensor loss) {
		if(norm1 == null || norm1.number != x1.number) {
			norm1 = Tensor.createGPUTensor(norm1, x1.number, 1, x1.height, x1.width, true);
			norm2 = Tensor.createGPUTensor(norm2, x1.number, 1, x1.height, x1.width, true);
		}
		op.normalizeKernel.l2norm1Dim2(x1, norm1);
//		norm1.showDM();
		op.normalizeKernel.l2norm1Dim2(x2, norm2);
//		norm2.showDM();
		kernel.cosine_similarity_loss_dim1(x1, norm1, x2, norm2, loss);
//		loss.showDM();
	}
	
	public void cosine_similarity_loss_back(Tensor x1,Tensor x2,Tensor dx1) {
//		x1.showDM("x1");
		float delta = 1.0f / x1.number / x1.height / x1.width;
		kernel.cosine_similarity_loss_back1(delta, x1, norm1, x2, norm2, dx1);
//		dx1.showDM("dx1");
		kernel.cosine_similarity_loss_back2(delta, x1, norm1, x2, norm2, norm2);
//		norm2.showDM("dnorm1");
		op.normalizeKernel.l2norm1Dim2_back_plus(x1, norm2, dx1);
//		x2.showDM("dnorm1");
//		op.add(x2, dx1, dx1);
	}

	public void cosine_similarity(Tensor student,Tensor teacher,Tensor output) {
		cosine_similarity(student, teacher, output, 1e-8f);
	}

	public void cosine_similarity(Tensor student,Tensor teacher,Tensor output,float eps) {
		kernel.cosine_similarity(student, teacher, output, eps);
	}

	public void cosine_similarity(Tensor student,Tensor teacher,Tensor output,int dim) {
		cosine_similarity(student, teacher, output, dim, 1e-8f);
	}

	public void cosine_similarity(Tensor student,Tensor teacher,Tensor output,int dim,float eps) {
		kernel.cosine_similarity(student, teacher, output, dim, eps);
	}

	public void cosine_similarity_back(Tensor gradOut,Tensor student,Tensor teacher,Tensor dStudent) {
		cosine_similarity_back(gradOut, student, teacher, dStudent, 1e-8f);
	}

	public void cosine_similarity_back(Tensor gradOut,Tensor student,Tensor teacher,Tensor dStudent,float eps) {
		kernel.cosine_similarity_back(gradOut, student, teacher, dStudent, eps);
	}

	public void cosine_similarity_back(Tensor gradOut,Tensor student,Tensor teacher,Tensor dStudent,int dim) {
		cosine_similarity_back(gradOut, student, teacher, dStudent, dim, 1e-8f);
	}

	public void cosine_similarity_back(Tensor gradOut,Tensor student,Tensor teacher,Tensor dStudent,int dim,float eps) {
		kernel.cosine_similarity_back(gradOut, student, teacher, dStudent, dim, eps);
	}
	
	public void t(Tensor t) {
		RandomUtils.gaussianRandomLogitNormal(t);
	}
	
	public void t(Tensor t, float mean, float std) {
		RandomUtils.gaussianRandomLogitNormal(t, mean, std);
	}
	
	public void t_new(Tensor t, float mean, float std) {
		RandomUtils.gaussianRandomLogitNormalNew(t, mean, std);
	}

	public void t_mix(Tensor t, float mean, float std, float logitNormalProbability, float uniformMin, float uniformMax) {
		RandomUtils.gaussianRandomLogitNormalUniform(t, mean, std, logitNormalProbability, uniformMin, uniformMax);
	}
	
	public void maximum(Tensor a, Tensor b, Tensor c) {
		for(int i = 0;i<a.dataLength;i++) {
			c.data[i] = Math.max(a.data[i], b.data[i]);
		}
        if (c.isHasGPU()) {
            c.hostToDevice();
        }
	}
	
	public void expand_mask(Tensor a, Tensor b, Tensor mask, Tensor out, int W, float maskRatio) {
		kernel.expand_mask(a, b, mask, out, W, maskRatio);
	}

	public void expand_mask_skip_text(Tensor a, Tensor b, Tensor mask, Tensor out, int W, int textTokenCount, float maskRatio) {
		kernel.expand_mask_skip_text(a, b, mask, out, W, textTokenCount, maskRatio);
	}
	
	public void expand_(Tensor a, Tensor out, int W) {
		kernel.expand_(a, out, W);
	}
	
//	public void t_time_shift(Tensor t, int C, int H, int W) {
//		RandomUtils.gaussianRandomLogitNormal(t);
//		int shift_base = 4096;
//		int shift_dim = C * H * W;
//		double shift = Math.sqrt(shift_dim / shift_base);
//		if( t.data == null) {
//    		t.data = new float[t.dataLength];
//    	}
//		for (int i = 0; i < t.dataLength; i++) {
//			double time_input =  t.data[i];
//			time_input = (shift * time_input) / (1 + (shift - 1) * time_input);
//	        t.data[i] = (float) Math.clamp(time_input, 0, 1);
//	    }
//        if (t.isHasGPU()) {
//            t.hostToDevice();
//        }
//	}
	
	/**
	 * 
	 * @param t
	 * @param x0 is noise
	 * @param x1 is org latend
	 * alpha_t = t
	 * sigma_t = 1 - t
	 * xt = alpha_t * x1 + sigma_t * x0
	 */
	public void compute_xt(Tensor t,Tensor x0, Tensor x1, Tensor xt) {
		kernel.compute_xt(x1, x0, t, xt);
	}
	
	/**
	 * 
	 * @param t
	 * @param x0 is noise
	 * @param x1 is org latend
	 * alpha_t = t
	 * sigma_t = 1 - t
	 * xt = alpha_t * x1 + sigma_t * x0
	 */
	public void compute_xt(Tensor t,Tensor x0, Tensor x1, Tensor xt, int C, int gh, int gw, int ps) {
		kernel.compute_xt(x1, x0, t, xt, C, gh, gw, ps);
	}
	
	public void compute_xt(Tensor t,Tensor x0, Tensor x1, Tensor xt, int C, int gh, int gw, int ps, int offset) {
		kernel.compute_xt(x1, x0, t, xt, C, gh, gw, ps, offset);
	}
	
	/**
	 * 
	 * @param t
	 * @param x0 is noise
	 * @param x1 is org latend
	 * @param ut is velocity
	 * d_alpha_t = 1
	 * d_sigma_t = -1
	 * ut = d_alpha_t * x1 + d_sigma_t * x0
	 */
	public void compute_ut(Tensor t,Tensor x0, Tensor x1,Tensor ut) {
		kernel.compute_ut(x1, x0, t, ut);
	}
	
	public void compute_ut(Tensor t,Tensor x0, Tensor x1,Tensor ut, int C, int gh, int gw, int ps) {
		kernel.compute_ut(x1, x0, t, ut, C, gh, gw, ps);
	}
	
	public void sample_t(Tensor t, float mean, float std) {
		RandomUtils.gaussianRandomLogitNormal(t, mean, std);
	}
	
	public void compute_z(Tensor x, Tensor t, Tensor noise, Tensor z) {
		kernel.compute_xt(x, noise, t, z);
	}
	
	public void compute_v(Tensor x, Tensor t, Tensor z, Tensor v, float t_eps) {
		kernel.compute_v(x, z, t, v, t_eps);
	}
	
	public void compute_dv(Tensor delta,Tensor t,Tensor dx, float t_eps) {
		kernel.compute_dv(delta, t, dx, t_eps);
	}
	
	public Tensor euler_step(JiT network, Tensor z, Tensor t, float t_, float t_next, Tensor context, Tensor cos, Tensor sin, Tensor z_next, float cfg_scale) {
		if(tmp == null || tmp.number != z.number) {
			tmp = Tensor.createGPUTensor(tmp, z.shape(), true);
		}
		Tensor v_pred = network.forward_with_cfg(this, z, t, context, cos, sin, tmp, cfg_scale);
		kernel.compute_z_next(v_pred, z, t_, t_next, z_next);
		return z_next;
	}
	
	public Tensor heun_step(JiT network, Tensor z, Tensor t, Tensor t_next, float t_, float t_next_, Tensor context, Tensor cos, Tensor sin, Tensor z_next_euler, Tensor z_next, float cfg_scale) {
		
		if(tmp == null || tmp.number != z.number) {
			tmp = Tensor.createGPUTensor(tmp, z.shape(), true);
		}
		
		Tensor v_pred_t = network.forward_with_cfg(this, z, t, context, cos, sin, tmp, cfg_scale);
		//z_next_euler = z + (t_next - t) * v_pred_t
		kernel.compute_z_next(v_pred_t, z, t_, t_next_, z_next_euler);

		Tensor v_pred_next = network.forward_with_cfg(this, z_next_euler, t_next, context, cos, sin, tmp, cfg_scale);
		
		op.add(v_pred_t, v_pred_next, v_pred_t);
		op.mul(v_pred_t, 0.5f, v_pred_t);
		//z_next = z + (t_next - t) * v_pred
		kernel.compute_z_next(v_pred_t, z, t_, t_next_, z_next);
		
		return z_next;
	}

	public Tensor euler_step(JiT_REPA network, Tensor z, Tensor t, float t_, float t_next, Tensor context, Tensor cos, Tensor sin, Tensor z_next, float cfg_scale) {
		if(tmp == null || tmp.number != z.number) {
			tmp = Tensor.createGPUTensor(tmp, z.shape(), true);
		}
		Tensor v_pred = network.forward_with_cfg(this, z, t, context, cos, sin, tmp, cfg_scale);
		kernel.compute_z_next(v_pred, z, t_, t_next, z_next);
		return z_next;
	}
	
	public Tensor heun_step(JiT_REPA network, Tensor z, Tensor t, Tensor t_next, float t_, float t_next_, Tensor context, Tensor cos, Tensor sin, Tensor z_next_euler, Tensor z_next, float cfg_scale) {
		
		if(tmp == null || tmp.number != z.number) {
			tmp = Tensor.createGPUTensor(tmp, z.shape(), true);
		}
		
		Tensor v_pred_t = network.forward_with_cfg(this, z, t, context, cos, sin, tmp, cfg_scale);
		//z_next_euler = z + (t_next - t) * v_pred_t
		kernel.compute_z_next(v_pred_t, z, t_, t_next_, z_next_euler);

		Tensor v_pred_next = network.forward_with_cfg(this, z_next_euler, t_next, context, cos, sin, tmp, cfg_scale);
		
		op.add(v_pred_t, v_pred_next, v_pred_t);
		op.mul(v_pred_t, 0.5f, v_pred_t);
		//z_next = z + (t_next - t) * v_pred
		kernel.compute_z_next(v_pred_t, z, t_, t_next_, z_next);
		
		return z_next;
	}
	
	public Tensor euler_step(Tensor z, Tensor t, float t_, float t_next, Tensor z_next, float cfg_scale) {
		if(tmp == null || tmp.number != z.number) {
			tmp = Tensor.createGPUTensor(tmp, z.shape(), true);
		}
		op.copyTensorGPU(z, tmp);
		Tensor v_pred = tmp;
		kernel.compute_z_next(v_pred, z, t_, t_next, z_next);
		return z_next;
	}
	
	public Tensor heun_step(Tensor z, Tensor t, Tensor t_next, float t_, float t_next_, Tensor z_next_euler, Tensor z_next, float cfg_scale) {
		
		if(tmp == null || tmp.number != z.number) {
			tmp = Tensor.createGPUTensor(tmp, z.shape(), true);
		}
		
		op.copyTensorGPU(z, tmp);
		
		Tensor v_pred_t = tmp;
		//z_next_euler = z + (t_next - t) * v_pred_t
		kernel.compute_z_next(v_pred_t, z, t_, t_next_, z_next_euler);

		Tensor v_pred_next = z_next_euler;
		
		op.add(v_pred_t, v_pred_next, v_pred_t);
		op.mul(v_pred_t, 0.5f, v_pred_t);

		//z_next = z + (t_next - t) * v_pred
		kernel.compute_z_next(v_pred_t, z, t_, t_next_, z_next);

		return z_next;
	}

	public Tensor cfm_loss(CUDAManager cudaManager, Tensor p, Tensor t) {
		if(mse_kernel == null) {
			mse_kernel = new MSELossKernel(cudaManager);
		}
		if(cfm_loss == null || cfm_loss.number != p.number) {
			cfm_loss = Tensor.createGPUTensor(cfm_loss, p.shape(), true);
		}
		mse_kernel.forward(p, t, cfm_loss);
		return cfm_loss;
	}
	
	public Tensor cfm_loss_back(CUDAManager cudaManager, Tensor p, Tensor t) {
		if(mse_kernel == null) {
			mse_kernel = new MSELossKernel(cudaManager);
		}
		if(cfm_delta == null || cfm_delta.number != p.number) {
			cfm_delta = Tensor.createGPUTensor(cfm_delta, p.shape(), true);
		}
		mse_kernel.backward(p, t, cfm_delta);
		return cfm_delta;
	}
	
	public void setTimestep_shift(float timestep_shift) {
		if(timestep_shift > 0) {
			this.timestep_shift = timestep_shift;
			T = null;
		}
	}
	
}
