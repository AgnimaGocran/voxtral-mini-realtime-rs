//! Gaussian noise for the FM Euler path (shape `[1, acoustic_dim]`).
//!
//! Samples on the CPU with [`rand`] / [`rand_distr`] as proper N(0, 1) i.i.d.
//! components. Some GPU `Tensor::random` paths can be a poor match for the
//! reference sampler and hurt perceived quality; a fresh vector each frame keeps
//! autoregressive termination (END_AUDIO) behavior intact.

use burn::tensor::backend::Backend;
use burn::tensor::{Tensor, TensorData};
use rand::rng;
use rand_distr::{Distribution, Normal};

/// One frame of standard-normal acoustic noise.
pub fn tensor<B: Backend>(acoustic_dim: usize, device: &B::Device) -> Tensor<B, 2> {
	let normal = Normal::<f32>::new(0.0, 1.0).expect("Normal(0,1) params");
	let mut rng = rng();
	let mut data = Vec::with_capacity(acoustic_dim);
	for _ in 0..acoustic_dim {
		data.push(normal.sample(&mut rng));
	}
	Tensor::from_data(TensorData::new(data, [1, acoustic_dim]), device)
}
