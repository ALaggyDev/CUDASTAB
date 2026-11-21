use std::time::Instant;

use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig1D};
use cuda_device::{DisjointSlice, kernel, launch_bounds, launch_contract, thread};
use cuda_host::cuda_module;

use crate::kernel_a::inner_a;

pub mod consts;
pub mod kernel_a;
pub mod kernel_b;
pub mod rtree;
pub mod seedfinding;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();

    ctx.set_stack_size(2048)?; // need to increase stack size from 1024 to 2048, otherwise the kernel will crash in front of your face.

    const N: usize = 10000000;
    // let a_host: Vec<f32> = (0..N).map(|i| i as f32).collect();
    // let b_host: Vec<f32> = (0..N).map(|i| (i * 2) as f32).collect();

    // let a_dev = DeviceBuffer::from_host(&stream, &a_host)?;
    // let b_dev = DeviceBuffer::from_host(&stream, &b_host)?;
    // let mut c_dev = DeviceBuffer::<f32>::zeroed(&stream, N)?;

    let now = Instant::now();

    let module = unsafe { inner_a::load(&ctx)? };

    let prepared =
        module.prepare_filter_seed(LaunchConfig1D::new((N as u32).div_ceil(256), 256, 0))?;
    module.filter_seed(&stream, &prepared, 0, N)?;

    stream.synchronize()?;

    println!("Generation time: {:?}", now.elapsed());

    Ok(())
}
