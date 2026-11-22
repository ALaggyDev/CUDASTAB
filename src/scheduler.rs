use std::{sync::mpsc, thread, time::Instant};

use cuda_core::{CudaContext, DeviceBuffer};

use crate::{
    A_BATCH_SIZE, A_QUEUE_SIZE, B_BATCH_MAX_SIZE, B_BATCH_MIN_SIZE, START_SEED, VERBOSE,
    cpu_flood_fill::measure_seed,
    cuda_launch_kernel,
    generator::Generator,
    get_threshold,
    kernel_a::inner_a,
    kernel_b::{SeedResult, inner_b},
    queue::HostQueue,
    seedfinding::biome_id::BiomeID,
};

// Note: Modify version in src/rtree/mod.rs

pub fn run_cuda_loop() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    ctx.set_stack_size(2048)?; // need to increase stack size from 1024 to 2048, otherwise the kernel will blow up in front of your face.

    let module_a = unsafe { inner_a::load(&ctx)? };
    let module_b = unsafe { inner_b::load(&ctx)? };

    let mut queue_a = HostQueue::<(i64, BiomeID)>::new(&stream, A_QUEUE_SIZE)?;
    let mut queue_b = HostQueue::<SeedResult>::new(&stream, B_BATCH_MAX_SIZE)?;
    let mut generators = DeviceBuffer::<Generator>::zeroed(&stream, B_BATCH_MAX_SIZE)?;

    // worker thread to flood fill and report results
    let (tx, rx) = mpsc::channel::<SeedResult>();
    thread::spawn(move || {
        for result in rx {
            let actual_size = measure_seed(result.seed, result.biome_id);

            println!(
                "!!!!! Seed: {} | Biome: {:?} | Upper Bound Size: {} | Actual Size: {}",
                result.seed, result.biome_id, result.upper_size, actual_size
            );
        }
    });

    for cur_seed in (START_SEED..).step_by(A_BATCH_SIZE) {
        let now_a = Instant::now();

        // Run the first kernel.
        cuda_launch_kernel!(
            module_a.filter_seed<<<(A_BATCH_SIZE as u32).div_ceil(256), 256, stream>>>
                (cur_seed, A_BATCH_SIZE, queue_a.device())
        );

        // Check count.
        let count = queue_a.count(&stream)?;

        if VERBOSE {
            println!(
                "Seed: {cur_seed} | Kernel A finished. {count} results so far. Time taken: {:?}",
                now_a.elapsed()
            );
        }

        if count < B_BATCH_MIN_SIZE {
            // Not enough results, skip to the next batch.
            if VERBOSE {
                println!("Seed: {cur_seed} | Not enough results for kernel B. Skipping.");
            }
            continue;
        }

        // Run the second kernel.
        let mut results = Vec::new();
        for batch_start in (0..count).step_by(B_BATCH_MAX_SIZE) {
            let batch_size = (count - batch_start).min(B_BATCH_MAX_SIZE);

            cuda_launch_kernel!(
                module_b.compute_upper_size<<<(batch_size as u32).div_ceil(256), 256, stream>>>(
                    batch_start,
                    batch_size,
                    &queue_a.queue,
                    &mut generators,
                    queue_b.device()
                )
            );

            let mut batch_results = queue_b.copy_to_host(&stream)?;
            if results.len() == 0 {
                results = batch_results;
            } else {
                results.append(&mut batch_results);
            }

            queue_b.clear(&stream)?;
        }

        if VERBOSE {
            println!(
                "Seed: {cur_seed} | Kernel B finished. {} results found. Time taken: {:?}. Seed/s: {:.2}",
                results.len(),
                now_a.elapsed(),
                A_BATCH_SIZE as f32 / now_a.elapsed().as_secs_f32()
            );
        }

        for result in results {
            if result.upper_size >= get_threshold(result.biome_id) {
                tx.send(result)?;
            }
        }

        queue_a.clear(&stream)?;
    }

    Ok(())
}
