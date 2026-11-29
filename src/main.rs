use std::{collections::HashMap, sync::OnceLock};

use crate::{scheduler::run_cuda_loop, seedfinding::biome_id::BiomeID};

pub mod consts;
pub mod cpu_flood_fill;
pub mod generator;
pub mod kernel_a;
pub mod kernel_b;
pub mod queue;
pub mod rtree;
pub mod scheduler;
pub mod seedfinding;

pub const START_SEED: i64 = 1_000_000_000_000;
pub const TARGET_BIOMES: [BiomeID; 2] = [
    BiomeID::FlowerForest,
    BiomeID::MushroomFields,
];

pub const A_BATCH_SIZE: usize = 2_000_000;
pub const A_QUEUE_SIZE: usize = A_BATCH_SIZE / 20;
pub const B_BATCH_MIN_SIZE: usize = 8192;
pub const B_BATCH_MAX_SIZE: usize = 131072; // each thread will take 11KB of VRAM! Don't make this too big!
pub const VERBOSE: bool = true;
pub const DEFAULT_THRESHOLD: i32 = 40000;

// Generator OR GeneratorWithOffset
pub type GPUGenerator = generator::GeneratorWithOffset;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    run_cuda_loop()
}

pub static REPORT_THRESHOLDS: OnceLock<HashMap<BiomeID, i32>> = OnceLock::new();

pub fn init_report_thresholds() -> HashMap<BiomeID, i32> {
    HashMap::from([
        (BiomeID::FlowerForest, 80000),
        (BiomeID::MushroomFields, 100000),
    ])
}

pub fn get_threshold(biome: BiomeID) -> i32 {
    REPORT_THRESHOLDS
        .get_or_init(init_report_thresholds)
        .get(&biome)
        .copied()
        .unwrap_or(DEFAULT_THRESHOLD)
}

/// Syntax: `my_module.my_kernel<<<4, 256, stream>>>(...)`
#[macro_export]
macro_rules! cuda_launch_kernel {
    ($module:ident.$func:ident<<<$blocks:expr, $threads:expr, $stream:ident>>>( $( $arg:expr),* $(,)?)) => {
        let prepared = pastey::paste!{
            $module.[<prepare_ $func>](cuda_core::launch::LaunchConfig1D::new($blocks, $threads, 0))?
        };
        $module.$func(&$stream, &prepared, $( $arg ),*)?;
    };
}
