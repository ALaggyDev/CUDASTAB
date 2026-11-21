use std::mem::MaybeUninit;

use cuda_device::gpu_printf;
use cuda_device::{kernel, launch_bounds, launch_contract, thread};
use cuda_host::cuda_module;

use crate::{
    consts::*,
    rtree::{self, quantize},
    seedfinding::{biome_id::BiomeID, perlin::PerlinNoise, rand::XoroshiroRand},
};

#[cuda_module]
pub mod inner_b {
    use super::*;

    // #[kernel(unchecked_indexing)]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, block = (256, 1, 1))]
    /// The second kernel.
    /// It traces the outer edges of the biome region and computes the upper bound of the size of the biome region with Green's Theorem. (Credit: crayon muncher)
    pub fn compute_upper_size(start: i64, size: usize) {
        // Compute seed index.
        let idx = thread::index_1d().get();
        if idx >= size {
            return;
        }
        let seed = start + idx as i64;
    }
}
