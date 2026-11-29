use cuda_core::DeviceCopy;
use cuda_device::DisjointSlice;
use cuda_device::{kernel, launch_bounds, launch_contract, thread};
use cuda_host::cuda_module;

use crate::{
    GPUGenerator, generator::need_river_bridge, queue::DeviceQueue, rustbiomes::biome_id::BiomeID,
};

#[derive(Clone, Debug)]
pub struct SeedResult {
    pub seed: i64,
    pub upper_size: i32,
    pub biome_id: BiomeID,
}

unsafe impl DeviceCopy for SeedResult {}
impl Copy for SeedResult {}

#[cuda_module]
pub mod inner_b {

    use super::*;

    // #[kernel(unchecked_indexing)]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, block = (256, 1, 1))]
    /// The second kernel. It traces the outer edges of the biome region
    /// and computes the upper bound of the size of the biome region with Green's Theorem. (Credit: crayon muncher)
    ///
    /// Logically, we trace the edges rather than the cell centers.
    pub fn compute_upper_size(
        start: usize,
        size: usize,
        seeds: &[(i64, BiomeID)],
        mut generators: DisjointSlice<GPUGenerator>,
        mut queue: DeviceQueue<SeedResult>,
    ) {
        // Get seed.
        let idx = thread::index_1d();
        if idx.get() >= size {
            return;
        }
        let (seed, target) = seeds[start + idx.get()];

        // Setup generator.
        let generator = generators.get_mut(idx).unwrap();
        generator.new(seed);

        let bridge = need_river_bridge(target);

        let mut nearby_idx = 0;
        let mut compute_biome = |x: i32, z: i32| -> BiomeID {
            let (biome, idx) = generator.compute_biome_with_hint(x, z, bridge, nearby_idx);
            nearby_idx = idx;
            biome
        };

        if compute_biome(0, 0) != target {
            // Very rarely, the extra river bridge may cause the 0, 0 quart cell to be different.
            // The simplest fix is to just skip this seed.
            return;
        }

        // Trace loop.
        let upper_size;
        let mut start_x = 1;
        let start_z = 0;
        'outer: loop {
            // Find the right-most edge of the region.
            while compute_biome(start_x, start_z) == target {
                start_x += 1;
            }

            let mut max_x = 0;

            let mut px = start_x;
            let mut pz = start_z;

            // 0 = north (-z), 1 = east (+x), 2 = south (+z), 3 = west (-x)
            let mut direction: u32 = 0;
            let mut size: i32 = 0;

            // Trace the edges.
            loop {
                let forward = match direction {
                    0 => (0, -1),
                    1 => (1, 0),
                    2 => (0, 1),
                    3 => (-1, 0),
                    _ => unreachable!(),
                };
                px += forward.0;
                pz += forward.1;

                // Green's Theorem
                size += px * -forward.1;

                if pz == start_z {
                    max_x = max_x.max(px);
                }

                if px == start_x && pz == start_z {
                    if size < 0 {
                        // We have traced a hole. Get another right edge and continue tracing.
                        start_x = max_x;
                        continue 'outer;
                    } else {
                        // We have traced the region!
                        upper_size = size;
                        break 'outer;
                    }
                }

                let left = match direction {
                    0 => (px - 1, pz),
                    1 => (px, pz),
                    2 => (px, pz + 1),
                    3 => (px - 1, pz + 1),
                    _ => unreachable!(),
                };
                let right = match direction {
                    0 => (px, pz),
                    1 => (px, pz + 1),
                    2 => (px - 1, pz + 1),
                    3 => (px - 1, pz),
                    _ => unreachable!(),
                };

                if compute_biome(left.0, left.1) != target {
                    // Turn left.
                    direction = (direction + 3) % 4;
                } else if compute_biome(right.0, right.1) == target {
                    // Turn right.
                    direction = (direction + 1) % 4;
                }
            }
        }

        queue.push(SeedResult {
            seed,
            upper_size,
            biome_id: target,
        });
    }
}
