use std::{collections::HashSet, mem::MaybeUninit};

use crate::{
    generator::{GeneratorWithOffset, need_river_bridge},
    seedfinding::biome_id::BiomeID,
};

/// Measures the actual size of the biome at origin (0, 0) using flood fill.
/// Does not match MC-Measure's size exactly, but close enough.
/// Note: We are not checking for the voronoi interpolation at (0, 0).
/// MC-Measure is stupid for checking that because it makes everyone's life harder.
pub fn measure_seed(seed: i64, target: BiomeID) -> i32 {
    let mut generator: GeneratorWithOffset = unsafe { MaybeUninit::zeroed().assume_init() };
    generator.new(seed);

    let bridge = need_river_bridge(target);

    if generator.compute_biome(0, 0, bridge) != target {
        // Very rarely, the extra river bridge may cause the 0, 0 quart cell to be different.
        // The simplest fix is to just skip this seed.
        return 0;
    }

    let mut queue = vec![(0, 0)];
    let mut visited = HashSet::new();
    visited.insert((0, 0));
    let mut size = 0;

    while let Some((x, z)) = queue.pop() {
        for (dx, dz) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
            let nx = x + dx;
            let nz = z + dz;

            if !visited.contains(&(nx, nz)) && generator.compute_biome(nx, nz, bridge) == target {
                queue.push((nx, nz));
                visited.insert((nx, nz));
            }
        }

        size += 1;
    }

    size
}
