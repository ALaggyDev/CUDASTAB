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
pub mod inner_a {
    use super::*;

    // #[kernel(unchecked_indexing)]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, block = (256, 1, 1))]
    /// The first kernel. Compute the biome at (0, 0) and filter the results.
    pub fn filter_seed(start: i64, size: usize) {
        // Compute seed index.
        let idx = thread::index_1d().get();
        if idx >= size {
            return;
        }
        let seed = start + idx as i64;

        // Compute noise values.
        //
        // Genius idea: Since we are only computing the noise value of a single point (0, 0) in a world,
        // we don't need to store any perlin noise generators in shared memory or global memory.
        // For every perlin noise generator, we can quickly create it, compute the noise value at (0, 0), and then immediately discard it.
        let positional = XoroshiroRand::new(seed as u64).fork_positional();
        let mut perlin: MaybeUninit<PerlinNoise> = MaybeUninit::uninit();

        let temperature = compute_noise_at_origin(
            &mut perlin,
            positional.from_hash(TEMPERATURE),
            &[(-10, 20.0 / 21.0), (-8, 10.0 / 63.0)],
        );
        let humidity = compute_noise_at_origin(
            &mut perlin,
            positional.from_hash(HUMIDITY),
            &[(-8, 320.0 / 567.0), (-7, 160.0 / 567.0)],
        );
        let continentalness = compute_noise_at_origin(
            &mut perlin,
            positional.from_hash(CONTINENTALNESS),
            &[
                (-9, 384.0 / 511.0),
                (-8, 192.0 / 511.0),
                (-7, 192.0 / 511.0),
                (-6, 96.0 / 511.0),
                (-5, 48.0 / 511.0),
                (-4, 12.0 / 511.0),
                (-3, 6.0 / 511.0),
                (-2, 3.0 / 511.0),
                (-1, 3.0 / 1022.0),
            ],
        );
        let erosion = compute_noise_at_origin(
            &mut perlin,
            positional.from_hash(EROSION),
            &[
                (-9, 200.0 / 279.0),
                (-8, 100.0 / 279.0),
                (-6, 25.0 / 279.0),
                (-5, 25.0 / 558.0),
            ],
        );
        let weirdness = compute_noise_at_origin(
            &mut perlin,
            positional.from_hash(WEIRDNESS),
            &[(-7, 40.0 / 63.0), (-6, 40.0 / 63.0), (-5, 10.0 / 63.0)],
        );

        let noises = [
            quantize(temperature),
            quantize(humidity),
            quantize(continentalness),
            quantize(erosion),
            0,
            quantize(weirdness),
        ];

        // Check biome.

        let biome = rtree::search(&noises, 0).0;

        if biome == BiomeID::MushroomFields
            && temperature + humidity + continentalness + erosion + weirdness < -3.0
        {
            gpu_printf!("Found seed {}.\n", seed);
        }
    }
}

fn compute_noise_at_origin(
    perlin: &mut MaybeUninit<PerlinNoise>,
    rand: XoroshiroRand,
    params: &[(i32, f64)],
) -> f64 {
    let mut value = 0.0;
    for param in params {
        let mut local_rand = rand.clone();

        for _ in 0..2 {
            let mut real_rand = local_rand
                .fork_positional()
                .from_hash(OCTAVES[(param.0 + 15) as usize]);
            unsafe {
                perlin.write(PerlinNoise::new(&mut real_rand));
                value += perlin.assume_init_ref().get_value(0.0, 0.0, 0.0) * param.1;
            }
        }
    }

    value
}
