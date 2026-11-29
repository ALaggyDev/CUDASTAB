use cuda_device::{kernel, launch_bounds, launch_contract, thread};
use cuda_host::cuda_module;

use crate::{
    consts::*,
    queue::DeviceQueue,
    rustbiomes::{
        biome_id::BiomeID,
        perlin_split,
        rand::{Rand, XoroshiroRand},
        rtree::{self, quantize},
    },
};

#[cuda_module]
pub mod inner_a {
    use crate::TARGET_BIOMES;

    use super::*;

    // #[kernel(unchecked_indexing)]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, block = (256, 1, 1))]
    /// The first kernel. Compute the biome at (0, 0) and filter the results.
    pub fn filter_seed(start: i64, size: usize, mut queue: DeviceQueue<(i64, BiomeID)>) {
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
        let mut p: [u8; 256] = [0; 256];

        let temperature = compute_noise_at_origin(
            &mut p,
            positional.from_hash(TEMPERATURE),
            &[(-10, 20.0 / 21.0), (-8, 10.0 / 63.0)],
        );
        let humidity = compute_noise_at_origin(
            &mut p,
            positional.from_hash(HUMIDITY),
            &[(-8, 320.0 / 567.0), (-7, 160.0 / 567.0)],
        );
        let continentalness = compute_noise_at_origin(
            &mut p,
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
            &mut p,
            positional.from_hash(EROSION),
            &[
                (-9, 200.0 / 279.0),
                (-8, 100.0 / 279.0),
                (-6, 25.0 / 279.0),
                (-5, 25.0 / 558.0),
            ],
        );
        let weirdness = compute_noise_at_origin(
            &mut p,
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

        let biome = rtree::search(&noises);

        if TARGET_BIOMES.contains(&biome) {
            queue.push((seed, biome));
        }
    }
}

fn compute_noise_at_origin(
    p: &mut [u8; 256],
    mut rand: XoroshiroRand,
    params: &[(i32, f32)],
) -> f32 {
    let mut value = 0.0;

    let a_positional = rand.fork_positional();
    let b_positional = rand.fork_positional();

    for param in params {
        for i in 0..2 {
            let mut real_rand = if i == 0 {
                a_positional.clone()
            } else {
                b_positional.clone()
            }
            .from_hash(OCTAVES[(param.0 + 15) as usize]);

            for i in 0..256 {
                p[i] = i as u8;
            }

            let xo = real_rand.next_float() * 256.0;
            let yo = real_rand.next_float() * 256.0;
            let zo = real_rand.next_float() * 256.0;

            for i in 0..256 {
                let j = real_rand.next_bound(256 - i as i32) as usize;
                p.swap(i, i + j);
            }

            value += perlin_split::get_value(&p, 0.0 + xo, 0.0 + yo, 0.0 + zo) * param.1;
        }
    }

    value
}
