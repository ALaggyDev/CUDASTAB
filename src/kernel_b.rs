use cuda_core::DeviceCopy;
use cuda_device::{kernel, launch_bounds, launch_contract, thread};
use cuda_host::cuda_module;

use crate::{
    consts::*,
    rtree::{self, quantize},
    seedfinding::{biome_id::BiomeID, perlin::PerlinNoise, rand::XoroshiroRand},
};

#[derive(Clone, Debug)]
pub struct SeedResult {
    pub seed: i64,
    pub upper_size: i32,
    pub biome_id: BiomeID,
}

unsafe impl DeviceCopy for SeedResult {}
impl Copy for SeedResult {}

#[derive(Clone)]
pub struct Generator {
    pub temperature: [PerlinNoise; 4],
    pub humidity: [PerlinNoise; 4],
    pub continentalness: [PerlinNoise; 18],
    pub erosion: [PerlinNoise; 8],
    pub weirdness: [PerlinNoise; 6],
}

unsafe impl DeviceCopy for Generator {}
impl Copy for Generator {} // I have no idea why DeviceCopy: Copy

impl Generator {
    pub fn new(self: &mut Generator, seed: i64) {
        let positional = XoroshiroRand::new(seed as u64).fork_positional();

        create_perlin(
            &mut self.temperature,
            positional.from_hash(TEMPERATURE),
            &[-10, -8],
        );
        create_perlin(
            &mut self.humidity,
            positional.from_hash(HUMIDITY),
            &[-8, -7],
        );
        create_perlin(
            &mut self.continentalness,
            positional.from_hash(CONTINENTALNESS),
            &[-9, -8, -7, -6, -5, -4, -3, -2, -1],
        );
        create_perlin(
            &mut self.erosion,
            positional.from_hash(EROSION),
            &[-9, -8, -6, -5],
        );
        create_perlin(
            &mut self.weirdness,
            positional.from_hash(WEIRDNESS),
            &[-7, -6, -5],
        );
    }

    pub fn compute_noise(&self, x: i32, z: i32) -> [i32; 6] {
        let x = x as f32;
        let z = z as f32;

        let temperature = sample_noise(
            &self.temperature,
            &[(1.0 / 1024.0, 20.0 / 21.0), (1.0 / 256.0, 10.0 / 63.0)],
            x,
            z,
        );
        let humidity = sample_noise(
            &self.humidity,
            &[(1.0 / 256.0, 320.0 / 567.0), (1.0 / 128.0, 160.0 / 567.0)],
            x,
            z,
        );
        let continentalness = sample_noise(
            &self.continentalness,
            &[
                (1.0 / 512.0, 384.0 / 511.0),
                (1.0 / 256.0, 192.0 / 511.0),
                (1.0 / 128.0, 192.0 / 511.0),
                (1.0 / 64.0, 96.0 / 511.0),
                (1.0 / 32.0, 48.0 / 511.0),
                (1.0 / 16.0, 12.0 / 511.0),
                (1.0 / 8.0, 6.0 / 511.0),
                (1.0 / 4.0, 3.0 / 511.0),
                (1.0 / 2.0, 3.0 / 1022.0),
            ],
            x,
            z,
        );
        let erosion = sample_noise(
            &self.erosion,
            &[
                (1.0 / 512.0, 200.0 / 279.0),
                (1.0 / 256.0, 100.0 / 279.0),
                (1.0 / 64.0, 25.0 / 279.0),
                (1.0 / 32.0, 25.0 / 558.0),
            ],
            x,
            z,
        );
        let weirdness = sample_noise(
            &self.weirdness,
            &[
                (1.0 / 128.0, 40.0 / 63.0),
                (1.0 / 64.0, 40.0 / 63.0),
                (1.0 / 32.0, 10.0 / 63.0),
            ],
            x,
            z,
        );

        [
            quantize(temperature),
            quantize(humidity),
            quantize(continentalness),
            quantize(erosion),
            0,
            quantize(weirdness),
        ]
    }

    pub fn compute_biome(&self, x: i32, z: i32, bridge: bool) -> BiomeID {
        // TODO: Use close_idx to speed up
        let mut noises = self.compute_noise(x, z);

        if bridge {
            if (-500..=500).contains(&noises[5]) {
                noises[5] = 501;
            }
        }

        rtree::search(&noises, 0).0
    }
}

fn create_perlin(perlins: &mut [PerlinNoise], rand: XoroshiroRand, octaves: &[i32]) {
    for (i, octave) in octaves.iter().enumerate() {
        let mut local_rand = rand.clone();

        for j in 0..2 {
            let mut real_rand = local_rand
                .fork_positional()
                .from_hash(OCTAVES[(octave + 15) as usize]);
            perlins[i * 2 + j] = PerlinNoise::new(&mut real_rand);
        }
    }
}

fn sample_noise(perlins: &[PerlinNoise], params: &[(f32, f32)], x: f32, z: f32) -> f32 {
    const SCALE: f32 = 337.0 / 331.0;
    let mut value = 0.0;
    for (i, (freq, amp)) in params.iter().enumerate() {
        value += perlins[i * 2].get_value(x * freq, 0.0, z * freq) * amp;
        value += perlins[i * 2 + 1].get_value(x * (freq * SCALE), 0.0, z * (freq * SCALE)) * amp;
    }
    value
}

// From MC-Measure's list
pub fn need_river_bridge(biome: BiomeID) -> bool {
    [
        BiomeID::Plains,
        BiomeID::Desert,
        BiomeID::Forest,
        BiomeID::DarkForest,
        BiomeID::Taiga,
        BiomeID::SnowyTaiga,
        BiomeID::SnowyPlains,
        BiomeID::SnowyPlains,
        BiomeID::Savanna,
        BiomeID::Badlands,
        BiomeID::WoodedBadlands,
        BiomeID::Beach,
        BiomeID::SnowyBeach,
        BiomeID::StonyShore,
        BiomeID::Grove,
        BiomeID::SnowySlopes,
    ]
    .contains(&biome)
}

#[cuda_module]
pub mod inner_b {
    use cuda_device::DisjointSlice;

    use crate::queue::DeviceQueue;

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
        mut generators: DisjointSlice<Generator>,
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

        if generator.compute_biome(0, 0, bridge) != target {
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
            while generator.compute_biome(start_x, start_z, bridge) == target {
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

                if generator.compute_biome(left.0, left.1, bridge) != target {
                    // Turn left.
                    direction = (direction + 3) % 4;
                } else if generator.compute_biome(right.0, right.1, bridge) == target {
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
