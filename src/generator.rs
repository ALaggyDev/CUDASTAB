use cuda_core::DeviceCopy;

use crate::{
    consts::{CONTINENTALNESS, EROSION, HUMIDITY, OCTAVES, OFFSET, TEMPERATURE, WEIRDNESS},
    rustbiomes::{
        biome_id::BiomeID,
        perlin::PerlinNoise,
        rand::XoroshiroRand,
        rtree::{self, quantize},
    },
};

/// Optimized for GPU, but also runnable on CPU.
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
        self.compute_noise_f32(x as f32, z as f32)
    }

    pub fn compute_noise_f32(&self, x: f32, z: f32) -> [i32; 6] {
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
        let mut noises = self.compute_noise(x, z);

        if bridge {
            if (-500..=500).contains(&noises[5]) {
                noises[5] = 501;
            }
        }

        rtree::search(&noises)
    }
}

fn create_perlin(perlins: &mut [PerlinNoise], mut rand: XoroshiroRand, octaves: &[i32]) {
    let a_positional = rand.fork_positional();
    let b_positional = rand.fork_positional();

    for (i, octave) in octaves.iter().enumerate() {
        for j in 0..2 {
            let mut real_rand = if j == 0 {
                a_positional.clone()
            } else {
                b_positional.clone()
            }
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

#[derive(Clone)]
pub struct GeneratorWithOffset {
    pub generator: Generator,
    pub offset: [PerlinNoise; 6],
}

impl GeneratorWithOffset {
    pub fn new(self: &mut GeneratorWithOffset, seed: i64) {
        let positional = XoroshiroRand::new(seed as u64).fork_positional();

        self.generator.new(seed);
        create_perlin(
            &mut self.offset,
            positional.from_hash(OFFSET),
            &[-3, -2, -1],
        );
    }

    pub fn compute_noise(&self, x: i32, z: i32) -> [i32; 6] {
        let mut x = x as f32;
        let mut z = z as f32;

        const PARAMS: [(f32, f32); 3] = [
            (1.0 / 8.0, 2.0 / 3.0),
            (1.0 / 4.0, 1.0 / 3.0),
            (1.0 / 2.0, 1.0 / 6.0),
        ];
        let offset_x = sample_noise(&self.offset, &PARAMS, x, z);
        let offset_z = {
            const SCALE: f32 = 337.0 / 331.0;
            let mut value = 0.0;

            for (i, (freq, amp)) in PARAMS.iter().enumerate() {
                value += self.offset[i * 2].get_value(z * freq, x * freq, 0.0) * amp;
                value +=
                    self.offset[i * 2 + 1].get_value(z * (freq * SCALE), x * (freq * SCALE), 0.0)
                        * amp;
            }
            value
        };

        x += offset_x * 4.0;
        z += offset_z * 4.0;

        self.generator.compute_noise_f32(x, z)
    }

    pub fn compute_biome(&self, x: i32, z: i32, bridge: bool) -> BiomeID {
        let mut noises = self.compute_noise(x, z);

        if bridge {
            if (-500..=500).contains(&noises[5]) {
                noises[5] = 501;
            }
        }

        rtree::search(&noises)
    }

    pub fn compute_biome_with_hint(
        &self,
        x: i32,
        z: i32,
        bridge: bool,
        nearby_idx: u16,
    ) -> (BiomeID, u16) {
        let mut noises = self.compute_noise(x, z);

        if bridge {
            if (-500..=500).contains(&noises[5]) {
                noises[5] = 501;
            }
        }

        rtree::search_with_hint(&noises, nearby_idx)
    }
}

unsafe impl DeviceCopy for GeneratorWithOffset {}
impl Copy for GeneratorWithOffset {}
