use cuda_device::{kernel, launch_bounds, launch_contract, thread};
use cuda_host::cuda_module;

macro_rules! compute_noise_at_origin {
    ($perlin:ident, $positional:ident, $octaves:ident, $hash:ident, [$((-$octave:literal, $amplitude:expr)),+ $(,)?] $(,)?) => {{
        let noise_rand = $positional.from_hash($hash);
        let mut value = 0.0;

        $({
            let mut local_rand = noise_rand.clone();

            let mut real_rand = local_rand.fork_positional().from_hash($octaves[15 - $octave]);
            $perlin = PerlinNoise::new(&mut real_rand);
            value += $perlin.get_value(0.0, 256.0, 0.0) * $amplitude;

            real_rand = local_rand.fork_positional().from_hash($octaves[15 - $octave]);
            $perlin = PerlinNoise::new(&mut real_rand);
            value += $perlin.get_value(0.0, 256.0, 0.0) * $amplitude;
        })+

        value
    }};
}

#[cuda_module]
pub mod inner_a {
    use cuda_device::gpu_printf;

    use crate::{
        rtree::{self, quantize},
        seedfinding::{biome_id::BiomeID, perlin::PerlinNoise, rand::XoroshiroRand},
    };

    use super::*;

    #[kernel]
    // #[kernel(unchecked_indexing)]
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
        let mut perlin: PerlinNoise;

        let temperature = compute_noise_at_origin!(
            perlin,
            positional,
            OCTAVES,
            TEMPERATURE,
            [(-10, 20.0 / 21.0), (-8, 10.0 / 63.0)],
        );
        let humidity = compute_noise_at_origin!(
            perlin,
            positional,
            OCTAVES,
            HUMIDITY,
            [(-8, 320.0 / 567.0), (-7, 160.0 / 567.0)],
        );
        let continentalness = compute_noise_at_origin!(
            perlin,
            positional,
            OCTAVES,
            CONTINENTALNESS,
            [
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
        let erosion = compute_noise_at_origin!(
            perlin,
            positional,
            OCTAVES,
            EROSION,
            [
                (-9, 200.0 / 279.0),
                (-8, 100.0 / 279.0),
                (-6, 25.0 / 279.0),
                (-5, 25.0 / 558.0)
            ],
        );
        let weirdness = compute_noise_at_origin!(
            perlin,
            positional,
            OCTAVES,
            WEIRDNESS,
            [(-7, 40.0 / 63.0), (-6, 40.0 / 63.0), (-5, 10.0 / 63.0)],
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

// const OFFSET: (u64, u64) = (0x080518cf6af25384, 0x3f3dfb40a54febd5);
const TEMPERATURE: (u64, u64) = (0x5c7e6b29735f0d7f, 0xf7d86f1bbc734988);
const HUMIDITY: (u64, u64) = (0x81bb4d22e8dc168e, 0xf1c8b4bea16303cd);
const CONTINENTALNESS: (u64, u64) = (0x83886c9d0ae3a662, 0xafa638a61b42e8ad);
const EROSION: (u64, u64) = (0xd02491e6058f6fd8, 0x4792512c94c17a80);
const WEIRDNESS: (u64, u64) = (0xefc8ef4d36102b34, 0x1beeeb324a0f24ea);
const OCTAVES: [(u64, u64); 16] = [
    (0x7eee475a921c6cf5, 0xf2bd39426f8da413), // md5 "octave_-15"
    (0xfc0027cef9683114, 0xb758d3954dcbfdd3), // md5 "octave_-14"
    (0xd1fc8a05be565eca, 0xdc2a3915cbdda25b), // md5 "octave_-13"
    (0xb198de63a8012672, 0x7b84cad43ef7b5a8), // md5 "octave_-12"
    (0x0fd787bfbc403ec3, 0x74a4a31ca21b48b8), // md5 "octave_-11"
    (0x36d326eed40efeb2, 0x5be9ce18223c636a), // md5 "octave_-10"
    (0x082fe255f8be6631, 0x4e96119e22dedc81), // md5 "octave_-9"
    (0x0ef68ec68504005e, 0x48b6bf93a2789640), // md5 "octave_-8"
    (0xf11268128982754f, 0x257a1d670430b0aa), // md5 "octave_-7"
    (0xe51c98ce7d1de664, 0x5f9478a733040c45), // md5 "octave_-6"
    (0x6d7b49e7e429850a, 0x2e3063c622a24777), // md5 "octave_-5"
    (0xbd90d5377ba1b762, 0xc07317d419a7548d), // md5 "octave_-4"
    (0x53d39c6752dac858, 0xbcd1c5a80ab65b3e), // md5 "octave_-3"
    (0xb4a24d7a84e7677b, 0x023ff9668e89b5c4), // md5 "octave_-2"
    (0xdffa22b534c5f608, 0xb9b67517d3665ca9), // md5 "octave_-1"
    (0xd50708086cef4d7c, 0x6e1651ecc7f43309), // md5 "octave_0"
];
