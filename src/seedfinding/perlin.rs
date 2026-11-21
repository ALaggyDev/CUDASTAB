use crate::seedfinding::{
    math::{lerp3, smootherstep},
    rand::{Rand, XoroshiroRand},
};

// Fun fact: The range of 3D Improved Perlin Noise is ±1.0363538112118025.

/// One layer of 3D Improved Perlin Noise.
///
/// # References
///
/// `net.minecraft.world.level.levelgen.synth.ImprovedNoise`
#[derive(Clone, Debug)]
pub struct PerlinNoise {
    pub p: [u8; 256],
    pub xo: f32,
    pub yo: f32,
    pub zo: f32,
}

impl PerlinNoise {
    /// Creates a new perlin noise generator with the given random number generator.
    pub fn new(rand: &mut XoroshiroRand) -> Self {
        // NOTE: Replaced `rand.next_double()` with `rand.next_float()`.
        // Valid with XoroshiroRand only. For other rands, use casting instead.
        let xo = rand.next_float() * 256.0;
        let yo = rand.next_float() * 256.0;
        let zo = rand.next_float() * 256.0;
        let mut p = [0u8; 256];

        for i in 0..256 {
            p[i] = i as u8;
        }

        for i in 0..256 {
            let j = rand.next_bound(256 - i as i32) as usize;
            p.swap(i, i + j);
        }

        Self { xo, yo, zo, p }
    }

    pub fn new_inplace(&mut self, rand: &mut XoroshiroRand) {
        // NOTE: Replaced `rand.next_double()` with `rand.next_float()`.
        // Valid with XoroshiroRand only. For other rands, use casting instead.
        self.xo = rand.next_float() * 256.0;
        self.yo = rand.next_float() * 256.0;
        self.zo = rand.next_float() * 256.0;

        for i in 0..256 {
            self.p[i] = i as u8;
        }

        for i in 0..256 {
            let j = rand.next_bound(256 - i as i32) as usize;
            self.p.swap(i, i + j);
        }
    }

    /// Computes the perlin noise value at the given coordinates.
    pub fn get_value(&self, x: f32, y: f32, z: f32) -> f32 {
        let (xf, xr) = Self::floor_fract(x + self.xo);
        let (yf, yr) = Self::floor_fract(y + self.yo);
        let (zf, zr) = Self::floor_fract(z + self.zo);

        let x0 = self.lookup(xf) as i32;
        let x1 = self.lookup(xf + 1) as i32;
        let xy00 = self.lookup(x0 + yf) as i32;
        let xy01 = self.lookup(x0 + yf + 1) as i32;
        let xy10 = self.lookup(x1 + yf) as i32;
        let xy11 = self.lookup(x1 + yf + 1) as i32;

        let d000 = Self::grad_dot(self.lookup(xy00 + zf), xr, yr, zr);
        let d100 = Self::grad_dot(self.lookup(xy10 + zf), xr - 1.0, yr, zr);
        let d010 = Self::grad_dot(self.lookup(xy01 + zf), xr, yr - 1.0, zr);
        let d110 = Self::grad_dot(self.lookup(xy11 + zf), xr - 1.0, yr - 1.0, zr);
        let d001 = Self::grad_dot(self.lookup(xy00 + zf + 1), xr, yr, zr - 1.0);
        let d101 = Self::grad_dot(self.lookup(xy10 + zf + 1), xr - 1.0, yr, zr - 1.0);
        let d011 = Self::grad_dot(self.lookup(xy01 + zf + 1), xr, yr - 1.0, zr - 1.0);
        let d111 = Self::grad_dot(self.lookup(xy11 + zf + 1), xr - 1.0, yr - 1.0, zr - 1.0);

        let x_alpha = smootherstep(xr);
        let y_alpha = smootherstep(yr);
        let z_alpha = smootherstep(zr);

        lerp3(
            x_alpha, y_alpha, z_alpha, d000, d100, d010, d110, d001, d101, d011, d111,
        )
    }

    #[inline]
    pub(crate) fn lookup(&self, i: i32) -> u8 {
        self.p[(i & 255) as usize]
    }

    #[inline]
    pub(crate) fn floor_fract(value: f32) -> (i32, f32) {
        // This function is very performant, especially on `RUSTFLAGS="-C target-cpu=native"`.

        let fl = value.floor();
        let int_fl = unsafe { fl.to_int_unchecked() };
        (int_fl, value - fl)
    }

    #[inline]
    pub(crate) fn grad_dot(hash: u8, x: f32, y: f32, z: f32) -> f32 {
        const EDGES: [(f32, f32, f32); 16] = [
            (1.0, 1.0, 0.0),
            (-1.0, 1.0, 0.0),
            (1.0, -1.0, 0.0),
            (-1.0, -1.0, 0.0),
            (1.0, 0.0, 1.0),
            (-1.0, 0.0, 1.0),
            (1.0, 0.0, -1.0),
            (-1.0, 0.0, -1.0),
            (0.0, 1.0, 1.0),
            (0.0, -1.0, 1.0),
            (0.0, 1.0, -1.0),
            (0.0, -1.0, -1.0),
            (1.0, 1.0, 0.0),
            (0.0, -1.0, 1.0),
            (-1.0, 1.0, 0.0),
            (0.0, -1.0, -1.0),
        ];

        let e = EDGES[(hash & 15) as usize];
        x * e.0 + y * e.1 + z * e.2
    }
}

// cuda-oxide
impl Copy for PerlinNoise {}
