use crate::seedfinding::rand::Rand;

/// Xoroshiro128++ random number generator.
///
/// # References
///
/// `net.minecraft.world.level.levelgen.XoroshiroRandomSource`
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct XoroshiroRand {
    lo: u64,
    hi: u64,
}

impl XoroshiroRand {
    pub const GOLDEN_RATIO_64: u64 = 0x9E3779B97F4A7C15;
    pub const SILVER_RATIO_64: u64 = 0x6A09E667F3BCC909;

    /// Expands a 64-bit world seed into the generator's 128-bit state.
    #[inline]
    #[lower::apply(wrapping)]
    pub fn new(seed: u64) -> Self {
        let silver_seed = seed ^ Self::SILVER_RATIO_64;
        let golden_seed = silver_seed + Self::GOLDEN_RATIO_64;
        Self::from_seed_pair(
            Self::mix_stafford_13(silver_seed),
            Self::mix_stafford_13(golden_seed),
        )
    }

    /// Creates a generator directly from its low and high state words.
    #[inline]
    pub fn from_seed_pair(lo: u64, hi: u64) -> Self {
        if lo | hi == 0 {
            Self {
                lo: Self::GOLDEN_RATIO_64,
                hi: Self::SILVER_RATIO_64,
            }
        } else {
            Self { lo, hi }
        }
    }

    /// Returns the current `(low, high)` state words.
    #[inline]
    pub fn seed_pair(&self) -> (u64, u64) {
        (self.lo, self.hi)
    }

    /// Forks a new generator.
    #[inline]
    pub fn fork(&mut self) -> Self {
        Self::from_seed_pair(self.next_long() as u64, self.next_long() as u64)
    }

    /// Creates a new positional factory.
    #[inline]
    pub fn fork_positional(&mut self) -> XoroshiroRandPositional {
        XoroshiroRandPositional {
            lo: self.next_long() as u64,
            hi: self.next_long() as u64,
        }
    }

    #[inline]
    fn next_bits(&mut self, bits: u32) -> u64 {
        debug_assert!((1..=64).contains(&bits));
        (self.next_long() as u64) >> (64 - bits)
    }

    #[lower::apply(wrapping)]
    pub(crate) fn mix_stafford_13(mut value: u64) -> u64 {
        value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9;
        value = (value ^ (value >> 27)) * 0x94D049BB133111EB;
        value ^ (value >> 31)
    }
}

impl Rand for XoroshiroRand {
    #[inline]
    fn next_int(&mut self) -> i32 {
        self.next_long() as i32
    }

    fn next_bound(&mut self, bound: i32) -> i32 {
        // Lemire's nearly divisionless random integer algorithm
        assert!(bound > 0, "bound must be positive");

        let bound = bound as u32;

        let mut product = (self.next_long() as u32 as u64) * bound as u64;

        if (product as u32) < bound {
            let threshold = bound.wrapping_neg() % bound;

            while (product as u32) < threshold {
                product = (self.next_long() as u32 as u64) * bound as u64;
            }
        }

        (product >> 32) as i32
    }

    #[inline]
    fn next_bool(&mut self) -> bool {
        self.next_long() & 1 != 0
    }

    #[lower::apply(wrapping)]
    fn next_long(&mut self) -> i64 {
        let lo = self.lo;
        let mut hi = self.hi;
        let result = (lo + hi).rotate_left(17) + lo;

        hi ^= lo;
        self.lo = lo.rotate_left(49) ^ hi ^ (hi << 21);
        self.hi = hi.rotate_left(28);
        result as i64
    }

    #[inline]
    fn next_float(&mut self) -> f32 {
        self.next_bits(24) as f32 * 2_f32.powi(-24)
    }

    #[inline]
    fn next_double(&mut self) -> f64 {
        self.next_bits(53) as f64 * 2_f64.powi(-53)
    }
}

/// A xoroshiro random factory for creating new generators at specific coordinates or from a string.
///
/// # References
///
/// `net.minecraft.world.level.levelgen.XoroshiroRandomSource.PositionalRandomFactory`
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct XoroshiroRandPositional {
    lo: u64,
    hi: u64,
}

impl XoroshiroRandPositional {
    /// Creates a new generator from the string hash.
    #[inline]
    pub fn from_hash(&self, hash: (u64, u64)) -> XoroshiroRand {
        XoroshiroRand::from_seed_pair(self.lo ^ hash.0, self.hi ^ hash.1)
    }

    /// Creates a new generator from the given seed.
    #[inline]
    pub fn from_seed(&self, seed: i64) -> XoroshiroRand {
        XoroshiroRand::from_seed_pair(self.lo ^ seed as u64, self.hi ^ seed as u64)
    }
}
