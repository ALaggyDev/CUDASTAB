use lower::wrapping::math as m;

use crate::seedfinding::rand::Rand;

/// Java's 48-bit linear congruential generator.
///
/// # References
///
/// `net.minecraft.world.level.levelgen.LegacyRandomSource`
/// `java.util.Random`
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct JavaRand {
    seed: u64,
}

impl JavaRand {
    pub const MULTIPLIER: u64 = 0x5DEECE66D;
    pub const ADDEND: u64 = 0xB;
    pub const MASK: u64 = (1 << 48) - 1;

    /// Creates a generator from an external seed.
    #[inline]
    pub fn new(seed: u64) -> Self {
        Self::from_internal_seed(seed ^ Self::MULTIPLIER)
    }

    /// Creates a generator from an already-scrambled 48-bit state.
    #[inline]
    pub fn from_internal_seed(seed: u64) -> Self {
        Self {
            seed: seed & Self::MASK,
        }
    }

    /// Returns the current 48-bit internal state.
    #[inline]
    pub fn internal_seed(&self) -> u64 {
        self.seed
    }

    /// Forks a new generator.
    #[inline]
    pub fn fork(&mut self) -> Self {
        Self::new(self.next_long() as u64)
    }

    /// Creates a new positional factory.
    #[inline]
    pub fn fork_positional(&mut self) -> JavaRandPositional {
        JavaRandPositional {
            seed: self.next_long() as u64,
        }
    }

    /// Rewinds the generator by one step backward.
    #[inline]
    #[lower::apply(wrapping)]
    pub fn previous(&mut self) {
        self.advance_const::<-1>();
    }

    /// Advances or rewinds the LCG by `steps` steps in logarithmic time.
    #[inline]
    #[lower::apply(wrapping)]
    pub fn advance(&mut self, steps: i64) {
        let (combined_multiplier, combined_addend) = Self::compute_combined(steps);

        self.seed = (combined_multiplier * self.seed + combined_addend) & Self::MASK;
    }

    /// Advances or rewinds the LCG by `STEPS` steps in constant time.
    #[inline]
    #[lower::apply(wrapping)]
    pub fn advance_const<const STEPS: i64>(&mut self) {
        let (combined_multiplier, combined_addend) = const { Self::compute_combined(STEPS) };

        self.seed = (combined_multiplier * self.seed + combined_addend) & Self::MASK;
    }

    #[inline]
    #[lower::apply(wrapping)]
    fn next_bits(&mut self, bits: u32) -> u32 {
        assert!((1..=32).contains(&bits), "bits must be in 1..=32");
        self.seed = (self.seed * Self::MULTIPLIER + Self::ADDEND) & Self::MASK;
        (self.seed >> (48u32 - bits)) as u32
    }

    #[lower::apply(wrapping)]
    const fn compute_combined(steps: i64) -> (u64, u64) {
        let mut steps = steps as u64;
        let mut multiplier = Self::MULTIPLIER;
        let mut addend = Self::ADDEND;
        let mut combined_multiplier = 1_u64;
        let mut combined_addend = 0_u64;

        while steps != 0 {
            if steps & 1 != 0 {
                combined_multiplier = combined_multiplier * multiplier;
                combined_addend = multiplier * combined_addend + addend;
            }
            addend = (multiplier + 1) * addend;
            multiplier = multiplier * multiplier;
            steps >>= 1;
        }

        (combined_multiplier, combined_addend)
    }
}

impl Rand for JavaRand {
    #[inline]
    fn next_int(&mut self) -> i32 {
        self.next_bits(32) as i32
    }

    #[inline]
    fn next_bound(&mut self, bound: i32) -> i32 {
        assert!(bound > 0, "bound must be positive");

        if (bound as u32).is_power_of_two() {
            return ((bound as i64 * self.next_bits(31) as i64) >> 31) as i32;
        }

        loop {
            let bits = self.next_bits(31) as i32;
            let value = bits % bound;
            // Java evaluates this addition as a wrapping signed `int`.
            if m!(bits - value + bound - 1) >= 0 {
                return value;
            }
        }
    }

    #[inline]
    fn next_bool(&mut self) -> bool {
        self.next_bits(1) != 0
    }

    #[inline]
    #[lower::apply(wrapping)]
    fn next_long(&mut self) -> i64 {
        let upper = self.next_bits(32) as i32 as i64;
        let lower = self.next_bits(32) as i32 as i64;
        (upper << 32) + lower
    }

    #[inline]
    fn next_float(&mut self) -> f32 {
        self.next_bits(24) as f32 * 2_f32.powi(-24)
    }

    #[inline]
    fn next_double(&mut self) -> f64 {
        let bits = ((self.next_bits(26) as u64) << 27) | self.next_bits(27) as u64;
        bits as f64 * 2_f64.powi(-53)
    }
}

/// A java random factory for creating new generators at specific coordinates or from a string.
///
/// # References
///
/// `net.minecraft.world.level.levelgen.LegacyRandomSource.PositionalRandomFactory`
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct JavaRandPositional {
    seed: u64,
}

impl JavaRandPositional {
    /// Creates a new generator from the string hash.
    #[inline]
    pub fn from_hash(&self, hash: u32) -> JavaRand {
        JavaRand::new(self.seed ^ (hash as i32 as i64 as u64))
    }

    /// Creates a new generator from the given seed.
    #[inline]
    pub fn from_seed(&self, seed: i64) -> JavaRand {
        JavaRand::new(self.seed ^ seed as u64)
    }
}
