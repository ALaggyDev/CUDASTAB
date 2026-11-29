//! Random number generators in Minecraft.
//!
//! There are three random number generators in Minecraft, which implement the [Rand] trait:
//! - [JavaRand] (`LegacyRandomSource`, Java random)
//! - [XoroshiroRand] (`XoroshiroRandomSource`, Xoroshiro128++)
//! - [WorldgenRand] (`WorldgenRandom`, a combination of Java random and Xoroshiro128++)
//!
//! Two "positional factories" are also exposed:
//! - [JavaRandPositional]
//! - [XoroshiroRandPositional]
//!
//! # Examples
//!
//! ```
//! use seedfinding::rand::{JavaRand, Rand};
//!
//! let mut rand = JavaRand::new(12345);
//! println!("Random int: {}", rand.next_int());
//! ```
//!
//! # References
//!
//! `net.minecraft.util.RandomSource`
//!
//! `net.minecraft.world.level.levelgen.LegacyRandomSource`
//!
//! `net.minecraft.world.level.levelgen.XoroshiroRandomSource`
//!
//! `net.minecraft.world.level.levelgen.WorldgenRandom`

mod java_rand;
mod xoroshiro_rand;

pub use java_rand::*;
pub use xoroshiro_rand::*;

/// Common operations implemented by Minecraft's random number generators.
///
/// # References
///
/// `net.minecraft.util.RandomSource`
pub trait Rand {
    /// Returns a uniformly distributed integer in `i32::MIN..=i32::MAX`.
    fn next_int(&mut self) -> i32;

    /// Returns a uniformly distributed integer in `0..bound`.
    ///
    /// # Panics
    ///
    /// The function will panic if `bound` is not positive.
    fn next_bound(&mut self, bound: i32) -> i32;

    /// Returns a uniformly distributed boolean.
    fn next_bool(&mut self) -> bool;

    /// Returns a uniformly distributed long integer in `i64::MIN..=i64::MAX`.
    fn next_long(&mut self) -> i64;

    /// Returns a uniformly distributed floating point number in `0.0..1.0`.
    fn next_float(&mut self) -> f32;

    /// Returns a uniformly distributed floating point number in `0.0..1.0`.
    fn next_double(&mut self) -> f64;

    /// Returns a normally distributed floating point number with mean 0.0 and standard deviation 1.0.
    ///
    /// Takes a [GaussianContainer] to store the second value of the pair.
    fn next_gaussian(&mut self, container: &mut GaussianContainer) -> f64 {
        // `GaussianContainer` is conceptually equivalent to `Option<f64>`,
        // we simply use `f64::NAN` to represent the `None` state to save 8 bytes of space.
        if container.0.to_bits() != f64::NAN.to_bits() {
            let value = container.0;
            container.0 = f64::NAN;
            value
        } else {
            let mut u1 = 0.0;
            let mut u2 = 0.0;
            let mut s = 0.0;

            while s >= 1.0 || s == 0.0 {
                u1 = 2.0 * self.next_double() - 1.0;
                u2 = 2.0 * self.next_double() - 1.0;
                s = u1 * u1 + u2 * u2;
            }

            let multiplier = (-2.0 * s.ln() / s).sqrt();
            container.0 = u2 * multiplier;
            u1 * multiplier
        }
    }
}

/// A container to store the second value of a Gaussian pair.
///
/// Uses in conjunction with [Rand::next_gaussian].
#[derive(Clone, Debug)]
pub struct GaussianContainer(f64);

impl GaussianContainer {
    #[inline]
    pub fn new() -> Self {
        Self(f64::NAN)
    }
}

impl Default for GaussianContainer {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}
