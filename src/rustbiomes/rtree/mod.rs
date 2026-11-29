//! Overworld biome tables.
//!
//! # How biome lookup works
//!
//! The six noise values (temperature, humidity, continentalness, erosion, depth, weirdness) form a 6D space
//! where each dimension corresponds to one of these noise values.
//! A `Climate.ParameterPoint` defines a biome and an axis-aligned box in this 6D space.
//! A biome can have multiple `Climate.ParameterPoint`.
//!
//! To determine the biome, Minecraft simply finds the closest `Climate.ParameterPoint` to the target noise values and outputs its biome.
//!
//! A [R-Tree](https://en.wikipedia.org/wiki/R-tree) is used to speed up the biome lookup.
//! A equally valid approach is to simply iterate through all `Climate.ParameterPoint` and find the closest one:
//! ```skip
//! PARAMETER_POINTS.iter().min_by_key(|&point| point.distance(target)).unwrap()
//! ```
//!
//! Currently, the R-Trees in this crate are directly ported from cubiomes, but this will change in the future.
//!
//! # Caveats
//!
//! Due to the bug [MC-241546](https://bugs.mojang.com/browse/MC/issues/MC-241546),
//! the biome lookup can yield different biomes when there are multiple closest `Climate.ParameterPoint`
//! to the target noise values (The original bug description is inaccurate).
//! Unfortunately there really isn't a good way to approach this bug - currently this implementation does NOT
//! guarantee any tie-breaking resolution order.
//!
//! # References
//!
//! `net.minecraft.world.level.biome.Climate.RTree`

use num_traits::FromPrimitive;

use crate::rustbiomes::biome_id::BiomeID;

pub mod rtree_1_18;
pub mod rtree_1_19;
pub mod rtree_1_19_3;
pub mod rtree_1_20;
pub mod rtree_1_21_4;
pub mod rtree_1_21_5;
pub mod rtree_26_2;
pub mod rtree_26_3;

// NOTE: UPDATE RTREE HERE
const RTREE: RTree = rtree_26_3::RTREE;

pub fn search(target: &[i32; 6]) -> BiomeID {
    RTREE.search(target, 0).0
}

pub fn search_with_hint(target: &[i32; 6], nearby_idx: u16) -> (BiomeID, u16) {
    RTREE.search(target, nearby_idx)
}

/// A R-Tree data structure for efficient biome lookup.
///
/// # References
///
/// `net.minecraft.world.level.biome.Climate.RTree`
#[derive(Clone, Debug)]
pub struct RTree<'a> {
    /// The parameter ranges.
    params: &'a [(i32, i32)],
    /// The nodes of the R-Tree.
    nodes: &'a [u64],
}

const LEAF_MARKER: usize = 0xFF00;

impl<'a> RTree<'a> {
    /// Creates a new R-Tree, while checking that the parameters and nodes are valid.
    pub const fn new(params: &'a [(i32, i32)], nodes: &'a [u64]) -> Self {
        assert!(nodes.len() < LEAF_MARKER - 1);

        let mut i = 0;
        while i < nodes.len() {
            let node = nodes[i];
            let payload = (node >> 48) as usize;

            // Check the parameter indices are within bounds.
            assert!(((node & 0xFF) as usize) < params.len());
            assert!((((node >> 8) & 0xFF) as usize) < params.len());
            assert!((((node >> 16) & 0xFF) as usize) < params.len());
            assert!((((node >> 24) & 0xFF) as usize) < params.len());
            assert!((((node >> 32) & 0xFF) as usize) < params.len());
            assert!((((node >> 40) & 0xFF) as usize) < params.len());

            if payload >= LEAF_MARKER {
                // A leaf node.
                // TODO: Check that the biome ID is valid in const context.
            } else {
                // A subtree.
                assert!(i < payload && payload <= nodes.len());
            }

            i += 1;
        }

        RTree { params, nodes }
    }

    /// Finds the closest biome and returns its leaf index.
    ///
    /// Either set `nearby_idx` to 0, or provide a nearby leaf index to speed up the search.
    pub fn search(&self, target: &[i32; 6], nearby_idx: u16) -> (BiomeID, u16) {
        let best_idx = nearby_idx as usize;
        let best_dx = if nearby_idx == 0 {
            u64::MAX
        } else {
            self.get_distance(target, self.nodes[best_idx])
        };

        let leaf_idx = self.find_leaf(target, best_idx, best_dx);

        let biome = BiomeID::from_u64((self.nodes[leaf_idx] >> 48) & 0xFF).unwrap();

        (biome, leaf_idx as u16)
    }

    fn find_leaf(&self, target: &[i32; 6], mut best_idx: usize, mut best_dx: u64) -> usize {
        let mut index = 1;

        while index < self.nodes.len() {
            let node = self.nodes[index];
            let distance = self.get_distance(target, node);

            let payload = (node >> 48) as usize;

            // The `(index < best_idx && distance == best_dx)` condition is used to break ties correctly.
            // Remove it to restore the original broken tie-breaking behavior in Minecraft (MC-241546).
            if distance < best_dx || (index < best_idx && distance == best_dx) {
                // Closest yet. If it's a leaf, update the closest.
                if payload >= LEAF_MARKER {
                    // A leaf. Update the closest index and distance.
                    best_idx = index;
                    if distance == 0 {
                        break;
                    }
                    best_dx = distance;
                }
                // Step to the next node.
                index += 1;
            } else {
                // Not closest. Skip this node or subtree.
                index = if payload >= LEAF_MARKER {
                    // A leaf. Step to the next node.
                    index + 1
                } else {
                    // A subtree. Skip the subtree.
                    payload
                };
            }
        }

        best_idx
    }

    /// Calculates the squared distance between the target point and a node in the R-Tree.
    #[inline(always)]
    fn get_distance(&self, target: &[i32; 6], node: u64) -> u64 {
        let mut distance: u64 = 0;

        for i in 0..6 {
            let param_idx = ((node >> (i * 8)) & 0xFF) as usize;
            // SAFETY: The bounds are checked in the constructor.
            let param = unsafe { self.params.get_unchecked(param_idx) };

            // Compute the distance between the target value and the parameter range.
            let above = target[i] - param.1;
            let below = param.0 - target[i];
            let raw = above.max(below).max(0) as u64;

            distance += raw * raw;
        }

        distance
    }
}

pub fn quantize(value: f32) -> i32 {
    // Round towards zero
    unsafe { (value * 10000.0).to_int_unchecked() }
}
