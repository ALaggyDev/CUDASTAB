use std::mem::transmute;

mod rtree_26_3;
pub use rtree_26_3::{NODES, ORDER, PARAMS, STEPS};

use crate::seedfinding::biome_id::BiomeID;

/// Finds the biome closest to the target point in the 6D space.
/// Optionally, a leaf node that is close to the target can be provided to speed up the search.
pub fn search(target: &[i32; 6], close_idx: u32) -> (BiomeID, u32) {
    let (a, b) = if close_idx != 0 {
        (close_idx, get_distance(target, close_idx))
    } else {
        (0, u64::MAX)
    };

    let leaf_idx = get_node(target, 0, 0, a, b);
    let leaf = NODES[leaf_idx as usize];

    let biome_id = unsafe { transmute(((leaf >> 48) & 0xFF) as u8) };

    (biome_id, leaf_idx)
}

/// Finds the closest leaf to the target point within this node.
fn get_node(target: &[i32; 6], node_idx: u32, depth: usize, close_idx: u32, close_dx: u64) -> u32 {
    // This is a leaf node, return itself.
    if STEPS[depth] == 0 {
        return node_idx;
    }

    // Find the correct step and depth.
    let mut step;
    let mut new_depth = depth;
    loop {
        step = STEPS[new_depth];
        new_depth += 1;
        if node_idx + step < NODES.len() as u32 {
            break;
        }
    }

    let node = NODES[node_idx as usize];
    let mut child_idx = (node >> 48) as u32;

    let mut closest_idx = close_idx;
    let mut ds = close_dx;

    for _ in 0..ORDER {
        // Compute the distance between the target point and the child node.
        let child_ds = get_distance(target, child_idx);

        if child_ds < ds {
            // Child node may be closer to the target point, recurse into it.
            let leaf_idx = get_node(target, child_idx, new_depth, closest_idx, ds);

            // Compute the distance between the target point and the leaf node.
            let leaf_ds = if child_idx == leaf_idx {
                child_ds
            } else {
                get_distance(target, leaf_idx)
            };

            if leaf_ds < ds {
                closest_idx = leaf_idx;
                ds = leaf_ds;
            }
        }

        child_idx += step;
        if child_idx >= NODES.len() as u32 {
            break;
        }
    }

    closest_idx
}

/// Calculates the squared distance between the target point and a node in the RTree.
fn get_distance(target: &[i32; 6], node_idx: u32) -> u64 {
    let node = NODES[node_idx as usize];
    let mut distance = 0;

    for i in 0..6 {
        let param_idx = ((node >> (i * 8)) & 0xFF) as usize;
        let param = PARAMS[param_idx];

        // Compute the distance between the target value and the parameter range.
        let above = target[i] - param.1;
        let below = param.0 - target[i];
        let raw = if above > 0 { above } else { below.max(0) } as i64;

        distance += raw * raw;
    }

    distance as u64
}

pub fn quantize(value: f32) -> i32 {
    // Round towards zero
    unsafe { (value * 10000.0).to_int_unchecked() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rtree() {
        search(&[12312, 10123, -1239, 123, 0, 12331], 0);
    }
}
