use crate::seedfinding::math::{lerp3, smootherstep};

/// Computes the perlin noise value at the given coordinates.
pub fn get_value(array: &[u8; 256], raw_x: f32, raw_y: f32, raw_z: f32) -> f32 {
    let (xf, xr) = floor_fract(raw_x);
    let (yf, yr) = floor_fract(raw_y);
    let (zf, zr) = floor_fract(raw_z);

    let x0 = lookup(array, xf) as i32;
    let x1 = lookup(array, xf + 1) as i32;
    let xy00 = lookup(array, x0 + yf) as i32;
    let xy01 = lookup(array, x0 + yf + 1) as i32;
    let xy10 = lookup(array, x1 + yf) as i32;
    let xy11 = lookup(array, x1 + yf + 1) as i32;

    let d000 = grad_dot(lookup(array, xy00 + zf), xr, yr, zr);
    let d100 = grad_dot(lookup(array, xy10 + zf), xr - 1.0, yr, zr);
    let d010 = grad_dot(lookup(array, xy01 + zf), xr, yr - 1.0, zr);
    let d110 = grad_dot(lookup(array, xy11 + zf), xr - 1.0, yr - 1.0, zr);
    let d001 = grad_dot(lookup(array, xy00 + zf + 1), xr, yr, zr - 1.0);
    let d101 = grad_dot(lookup(array, xy10 + zf + 1), xr - 1.0, yr, zr - 1.0);
    let d011 = grad_dot(lookup(array, xy01 + zf + 1), xr, yr - 1.0, zr - 1.0);
    let d111 = grad_dot(lookup(array, xy11 + zf + 1), xr - 1.0, yr - 1.0, zr - 1.0);

    let x_alpha = smootherstep(xr);
    let y_alpha = smootherstep(yr);
    let z_alpha = smootherstep(zr);

    lerp3(
        x_alpha, y_alpha, z_alpha, d000, d100, d010, d110, d001, d101, d011, d111,
    )
}

#[inline]
pub(crate) fn lookup(array: &[u8; 256], i: i32) -> u8 {
    array[(i & 255) as usize]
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
