//! Common math functions.

#[inline]
pub fn smootherstep(x: f32) -> f32 {
    x * x * x * (x * (x * 6.0 - 15.0) + 10.0)
}

#[inline]
pub fn lerp(a1: f32, x0: f32, x1: f32) -> f32 {
    x0 + a1 * (x1 - x0)
}

#[inline]
pub fn lerp2(a1: f32, a2: f32, x00: f32, x10: f32, x01: f32, x11: f32) -> f32 {
    let ab = lerp(a1, x00, x10);
    let cd = lerp(a1, x01, x11);
    lerp(a2, ab, cd)
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn lerp3(
    a1: f32,
    a2: f32,
    a3: f32,
    x000: f32,
    x100: f32,
    x010: f32,
    x110: f32,
    x001: f32,
    x101: f32,
    x011: f32,
    x111: f32,
) -> f32 {
    let ab_cd = lerp2(a1, a2, x000, x100, x010, x110);
    let ef_gh = lerp2(a1, a2, x001, x101, x011, x111);
    lerp(a3, ab_cd, ef_gh)
}
