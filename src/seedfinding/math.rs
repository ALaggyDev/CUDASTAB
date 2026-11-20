//! Common math functions.

#[inline]
pub fn smootherstep(x: f64) -> f64 {
    x * x * x * (x * (x * 6.0 - 15.0) + 10.0)
}

#[inline]
pub fn lerp(a1: f64, x0: f64, x1: f64) -> f64 {
    x0 + a1 * (x1 - x0)
}

#[inline]
pub fn lerp2(a1: f64, a2: f64, x00: f64, x10: f64, x01: f64, x11: f64) -> f64 {
    let ab = lerp(a1, x00, x10);
    let cd = lerp(a1, x01, x11);
    lerp(a2, ab, cd)
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn lerp3(
    a1: f64,
    a2: f64,
    a3: f64,
    x000: f64,
    x100: f64,
    x010: f64,
    x110: f64,
    x001: f64,
    x101: f64,
    x011: f64,
    x111: f64,
) -> f64 {
    let ab_cd = lerp2(a1, a2, x000, x100, x010, x110);
    let ef_gh = lerp2(a1, a2, x001, x101, x011, x111);
    lerp(a3, ab_cd, ef_gh)
}
