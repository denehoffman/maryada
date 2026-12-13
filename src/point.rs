//! Binary64 scalar counterparts of the real interval operations.
//!
//! For finite inputs in the real domain of an operation, the matching
//! interval operation encloses its scalar result. This covers any input in
//! the box, including its interior. An infinite result due to overflow is
//! indicated by an infinite endpoint. Intervals identify both signs of zero.
//!
//! ```
//! use maryada::{EnclosureOps, Interval, IntervalOps, expm1, point};
//!
//! let xs = Interval::new(-1e-8, 1e-8);
//! assert!(expm1(xs).contains(point::expm1(1e-12)));
//! assert!(xs.sin().contains(point::sin(-1e-9)));
//! ```
//!
//! The guarantee assumes binary64 operations in round-to-nearest, ties-to-even
//! mode with gradual underflow and no excess precision. It applies to the
//! functions in this module. Other math libraries can round differently.
//! See [`atan2`] for the branch cut and [`pow`] for the real power domain.
//! Outside the real domain, NaNs and infinities carry no enclosure guarantee.

use crate::{
    DotLengthMismatch,
    rounding::{ExactSum, WideFloatClass},
};

// Keep the public signatures specific to binary64. In particular a generic
// re-export would also accept f32 values with a different rounding lattice.
macro_rules! unary {
    ($($name:ident => $kernel:path, $doc:literal;)*) => {$(
        #[doc = $doc]
        #[inline]
        #[must_use]
        pub fn $name(x: f64) -> f64 {
            $kernel(x)
        }
    )*};
}

unary! {
    sqrt => fpmath::sqrt, "Returns the nonnegative square root, preserving signed zero.";
    exp => fpmath::exp, "Returns `e^x`.";
    expm1 => fpmath::exp_m1, "Returns `e^x - 1` accurately near zero, preserving signed zero.";
    exp2 => fpmath::exp2, "Returns `2^x`.";
    exp10 => fpmath::exp10, "Returns `10^x`.";
    log => fpmath::ln, "Returns the natural logarithm. Both signs of zero give negative infinity.";
    log1p => fpmath::ln_1p, "Returns the natural logarithm of `1 + x` accurately near zero.";
    log2 => fpmath::log2, "Returns the base-two logarithm.";
    log10 => fpmath::log10, "Returns the base-ten logarithm.";
    sin => fpmath::sin, "Returns the sine of an angle in radians.";
    cos => fpmath::cos, "Returns the cosine of an angle in radians.";
    tan => fpmath::tan, "Returns the tangent of an angle in radians.";
    asin => fpmath::asin, "Returns the inverse sine in radians.";
    acos => fpmath::acos, "Returns the inverse cosine in radians.";
    atan => fpmath::atan, "Returns the inverse tangent in radians.";
    sinh => fpmath::sinh, "Returns the hyperbolic sine.";
    cosh => fpmath::cosh, "Returns the hyperbolic cosine.";
    tanh => fpmath::tanh, "Returns the hyperbolic tangent.";
    asinh => fpmath::asinh, "Returns the inverse hyperbolic sine.";
    acosh => fpmath::acosh, "Returns the inverse hyperbolic cosine.";
    atanh => fpmath::atanh, "Returns the inverse hyperbolic tangent.";
    ceil => libm::ceil, "Rounds toward positive infinity.";
    floor => libm::floor, "Rounds toward negative infinity.";
    trunc => libm::trunc, "Rounds toward zero.";
    round_ties_to_even => libm::roundeven, "Rounds to nearest with ties to even.";
    round_ties_to_away => libm::round, "Rounds to nearest with ties away from zero.";
}

/// Returns the additive inverse.
#[must_use]
pub const fn neg(x: f64) -> f64 {
    -x
}

/// Returns the sum.
#[must_use]
pub const fn add(x: f64, y: f64) -> f64 {
    x + y
}

/// Returns the difference.
#[must_use]
pub const fn sub(x: f64, y: f64) -> f64 {
    x - y
}

/// Returns the product.
#[must_use]
pub const fn mul(x: f64, y: f64) -> f64 {
    x * y
}

/// Returns the quotient.
#[must_use]
pub const fn div(x: f64, y: f64) -> f64 {
    x / y
}

/// Returns the reciprocal.
#[must_use]
pub const fn recip(x: f64) -> f64 {
    1.0 / x
}

/// Returns the square.
#[must_use]
pub const fn sqr(x: f64) -> f64 {
    x * x
}

/// Returns `x * y + z` with a single rounding.
#[inline]
#[must_use]
pub fn fma(x: f64, y: f64, z: f64) -> f64 {
    libm::fma(x, y, z)
}

/// Returns the Euclidean norm of `(x, y)`.
#[inline]
#[must_use]
pub fn hypot(x: f64, y: f64) -> f64 {
    fpmath::hypot(x, y)
}

/// Returns the absolute value.
#[must_use]
pub const fn abs(x: f64) -> f64 {
    x.abs()
}

/// Returns the smaller argument.
#[must_use]
pub const fn min(x: f64, y: f64) -> f64 {
    x.min(y)
}

/// Returns the larger argument.
#[must_use]
pub const fn max(x: f64, y: f64) -> f64 {
    x.max(y)
}

/// Returns −1, 0 or 1, preserving signed zero.
#[must_use]
pub const fn sign(x: f64) -> f64 {
    if x == 0.0 { x } else { x.signum() }
}

/// Raises `x` to an integer power. The zeroth power is one, including at zero.
#[inline]
#[must_use]
pub fn pown(x: f64, n: i32) -> f64 {
    fpmath::powi(x, n)
}

/// Raises a positive base to a real power. Zero is allowed for positive
/// exponents. Other inputs outside the domain of [`crate::pow`] give NaN.
/// Use [`pown`] for integer powers of negative bases.
#[inline]
#[must_use]
pub fn pow(x: f64, y: f64) -> f64 {
    if x > 0.0 {
        fpmath::pow(x, y)
    } else if x == 0.0 && y > 0.0 {
        0.0
    } else {
        f64::NAN
    }
}

/// Returns the sine and cosine of an angle in radians, in that order.
#[inline]
#[must_use]
pub fn sin_cos(x: f64) -> (f64, f64) {
    fpmath::sin_cos(x)
}

/// Returns `(sin(π x), cos(π x))` with exact axis values at half-integers.
///
/// For `x` in `xs`, the ordinary sine and cosine of `xs * Interval::PI`
/// enclose the pair. Use `sinpi_cospi(2.0 * u)` for a fraction of a turn.
#[inline]
#[must_use]
pub fn sinpi_cospi(x: f64) -> (f64, f64) {
    fpmath::sinpi_cospi(x)
}

/// Returns the angle of `(x, y)` in radians in (−π, π].
///
/// As in [`crate::atan2`], either sign of zero on the negative real axis
/// selects +π. The origin has no angle and gives NaN.
#[inline]
#[must_use]
pub fn atan2(y: f64, x: f64) -> f64 {
    if y == 0.0 && x == 0.0 {
        f64::NAN
    } else if y == 0.0 && x < 0.0 {
        core::f64::consts::PI
    } else {
        fpmath::atan2(y, x)
    }
}

/// Sums finite terms exactly and rounds once to nearest, ties to even.
/// An empty slice gives zero. Nonfinite operands give NaN.
#[must_use]
pub fn sum(terms: &[f64]) -> f64 {
    let mut acc = ExactSum::new();
    for &term in terms {
        if !term.is_finite() {
            return f64::NAN;
        }
        acc.add(term);
    }
    acc.finish_nearest()
}

/// Sums exact products and rounds once to nearest, ties to even.
/// Empty slices give zero. Nonfinite operands give NaN.
///
/// # Errors
///
/// Returns [`DotLengthMismatch`] if the slice lengths differ.
pub fn dot(left: &[f64], right: &[f64]) -> Result<f64, DotLengthMismatch> {
    if left.len() != right.len() {
        return Err(DotLengthMismatch {
            left: left.len(),
            right: right.len(),
        });
    }
    let mut acc = ExactSum::new();
    for (&a, &b) in left.iter().zip(right) {
        if !a.is_finite() || !b.is_finite() {
            return Ok(f64::NAN);
        }
        acc.add_product(WideFloatClass::exact_product(a, b));
    }
    Ok(acc.finish_nearest())
}
