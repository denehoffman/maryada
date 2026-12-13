use core::{
    cmp::Ordering,
    f64::consts::{FRAC_PI_2, FRAC_PI_4, LN_2, LN_10, PI, TAU},
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Direction {
    Down,
    Up,
}

impl Direction {
    #[inline]
    const fn exact_zero(self) -> f64 {
        match self {
            Self::Down => -0.0,
            Self::Up => 0.0,
        }
    }

    const fn opposite(self) -> Self {
        match self {
            Self::Down => Self::Up,
            Self::Up => Self::Down,
        }
    }

    const fn constant_bound(self, value: f64) -> f64 {
        match self {
            Self::Down => value.next_down(),
            Self::Up => value.next_up(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum FloatClass {
    Zero { negative: bool },
    Finite(Dyadic),
    Infinity { negative: bool },
    NaN,
}

#[derive(Clone, Copy, Debug)]
pub struct Dyadic {
    pub negative: bool,
    pub significand: u64,
    pub exponent: i32,
}

impl Dyadic {
    #[inline]
    #[allow(clippy::arithmetic_side_effects)]
    const fn normalize(&self) -> Self {
        let mut value = Self {
            negative: self.negative,
            significand: self.significand,
            exponent: self.exponent,
        };
        let bits = 64 - value.significand.leading_zeros();
        let shift = 53 - bits;
        value.significand <<= shift;
        value.exponent -= shift.cast_signed();
        value
    }
}

#[derive(Clone, Copy, Debug)]
pub enum WideFloatClass {
    Zero { negative: bool },
    Finite(WideDyadic),
    Infinity { negative: bool },
    NaN,
}

#[derive(Clone, Copy, Debug)]
pub struct WideDyadic {
    negative: bool,
    significand: u128,
    exponent: i32,
}

impl From<Dyadic> for WideDyadic {
    fn from(value: Dyadic) -> Self {
        Self {
            negative: value.negative,
            significand: u128::from(value.significand),
            exponent: value.exponent,
        }
    }
}

// These checked conversions enforce exact-arithmetic representation
// invariants; failure would indicate a bug in the preceding bounds proofs.
#[allow(clippy::arithmetic_side_effects, clippy::expect_used)]
impl WideDyadic {
    /// Central binary64 rounding and packing operation.
    ///
    /// `sticky` means additional discarded nonzero bits exist below the
    /// supplied significand.
    fn pack(&self, sticky: bool, direction: Direction) -> f64 {
        #[inline]
        const fn overflow(negative: bool, direction: Direction) -> f64 {
            let sign = (if negative { 1_u64 } else { 0 }) << 63;

            let toward_infinity = match direction {
                Direction::Down => negative,
                Direction::Up => !negative,
            };

            let magnitude = if toward_infinity {
                0x7ff0_0000_0000_0000
            } else {
                0x7fef_ffff_ffff_ffff
            };

            f64::from_bits(sign | magnitude)
        }

        #[inline]
        fn round_right(
            significand: u128,
            shift: u32,
            sticky: bool,
            negative: bool,
            direction: Direction,
        ) -> u128 {
            let truncated = significand.checked_shr(shift).unwrap_or(0);
            let discarded = match shift {
                0 => false,
                1..=127 => {
                    let mask = (1u128 << shift) - 1;
                    significand & mask != 0
                }
                _ => significand != 0,
            };
            let inexact = sticky || discarded;
            let increment_magnitude = inexact
                && match direction {
                    Direction::Down => negative,
                    Direction::Up => !negative,
                };
            truncated + u128::from(increment_magnitude)
        }
        let sign = u64::from(self.negative) << 63;
        assert!(
            self.significand != 0 || !sticky,
            "zero significand cannot have an unspecified nonzero tail",
        );
        if self.significand == 0 {
            return f64::from_bits(sign);
        }
        let bit_length = 128i64 - i64::from(self.significand.leading_zeros());
        let mut top_exponent = i64::from(self.exponent) + bit_length - 1;
        if top_exponent > 1023 {
            return overflow(self.negative, direction);
        }
        let subnormal = top_exponent < -1022;
        let quantum_exponent = if subnormal { -1074 } else { top_exponent - 52 };
        let shift = quantum_exponent - i64::from(self.exponent);
        assert!(
            !sticky || shift >= 0,
            "sticky information is insufficient when left-shifting",
        );
        let mut rounded = if shift >= 0 {
            round_right(
                self.significand,
                u32::try_from(shift).expect("right shift must fit in u32"),
                sticky,
                self.negative,
                direction,
            )
        } else {
            self.significand << u32::try_from(-shift).expect("left shift must fit in u32")
        };
        if subnormal {
            debug_assert!(rounded <= 1u128 << 52);
            let rounded = u64::try_from(rounded).expect("subnormal significand fits in u64");
            return f64::from_bits(sign | rounded);
        }
        if rounded == 1u128 << 53 {
            rounded >>= 1;
            top_exponent += 1;
            if top_exponent > 1023 {
                return overflow(self.negative, direction);
            }
        }
        debug_assert!(((1u128 << 52)..(1u128 << 53)).contains(&rounded));
        let biased_exponent =
            u64::try_from(top_exponent + 1023).expect("validated binary64 exponent");
        let rounded = u64::try_from(rounded).expect("normal significand fits in u64");
        f64::from_bits(sign | (biased_exponent << 52) | (rounded & ((1u64 << 52) - 1)))
    }

    fn round_sum(x: Self, y: Self, direction: Direction) -> f64 {
        if x.negative == y.negative {
            Self::round_same_sign_sum(x, y, direction)
        } else {
            match Self::magnitude_cmp(x, y) {
                Ordering::Equal => direction.exact_zero(),

                Ordering::Greater => Self::round_difference(x, y, direction),

                Ordering::Less => Self::round_difference(y, x, direction),
            }
        }
    }

    fn round_same_sign_sum(x: Self, y: Self, direction: Direction) -> f64 {
        // Retain a 127-bit fixed-point window. The operand with the
        // greatest top exponent is represented exactly; the other may
        // contribute a sticky tail.
        let top = x.top_exponent().max(y.top_exponent());
        let quantum = top - 126;
        let (x_significand, x_sticky) = Self::project(x, quantum);
        let (y_significand, y_sticky) = Self::project(y, quantum);
        debug_assert!(!(x_sticky && y_sticky));
        Self {
            negative: x.negative,
            significand: x_significand + y_significand,
            exponent: i32::try_from(quantum).expect("FMA exponent fits in i32"),
        }
        .pack(x_sticky || y_sticky, direction)
    }

    fn round_difference(larger: Self, smaller: Self, direction: Direction) -> f64 {
        debug_assert_eq!(Self::magnitude_cmp(larger, smaller), Ordering::Greater,);
        let quantum = larger.top_exponent() - 126;
        let (larger_significand, larger_sticky) = Self::project(larger, quantum);
        let (smaller_significand, smaller_sticky) = Self::project(smaller, quantum);
        // The larger operand determines the window and is exact.
        debug_assert!(!larger_sticky);
        let difference = larger_significand - smaller_significand;
        if smaller_sticky {
            // If the discarded part is ε, with 0 < ε < 1:
            //
            //     A - (B + ε)
            //       = (A - B - 1) + (1 - ε)
            //
            // This converts a negative discarded correction into the
            // positive-tail convention expected by pack().
            assert!(difference > 1);
            Self {
                negative: larger.negative,
                significand: difference - 1,
                exponent: i32::try_from(quantum).expect("FMA exponent fits in i32"),
            }
            .pack(true, direction)
        } else {
            debug_assert_ne!(difference, 0);
            Self {
                negative: larger.negative,
                significand: difference,
                exponent: i32::try_from(quantum).expect("FMA exponent fits in i32"),
            }
            .pack(false, direction)
        }
    }

    fn project(value: Self, quantum: i64) -> (u128, bool) {
        let shift = i64::from(value.exponent) - quantum;
        if shift >= 0 {
            let shift = u32::try_from(shift).expect("projection shift fits in u32");
            debug_assert!(shift < 128);
            (value.significand << shift, false)
        } else {
            let shift = u32::try_from(-shift).expect("projection shift fits in u32");
            let truncated = value.significand.checked_shr(shift).unwrap_or(0);
            let discarded = match shift {
                0 => false,
                1..=127 => {
                    let mask = (1_u128 << shift) - 1;
                    value.significand & mask != 0
                }
                _ => value.significand != 0,
            };
            (truncated, discarded)
        }
    }

    fn magnitude_cmp(x: Self, y: Self) -> Ordering {
        match x.top_exponent().cmp(&y.top_exponent()) {
            Ordering::Equal => {}
            ordering => return ordering,
        }
        let common_exponent = x.exponent.min(y.exponent);
        let x_shift = u32::try_from(x.exponent - common_exponent).expect("nonnegative shift");
        let y_shift = u32::try_from(y.exponent - common_exponent).expect("nonnegative shift");
        debug_assert!(x_shift < 128);
        debug_assert!(y_shift < 128);
        (x.significand << x_shift).cmp(&(y.significand << y_shift))
    }

    fn top_exponent(&self) -> i64 {
        debug_assert_ne!(self.significand, 0);
        let bit_length = 128 - self.significand.leading_zeros();
        i64::from(self.exponent) + i64::from(bit_length) - 1
    }
}

impl FloatClass {
    /// Exact binary64 decomposition.
    ///
    /// finite value = (-1)^negative * significand * 2^exponent
    // The exponent field is masked to eleven bits before this conversion.
    #[allow(
        clippy::arithmetic_side_effects,
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    pub const fn new(value: f64) -> Self {
        let bits = value.to_bits();
        let negative = bits >> 63 != 0;
        let raw_exp = ((bits >> 52) & 0x7ff) as i32;
        let fraction = bits & ((1u64 << 52) - 1);
        match (raw_exp, fraction) {
            (0, 0) => Self::Zero { negative },
            (0, _) => Self::Finite(Dyadic {
                negative,
                significand: fraction,
                exponent: -1074,
            }),
            (0x7ff, 0) => Self::Infinity { negative },
            (0x7ff, _) => Self::NaN,
            _ => Self::Finite(Dyadic {
                negative,
                significand: fraction | (1u64 << 52),
                exponent: raw_exp - 1075,
            }),
        }
    }
}

impl WideFloatClass {
    #[allow(clippy::arithmetic_side_effects)]
    pub(crate) fn exact_product(x: f64, y: f64) -> Self {
        match (FloatClass::new(x), FloatClass::new(y)) {
            (FloatClass::NaN, _)
            | (_, FloatClass::NaN)
            | (FloatClass::Zero { .. }, FloatClass::Infinity { .. })
            | (FloatClass::Infinity { .. }, FloatClass::Zero { .. }) => Self::NaN,
            (
                FloatClass::Infinity { negative: x },
                FloatClass::Infinity { negative: y }
                | FloatClass::Finite(Dyadic { negative: y, .. }),
            )
            | (
                FloatClass::Finite(Dyadic { negative: x, .. }),
                FloatClass::Infinity { negative: y },
            ) => Self::Infinity { negative: x ^ y },
            (
                FloatClass::Zero { negative: x },
                FloatClass::Zero { negative: y } | FloatClass::Finite(Dyadic { negative: y, .. }),
            )
            | (FloatClass::Finite(Dyadic { negative: x, .. }), FloatClass::Zero { negative: y }) => {
                Self::Zero { negative: x ^ y }
            }
            (FloatClass::Finite(x), FloatClass::Finite(y)) => Self::Finite(WideDyadic {
                negative: x.negative ^ y.negative,

                // Each input has at most 53 significand bits,
                // so the exact product has at most 106 bits.
                significand: u128::from(x.significand) * u128::from(y.significand),

                exponent: x.exponent + y.exponent,
            }),
        }
    }

    pub(crate) fn interval_product(x: f64, y: f64, _: Direction) -> Self {
        if x == 0.0 || y == 0.0 {
            Self::Zero { negative: false }
        } else {
            Self::exact_product(x, y)
        }
    }

    // The two candidates for a mixed-sign product bound have the same
    // nonzero sign. The larger magnitude is the outward choice.
    pub(crate) fn outward(self, other: Self, _: Direction) -> Self {
        match (self, other) {
            (Self::Infinity { .. }, _) | (_, Self::Zero { .. }) => self,
            (_, Self::Infinity { .. }) | (Self::Zero { .. }, _) => other,
            (Self::Finite(a), Self::Finite(b)) if WideDyadic::magnitude_cmp(a, b).is_lt() => other,
            _ => self,
        }
    }
}

// Round the sum of two exact finite products. Keeping both products wide also
// permits cancellation when an individual product would overflow binary64.
#[cfg(feature = "complex")]
pub fn two_product_bounds(left: (f64, f64), right: (f64, f64)) -> (f64, f64) {
    use WideFloatClass::{Finite, Zero};
    let round = |value: WideDyadic| {
        (
            value.pack(false, Direction::Down),
            value.pack(false, Direction::Up),
        )
    };
    match (
        WideFloatClass::exact_product(left.0, left.1),
        WideFloatClass::exact_product(right.0, right.1),
    ) {
        (Finite(a), Finite(b)) => (
            WideDyadic::round_sum(a, b, Direction::Down),
            WideDyadic::round_sum(a, b, Direction::Up),
        ),
        (Finite(value), Zero { .. }) | (Zero { .. }, Finite(value)) => round(value),
        (Zero { .. }, Zero { .. }) => (-0.0, 0.0),
        _ => (f64::NAN, f64::NAN),
    }
}

// Binary64 products are multiples of 2^-2148 and have magnitude below 2^2048.
// A slice has at most 2^64 - 1 terms, which puts each sign total below 2^2112.
const SUM_EXPONENT: i32 = -2148;
const SUM_WORDS: usize = 67;

#[cfg(feature = "linalg")]
pub fn pack_integer(value: i128, exponent: i32, direction: Direction) -> f64 {
    WideDyadic {
        negative: value < 0,
        significand: value.unsigned_abs(),
        exponent,
    }
    .pack(false, direction)
}

pub struct ExactSum {
    positive: [u64; SUM_WORDS],
    negative: [u64; SUM_WORDS],
    infinite: bool,
}

impl ExactSum {
    pub(crate) const fn new() -> Self {
        Self {
            positive: [0; SUM_WORDS],
            negative: [0; SUM_WORDS],
            infinite: false,
        }
    }

    pub(crate) fn add(&mut self, value: f64) {
        match FloatClass::new(value) {
            FloatClass::Finite(value) => self.add_finite(value.into()),
            FloatClass::Infinity { .. } => self.infinite = true,
            _ => {}
        }
    }

    pub(crate) fn add_product(&mut self, product: WideFloatClass) {
        match product {
            WideFloatClass::Finite(value) => self.add_finite(value),
            WideFloatClass::Infinity { .. } => self.infinite = true,
            _ => {}
        }
    }

    // Compare the finite contributions in the accumulator.
    pub(crate) fn sign(&self) -> Ordering {
        self.positive.iter().rev().cmp(self.negative.iter().rev())
    }

    // The shift is between 0 and 4090. Exactly three limbs suffice for
    // the shifted significand. Any carry fits in the sign total above.
    #[allow(
        clippy::arithmetic_side_effects,
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::expect_used
    )]
    fn add_finite(&mut self, value: WideDyadic) {
        if self.infinite {
            return;
        }
        let offset = usize::try_from(value.exponent - SUM_EXPONENT).expect("nonnegative shift");
        let shift = offset % 64;
        let low = value.significand as u64;
        let high = (value.significand >> 64) as u64;
        let addends = if shift == 0 {
            [low, high, 0]
        } else {
            [
                low << shift,
                (high << shift) | (low >> (64 - shift)),
                high >> (64 - shift),
            ]
        };
        let total = if value.negative {
            &mut self.negative
        } else {
            &mut self.positive
        };
        let mut words = total.iter_mut().skip(offset / 64);
        let mut carry = false;
        for (word, addend) in words.by_ref().zip(addends) {
            let (sum, carry_addend) = word.overflowing_add(addend);
            let (sum, carry_in) = sum.overflowing_add(u64::from(carry));
            *word = sum;
            carry = carry_addend || carry_in;
        }
        for word in words {
            if !carry {
                break;
            }
            let (sum, next_carry) = word.overflowing_add(1);
            *word = sum;
            carry = next_carry;
        }
        // A sum iterator is not limited to a slice's length. Even with
        // maximum-magnitude binary64 summands, exhausting a bank takes
        // over 2^1116 additions. Check the carry to prevent wraparound.
        assert!(!carry, "exact reduction accumulator overflow");
    }

    pub(crate) fn finish(self, direction: Direction) -> f64 {
        if self.infinite {
            return infinity(direction == Direction::Down);
        }
        self.finite_parts().map_or_else(
            || direction.exact_zero(),
            |(value, sticky)| value.pack(sticky, direction),
        )
    }

    // The leading two words retain the rounding bit even at a word
    // boundary. All less significant bits contribute to the sticky flag.
    #[allow(clippy::arithmetic_side_effects)]
    pub(crate) fn finish_nearest(self) -> f64 {
        let Some((value, sticky)) = self.finite_parts() else {
            return 0.0;
        };
        let top = value.top_exponent();
        let shift = (top - 52).max(-1074) - i64::from(value.exponent);
        let away = if top > 1023 {
            true
        } else if (1..=128).contains(&shift) {
            let half = 1_u128 << (shift - 1);
            let odd = value.significand & (half << 1) != 0;
            value.significand & half != 0 && (sticky || odd || value.significand & (half - 1) != 0)
        } else {
            // Exact, or strictly below half the smallest subnormal.
            false
        };
        let direction = if away == value.negative {
            Direction::Down
        } else {
            Direction::Up
        };
        value.pack(sticky, direction)
    }

    #[allow(clippy::arithmetic_side_effects, clippy::expect_used)]
    fn finite_parts(mut self) -> Option<(WideDyadic, bool)> {
        debug_assert!(!self.infinite);
        let negative = self.sign().is_lt();
        let (larger, smaller) = if negative {
            (&mut self.negative, &self.positive)
        } else {
            (&mut self.positive, &self.negative)
        };
        let mut borrow = false;
        for (word, &subtrahend) in larger.iter_mut().zip(smaller) {
            let (difference, borrow_subtrahend) = word.overflowing_sub(subtrahend);
            let (difference, borrow_in) = difference.overflowing_sub(u64::from(borrow));
            *word = difference;
            borrow = borrow_subtrahend || borrow_in;
        }
        debug_assert!(!borrow);

        let mut words = larger
            .iter()
            .enumerate()
            .rev()
            .skip_while(|(_, word)| **word == 0);
        let (top_index, &top) = words.next()?;
        let (index, significand) = if let Some((index, &next)) = words.next() {
            (index, (u128::from(top) << 64) | u128::from(next))
        } else {
            (top_index, u128::from(top))
        };
        // The two highest words provide at least 65 bits whenever there
        // are lower words. Their nonzero bits matter only as a sticky flag.
        let exponent = SUM_EXPONENT + 64 * i32::try_from(index).expect("bounded limb index");
        let value = WideDyadic {
            negative,
            significand,
            exponent,
        };
        Some((value, words.any(|(_, &word)| word != 0)))
    }
}

#[inline]
fn finish(rounded: f64, error: f64, direction: Direction) -> f64 {
    if error == 0.0 || !rounded.is_finite() {
        return rounded;
    }
    match direction {
        Direction::Down if error < 0.0 => rounded.next_down(),
        Direction::Up if error > 0.0 => rounded.next_up(),
        _ => rounded,
    }
}

#[inline]
const fn signed_zero(negative: bool) -> f64 {
    f64::from_bits((if negative { 1 } else { 0 }) << 63)
}

#[inline]
const fn infinity(negative: bool) -> f64 {
    f64::from_bits(((if negative { 1 } else { 0 }) << 63) | 0x7ff0_0000_0000_0000)
}

#[inline]
const fn overflow(negative: bool, direction: Direction) -> f64 {
    let outward = match direction {
        Direction::Down => negative,
        Direction::Up => !negative,
    };

    if outward {
        infinity(negative)
    } else {
        f64::MAX.copysign(if negative { -1.0 } else { 1.0 })
    }
}

const fn add_zero(x_negative: bool, y_negative: bool, direction: Direction) -> f64 {
    let negative = if x_negative == y_negative {
        x_negative
    } else {
        matches!(direction, Direction::Down)
    };
    signed_zero(negative)
}

pub fn neg(x: f64) -> f64 {
    -x
}

/// Returns the exact residual of the finite round-to-nearest sum `sum = x + y`.
#[inline]
pub fn sum_residual(x: f64, y: f64, sum: f64) -> f64 {
    debug_assert!(sum.is_finite());
    // FastTwoSum with the larger magnitude first keeps both subtractions
    // finite whenever the rounded sum is finite.
    let (large, small) = if x.abs() < y.abs() { (y, x) } else { (x, y) };
    small - (sum - large)
}

pub fn add(x: f64, y: f64, direction: Direction) -> f64 {
    let sum = x + y;
    if sum.is_nan() {
        return sum;
    }
    if sum.is_infinite() && x.is_finite() && y.is_finite() {
        return overflow(sum.is_sign_negative(), direction);
    }
    if !sum.is_finite() {
        return sum;
    }
    let error = sum_residual(x, y, sum);
    if sum == 0.0 && error == 0.0 {
        return direction.exact_zero();
    }
    finish(sum, error, direction)
}

pub fn sub(x: f64, y: f64, direction: Direction) -> f64 {
    add(x, neg(y), direction)
}

#[allow(clippy::arithmetic_side_effects)]
pub fn mul(x: f64, y: f64, direction: Direction) -> f64 {
    match (FloatClass::new(x), FloatClass::new(y)) {
        (FloatClass::NaN, _)
        | (_, FloatClass::NaN)
        | (FloatClass::Zero { .. }, FloatClass::Infinity { .. })
        | (FloatClass::Infinity { .. }, FloatClass::Zero { .. }) => f64::NAN,
        (
            FloatClass::Infinity { negative: a },
            FloatClass::Infinity { negative: b } | FloatClass::Finite(Dyadic { negative: b, .. }),
        )
        | (FloatClass::Finite(Dyadic { negative: a, .. }), FloatClass::Infinity { negative: b }) => {
            infinity(a ^ b)
        }
        (
            FloatClass::Zero { negative: a },
            FloatClass::Zero { negative: b } | FloatClass::Finite(Dyadic { negative: b, .. }),
        )
        | (FloatClass::Finite(Dyadic { negative: a, .. }), FloatClass::Zero { negative: b }) => {
            signed_zero(a ^ b)
        }
        (FloatClass::Finite(a), FloatClass::Finite(b)) => WideDyadic {
            negative: a.negative ^ b.negative,
            significand: u128::from(a.significand) * u128::from(b.significand),
            exponent: a.exponent + b.exponent,
        }
        .pack(false, direction),
    }
}

#[allow(clippy::arithmetic_side_effects)]
fn div_finite(numerator: Dyadic, denominator: Dyadic, scale: i32, direction: Direction) -> f64 {
    let numerator = numerator.normalize();
    let denominator = denominator.normalize();
    let scaled = u128::from(numerator.significand) << 74;
    let divisor = u128::from(denominator.significand);
    let quotient = scaled / divisor;
    let remainder = scaled % divisor;
    WideDyadic {
        negative: numerator.negative ^ denominator.negative,
        significand: quotient,
        exponent: numerator.exponent - denominator.exponent - 74 + scale,
    }
    .pack(remainder != 0, direction)
}

#[allow(clippy::arithmetic_side_effects)]
fn div_normal(
    x: f64,
    y: f64,
    numerator: Dyadic,
    denominator: Dyadic,
    direction: Direction,
) -> Option<f64> {
    const HIDDEN_BIT: u64 = 1 << 52;
    if numerator.significand < HIDDEN_BIT || denominator.significand < HIDDEN_BIT {
        return None;
    }
    let quotient = x / y;
    let FloatClass::Finite(candidate) = FloatClass::new(quotient) else {
        return None;
    };
    if candidate.significand < HIDDEN_BIT {
        return None;
    }

    // Align |x| with the exact product |q * y|. Normal inputs have 53-bit
    // significands, so the usual nearby quotient needs a shift of 52 or 53.
    let shift = numerator.exponent - denominator.exponent - candidate.exponent;
    if !(52..=53).contains(&shift) {
        return None;
    }
    let dividend = u128::from(numerator.significand) << shift;
    let product = u128::from(candidate.significand) * u128::from(denominator.significand);

    // Half the quotient's quantum is no larger than either neighbor spacing,
    // even at a binade boundary. This exact residual check certifies that the
    // quotient and its neighbor in the residual's direction bracket x / y.
    if 2 * dividend.abs_diff(product) >= u128::from(denominator.significand) {
        return None;
    }
    let order = dividend.cmp(&product);
    let order = if candidate.negative {
        order.reverse()
    } else {
        order
    };
    Some(match (direction, order) {
        (Direction::Down, Ordering::Less) => quotient.next_down(),
        (Direction::Up, Ordering::Greater) => quotient.next_up(),
        _ => quotient,
    })
}

pub fn div(x: f64, y: f64, direction: Direction) -> f64 {
    match (FloatClass::new(x), FloatClass::new(y)) {
        (FloatClass::NaN, _)
        | (_, FloatClass::NaN)
        | (FloatClass::Zero { .. }, FloatClass::Zero { .. })
        | (FloatClass::Infinity { .. }, FloatClass::Infinity { .. }) => f64::NAN,
        (
            FloatClass::Infinity { negative: a },
            FloatClass::Zero { negative: b } | FloatClass::Finite(Dyadic { negative: b, .. }),
        )
        | (FloatClass::Finite(Dyadic { negative: a, .. }), FloatClass::Zero { negative: b }) => {
            infinity(a ^ b)
        }
        (
            FloatClass::Zero { negative: a },
            FloatClass::Infinity { negative: b } | FloatClass::Finite(Dyadic { negative: b, .. }),
        )
        | (FloatClass::Finite(Dyadic { negative: a, .. }), FloatClass::Infinity { negative: b }) => {
            signed_zero(a ^ b)
        }
        (FloatClass::Finite(a), FloatClass::Finite(b)) => {
            div_normal(x, y, a, b, direction).unwrap_or_else(|| div_finite(a, b, 0, direction))
        }
    }
}

#[cfg(feature = "complex")]
pub fn div_scaled(x: f64, y: f64, scale: i32, direction: Direction) -> f64 {
    if let (FloatClass::Finite(x), FloatClass::Finite(y)) = (FloatClass::new(x), FloatClass::new(y))
    {
        div_finite(x, y, scale, direction)
    } else {
        div(x, y, direction)
    }
}

#[cfg(feature = "complex")]
#[allow(clippy::arithmetic_side_effects)]
pub fn scale_pow2(value: f64, scale: i32, direction: Direction) -> f64 {
    let FloatClass::Finite(value) = FloatClass::new(value) else {
        return value;
    };
    let mut wide = WideDyadic::from(value);
    wide.exponent += scale;
    wide.pack(false, direction)
}

pub fn recip(x: f64, direction: Direction) -> f64 {
    div(1.0, x, direction)
}

pub fn sqr(x: f64, direction: Direction) -> f64 {
    mul(x, x, direction)
}

#[allow(clippy::arithmetic_side_effects)]
fn sqrt_finite(value: Dyadic, direction: Direction) -> f64 {
    let value = value.normalize();
    let mut significand = u128::from(value.significand);
    let mut exponent = value.exponent;
    if exponent & 1 != 0 {
        significand <<= 1;
        exponent -= 1;
    }
    sqrt_dyadic(significand << 72, exponent - 72, false, direction)
}

#[allow(clippy::arithmetic_side_effects)]
fn sqrt_dyadic(radicand: u128, exponent: i32, sticky: bool, direction: Direction) -> f64 {
    debug_assert_eq!(exponent & 1, 0);
    let root = radicand.isqrt();
    // A tail smaller than one cannot change the integer square root. It
    // still makes the root inexact when the retained radicand is a square.
    WideDyadic {
        negative: false,
        significand: root,
        exponent: exponent / 2,
    }
    .pack(sticky || root * root != radicand, direction)
}

pub fn sqrt(x: f64, direction: Direction) -> f64 {
    match FloatClass::new(x) {
        FloatClass::NaN
        | FloatClass::Infinity { negative: true }
        | FloatClass::Finite(Dyadic { negative: true, .. }) => f64::NAN,
        FloatClass::Infinity { negative: false } => f64::INFINITY,
        FloatClass::Zero { negative } => signed_zero(negative),
        FloatClass::Finite(value) => sqrt_finite(value, direction),
    }
}

#[allow(clippy::arithmetic_side_effects, clippy::expect_used)]
pub fn hypot(x: f64, y: f64, direction: Direction) -> f64 {
    match (
        WideFloatClass::exact_product(x, x),
        WideFloatClass::exact_product(y, y),
    ) {
        (WideFloatClass::NaN, _) | (_, WideFloatClass::NaN) => f64::NAN,
        (WideFloatClass::Infinity { .. }, _) | (_, WideFloatClass::Infinity { .. }) => {
            f64::INFINITY
        }
        (WideFloatClass::Zero { .. }, _) => y.abs(),
        (_, WideFloatClass::Zero { .. }) => x.abs(),
        (WideFloatClass::Finite(x), WideFloatClass::Finite(y)) => {
            if x.exponent == y.exponent {
                // The inputs already share a grid. Normal inputs have
                // 53-bit significands and subnormals use the minimum
                // binary64 quantum, so the root needs no finer grid.
                return sqrt_dyadic(x.significand + y.significand, x.exponent, false, direction);
            }
            // Scale the exact products with an even power of two so the
            // square root can be rescaled exactly. Each projection uses at
            // most 127 bits and the sum fits in 128. The dominant square has
            // at most 106 bits, so at most one projection discards a tail.
            let top = x.top_exponent().max(y.top_exponent());
            let quantum = (top - 125) & !1;
            let (x, x_sticky) = WideDyadic::project(x, quantum);
            let (y, y_sticky) = WideDyadic::project(y, quantum);
            debug_assert!(!(x_sticky && y_sticky));
            sqrt_dyadic(
                x + y,
                i32::try_from(quantum).expect("hypot exponent fits in i32"),
                x_sticky || y_sticky,
                direction,
            )
        }
    }
}

pub fn fma(x: f64, y: f64, z: f64, direction: Direction) -> f64 {
    let product = WideFloatClass::exact_product(x, y);
    match (product, FloatClass::new(z)) {
        (WideFloatClass::NaN, _) | (_, FloatClass::NaN) => f64::NAN,
        (
            WideFloatClass::Infinity {
                negative: product_negative,
            },
            FloatClass::Infinity {
                negative: z_negative,
            },
        ) => {
            if product_negative == z_negative {
                infinity(product_negative)
            } else {
                f64::NAN
            }
        }
        (WideFloatClass::Infinity { negative }, _) | (_, FloatClass::Infinity { negative }) => {
            infinity(negative)
        }
        (
            WideFloatClass::Zero {
                negative: product_negative,
            },
            FloatClass::Zero {
                negative: z_negative,
            },
        ) => add_zero(product_negative, z_negative, direction),
        (WideFloatClass::Zero { .. }, FloatClass::Finite(_)) => z,
        (WideFloatClass::Finite(product), FloatClass::Zero { .. }) => {
            product.pack(false, direction)
        }
        (WideFloatClass::Finite(product), FloatClass::Finite(z)) => {
            WideDyadic::round_sum(product, WideDyadic::from(z), direction)
        }
    }
}

// Power functions.

pub fn pown(x: f64, p: i32, direction: Direction) -> f64 {
    if p == 0 {
        return 1.0;
    }
    if x.is_nan() {
        return f64::NAN;
    }
    let negative = x.is_sign_negative() && p & 1 != 0;
    let magnitude_direction = if negative {
        direction.opposite()
    } else {
        direction
    };
    let mut base = if p < 0 {
        recip(x.abs(), magnitude_direction)
    } else {
        x.abs()
    };
    let mut exponent = p.unsigned_abs();
    let mut magnitude = 1.0;
    while exponent != 0 {
        if exponent & 1 != 0 {
            magnitude = mul(magnitude, base, magnitude_direction);
        }
        exponent >>= 1;
        if exponent != 0 {
            base = sqr(base, magnitude_direction);
        }
    }
    if negative { -magnitude } else { magnitude }
}

fn outward_positive_approximation(value: f64, direction: Direction) -> f64 {
    // The pinned libm exp kernel documents error strictly below one ulp.
    // One representable step therefore encloses the exact result; zeros and
    // overflow require separate one-sided handling.
    if value == 0.0 {
        return match direction {
            Direction::Down => -0.0,
            Direction::Up => f64::from_bits(1),
        };
    }
    if value == f64::INFINITY {
        return match direction {
            Direction::Down => f64::MAX,
            Direction::Up => f64::INFINITY,
        };
    }
    outward_finite_approximation(value, direction)
}

fn outward_finite_approximation(value: f64, direction: Direction) -> f64 {
    debug_assert!(value.is_finite());
    match direction {
        Direction::Down => value.next_down(),
        Direction::Up => value.next_up(),
    }
}

pub fn exp(x: f64, direction: Direction) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == f64::NEG_INFINITY {
        return direction.exact_zero();
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    if x == 0.0 {
        return 1.0;
    }
    outward_positive_approximation(libm::exp(x), direction)
}

const TINY_INCREMENT: f64 = f64::from_bits(0x3c90_0000_0000_0000); // 2^-54

pub fn expm1(x: f64, direction: Direction) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == f64::NEG_INFINITY {
        return -1.0;
    }
    if x == 0.0 {
        return direction.exact_zero();
    }
    let magnitude = x.abs();
    if magnitude <= TINY_INCREMENT {
        // 0 < exp(x) - 1 - x < x² in this range. The correction is
        // smaller than the spacing to the next binary64 value above x.
        return match direction {
            Direction::Down => x,
            Direction::Up => x.next_up(),
        };
    }
    if magnitude <= 0.5 {
        if x > 0.0 {
            return expm1_series_positive(x, direction);
        }
        // If p = expm1(-x), then expm1(x) = -p/(1+p). The magnitude
        // p/(1+p) increases with p, so select one endpoint before dividing.
        let magnitude_direction = direction.opposite();
        let p = expm1_series_positive(magnitude, magnitude_direction);
        let denominator = add(1.0, p, direction);
        return -div(p, denominator, magnitude_direction);
    }
    sub(exp(x, direction), 1.0, direction).max(-1.0)
}

fn expm1_series_positive(x: f64, direction: Direction) -> f64 {
    // Factor x + x²/2 · (1 + x/3 · (1 + ...)) and evaluate inward
    // from degree 16. At that degree the omitted normalized terms have
    // ratio at most 1/34 for x <= 1/2, so the factor is in [1, 34/33].
    let mut factor = match direction {
        Direction::Down => 1.0,
        Direction::Up => 1.0625,
    };
    for degree in (3..=16).rev() {
        let ratio = div(x, f64::from(degree), direction);
        factor = fma(ratio, factor, 1.0, direction);
    }
    let half_square = mul(mul(x, 0.5, direction), x, direction);
    fma(half_square, factor, x, direction)
}

#[allow(
    clippy::as_conversions,
    clippy::arithmetic_side_effects,
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::expect_used
)]
pub fn exp2(x: f64, direction: Direction) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == f64::NEG_INFINITY {
        return direction.exact_zero();
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    if (-1074.0..=-1023.0).contains(&x) && x == (x as i32) as f64 {
        return f64::from_bits(
            1u64 << u32::try_from(x as i32 + 1074).expect("subnormal exponent is nonnegative"),
        );
    }
    if (-1022.0..=1023.0).contains(&x) && x == (x as i32) as f64 {
        return f64::from_bits(
            u64::try_from(x as i32 + 1023).expect("normal exponent is nonnegative") << 52,
        );
    }
    let approximation = libm::exp2(x);
    if approximation.is_normal() {
        // The generic libm kernel documents peak error below 0.503 ulp for
        // normal results. Its optional x87 implementation documents at most a
        // one-ulp binary64 error, so one outward step covers either path.
        return outward_finite_approximation(approximation, direction);
    }
    // libm does not state the same bound for subnormal or infinite results.
    // Retain the directed composition for those ranges.
    let ln_2 = match (x.is_sign_negative(), direction) {
        (false, Direction::Down) | (true, Direction::Up) => LN_2,
        (false, Direction::Up) | (true, Direction::Down) => LN_2.next_up(),
    };
    exp(mul(x, ln_2, direction), direction)
}

#[allow(
    clippy::as_conversions,
    clippy::cast_lossless,
    clippy::cast_possible_truncation
)]
pub fn exp10(x: f64, direction: Direction) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == f64::NEG_INFINITY {
        return direction.exact_zero();
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    if x == 0.0 {
        return 1.0;
    }
    if (-323.0..=308.0).contains(&x) && x == (x as i32) as f64 {
        return pown(10.0, x as i32, direction);
    }
    let ln_10 = match (x.is_sign_negative(), direction) {
        (false, Direction::Down) | (true, Direction::Up) => LN_10.next_down(),
        (false, Direction::Up) | (true, Direction::Down) => LN_10,
    };
    exp(mul(x, ln_10, direction), direction)
}

pub fn log(x: f64, direction: Direction) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    if x == 1.0 {
        return direction.exact_zero();
    }
    // The pinned libm log kernel documents error strictly below one ulp.
    outward_finite_approximation(libm::log(x), direction)
}

pub fn log1p(x: f64, direction: Direction) -> f64 {
    if x.is_nan() || x < -1.0 {
        return f64::NAN;
    }
    if x == -1.0 {
        return f64::NEG_INFINITY;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    if x == 0.0 {
        return direction.exact_zero();
    }
    if x.abs() <= TINY_INCREMENT {
        // 0 < x - log(1+x) < x² in this range. The correction is
        // smaller than the spacing to the next binary64 value below x.
        return match direction {
            Direction::Down => x.next_down(),
            Direction::Up => x,
        };
    }
    // The pinned libm log1p kernel documents error below one ulp.
    outward_finite_approximation(libm::log1p(x), direction)
}

#[allow(clippy::arithmetic_side_effects)]
pub fn log2(x: f64, direction: Direction) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    if let FloatClass::Finite(value) = FloatClass::new(x)
        && value.significand.is_power_of_two()
    {
        let exponent = value.exponent + value.significand.trailing_zeros().cast_signed();
        return if exponent == 0 {
            direction.exact_zero()
        } else {
            f64::from(exponent)
        };
    }
    // The correctly rounded LN_2 lies below exact ln(2).
    log_over_constant(x, LN_2, LN_2.next_up(), direction)
}

pub fn log10(x: f64, direction: Direction) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    if x == 1.0 {
        return direction.exact_zero();
    }
    // The correctly rounded LN_10 lies above exact ln(10).
    log_over_constant(x, LN_10.next_down(), LN_10, direction)
}

fn log_over_constant(
    x: f64,
    constant_lower: f64,
    constant_upper: f64,
    direction: Direction,
) -> f64 {
    // Division by both positive endpoints handles either sign of log(x).
    let numerator = log(x, direction);
    match direction {
        Direction::Down => f64::min(
            div(numerator, constant_lower, Direction::Down),
            div(numerator, constant_upper, Direction::Down),
        ),
        Direction::Up => f64::max(
            div(numerator, constant_lower, Direction::Up),
            div(numerator, constant_upper, Direction::Up),
        ),
    }
}

// Trigonometric functions.

pub fn sin_bounds(x: f64) -> Bounds {
    if !x.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    if x == 0.0 {
        return (-0.0, 0.0);
    }
    reduce_trig(x).map_or((-1.0, 1.0), |angle| angle.bounds(TrigFunction::Sin))
}

pub fn cos_bounds(x: f64) -> Bounds {
    if !x.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    if x == 0.0 {
        return (1.0, 1.0);
    }
    reduce_trig(x).map_or((-1.0, 1.0), |angle| angle.bounds(TrigFunction::Cos))
}

pub fn tan(x: f64, direction: Direction) -> f64 {
    if !x.is_finite() {
        return f64::NAN;
    }
    if x == 0.0 {
        return direction.exact_zero();
    }
    let Some(angle) = reduce_trig(x) else {
        return match direction {
            Direction::Down => f64::NEG_INFINITY,
            Direction::Up => f64::INFINITY,
        };
    };
    let (cos_lower, cos_upper) = angle.bounds(TrigFunction::Cos);
    if cos_lower <= 0.0 && cos_upper >= 0.0 {
        return match direction {
            Direction::Down => f64::NEG_INFINITY,
            Direction::Up => f64::INFINITY,
        };
    }
    let (sin_lower, sin_upper) = angle.bounds(TrigFunction::Sin);
    let candidates = [
        div(sin_lower, cos_lower, direction),
        div(sin_lower, cos_upper, direction),
        div(sin_upper, cos_lower, direction),
        div(sin_upper, cos_upper, direction),
    ];
    match direction {
        Direction::Down => candidates.into_iter().fold(f64::INFINITY, f64::min),
        Direction::Up => candidates.into_iter().fold(f64::NEG_INFINITY, f64::max),
    }
}

type Bounds = (f64, f64);

#[derive(Clone, Copy)]
enum TrigFunction {
    Sin,
    Cos,
}

#[derive(Clone, Copy)]
struct ReducedAngle {
    remainder: Bounds,
    quadrant: i64,
}

impl ReducedAngle {
    fn bounds(self, function: TrigFunction) -> Bounds {
        // Cosine uses the next quadrant without changing the remainder.
        let quadrant = match function {
            TrigFunction::Sin => self.quadrant,
            TrigFunction::Cos => self.quadrant.wrapping_add(1).rem_euclid(4),
        };
        let (a, b) = self.remainder;
        let (lower, upper) = if quadrant & 1 == 0 {
            (sin_series(a, Direction::Down), sin_series(b, Direction::Up))
        } else {
            let lower = f64::min(
                cos_series(a, Direction::Down),
                cos_series(b, Direction::Down),
            );
            let upper = if a <= 0.0 && b >= 0.0 {
                1.0
            } else {
                f64::max(cos_series(a, Direction::Up), cos_series(b, Direction::Up))
            };
            (lower, upper)
        };
        if quadrant < 2 {
            (lower, upper)
        } else {
            (-upper, -lower)
        }
    }
}

// Adjacent binary64 bounds for pi/2 - FRAC_PI_2. They can be verified
// with the alternating series in pi/2 = 8 atan(1/5) - 2 atan(1/239).
const HALF_PI_TAIL_LOWER: f64 = f64::from_bits(0x3c91_a626_3314_5c06);
const HALF_PI_TAIL_UPPER: f64 = f64::from_bits(0x3c91_a626_3314_5c07);

// The quotient is rounded to an exactly representable integer before this
// conversion, and the bound limits it to the range of `i64`.
#[allow(clippy::as_conversions, clippy::cast_possible_truncation)]
fn reduce_trig(x: f64) -> Option<ReducedAngle> {
    debug_assert!(x.is_finite());
    // Any exactly represented integer multiple is valid for the reduction.
    // The subsequent remainder check rejects a quotient whose binary64
    // selection or pi enclosure is too imprecise.
    let multiple = libm::round(x / FRAC_PI_2);
    if multiple.abs() > 4_503_599_627_370_496.0 {
        return reduce_large_trig(x);
    }
    let multiple_integer = multiple as i64;
    if multiple_integer == 0 {
        return Some(ReducedAngle {
            remainder: (x, x),
            quadrant: 0,
        });
    }

    // Cancel the leading part before subtracting the small tail.
    let (tail_for_lower, tail_for_upper) = if multiple.is_sign_negative() {
        (HALF_PI_TAIL_LOWER, HALF_PI_TAIL_UPPER)
    } else {
        (HALF_PI_TAIL_UPPER, HALF_PI_TAIL_LOWER)
    };
    let remainder_lower = fma(
        -multiple,
        tail_for_lower,
        fma(-multiple, FRAC_PI_2, x, Direction::Down),
        Direction::Down,
    );
    let remainder_upper = fma(
        -multiple,
        tail_for_upper,
        fma(-multiple, FRAC_PI_2, x, Direction::Up),
        Direction::Up,
    );
    if remainder_lower < -0.8 || remainder_upper > 0.8 {
        return reduce_large_trig(x);
    }

    Some(ReducedAngle {
        remainder: (remainder_lower, remainder_upper),
        quadrant: multiple_integer.rem_euclid(4),
    })
}

// floor(2/pi * 2^1280), least significant word first. The floor can be
// verified by inverting the rational Machin bounds from 288 terms of each
// arctangent series.
const TWO_OVER_PI: [u64; 20] = [
    0xf0cf_bc20_9af4_361d,
    0x5603_3046_fc7b_6bab,
    0x6bfb_5fb1_1f8d_5d08,
    0x3d07_39f7_8a52_92ea,
    0x7527_bac7_ebe5_f17b,
    0x4f46_3f66_9e5f_ea2d,
    0x6d36_7ecf_27cb_09b7,
    0xef2f_118b_5a0a_6d1f,
    0x1ff8_97ff_de05_980f,
    0x9c84_5f8b_bdf9_283b,
    0x3991_d639_8353_39f4,
    0xe99c_7026_b45f_7e41,
    0xe882_35f5_2ebb_4484,
    0xfe1d_eb1c_b129_a73e,
    0x0649_2eea_09d1_921c,
    0xb724_6e3a_424d_d2e0,
    0xfe51_63ab_debb_c561,
    0xdb62_9599_3c43_9041,
    0xfc27_57d1_f534_ddc0,
    0xa2f9_836e_4e44_1529,
];

#[cold]
#[allow(
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation
)]
fn reduce_large_trig(x: f64) -> Option<ReducedAngle> {
    let FloatClass::Finite(value) = FloatClass::new(x) else {
        return None;
    };
    let mut product = [0_u64; TWO_OVER_PI.len() + 1];
    let (last, words) = product.split_last_mut()?;
    let mut carry = 0_u64;
    for (word, limb) in words.iter_mut().zip(TWO_OVER_PI) {
        // The significand and the carry have at most 53 bits.
        let wide = u128::from(limb) * u128::from(value.significand) + u128::from(carry);
        *word = wide as u64;
        carry = (wide >> 64) as u64;
    }
    *last = carry;

    let binary_point = usize::try_from(1280 - value.exponent).ok()?;
    let fraction = (u128::from(fixed_point_word(&product, binary_point - 64)) << 64)
        | u128::from(fixed_point_word(&product, binary_point - 128));
    // The sign bit chooses the nearest quadrant of the truncated fraction.
    // Interpreting the word as signed subtracts one when rounding up.
    let signed_fraction = fraction.cast_signed();
    let whole = fixed_point_word(&product, binary_point) & 3;
    let quadrant = (whole.cast_signed() + i64::from(signed_fraction < 0)).rem_euclid(4);
    let fraction = WideDyadic {
        negative: signed_fraction < 0,
        significand: signed_fraction.unsigned_abs(),
        exponent: -128,
    };

    // The exponent is at most 971, so the constant's truncation loses
    // less than 2^(53 + 971 - 1280) = 2^-256 in x * 2/pi. Keeping the
    // leading 128 fraction bits loses less than another 2^-128.
    let fraction_error = f64::from_bits(0x3800_0000_0000_0000); // 2^-127
    let fraction_lower = fraction.pack(false, Direction::Down);
    let fraction_upper = add(
        fraction.pack(false, Direction::Up),
        fraction_error,
        Direction::Up,
    );
    let (fraction_lower, fraction_upper, quadrant) = if value.negative {
        (-fraction_upper, -fraction_lower, (-quadrant).rem_euclid(4))
    } else {
        (fraction_lower, fraction_upper, quadrant)
    };

    // FRAC_PI_2 is below exact pi/2, as shown by the positive tail.
    let half_pi_upper = FRAC_PI_2.next_up();
    let pi_for_lower = if fraction_lower < 0.0 {
        half_pi_upper
    } else {
        FRAC_PI_2
    };
    let pi_for_upper = if fraction_upper < 0.0 {
        FRAC_PI_2
    } else {
        half_pi_upper
    };
    Some(ReducedAngle {
        remainder: (
            mul(fraction_lower, pi_for_lower, Direction::Down),
            mul(fraction_upper, pi_for_upper, Direction::Up),
        ),
        quadrant,
    })
}

#[allow(clippy::arithmetic_side_effects)]
fn fixed_point_word(words: &[u64], bit: usize) -> u64 {
    let index = bit / 64;
    let shift = bit % 64;
    let lower = words.get(index).copied().unwrap_or_default() >> shift;
    if shift == 0 {
        lower
    } else {
        lower | (words.get(index + 1).copied().unwrap_or_default() << (64 - shift))
    }
}

fn sin_series(x: f64, direction: Direction) -> f64 {
    if x.is_sign_negative() {
        return -sin_series(-x, direction.opposite());
    }
    let factor = trig_series(x, &SIN_SERIES, direction);
    mul(x, factor, direction)
}

fn cos_series(x: f64, direction: Direction) -> f64 {
    trig_series(x.abs(), &COS_SERIES, direction)
}

struct TrigSeries {
    coefficients: [Bounds; 9],
    omitted_coefficient_upper: f64,
}

// The factorial arguments below are exact in binary64. One step in each
// direction encloses the exact reciprocal of each rounded constant.
#[allow(clippy::arithmetic_side_effects)]
const fn reciprocal_factorial(factorial: f64) -> Bounds {
    let reciprocal = 1.0 / factorial;
    (reciprocal.next_down(), reciprocal.next_up())
}

const SIN_SERIES: TrigSeries = TrigSeries {
    coefficients: [
        (1.0, 1.0),
        reciprocal_factorial(6.0),
        reciprocal_factorial(120.0),
        reciprocal_factorial(5_040.0),
        reciprocal_factorial(362_880.0),
        reciprocal_factorial(39_916_800.0),
        reciprocal_factorial(6_227_020_800.0),
        reciprocal_factorial(1_307_674_368_000.0),
        reciprocal_factorial(355_687_428_096_000.0),
    ],
    omitted_coefficient_upper: reciprocal_factorial(121_645_100_408_832_000.0).1,
};

const COS_SERIES: TrigSeries = TrigSeries {
    coefficients: [
        (1.0, 1.0),
        (0.5, 0.5),
        reciprocal_factorial(24.0),
        reciprocal_factorial(720.0),
        reciprocal_factorial(40_320.0),
        reciprocal_factorial(3_628_800.0),
        reciprocal_factorial(479_001_600.0),
        reciprocal_factorial(87_178_291_200.0),
        reciprocal_factorial(20_922_789_888_000.0),
    ],
    omitted_coefficient_upper: reciprocal_factorial(6_402_373_705_728_000.0).1,
};

fn trig_series(x: f64, series: &TrigSeries, direction: Direction) -> f64 {
    debug_assert!((0.0..=0.8).contains(&x));
    let square_lower = mul(x, x, Direction::Down);
    let square_upper = mul(x, x, Direction::Up);

    // Each normalized Taylor tail is coefficient - x^2 * next_tail.
    // The terms decrease, so each tail lies between zero and its first
    // coefficient. Start with that enclosure for the omitted tail.
    let mut tail_direction = if series.coefficients.len() & 1 == 0 {
        direction
    } else {
        direction.opposite()
    };
    let mut tail = match tail_direction {
        Direction::Down => 0.0,
        Direction::Up => series.omitted_coefficient_upper,
    };
    for &(lower, upper) in series.coefficients.iter().rev() {
        // Subtracting a nonnegative product reverses the direction needed
        // from the tail. Compute only the bound used by the next step.
        tail = match tail_direction {
            Direction::Down => sub(
                upper,
                mul(square_lower, tail, Direction::Down),
                Direction::Up,
            ),
            Direction::Up => sub(
                lower,
                mul(square_upper, tail, Direction::Up),
                Direction::Down,
            ),
        };
        tail = f64::max(0.0, tail);
        tail_direction = tail_direction.opposite();
    }
    tail
}

pub fn asin(x: f64, direction: Direction) -> f64 {
    if x.is_nan() || !(-1.0..=1.0).contains(&x) {
        return f64::NAN;
    }
    if x == 0.0 {
        return direction.exact_zero();
    }
    if x == 1.0 {
        return direction.constant_bound(FRAC_PI_2);
    }
    if x == -1.0 {
        return -direction.opposite().constant_bound(FRAC_PI_2);
    }
    // asin(x) = atan(x / sqrt(1-x^2))
    let square_lower = sqr(x, Direction::Down);
    let square_upper = sqr(x, Direction::Up);
    let radicand_lower = sub(1.0, square_upper, Direction::Down);
    let radicand_upper = sub(1.0, square_lower, Direction::Up);
    let denominator_lower = sqrt(radicand_lower, Direction::Down);
    let denominator_upper = sqrt(radicand_upper, Direction::Up);
    let ratio = match direction {
        Direction::Down => f64::min(
            div(x, denominator_lower, Direction::Down),
            div(x, denominator_upper, Direction::Down),
        ),
        Direction::Up => f64::max(
            div(x, denominator_lower, Direction::Up),
            div(x, denominator_upper, Direction::Up),
        ),
    };
    atan(ratio, direction)
}

pub fn acos(x: f64, direction: Direction) -> f64 {
    if x.is_nan() || !(-1.0..=1.0).contains(&x) {
        return f64::NAN;
    }
    if x == 1.0 {
        return direction.exact_zero();
    }
    sub(
        direction.constant_bound(FRAC_PI_2),
        asin(x, direction.opposite()),
        direction,
    )
}

pub fn atan(x: f64, direction: Direction) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 {
        return direction.exact_zero();
    }
    let magnitude_direction = if x.is_sign_negative() {
        direction.opposite()
    } else {
        direction
    };
    let result = atan_positive(x.abs(), magnitude_direction);
    if x.is_sign_negative() {
        -result
    } else {
        result
    }
}

fn atan_positive(x: f64, direction: Direction) -> f64 {
    debug_assert!(x >= 0.0);
    if x.is_infinite() {
        return direction.constant_bound(FRAC_PI_2);
    }
    if x <= 0.5 {
        return atan_series_positive(x, direction);
    }
    let reverse = direction.opposite();
    if x <= 1.0 {
        // atan(x) = pi/4 - atan((1-x)/(1+x)). The transformed argument is
        // in [0, 1/3], and its bound must be opposite to the result direction.
        let numerator = sub(1.0, x, reverse);
        let denominator = add(1.0, x, direction);
        let reduced = div(numerator, denominator, reverse);
        return sub(
            direction.constant_bound(FRAC_PI_4),
            atan_series_positive(reduced, reverse),
            direction,
        );
    }
    // atan(x) = pi/2 - atan(1/x)
    let reduced = div(1.0, x, reverse);
    sub(
        direction.constant_bound(FRAC_PI_2),
        atan_positive(reduced, reverse),
        direction,
    )
}

#[allow(clippy::arithmetic_side_effects)]
fn atan_series_positive(x: f64, direction: Direction) -> f64 {
    debug_assert!((0.0..=0.5).contains(&x));
    let square_lower = mul(x, x, Direction::Down);
    let square_upper = mul(x, x, Direction::Up);
    let mut power_lower = x;
    let mut power_upper = x;
    let mut lower = 0.0;
    let mut upper = 0.0;
    // atan(x) = x - x^3/3 + x^5/5 - ... . On [0, 1/2] the term
    // magnitudes decrease. Enclose 28 terms, then use the magnitude of the
    // next term as the alternating-series remainder bound.
    for index in 0_u32..28 {
        let denominator = f64::from(2 * index + 1);
        let term_lower = div(power_lower, denominator, Direction::Down);
        let term_upper = div(power_upper, denominator, Direction::Up);
        if index & 1 == 0 {
            lower = add(lower, term_lower, Direction::Down);
            upper = add(upper, term_upper, Direction::Up);
        } else {
            lower = sub(lower, term_upper, Direction::Down);
            upper = sub(upper, term_lower, Direction::Up);
        }
        power_lower = mul(power_lower, square_lower, Direction::Down);
        power_upper = mul(power_upper, square_upper, Direction::Up);
    }
    // The next (positive) term can only raise the 28-term partial sum.
    let remainder = div(power_upper, 57.0, Direction::Up);
    upper = add(upper, remainder, Direction::Up);
    match direction {
        Direction::Down => lower,
        Direction::Up => upper,
    }
}

pub fn atan2(y: f64, x: f64, direction: Direction) -> f64 {
    if x.is_nan() || y.is_nan() || (x == 0.0 && y == 0.0) {
        return f64::NAN;
    }
    let signed_constant = |value: f64, negative: bool, direction: Direction| {
        if negative {
            -direction.opposite().constant_bound(value)
        } else {
            direction.constant_bound(value)
        }
    };
    if y.is_infinite() {
        if x.is_infinite() {
            let magnitude_direction = if y.is_sign_negative() {
                direction.opposite()
            } else {
                direction
            };
            let quarter = magnitude_direction.constant_bound(FRAC_PI_4);
            let magnitude = if x.is_sign_negative() {
                mul(quarter, 3.0, magnitude_direction)
            } else {
                quarter
            };
            return if y.is_sign_negative() {
                -magnitude
            } else {
                magnitude
            };
        }
        return signed_constant(FRAC_PI_2, y.is_sign_negative(), direction);
    }
    if x.is_infinite() {
        if x.is_sign_positive() {
            return direction.exact_zero();
        }
        return signed_constant(PI, y < 0.0, direction);
    }
    if x == 0.0 {
        return signed_constant(FRAC_PI_2, y < 0.0, direction);
    }
    if x > 0.0 {
        return atan(div(y, x, direction), direction);
    }
    if y < 0.0 {
        let angle = atan(div(y.abs(), x.abs(), direction), direction);
        add(signed_constant(PI, true, direction), angle, direction)
    } else {
        let reverse = direction.opposite();
        let angle = atan(div(y, x.abs(), reverse), reverse);
        sub(direction.constant_bound(PI), angle, direction)
    }
}

// Hyperbolic functions.

pub fn sinh(x: f64, direction: Direction) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 {
        return direction.exact_zero();
    }
    if x.is_infinite() {
        return x;
    }
    let magnitude_direction = if x.is_sign_negative() {
        direction.opposite()
    } else {
        direction
    };
    let magnitude = x.abs();
    let result = if magnitude <= 1.0 {
        sinh_series_positive(magnitude, magnitude_direction)
    } else {
        // Outside the cancellation-prone region, use
        // sinh(x) = (exp(x) - exp(-x)) / 2.
        let positive = exp(magnitude, magnitude_direction);
        let negative = exp(-magnitude, magnitude_direction.opposite());
        mul(
            sub(positive, negative, magnitude_direction),
            0.5,
            magnitude_direction,
        )
    };
    if x.is_sign_negative() {
        -result
    } else {
        result
    }
}

#[allow(clippy::arithmetic_side_effects)]
fn sinh_series_positive(x: f64, direction: Direction) -> f64 {
    debug_assert!((0.0..=1.0).contains(&x));
    // All terms of sinh(x) are nonnegative here. Directed recurrence through
    // x^17/17! gives a lower or upper partial sum without cancellation.
    let square = mul(x, x, direction);
    let mut term = x;
    let mut sum = x;
    for index in 1_u32..=8 {
        let denominator = f64::from(2 * index * (2 * index + 1));
        term = div(mul(term, square, direction), denominator, direction);
        sum = add(sum, term, direction);
    }
    if direction == Direction::Down {
        return sum;
    }
    // The omitted positive tail starts with x^19/19!. Each later term is at
    // most 1/420 of its predecessor for x <= 1, so a geometric majorant is
    // rigorous and adds less than one binary64 ulp near x = 1.
    let next = div(mul(term, square, Direction::Up), 18.0 * 19.0, Direction::Up);
    let ratio = div(square, 20.0 * 21.0, Direction::Up);
    let tail = div(next, sub(1.0, ratio, Direction::Down), Direction::Up);
    add(sum, tail, Direction::Up)
}

pub fn cosh(x: f64, direction: Direction) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x.is_infinite() {
        return f64::INFINITY;
    }
    if x == 0.0 {
        return 1.0;
    }
    let magnitude = x.abs();
    // cosh(x) = (exp(|x|) + exp(-|x|)) / 2. Each operand and operation is
    // rounded in the requested direction, so the composition inherits the
    // enclosure guarantee of exp without relying on a separate cosh kernel.
    let sum = add(
        exp(magnitude, direction),
        exp(-magnitude, direction),
        direction,
    );
    f64::max(mul(sum, 0.5, direction), 1.0)
}

const TINY_HYPERBOLIC_ARGUMENT: f64 = f64::from_bits(0x3e40_0000_0000_0000); // 2^-27

pub fn tanh(x: f64, direction: Direction) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 {
        return direction.exact_zero();
    }
    if x == f64::NEG_INFINITY {
        return -1.0;
    }
    if x == f64::INFINITY {
        return 1.0;
    }
    let magnitude_direction = if x.is_sign_negative() {
        direction.opposite()
    } else {
        direction
    };
    let magnitude = x.abs();
    let reverse = magnitude_direction.opposite();
    let result = if magnitude <= TINY_HYPERBOLIC_ARGUMENT {
        // x - tanh(x) = ∫ tanh²(t) dt < x³ for positive x. Here x³
        // is smaller than the spacing to the next value below x.
        match magnitude_direction {
            Direction::Down => magnitude.next_down(),
            Direction::Up => magnitude,
        }
    } else if magnitude >= 20.0 {
        // 1 - tanh(x) < 2 exp(-2x) <= 2 exp(-40) < 2^-53,
        // the spacing immediately below 1.
        match magnitude_direction {
            Direction::Down => 1.0_f64.next_down(),
            Direction::Up => 1.0,
        }
    } else if magnitude <= 0.25 {
        // p/(2+p) increases with p = expm1(2x). Using expm1 keeps
        // the numerator accurate when x is small.
        let twice = add(magnitude, magnitude, magnitude_direction);
        let p = expm1(twice, magnitude_direction);
        div(p, add(2.0, p, reverse), magnitude_direction)
    } else {
        // (1-q)/(1+q) decreases with q = exp(-2x). The negative
        // exponent avoids overflow, and q stays away from 1 here.
        let twice = add(magnitude, magnitude, magnitude_direction);
        let q = exp(-twice, reverse);
        div(
            sub(1.0, q, magnitude_direction),
            add(1.0, q, reverse),
            magnitude_direction,
        )
    };
    if x.is_sign_negative() {
        -result
    } else {
        result
    }
}

pub fn asinh(x: f64, direction: Direction) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 {
        return direction.exact_zero();
    }
    if x.is_infinite() {
        return x;
    }
    let magnitude_direction = if x.is_sign_negative() {
        direction.opposite()
    } else {
        direction
    };
    let magnitude = x.abs();
    let result = if magnitude <= TINY_HYPERBOLIC_ARGUMENT {
        // The derivative deficit 1 - 1/sqrt(1+t²) is less than t²,
        // so x - asinh(x) < x³, below the spacing immediately below x.
        match magnitude_direction {
            Direction::Down => magnitude.next_down(),
            Direction::Up => magnitude,
        }
    } else if magnitude <= 1.0 {
        // Rationalize sqrt(1+x²)-1 to keep the small correction. The
        // quotient s/(1+sqrt(1+s)) increases with s = x².
        let square = sqr(magnitude, magnitude_direction);
        let reverse = magnitude_direction.opposite();
        let root = sqrt(add(1.0, square, reverse), reverse);
        let correction = div(square, add(1.0, root, reverse), magnitude_direction);
        log1p(
            add(magnitude, correction, magnitude_direction),
            magnitude_direction,
        )
    } else {
        // asinh(x) = log(x) + log(1 + sqrt(1 + 1/x^2)); this form avoids
        // overflow in x^2 for large x.
        let inverse = div(1.0, magnitude, magnitude_direction);
        let square = sqr(inverse, magnitude_direction);
        let root = sqrt(add(1.0, square, magnitude_direction), magnitude_direction);
        add(
            log(magnitude, magnitude_direction),
            log(add(1.0, root, magnitude_direction), magnitude_direction),
            magnitude_direction,
        )
    };
    if x.is_sign_negative() {
        -result
    } else {
        result
    }
}

pub fn acosh(x: f64, direction: Direction) -> f64 {
    if x.is_nan() || x < 1.0 {
        return f64::NAN;
    }
    if x == 1.0 {
        return direction.exact_zero();
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    // acosh(x) = log(x) + log(1 + sqrt(1 - 1/x^2)). The reciprocal is
    // evaluated oppositely because it is subtracted inside the square root.
    let reverse = direction.opposite();
    let inverse = div(1.0, x, reverse);
    let square = sqr(inverse, reverse);
    let radicand = sub(1.0, square, direction);
    let root = sqrt(radicand, direction);
    add(
        log(x, direction),
        log(add(1.0, root, direction), direction),
        direction,
    )
}

pub fn atanh(x: f64, direction: Direction) -> f64 {
    if x.is_nan() || !(-1.0..=1.0).contains(&x) {
        return f64::NAN;
    }
    if x == -1.0 {
        return f64::NEG_INFINITY;
    }
    if x == 1.0 {
        return f64::INFINITY;
    }
    if x == 0.0 {
        return direction.exact_zero();
    }
    let magnitude_direction = if x.is_sign_negative() {
        direction.opposite()
    } else {
        direction
    };
    let magnitude = x.abs();
    let result = if magnitude <= TINY_HYPERBOLIC_ARGUMENT {
        // The derivative excess t²/(1-t²) is at most 2t² here,
        // so atanh(x) - x < x³, below the spacing immediately above x.
        match magnitude_direction {
            Direction::Down => magnitude,
            Direction::Up => magnitude.next_up(),
        }
    } else {
        // atanh(x) = log1p(2x/(1-x))/2, without rounding (1+x)/(1-x)
        // to a value close to 1 before taking the logarithm.
        let numerator = add(magnitude, magnitude, magnitude_direction);
        let denominator = sub(1.0, magnitude, magnitude_direction.opposite());
        let ratio = div(numerator, denominator, magnitude_direction);
        mul(log1p(ratio, magnitude_direction), 0.5, magnitude_direction)
    };
    if x.is_sign_negative() {
        -result
    } else {
        result
    }
}

// NOTE: The required tightest integer-valued functions are all basically just direct libm
// implementations, so no need to have crate-only methods here.

// Numeric interval queries.

pub fn radius(inf: f64, sup: f64, midpoint: f64) -> f64 {
    // Each distance must be rounded upward independently: rounding the
    // width first and then halving can underestimate after two roundings.
    let below = sub(midpoint, inf, Direction::Up);
    let above = sub(sup, midpoint, Direction::Up);
    f64::max(below, above)
}

pub fn inner_radius(inf: f64, sup: f64, midpoint: f64) -> f64 {
    // Each distance must be rounded upward independently: rounding the
    // width first and then halving can underestimate after two roundings.
    let below = sub(midpoint, inf, Direction::Down);
    let above = sub(sup, midpoint, Direction::Down);
    f64::max(below, above)
}

// Exact parsing of all required number literal forms.

pub fn number_literal(literal: &str, direction: Direction) -> Option<f64> {
    let bytes = literal.as_bytes();
    if bytes.is_empty() || bytes.iter().any(u8::is_ascii_whitespace) {
        return None;
    }

    let (negative, unsigned) = strip_number_sign(bytes)?;
    if eq_ascii_case(unsigned, b"inf") || eq_ascii_case(unsigned, b"infinity") {
        return Some(if negative {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        });
    }

    if bytes.contains(&b'/') {
        return parse_rational_literal(bytes, direction);
    }
    if unsigned.len() >= 2
        && unsigned.first() == Some(&b'0')
        && unsigned
            .get(1)
            .is_some_and(|byte| byte.eq_ignore_ascii_case(&b'x'))
    {
        return parse_hex_literal(bytes, direction);
    }
    parse_decimal_literal(literal, direction)
}

#[derive(Clone, Copy)]
struct DecimalLiteral<'a> {
    negative: bool,
    mantissa: &'a [u8],
    digits_before_point: usize,
    leading_zero_digits: usize,
    significant_digits: usize,
    exponent: i64,
    nonzero: bool,
}

#[derive(Clone, Copy)]
struct IntegerLiteral<'a> {
    negative: bool,
    digits: &'a [u8],
}

pub struct ExactDecimal {
    /// Decimal digits in little-endian order.
    pub digits: [u8; 800],
    pub len: usize,
    /// The value is `digits * 10^shift`.
    pub shift: i32,
}

fn strip_number_sign(bytes: &[u8]) -> Option<(bool, &[u8])> {
    match bytes.split_first()? {
        (b'-', rest) => Some((true, rest)),
        (b'+', rest) => Some((false, rest)),
        _ => Some((false, bytes)),
    }
}

fn eq_ascii_case(left: &[u8], right: &[u8]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .all(|(left, right)| left.eq_ignore_ascii_case(right))
}

#[allow(clippy::arithmetic_side_effects)]
fn parse_signed_decimal_exponent(bytes: &[u8]) -> Option<i64> {
    let (negative, digits) = strip_number_sign(bytes)?;
    if digits.is_empty() || !digits.iter().all(u8::is_ascii_digit) {
        return None;
    }
    let mut value = 0i64;
    for &digit in digits {
        value = value
            .saturating_mul(10)
            .saturating_add(i64::from(digit - b'0'));
    }
    Some(if negative {
        value.saturating_neg()
    } else {
        value
    })
}

#[allow(clippy::arithmetic_side_effects)]
fn analyze_decimal_literal(literal: &str) -> Option<DecimalLiteral<'_>> {
    let bytes = literal.as_bytes();
    let (negative, unsigned) = strip_number_sign(bytes)?;
    if unsigned.is_empty() {
        return None;
    }
    let exponent_index = unsigned
        .iter()
        .position(|byte| byte.eq_ignore_ascii_case(&b'e'));
    let (mantissa, exponent) = if let Some(index) = exponent_index {
        let exponent_text = unsigned.get(index + 1..)?;
        if exponent_text
            .iter()
            .any(|byte| byte.eq_ignore_ascii_case(&b'e'))
        {
            return None;
        }
        (
            unsigned.get(..index)?,
            parse_signed_decimal_exponent(exponent_text)?,
        )
    } else {
        (unsigned, 0)
    };

    let mut point = None;
    let mut digit_count = 0usize;
    let mut digits_before_point = 0usize;
    let mut leading_zero_digits = 0usize;
    let mut nonzero = false;
    for (index, &byte) in mantissa.iter().enumerate() {
        if byte == b'.' {
            if point.replace(index).is_some() {
                return None;
            }
        } else if byte.is_ascii_digit() {
            if point.is_none() {
                digits_before_point += 1;
            }
            digit_count += 1;
            if !nonzero {
                if byte == b'0' {
                    leading_zero_digits += 1;
                } else {
                    nonzero = true;
                }
            }
        } else {
            return None;
        }
    }
    if digit_count == 0 {
        return None;
    }

    Some(DecimalLiteral {
        negative,
        mantissa,
        digits_before_point,
        leading_zero_digits,
        significant_digits: digit_count - leading_zero_digits,
        exponent,
        nonzero,
    })
}

#[allow(
    clippy::arithmetic_side_effects,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::unreachable
)]
pub fn exact_decimal_from_float(value: f64) -> ExactDecimal {
    debug_assert!(value.is_finite());
    let mut result = ExactDecimal {
        digits: [0; 800],
        len: 0,
        shift: 0,
    };
    if value == 0.0 {
        return result;
    }
    let FloatClass::Finite(dyadic) = FloatClass::new(value.abs()) else {
        unreachable!();
    };
    let mut significand = dyadic.significand;
    while significand != 0 {
        result.digits[result.len] =
            u8::try_from(significand % 10).expect("decimal digit fits in u8");
        result.len += 1;
        significand /= 10;
    }
    let (factor, count) = if dyadic.exponent < 0 {
        result.shift = dyadic.exponent;
        (5, dyadic.exponent.unsigned_abs())
    } else {
        (2, dyadic.exponent.cast_unsigned())
    };
    for _ in 0..count {
        let mut carry = 0u16;
        for digit in &mut result.digits[..result.len] {
            let product = u16::from(*digit) * factor + carry;
            *digit = u8::try_from(product % 10).expect("decimal digit fits in u8");
            carry = product / 10;
        }
        while carry != 0 {
            debug_assert!(result.len < result.digits.len());
            result.digits[result.len] = u8::try_from(carry % 10).expect("decimal digit fits in u8");
            result.len += 1;
            carry /= 10;
        }
    }
    result
}

// Write the digits of a sum or difference from least to most significant.
// For subtraction, the left input has the greater magnitude.
#[allow(clippy::arithmetic_side_effects)]
pub fn sum_decimal_digits(
    mut left: impl Iterator<Item = u8> + Clone,
    mut right: impl Iterator<Item = u8> + Clone,
    subtract: bool,
) -> impl Iterator<Item = u8> + Clone {
    let factor = if subtract { -1 } else { 1 };
    let mut carry = 0_i16;
    core::iter::from_fn(move || {
        let (left, right) = (left.next(), right.next());
        if left.is_none() && right.is_none() {
            debug_assert!(carry == 0 || carry == 1);
            return (core::mem::take(&mut carry) == 1).then_some(1);
        }
        let column = carry + i16::from(left.unwrap_or(0)) + factor * i16::from(right.unwrap_or(0));
        carry = column.div_euclid(10);
        u8::try_from(column.rem_euclid(10)).ok()
    })
}

// Decimal lengths and positions are bounded by the representable input
// slice and therefore fit in the arithmetic width used here.
#[allow(
    clippy::arithmetic_side_effects,
    clippy::expect_used,
    clippy::indexing_slicing
)]
fn compare_decimal_to_float(decimal: DecimalLiteral<'_>, value: f64) -> Ordering {
    if !decimal.nonzero {
        return if value == 0.0 {
            Ordering::Equal
        } else if value > 0.0 {
            Ordering::Less
        } else {
            Ordering::Greater
        };
    }
    if value == f64::INFINITY {
        return Ordering::Less;
    }
    if value == f64::NEG_INFINITY {
        return Ordering::Greater;
    }
    if value == 0.0 || decimal.negative != value.is_sign_negative() {
        return if decimal.negative {
            Ordering::Less
        } else {
            Ordering::Greater
        };
    }

    let exact = exact_decimal_from_float(value);
    let decimal_position = i64::try_from(decimal.digits_before_point)
        .expect("decimal position fits in i64")
        .saturating_add(decimal.exponent)
        .saturating_sub(
            i64::try_from(decimal.leading_zero_digits)
                .expect("decimal leading-zero count fits in i64"),
        );
    let exact_position = i64::try_from(exact.len).expect("exact decimal length fits in i64")
        + i64::from(exact.shift);
    let mut magnitude_order = decimal_position.cmp(&exact_position);
    if magnitude_order == Ordering::Equal {
        let mut input = decimal
            .mantissa
            .iter()
            .copied()
            .filter(u8::is_ascii_digit)
            .skip(decimal.leading_zero_digits);
        let count = decimal.significant_digits.max(exact.len);
        for index in 0..count {
            let input_digit = input.next().map_or(0, |digit| digit - b'0');
            let exact_digit = if index < exact.len {
                exact.digits[exact.len - 1 - index]
            } else {
                0
            };
            match input_digit.cmp(&exact_digit) {
                Ordering::Equal => {}
                order => {
                    magnitude_order = order;
                    break;
                }
            }
        }
    }
    if decimal.negative {
        magnitude_order.reverse()
    } else {
        magnitude_order
    }
}

fn select_directed_neighbor(value: f64, exact_order: Ordering, direction: Direction) -> f64 {
    match (exact_order, direction) {
        (Ordering::Less, Direction::Down) | (Ordering::Greater, Direction::Up) => {
            if exact_order == Ordering::Less {
                value.next_down()
            } else {
                value.next_up()
            }
        }
        _ => value,
    }
}

fn parse_decimal_literal(literal: &str, direction: Direction) -> Option<f64> {
    let decimal = analyze_decimal_literal(literal)?;
    let nearest = literal.parse::<f64>().ok()?;
    Some(select_directed_neighbor(
        nearest,
        compare_decimal_to_float(decimal, nearest),
        direction,
    ))
}

fn parse_integer_literal(bytes: &[u8], allow_negative: bool) -> Option<IntegerLiteral<'_>> {
    let (negative, unsigned) = strip_number_sign(bytes)?;
    if negative && !allow_negative {
        return None;
    }
    if unsigned.is_empty() || !unsigned.iter().all(u8::is_ascii_digit) {
        return None;
    }
    let first_nonzero = unsigned
        .iter()
        .position(|&digit| digit != b'0')
        .unwrap_or(unsigned.len());
    Some(IntegerLiteral {
        negative: negative && first_nonzero != unsigned.len(),
        digits: unsigned.get(first_nonzero..)?,
    })
}

#[allow(
    clippy::arithmetic_side_effects,
    clippy::expect_used,
    clippy::indexing_slicing
)]
fn product_digit(
    q: IntegerLiteral<'_>,
    value: &ExactDecimal,
    position: usize,
    carry: &mut u64,
) -> u8 {
    let mut sum = *carry;
    let first = position.saturating_sub(value.len.saturating_sub(1));
    let last = position.min(q.digits.len().saturating_sub(1));
    if !q.digits.is_empty() && first <= last {
        for q_index in first..=last {
            let q_digit = u64::from(q.digits[q.digits.len() - 1 - q_index] - b'0');
            let value_digit = u64::from(value.digits[position - q_index]);
            sum += q_digit * value_digit;
        }
    }
    *carry = sum / 10;
    u8::try_from(sum % 10).expect("decimal digit fits in u8")
}

#[allow(clippy::arithmetic_side_effects, clippy::indexing_slicing)]
fn compare_integer_to_product(
    numerator: IntegerLiteral<'_>,
    numerator_shift: usize,
    denominator: IntegerLiteral<'_>,
    value: &ExactDecimal,
    product_shift: usize,
) -> Ordering {
    let end = numerator_shift.saturating_add(numerator.digits.len()).max(
        product_shift
            .saturating_add(denominator.digits.len())
            .saturating_add(value.len)
            .saturating_add(1),
    );
    let mut carry = 0u64;
    let mut order = Ordering::Equal;
    for position in 0..end {
        let left = if position >= numerator_shift {
            let index = position - numerator_shift;
            if index < numerator.digits.len() {
                numerator.digits[numerator.digits.len() - 1 - index] - b'0'
            } else {
                0
            }
        } else {
            0
        };
        let right = if position >= product_shift {
            product_digit(denominator, value, position - product_shift, &mut carry)
        } else {
            0
        };
        if left != right {
            order = left.cmp(&right);
        }
    }
    debug_assert_eq!(carry, 0);
    order
}

#[allow(clippy::arithmetic_side_effects, clippy::expect_used)]
fn compare_rational_magnitude_to_float(
    numerator: IntegerLiteral<'_>,
    denominator: IntegerLiteral<'_>,
    value: f64,
) -> Ordering {
    debug_assert!(!numerator.negative && !denominator.negative && value >= 0.0);
    if numerator.digits.is_empty() {
        return if value == 0.0 {
            Ordering::Equal
        } else {
            Ordering::Less
        };
    }
    if value == 0.0 {
        return Ordering::Greater;
    }
    if value == f64::INFINITY {
        return Ordering::Less;
    }
    let exact = exact_decimal_from_float(value);
    if exact.shift >= 0 {
        compare_integer_to_product(
            numerator,
            0,
            denominator,
            &exact,
            usize::try_from(exact.shift).expect("nonnegative decimal shift fits in usize"),
        )
    } else {
        compare_integer_to_product(
            numerator,
            usize::try_from(exact.shift.unsigned_abs())
                .expect("decimal shift magnitude fits in usize"),
            denominator,
            &exact,
            0,
        )
    }
}

#[allow(clippy::arithmetic_side_effects)]
fn parse_rational_literal(bytes: &[u8], direction: Direction) -> Option<f64> {
    let slash = bytes.iter().position(|&byte| byte == b'/')?;
    let denominator_bytes = bytes.get(slash + 1..)?;
    if denominator_bytes.contains(&b'/') {
        return None;
    }
    let numerator = parse_integer_literal(bytes.get(..slash)?, true)?;
    let denominator = parse_integer_literal(denominator_bytes, false)?;
    if denominator.digits.is_empty() {
        return None;
    }
    if numerator.digits.is_empty() {
        return Some(if numerator.negative { -0.0 } else { 0.0 });
    }
    let magnitude_numerator = IntegerLiteral {
        negative: false,
        digits: numerator.digits,
    };

    let mut lower_bits = 0u64;
    let mut upper_bits = f64::INFINITY.to_bits();
    while upper_bits - lower_bits > 1 {
        let middle_bits = lower_bits + (upper_bits - lower_bits) / 2;
        let middle = f64::from_bits(middle_bits);
        match compare_rational_magnitude_to_float(magnitude_numerator, denominator, middle) {
            Ordering::Less => upper_bits = middle_bits,
            Ordering::Greater => lower_bits = middle_bits,
            Ordering::Equal => {
                let exact = if numerator.negative { -middle } else { middle };
                return Some(exact);
            }
        }
    }
    let lower = f64::from_bits(lower_bits);
    let upper = f64::from_bits(upper_bits);
    Some(match (numerator.negative, direction) {
        (false, Direction::Down) => lower,
        (false, Direction::Up) => upper,
        (true, Direction::Down) => -upper,
        (true, Direction::Up) => -lower,
    })
}

#[allow(clippy::arithmetic_side_effects)]
fn parse_hex_mantissa(mantissa: &[u8]) -> Option<(u128, usize, usize, usize, bool, bool)> {
    let mut point_seen = false;
    let mut digit_count = 0usize;
    let mut fractional_digits = 0usize;
    let mut significant_started = false;
    let mut significant_digits = 0usize;
    let mut retained_digits = 0usize;
    let mut significand = 0u128;
    let mut sticky = false;
    for &byte in mantissa {
        if byte == b'.' {
            if point_seen {
                return None;
            }
            point_seen = true;
            continue;
        }
        let digit = match byte {
            b'0'..=b'9' => byte - b'0',
            b'a'..=b'f' => byte - b'a' + 10,
            b'A'..=b'F' => byte - b'A' + 10,
            _ => return None,
        };
        digit_count += 1;
        if point_seen {
            fractional_digits += 1;
        }
        if digit != 0 {
            significant_started = true;
        }
        if significant_started {
            significant_digits += 1;
            if retained_digits < 31 {
                significand = (significand << 4) | u128::from(digit);
                retained_digits += 1;
            } else {
                sticky |= digit != 0;
            }
        }
    }
    (digit_count != 0).then_some((
        significand,
        fractional_digits,
        significant_digits,
        retained_digits,
        sticky,
        significant_started,
    ))
}

#[allow(clippy::arithmetic_side_effects, clippy::expect_used)]
fn parse_hex_literal(bytes: &[u8], direction: Direction) -> Option<f64> {
    let (negative, unsigned) = strip_number_sign(bytes)?;
    if unsigned.len() < 4
        || unsigned.first() != Some(&b'0')
        || !unsigned
            .get(1)
            .is_some_and(|byte| byte.eq_ignore_ascii_case(&b'x'))
    {
        return None;
    }
    let exponent_index = unsigned
        .get(2..)?
        .iter()
        .position(|byte| byte.eq_ignore_ascii_case(&b'p'))?
        + 2;
    let exponent_text = unsigned.get(exponent_index + 1..)?;
    if exponent_text
        .iter()
        .any(|byte| byte.eq_ignore_ascii_case(&b'p'))
    {
        return None;
    }
    let exponent = parse_signed_decimal_exponent(exponent_text)?;
    let mantissa = unsigned.get(2..exponent_index)?;
    let (
        significand,
        fractional_digits,
        significant_digits,
        retained_digits,
        sticky,
        significant_started,
    ) = parse_hex_mantissa(mantissa)?;
    if !significant_started {
        return Some(if negative { -0.0 } else { 0.0 });
    }
    let omitted_digits = significant_digits - retained_digits;
    let binary_exponent = exponent
        .saturating_sub(
            i64::try_from(fractional_digits)
                .expect("fractional digit count fits in i64")
                .saturating_mul(4),
        )
        .saturating_add(
            i64::try_from(omitted_digits)
                .expect("omitted digit count fits in i64")
                .saturating_mul(4),
        );
    if binary_exponent > 4096 {
        return Some(match (negative, direction) {
            (false, Direction::Down) => f64::MAX,
            (false, Direction::Up) => f64::INFINITY,
            (true, Direction::Down) => f64::NEG_INFINITY,
            (true, Direction::Up) => -f64::MAX,
        });
    }
    if binary_exponent < -4096 {
        return Some(match (negative, direction) {
            (false, Direction::Down) => -0.0,
            (false, Direction::Up) => f64::from_bits(1),
            (true, Direction::Down) => -f64::from_bits(1),
            (true, Direction::Up) => 0.0,
        });
    }
    Some(
        WideDyadic {
            negative,
            significand,
            exponent: i32::try_from(binary_exponent).expect("hex exponent fits in i32"),
        }
        .pack(sticky, direction),
    )
}

// Certified argument-reduction predicates used by interval kernels.

#[derive(Clone, Copy)]
pub enum TrigPoint {
    SinMinimum,
    SinMaximum,
    CosMinimum,
    CosMaximum,
    TanPole,
}

#[allow(
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_precision_loss
)]
pub fn contains_trig_point(inf: f64, sup: f64, point: TrigPoint) -> bool {
    if !inf.is_finite() || !sup.is_finite() {
        return true;
    }

    let (phase, phase_quadrant) = match point {
        TrigPoint::SinMinimum => (-FRAC_PI_2, -1),
        TrigPoint::SinMaximum | TrigPoint::TanPole => (FRAC_PI_2, 1),
        TrigPoint::CosMinimum => (PI, 2),
        TrigPoint::CosMaximum => (0.0, 0),
    };
    let (period, period_quadrants) = if matches!(point, TrigPoint::TanPole) {
        (PI, 2)
    } else {
        (TAU, 4)
    };
    let (phase_lower, phase_upper) = if phase == 0.0 {
        (-0.0, 0.0)
    } else {
        (phase.next_down(), phase.next_up())
    };
    let period_lower = period.next_down();
    let period_upper = period.next_up();
    let numerator_lower = sub(inf, phase_upper, Direction::Down);
    let numerator_upper = sub(sup, phase_lower, Direction::Up);
    let quotient_lower = f64::min(
        div(numerator_lower, period_lower, Direction::Down),
        div(numerator_lower, period_upper, Direction::Down),
    );
    let quotient_upper = f64::max(
        div(numerator_upper, period_lower, Direction::Up),
        div(numerator_upper, period_upper, Direction::Up),
    );
    if libm::ceil(quotient_lower) > libm::floor(quotient_upper) {
        return false;
    }

    let width = sub(sup, inf, Direction::Up);
    if width >= period_lower {
        return true;
    }
    let Some(angle) = reduce_trig(inf) else {
        return true;
    };
    let (remainder_lower, remainder_upper) = angle.remainder;
    let mut quarter_turns = (phase_quadrant - angle.quadrant).rem_euclid(period_quadrants);
    if quarter_turns == 0 && remainder_lower > 0.0 {
        quarter_turns = period_quadrants;
    }
    // The first possible point is at the selected quadrant plus at most
    // four quarter turns. Subtract the upper remainder for a lower bound
    // on the distance. FRAC_PI_2 is below the exact quarter turn.
    let distance = fma(
        quarter_turns as f64,
        FRAC_PI_2,
        -remainder_upper,
        Direction::Down,
    );
    distance <= width
}

#[cfg(test)]
mod tests {
    use super::{Direction, FloatClass, div, div_finite, div_normal};

    #[test]
    fn normal_division_certifies_exact_and_inexact_candidates() {
        for (x, y) in [(1.0, 2.0), (1.0, 3.0), (-1.0, 3.0), (3.0, -7.0)] {
            let (FloatClass::Finite(a), FloatClass::Finite(b)) =
                (FloatClass::new(x), FloatClass::new(y))
            else {
                continue;
            };
            for direction in [Direction::Down, Direction::Up] {
                assert_eq!(
                    div_normal(x, y, a, b, direction).map(f64::to_bits),
                    Some(div_finite(a, b, 0, direction).to_bits())
                );
            }
        }
    }

    #[test]
    fn directed_division_matches_integer_quotients_bit_for_bit() {
        const EXPONENT_BITS: u64 = 0x7ff0_0000_0000_0000;
        let check = |x, y| {
            let (FloatClass::Finite(a), FloatClass::Finite(b)) =
                (FloatClass::new(x), FloatClass::new(y))
            else {
                return;
            };
            for direction in [Direction::Down, Direction::Up] {
                assert_eq!(
                    div(x, y, direction).to_bits(),
                    div_finite(a, b, 0, direction).to_bits(),
                    "{x} / {y} toward {direction:?}"
                );
            }
        };

        let boundaries = [
            f64::from_bits(1),
            f64::MIN_POSITIVE.next_down(),
            f64::MIN_POSITIVE,
            f64::MIN_POSITIVE.next_up(),
            0.5,
            1.0_f64.next_down(),
            1.0,
            1.0_f64.next_up(),
            2.0,
            f64::MAX.next_down(),
            f64::MAX,
        ];
        for x in boundaries {
            for y in boundaries {
                for x in [x, -x] {
                    for y in [y, -y] {
                        check(x, y);
                    }
                }
            }
        }

        let mut state = 0x78db_27b6_ec3f_a9d1_u64;
        let mut next = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            state
        };
        for _ in 0..32_768 {
            let x = next();
            let y = next();
            check(f64::from_bits(x), f64::from_bits(y));
            // Correlated exponents exercise both shifts without falling
            // back because the quotient overflowed or became subnormal.
            let same_binade = (x & EXPONENT_BITS) | (y & !EXPONENT_BITS);
            check(f64::from_bits(x), f64::from_bits(same_binade));
        }
    }
}
