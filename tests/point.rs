#![allow(missing_docs)]

use core::f64::consts::{FRAC_PI_2, LN_2, PI, TAU};
use maryada::{DotLengthMismatch, EnclosureOps, Interval, IntervalOps, point};

fn encloses(name: &str, x: f64, range: Interval, value: f64) {
    let (lo, hi) = range.bounds();
    assert!(
        lo <= value && value <= hi,
        "{name} at {x:?} returned {value:?} outside {range:?}"
    );
}

fn check_unary(x: f64, xs: Interval) {
    assert!(xs.contains(x));
    macro_rules! check {
        ($($name:ident),+) => {
            $(encloses(stringify!($name), x, maryada::$name(xs), point::$name(x));)+
        };
    }
    check!(
        neg,
        sqr,
        abs,
        sign,
        ceil,
        floor,
        trunc,
        round_ties_to_even,
        round_ties_to_away
    );
    check!(
        exp, expm1, exp2, exp10, sin, cos, tan, atan, sinh, cosh, tanh, asinh
    );
    if x != 0.0 {
        check!(recip);
    }
    if x >= 0.0 {
        check!(sqrt);
    }
    if x > 0.0 {
        check!(log, log2, log10);
    }
    if x > -1.0 {
        check!(log1p);
    }
    if x.abs() <= 1.0 {
        check!(asin, acos);
    }
    if x.abs() < 1.0 {
        check!(atanh);
    }
    if x >= 1.0 {
        check!(acosh);
    }

    let (s, c) = point::sin_cos(x);
    encloses("sin_cos sine", x, xs.sin(), s);
    encloses("sin_cos cosine", x, xs.cos(), c);
    let radians = maryada::mul(xs, Interval::PI);
    let (s, c) = point::sinpi_cospi(x);
    encloses("sinpi_cospi sine", x, radians.sin(), s);
    encloses("sinpi_cospi cosine", x, radians.cos(), c);
}

#[test]
fn singleton_and_interior_points_near_domain_and_rounding_boundaries() {
    for x in [
        -f64::MAX,
        -745.133_219_101_941_1,
        -708.396_418_532_264_1,
        -56.0 * LN_2,
        -2.0,
        -1.5,
        -1.0,
        -0.5,
        -f64::EPSILON,
        -f64::MIN_POSITIVE,
        -0.0,
        0.0,
        f64::MIN_POSITIVE,
        f64::EPSILON,
        0.125,
        0.5 * LN_2,
        0.5,
        LN_2,
        1.0,
        1.5,
        2.0,
        FRAC_PI_2,
        PI,
        TAU,
        709.782_712_893_384,
        1e100,
        f64::MAX,
    ] {
        let xs = Interval::new(x.next_down(), x.next_up());
        for v in [x.next_down(), x, x.next_up()] {
            if v.is_finite() {
                check_unary(v, Interval::from(v));
                check_unary(v, xs);
            }
        }
    }
    for x in [-1.5, -0.25, 0.0, 0.125, 1.0, 1.5] {
        check_unary(x, Interval::new(-2.0, 2.0));
    }
}

#[test]
fn transfer_functions_across_all_normal_exponents() {
    for exponent in 1..=2046_u64 {
        let power = f64::from_bits(exponent << 52);
        for x in [power, -power] {
            let xs = Interval::new(x.next_down().next_down(), x.next_up().next_up());
            for v in [x.next_down(), x, x.next_up()] {
                encloses("exp", v, xs.exp(), point::exp(v));
                encloses("expm1", v, maryada::expm1(xs), point::expm1(v));
                if v > 0.0 {
                    encloses("log", v, xs.log(), point::log(v));
                }
            }
        }
    }
}

#[test]
fn preserves_tight_tanh_and_exact_axes() {
    // The libm approximation can exceed x here. The exact value is below x.
    let x = 3.279_466_645_145_031e-15_f64;
    assert_eq!(Interval::from(x).tanh(), Interval::new(x.next_down(), x));
    assert_eq!(point::tanh(x), x);
    assert_eq!(point::sinpi_cospi(0.5), (1.0, 0.0));
    assert_eq!(point::sinpi_cospi(1.0), (0.0, -1.0));
    assert_eq!(point::sinpi_cospi(1.5), (-1.0, 0.0));
    assert_eq!(point::sinpi_cospi(2.0), (0.0, 1.0));
}

#[test]
fn signed_zero_branch_cut_and_real_domains() {
    for zero in [0.0_f64, -0.0] {
        assert_eq!(point::exp(zero), 1.0);
        assert_eq!(point::log(zero), f64::NEG_INFINITY);
        for f in [
            point::sqrt,
            point::sign,
            point::sin,
            point::expm1,
            point::log1p,
        ] {
            assert_eq!(f(zero).to_bits(), zero.to_bits());
        }
        assert_eq!(point::atan2(zero, -1.0), PI);
        assert!(maryada::atan2(Interval::ZERO, -Interval::ONE).contains(point::atan2(zero, -1.0)));
        assert!(point::atan2(zero, 0.0).is_nan());
        assert!(point::atan2(zero, -0.0).is_nan());
        assert_eq!(point::pown(zero, 0), 1.0);
        assert!(point::pow(zero, 0.0).is_nan());
        assert!(point::pow(zero, -1.0).is_nan());
        assert_eq!(point::pow(zero, 0.5), 0.0);
    }
    assert!(point::pow(-2.0, 3.0).is_nan());
    assert_eq!(point::pown(-2.0, 3), -8.0);
    assert!(point::log(-1.0).is_nan());
    assert!(point::acosh(-2.0).is_nan());
    assert!(point::sqrt(-1.0).is_nan());
    assert!(point::asin(1.5).is_nan());
    assert_eq!(point::expm1(f64::NEG_INFINITY), -1.0);
    assert_eq!(point::expm1(f64::MAX), f64::INFINITY);
    assert_eq!(point::exp(-f64::MAX), 0.0);
}

#[test]
fn multiple_inputs_include_interior_values() {
    let inputs = [
        -f64::MAX,
        -2.0,
        -1.0,
        -0.0,
        f64::from_bits(1),
        0.5,
        1.0,
        2.0,
        f64::MAX,
    ];
    for x in inputs {
        for y in inputs {
            for box_of in [Interval::from, |v: f64| {
                Interval::new(v.next_down(), v.next_up())
            }] {
                let a = box_of(x);
                let b = box_of(y);
                macro_rules! check {
                    ($($name:ident),+) => {
                        $(encloses(stringify!($name), x, maryada::$name(a, b), point::$name(x, y));)+
                    };
                }
                check!(add, sub, mul, min, max);
                if y != 0.0 {
                    check!(div);
                }
                if x > 0.0 || (x == 0.0 && y > 0.0) {
                    check!(pow);
                }
                if x != 0.0 || y != 0.0 {
                    check!(atan2);
                }
                encloses("hypot", x, a.hypot(b), point::hypot(x, y));
                encloses("fma", x, maryada::fma(a, b, -a), point::fma(x, y, -x));
            }
        }
        for n in [i32::MIN, -3, -1, 0, 1, 2, 3, i32::MAX] {
            if x != 0.0 || n >= 0 {
                encloses("pown", x, Interval::from(x).pown(n), point::pown(x, n));
            }
        }
    }
}

#[test]
fn reductions_round_once_including_ties_sticky_bits_and_overflow() {
    let half = f64::EPSILON / 2.0;
    let tiny = f64::from_bits(1);
    let max = f64::MAX;
    assert_eq!(point::sum(&[]), 0.0);
    assert_eq!(point::sum(&[1.0, half]), 1.0);
    assert_eq!(point::sum(&[1.0, half, tiny]), 1.0_f64.next_up());
    assert_eq!(point::sum(&[-1.0, -half, -tiny]), (-1.0_f64).next_down());
    assert_eq!(
        point::sum(&[1.0_f64.next_up(), half]),
        1.0_f64.next_up().next_up()
    );
    assert_eq!(point::sum(&[max, max]), f64::INFINITY);
    assert_eq!(point::sum(&[-max, -max]), f64::NEG_INFINITY);
    assert_eq!(point::sum(&[max, max, tiny, -max, -max]), tiny);
    assert_eq!(point::dot(&[max, max, tiny], &[max, -max, 1.0]), Ok(tiny));
    assert_eq!(point::dot(&[tiny], &[0.5]), Ok(0.0));
    assert_eq!(point::dot(&[tiny, tiny], &[0.5, tiny]), Ok(tiny));
    assert_eq!(point::dot(&[tiny], &[1.5]), Ok(tiny.next_up()));
    assert_eq!(
        point::dot(&[1.0], &[]),
        Err(DotLengthMismatch { left: 1, right: 0 })
    );
    assert_eq!(point::dot(&[], &[]), Ok(0.0));
    assert!(point::sum(&[f64::NAN]).is_nan());
    assert!(point::dot(&[f64::INFINITY], &[0.0]).is_ok_and(f64::is_nan));
}
