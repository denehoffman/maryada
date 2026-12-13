//! A `no_std` binary64 real interval arithmetic library conforming to IEEE 1788.1.
//!
//! The complex interval extensions are outside the scope of the
//! standard.
//!
//! maryada provides [`Interval`] and [`DecoratedInterval`] for outward-rounded
//! real interval arithmetic and text and binary interchange. The `complex`
//! feature adds `ComplexBox` and `ComplexDisk`. Most real arithmetic functions
//! are generic over [`IntervalDatum`], so the same standards-oriented
//! free-function API works with bare and decorated intervals.
//!
//! [`EnclosureOps`] provides chaining-friendly operations shared by real
//! intervals and complex boxes. [`IntervalOps`] adds operations specific to
//! real intervals:
//!
//! ```
//! use maryada::{EnclosureOps, Interval, IntervalOps};
//!
//! let x = Interval::new(1.0, 2.0);
//! let y = x.sqr();
//!
//! assert_eq!(y.bounds(), (1.0, 4.0));
//! ```
//!
//! [`point`] provides binary64 counterparts to real interval operations. For
//! example, `exp(xs)` encloses `point::exp(x)` for every finite `x` in `xs`.
//!
//! Operations return enclosing intervals. Decorated operations additionally
//! propagate the weakest input or operation decoration. APIs that report IEEE
//! exception conditions accept a [`SignalSink`]; pass `&mut ()` to ignore them.

#![no_std]

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
mod readme {}

#[cfg(feature = "branch")]
extern crate alloc;

#[cfg(feature = "branch")]
mod branch;
#[cfg(feature = "complex")]
mod complex;
#[cfg(feature = "complex")]
mod complex_disk;
mod decimal_text;
mod dual;
mod enclosure;
mod interchange;
#[cfg(feature = "linalg")]
mod linalg;
mod ops;
pub mod point;
mod rounding;
#[cfg(feature = "serde")]
mod serialization;
mod signals;
mod text;
mod types;
mod ux;

#[cfg(feature = "branch")]
pub use branch::*;
#[cfg(feature = "complex")]
pub use complex::{ComplexBox, ComplexEnclosure};
#[cfg(feature = "complex")]
pub use complex_disk::{ComplexDisk, ComplexDiskError};
pub use decimal_text::{DecimalIntervalFormat, write_interval_decimal};
pub use dual::IntervalDual;
pub use enclosure::EnclosureOps;
pub use interchange::*;
#[cfg(all(feature = "linalg", feature = "num-complex", feature = "alloc"))]
pub use linalg::{DComplexIntervalMatrix, DComplexIntervalRowVector, DComplexIntervalVector};
#[cfg(all(feature = "linalg", feature = "alloc"))]
pub use linalg::{DIntervalMatrix, DIntervalRowVector, DIntervalVector};
#[cfg(feature = "linalg")]
pub use linalg::{
    EpsilonInflationSolver, GaussSeidelSolver, GaussianEliminationSolver, HansenBliekRohnSolver,
    InitialEnclosure, IntervalMatrix, JacobiSolver, KrawczykError, KrawczykOutcome, KrawczykSolver,
    MatrixShapeError, OIntervalMatrix, OIntervalRowVector, OIntervalVector, Preconditioned,
    Preconditioner, PreparedEpsilonInflation, SIntervalMatrix, SIntervalRowVector, SIntervalVector,
    SolveError, Solver, StoppingTolerance, krawczyk_contract,
};
#[cfg(all(feature = "linalg", feature = "num-complex"))]
pub use linalg::{
    OComplexIntervalMatrix, OComplexIntervalRowVector, OComplexIntervalVector,
    SComplexIntervalMatrix, SComplexIntervalRowVector, SComplexIntervalVector,
};
pub use ops::*;
pub use signals::{Signal, SignalFlags, SignalSink};
pub use text::{
    ParseIntervalDiagnostic, ParseIntervalError, ParseIntervalErrorKind, TextError,
    interval_to_text,
};
pub use types::{
    DecoratedInterval, Decoration, Interval, IntervalConstructionError, IntervalDatum, IntervalSet,
    InvalidDecoration,
};
pub use ux::IntervalOps;

pub mod prelude {
    //! Common interval types for glob imports.

    pub use crate::{DecoratedInterval, Decoration, EnclosureOps, Interval, IntervalOps};
}
