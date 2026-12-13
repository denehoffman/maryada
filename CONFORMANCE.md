# IEEE Std 1788.1-2017 conformance

maryada conforms to IEEE Std 1788.1-2017 for its binary64 real interval API. This document describes the scope of that conformance, the declared accuracy modes, and the implementation of the standard's required features. The crate's complex interval extensions are outside the scope of the standard.

## Declared operation accuracy

The ranges below comprise all binary64 interval inputs, including empty and unbounded inputs. A decorated operation has the same accuracy as its interval part.

| Operations | Declared mode |
| --- | --- |
| `neg`, `add`, `sub`, `mul`, `div`, `recip`, `sqr`, `sqrt`, `fma` | tightest |
| `sign`, `ceil`, `floor`, `trunc`, `roundTiesToEven`, `roundTiesToAway` | tightest |
| `abs`, `min`, `max` | tightest |
| `cancelMinus`, `cancelPlus` | result prescribed by 6.7.3 |
| `intersection`, `convexHull` | tightest |
| `exp`, `log` | accurate |
| `pown`, `pow`, `exp2`, `exp10`, `log2`, `log10` | valid |
| `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2` | valid |
| `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh` | valid |

"Tightest", "accurate", "valid", and the accuracy of a decorated operation have the meanings defined in 6.5. The remaining valid declarations are deliberately weaker than the standard's recommended accurate mode. Accurate mode is a recommendation ("should") in 6.5.2, whereas valid enclosure is the conformance requirement for those operations.

For finite bounded inputs, `mid` uses Rust's binary64 midpoint operation. It avoids overflow in the sum and returns the binary64 midpoint rounded to nearest. The other cases of `mid`, and `inf`, `sup`, `wid`, `rad`, `mag`, and `mig`, follow 6.7.6 directly.

`intervalToText` recognizes an absent conversion specifier, the empty string, and `hex`. They all select the same exact hexadecimal interval-literal layout. An unrecognized specifier falls back to that layout, which still exactly encloses the input.

## Mandatory features

| Requirement | Implementation | Conformance coverage |
| --- | --- | --- |
| 5.2 decorations | `Decoration` provides `ill`, `trv`, `def`, `dac`, and `com` in propagation order. | `tests/decorations.rs` covers ordering, permitted combinations, and propagation. |
| 6.7.1 constants | Bare and decorated Empty and Entire constants use the prescribed initial decorations. | `tests/interval_api.rs` covers the required constants and initial decorations. |
| 6.7.2 elementary functions | Every operation in Table 4.1 has bare and decorated entry points. | The ITF1788 runner covers every operation family. Tightest kernels use exact directed algorithms; other kernels use documented source-error bounds or directed compositions with explicit remainders. |
| 6.7.3 cancellative operations | `cancelMinus` and `cancelPlus`, including trivial decorated versions. | The portable ITF1788 cancellation cases cover both operations. |
| 6.7.4 set operations | `intersection` and `convexHull`, including trivial decorated versions. | The portable ITF1788 set cases cover both operations. |
| 6.7.5 constructors | Bare and decorated numeric and text constructors, with required failure values and signals. | `tests/text_interchange.rs` and `tests/signals.rs` cover the grammar and exception behavior. |
| 6.7.6 numeric functions | `inf`, `sup`, `mid`, `rad`, `wid`, `mag`, and `mig`; `midRad` is also provided. | The portable ITF1788 numeric cases cover the required functions. |
| 6.7.7 boolean functions | `isEmpty`, `isEntire`, `equal`, `subset`, `interior`, `disjoint`, and decorated `isNaI`. | The portable ITF1788 boolean cases cover the required functions. |
| 6.7.8 decoration operations | Decoration comparisons, `newDec`, `intervalPart`, `decorationPart`, and `setDec`. | `tests/decorations.rs` and `tests/signals.rs` cover initialization, permitted combinations, the min rule, local classes, NaI propagation, and signals. |
| 6.8.2 text input | Required number, bracket, uncertain, decorated, Empty, Entire, and NaI forms. | `tests/text_interchange.rs` covers accepted and rejected forms, accuracy-relaxed inputs, overflow, and signals. |
| 6.8.3 text output | Exact hexadecimal enclosure layout for bare and decorated intervals; invalid specifiers still produce valid enclosing literals. | `tests/text_interchange.rs` covers round trips and the recognized specifiers documented above. |
| 7.3 interchange | Standard inf-sup and inf-sup-decoration encodings in both byte orders. | `tests/text_interchange.rs` covers canonical special objects, every decoration octet, round trips, and malformed-object signals. |

## Implementation details

### Numerical enclosure mechanisms

The basic directed kernels determine error directions with exact arithmetic. Finite multiplication uses an exact dyadic product of at most 106 significand bits. Division can start from a normal hardware quotient and use an exact dyadic residual to certify the quotient and its adjacent bound. The fallback retains 74 quotient bits and a remainder flag. Square root uses an integer square root and exact remainder. Fused multiply-add combines the exact product with the addend in a 127-bit fixed-point window. The common packer rounds the retained dyadic value toward the requested direction, including subnormal and overflow cases. Addition uses an error-free two-sum decomposition. These mechanisms establish the `tightest` declarations for the basic operations.

The `sum` and `dot` extensions accumulate exact endpoint values on the `2^-2148` product grid. Dot selects the exact lower and upper product for each interval pair. Every finite binary64 product has magnitude below `2^2048`, so 67 64-bit words per sign accommodate any slice length on a 64-bit or smaller target. The two sign totals are subtracted before final directed rounding. This gives the tightest binary64 bounds even when individual terms would overflow or underflow in binary64.

For large bare interval matrix products, a scan can certify that each operand's endpoints are signed 64-bit integers on a common power-of-two grid. The sum of the operands' magnitude bit lengths plus the ceiling of the base-two logarithm of the inner dimension bounds the bit length needed for every partial sum. When it fits in a signed 128-bit integer, the product accumulates exact endpoint products in row blocks and rounds each result once. The directed interval FMA loop handles all other inputs.

The pinned `libm` sources give explicit finite-result error bounds below one ulp for `exp` and `log`. maryada widens these results by one representable step in each requested direction and handles exact values, infinities, underflow, and overflow separately. The resulting endpoint is at most one representable step outside the tightest endpoint, which establishes the `accurate` declaration for `exp` and `log`. For normal nonintegral results, `exp2` similarly uses the pinned kernel's documented error bound below 0.503 ulp and widens by one step; subnormal and infinite results retain a directed multiplication by a one-sided enclosure of `ln(2)` followed by `exp`. `log2` and `log10` use directed division of a `log` enclosure by one-sided adjacent binary64 enclosures of `ln(2)` and `ln(10)`. `sinh` uses a positive-term directed series with a geometric remainder bound near zero and its exponential identity elsewhere; `cosh` uses its exponential identity throughout. `tanh`, `asinh`, `acosh`, and `atanh` use stable directed identities built from those kernels. `atan2` uses directed division, `atan`, and outward enclosures of the required multiples of pi; `atan` itself uses range reduction to a directed alternating series with an explicit next-term remainder bound. `asin` and `acos` reduce to directed `atan` and square root identities. `exp10` and `pow` are likewise interval compositions of directed kernels rather than calls to unchecked point implementations.

For `sin`, `cos`, and `tan`, endpoint evaluation uses an integer multiple of an outward-enclosed `pi/2` and a remainder contained in `[-0.8, 0.8]`. The fast reduction subtracts the leading binary64 part of `pi/2` before subtracting its enclosed tail, using directed fused multiply-add for both steps. For large arguments, fixed-point multiplication by the 1280-bit lower approximation of `2/pi` determines a quadrant and a signed 128-bit fraction. Truncation of the constant and the fraction contributes less than `2^-127` to the scaled argument. The fraction and its error bound enclose the remainder in units of `pi/2`. The quadrant selects the sine or cosine Taylor series of the remainder. Each normalized Taylor tail has decreasing terms, so its exact value lies between zero and its first coefficient. Directed Horner evaluation starts with that enclosure of the omitted tail and uses outward enclosures of the retained coefficients. It alternates rounding directions at each subtraction to propagate the requested bound.

For non-singleton trigonometric inputs, a directed phase quotient tests for possible extrema or tangent poles. If a narrow interval might contain one, the lower endpoint's reduced angle gives a lower bound on the distance to the first candidate. A distance greater than the interval's upper width excludes the candidate.

The conformance runner includes 4,642 portable ITF1788 cases. It requires exact interval bounds and exact decorations for the operation groups whose accuracy is required to be tightest. For the remaining elementary functions it checks containment of the tight reference result. These cases exercise sampled enclosures, while the directed construction of the kernels provides the guarantee over all binary64 inputs.

The `libm` dependency is pinned to version 0.2.16 so a later compatible release cannot silently change the elementary kernels used by the implementation.

Additional integration tests cover the required decimal, hexadecimal, rational, bracket, uncertain, decorated, empty, entire, and NaI literal forms; malformed and accuracy-relaxed inputs; text-output round trips; canonical and malformed big- and little-endian interchange encodings; and the required exception conditions.

## Binary64 point operations

The `point` module is an extension outside IEEE 1788.1. For finite binary64
inputs in the real domain, each ordinary interval operation encloses the
matching point result. The statement applies to every input in the box.
It assumes binary64 operations with round-to-nearest, ties-to-even, gradual
underflow and no excess precision. Overflow is represented by an infinite
endpoint. The interval membership predicate is for finite real numbers.

Let the exact result be `y`. A binary64 interval containing `y` necessarily
contains both its downward and upward binary64 roundings. They coincide if
`y` is representable. Thus a faithfully rounded scalar result belongs to
every such interval, independently of how the interval kernel computes its
bounds or whether the scalar approximation is monotone.

The elementary point kernels rely on the [accuracy contract of fpmath
0.2.0](https://docs.rs/fpmath/0.2.0/fpmath/#accuracy). Its error limit of
0.5 + 2⁻¹⁰ ulp is strictly less than one step in the ordered sequence of
binary64 values. The [upstream error measure](https://github.com/eduardosm/rust-fpmath/blob/b43435ec9f5cddf902290af8192f72fd24a5403e/tests/math/f64/mod.rs#L44-L92)
counts each adjacent pair as one step even across a power of two. This
implies faithful rounding, including at changes of spacing. Recheck that
contract when changing the pinned version. The paired `sinpi_cospi` uses
the same argument for each component with exact angle π times its input.
The product with `Interval::PI` encloses that angle.

Basic arithmetic uses binary64 rounding. The fused multiply-add and
integer rounding functions use the pinned `libm` primitives. Scalar `sum`
and `dot` reuse the exact accumulator and choose the nearest direction
from the rounding bit, retained parity and sticky bits. Sign maps both
zeros to zero. Real `pow` excludes negative bases and zero to a nonpositive
exponent. The `atan2` cut takes +π for both signs of zero on the negative
axis, and the origin has no real value.

## Conformance statement

maryada provides all four conformance requirements in 1.5: the five decorations; all required operations in 6.7 with the mandatory accuracy modes; text input and output under 6.8.2 and 6.8.3; and the interchange representation under 7.3. The operation table supplies the tightness documentation required by 6.5.3 over the complete input range.

The remaining elementary functions declared valid may also be raised to the standard's recommended accurate mode in the future. Accurate mode is not required for conformance, and the current valid implementations satisfy the applicable requirements.
