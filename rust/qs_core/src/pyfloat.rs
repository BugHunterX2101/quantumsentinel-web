// Additional terms under AGPL-3.0 section 7: see NOTICE
//! The CPython number semantics the L2 reference depends on, reproduced
//! bit for bit.
//!
//! The Python reference is the specification, so every value this crate
//! stores must be the value CPython would have stored: the same IEEE-754
//! double, and an `int` where CPython would hold an `int` (it reaches JSON
//! as `0`, not `0.0`, and so changes every hash taken over the output).
//! Rust never contracts `a * b + c` into a fused multiply-add, and this
//! crate is built without fast-math, so plain `f64` arithmetic in the same
//! order as the Python source gives the same results.
//!
//! `backend/services/l2_native.py` checks these helpers against the running
//! interpreter's own `sum`, `round`, `max` and `min` before it enables the
//! native core, so a Python release that changed any of them would turn the
//! native path off rather than produce different numbers.

/// `_EPS` of order_book.py, matching_engine.py and paper_exchange.py.
pub const EPS: f64 = 1e-9;

/// A number as Python stored it: a float, or an int whose value is `v`
/// exactly (only small ints occur: the 0 of an empty `sum()`, and an int
/// order quantity or starting cash, which the wrapper bounds below 2**53).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Num {
    pub v: f64,
    pub int: bool,
}

impl Num {
    /// The int 0 that `sum()` returns for an empty sequence.
    pub const INT0: Num = Num { v: 0.0, int: true };

    #[inline]
    pub fn f(v: f64) -> Num {
        Num { v, int: false }
    }
}

/// `max(a, b)` as the builtin computes it: the first argument unless the
/// second compares greater (so `max(0.0, -0.0)` is `0.0`, `max(-0.0, 0.0)`
/// is `-0.0`, and a NaN second argument never wins).
#[inline]
pub fn py_max(a: f64, b: f64) -> f64 {
    if b > a {
        b
    } else {
        a
    }
}

/// `min(a, b)` as the builtin computes it: the first argument unless the
/// second compares less.
#[inline]
pub fn py_min(a: f64, b: f64) -> f64 {
    if b < a {
        b
    } else {
        a
    }
}

/// `max(a, b)` where `a` may be an int: the int survives a tie.
#[inline]
pub fn num_max(a: Num, b: f64) -> Num {
    if b > a.v {
        Num::f(b)
    } else {
        a
    }
}

/// Builtin `sum()` of floats with its default int start of 0 (CPython 3.12
/// and later): the first float is added to the int 0 (`0.0 + x`, so -0.0
/// becomes 0.0), the rest by Neumaier's compensated summation, and the
/// compensation is added at the end only when it is non-zero and finite.
/// No items at all gives the int 0.
#[derive(Clone, Copy)]
pub struct PySum {
    f: f64,
    c: f64,
    started: bool,
}

impl PySum {
    #[inline]
    pub fn new() -> Self {
        PySum { f: 0.0, c: 0.0, started: false }
    }

    #[inline]
    pub fn add(&mut self, x: f64) {
        if !self.started {
            self.f = 0.0 + x;
            self.started = true;
            return;
        }
        let t = self.f + x;
        if self.f.abs() >= x.abs() {
            self.c += (self.f - t) + x;
        } else {
            self.c += (x - t) + self.f;
        }
        self.f = t;
    }

    #[inline]
    pub fn value(&self) -> Num {
        if !self.started {
            return Num::INT0;
        }
        let mut f = self.f;
        if self.c != 0.0 && self.c.is_finite() {
            f += self.c;
        }
        Num::f(f)
    }
}

/// `int(round(x))`: round half to even. The wrapper only admits inputs whose
/// ticks stay below 2**53 in magnitude, where this is exact.
#[inline]
pub fn round_ticks(x: f64) -> i64 {
    x.round_ties_even() as i64
}

/// The largest ndigits `py_round` accepts; the wrapper refuses tick sizes
/// that need more decimals.
pub const MAX_DECIMALS: u32 = 22;

/// `round(x, ndigits)` for a float and 0 <= ndigits <= 22.
///
/// CPython rounds the exact binary value of `x` to `ndigits` decimal places,
/// ties to even (`_Py_dg_dtoa` mode 3), then converts that decimal back to
/// the nearest double (`_Py_dg_strtod`). Here: `x = m * 2**e` exactly, so
/// `N = round_half_even(m * 10**ndigits / 2**-e)` is computed exactly in
/// 128-bit integers, and the result is the double nearest `N / 10**ndigits`.
/// When `N < 2**53` both operands are exact doubles and one IEEE division is
/// that nearest double (Clinger's fast path, exact for 10**ndigits <= 10**22);
/// otherwise Rust's correctly rounded decimal parser gives it. A zero result
/// keeps the sign of `x`, as CPython's "-0e..." string does.
pub fn py_round(x: f64, ndigits: u32) -> f64 {
    debug_assert!(ndigits <= MAX_DECIMALS);
    if !x.is_finite() || x == 0.0 {
        return x; // NaN, infinities and both zeros round to themselves
    }
    let bits = x.to_bits();
    let negative = (bits >> 63) != 0;
    let biased = ((bits >> 52) & 0x7ff) as i32;
    let fraction = bits & ((1u64 << 52) - 1);
    let (mantissa, exponent) = if biased == 0 {
        (fraction, -1074)
    } else {
        (fraction | (1u64 << 52), biased - 1075)
    };
    if exponent >= 0 {
        return x; // an integer already: it has no fractional digits to round
    }
    let scale: u128 = 10u128.pow(ndigits);
    let product = (mantissa as u128) * scale; // < 2**53 * 10**22 < 2**127
    let shift = (-exponent) as u32;
    let n: u128 = if shift >= 128 {
        0 // product / 2**shift < 1/2: rounds to zero
    } else {
        let quotient = product >> shift;
        let remainder = product & ((1u128 << shift) - 1);
        let half = 1u128 << (shift - 1);
        if remainder > half || (remainder == half && (quotient & 1) == 1) {
            quotient + 1
        } else {
            quotient
        }
    };
    let magnitude = if n < (1u128 << 53) {
        (n as f64) / (scale as f64)
    } else {
        format!("{}e-{}", n, ndigits).parse::<f64>().unwrap_or(f64::NAN)
    };
    if negative {
        -magnitude
    } else {
        magnitude
    }
}
