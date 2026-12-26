// Additional terms under AGPL-3.0 section 7: see NOTICE
//! The `_qs_core` Python module.
//!
//! The functions here only move data across the boundary. They read the
//! feed's `BookEvent`s (refusing, by returning None, any event whose fields
//! are not exactly the types the port reproduces), run the core with the
//! GIL released, and hand back plain tuples, from which
//! `backend/services/l2_native.py` rebuilds the reference's objects.

use std::panic::{catch_unwind, AssertUnwindSafe};

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::ffi;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple};

use crate::book::{Book, BookEv, Kind, OType, Order, Side, Tif};
use crate::pyds::{Interner, NONE};
use crate::pyfloat::{self as pf, Num, PySum};
use crate::replay::{replay as run_replay, Engine, ReplayCfg, ReplayOut, Signal, Snap};
use crate::sim::{Det, Ev, Sim};

/// Prices must stay below 2**62 ticks, where `int(round(price / tick))` and
/// the tick arithmetic are exact in 64-bit integers.
const TICKS_LIMIT: f64 = 4_611_686_018_427_387_904.0;
/// Int quantities and cash must stay below 2**53, where a double holds them
/// exactly and compares with floats as Python's int does.
const INT_LIMIT: i64 = 1 << 53;

type Obj<'py> = Bound<'py, PyAny>;

pyo3::create_exception!(
    _qs_core,
    CorePanic,
    PyRuntimeError,
    "The core panicked: a port defect. Its state is discarded; the reference can rerun the input."
);

/// Run `f`, turning a panic into `CorePanic` (a panic never crosses into
/// Python as PyO3's `PanicException`, which derives from `BaseException`).
fn guarded<T>(f: impl FnOnce() -> T) -> PyResult<T> {
    catch_unwind(AssertUnwindSafe(f)).map_err(|e| {
        let text = e
            .downcast_ref::<&str>()
            .map(|s| s.to_string())
            .or_else(|| e.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "panic".to_string());
        CorePanic::new_err(text)
    })
}

#[inline]
fn none(py: Python<'_>) -> Obj<'_> {
    py.None().into_bound(py)
}

#[inline]
fn fl(py: Python<'_>, v: f64) -> Obj<'_> {
    PyFloat::new(py, v).into_any()
}

#[inline]
fn ofl(py: Python<'_>, v: Option<f64>) -> Obj<'_> {
    match v {
        Some(v) => fl(py, v),
        None => none(py),
    }
}

#[inline]
fn int(py: Python<'_>, v: i64) -> Obj<'_> {
    v.into_pyobject(py).expect("an i64 converts").into_any()
}

#[inline]
fn num(py: Python<'_>, v: Num) -> Obj<'_> {
    if v.int {
        int(py, v.v as i64)
    } else {
        fl(py, v.v)
    }
}

#[inline]
fn boo(py: Python<'_>, v: bool) -> Obj<'_> {
    PyBool::new(py, v).to_owned().into_any()
}

fn tup<'py>(py: Python<'py>, items: Vec<Obj<'py>>) -> PyResult<Obj<'py>> {
    Ok(PyTuple::new(py, items)?.into_any())
}

fn list<'py>(py: Python<'py>, items: Vec<Obj<'py>>) -> PyResult<Obj<'py>> {
    Ok(PyList::new(py, items)?.into_any())
}

#[inline]
fn same(a: &Obj<'_>, b: &Obj<'_>) -> bool {
    a.as_ptr() == b.as_ptr()
}

/// An exact `float` (not a subclass, not an int).
#[inline]
fn exact_float(o: &Obj<'_>) -> Option<f64> {
    o.cast_exact::<PyFloat>().ok().map(|f| f.value())
}

/// None, or an exact finite float.
fn opt_finite(o: &Obj<'_>) -> Option<Option<f64>> {
    if o.is_none() {
        return Some(None);
    }
    match exact_float(o) {
        Some(v) if v.is_finite() => Some(Some(v)),
        _ => None,
    }
}

/// An exact float, or an exact int below 2**53 (bool is not an int here).
fn number(o: &Obj<'_>) -> Option<Num> {
    if let Some(v) = exact_float(o) {
        return Some(Num::f(v));
    }
    let i = o.cast_exact::<PyInt>().ok()?;
    let v: i64 = i.extract().ok()?;
    if v.unsigned_abs() > INT_LIMIT as u64 {
        return None;
    }
    Some(Num { v: v as f64, int: true })
}

/// Reads one `__slots__` field of an exact `BookEvent`, as `event.name` would,
/// without looking the name up again for every event.
struct Slot<'py> {
    descr: Obj<'py>,
    get: ffi::descrgetfunc,
}

impl<'py> Slot<'py> {
    fn new(class: &Obj<'py>, name: &str) -> PyResult<Self> {
        let py = class.py();
        let descr = class.getattr("__dict__")?.get_item(name)?;
        let member = py.import("types")?.getattr("MemberDescriptorType")?;
        if !descr.get_type().is(&member) {
            return Err(PyValueError::new_err(format!("BookEvent.{name} is not a slot")));
        }
        // SAFETY: a type's tp_descr_get slot holds a descrgetfunc or NULL.
        let get = unsafe {
            let slot = ffi::PyType_GetSlot(ffi::Py_TYPE(descr.as_ptr()), ffi::Py_tp_descr_get);
            std::mem::transmute::<*mut std::ffi::c_void, Option<ffi::descrgetfunc>>(slot)
        };
        let get = get.ok_or_else(|| PyValueError::new_err("member descriptors have no __get__"))?;
        Ok(Slot { descr, get })
    }

    #[inline]
    fn read(&self, event: &Obj<'py>) -> PyResult<Obj<'py>> {
        // SAFETY: the interpreter is attached, and `get` is the descriptor's own
        // __get__, which checks the object's type and returns a new reference or
        // NULL with an exception set.
        unsafe {
            let value = (self.get)(self.descr.as_ptr(), event.as_ptr(), ffi::Py_TYPE(event.as_ptr()).cast());
            Bound::from_owned_ptr_or_err(event.py(), value)
        }
    }
}

/// The feed's classes and enum members, compared by identity.
struct Classes<'py> {
    event: Obj<'py>,
    /// timestamp, event_type, side, price, size, order_id
    fields: [Slot<'py>; 6],
    kinds: [Obj<'py>; 4],
    sides: [Obj<'py>; 2],
}

impl<'py> Classes<'py> {
    fn new(t: &Bound<'py, PyTuple>) -> PyResult<Self> {
        if t.len() != 7 {
            return Err(PyValueError::new_err("classes: (BookEvent, ADD, CANCEL, MODIFY, TRADE, BUY, SELL)"));
        }
        let event = t.get_item(0)?;
        let field = |name| Slot::new(&event, name);
        Ok(Classes {
            fields: [field("timestamp")?, field("event_type")?, field("side")?, field("price")?, field("size")?, field("order_id")?],
            event,
            kinds: [t.get_item(1)?, t.get_item(2)?, t.get_item(3)?, t.get_item(4)?],
            sides: [t.get_item(5)?, t.get_item(6)?],
        })
    }
}

/// The text of interned ids as str objects, each made once, when the output
/// first needs it (few of a feed's ids are ever in it).
#[derive(Default)]
struct Strs {
    objs: Vec<Option<Py<PyString>>>,
}

impl Strs {
    fn get<'py>(&mut self, py: Python<'py>, ids: &Interner, id: u32) -> Obj<'py> {
        let i = id as usize;
        if self.objs.len() <= i {
            self.objs.resize_with(i + 1, || None);
        }
        if let Some(s) = &self.objs[i] {
            return s.bind(py).clone().into_any();
        }
        let s = PyString::new(py, ids.get(id));
        self.objs[i] = Some(s.clone().unbind());
        s.into_any()
    }
}

fn check_grid(tick: f64, decimals: u32) -> PyResult<()> {
    if !(tick.is_finite() && tick > 0.0) {
        return Err(PyValueError::new_err("tick must be finite and positive"));
    }
    if decimals > pf::MAX_DECIMALS {
        return Err(PyValueError::new_err("decimals must be at most 22"));
    }
    Ok(())
}

/// One `BookEvent`, or None when its fields are not exactly what the port
/// reproduces (the caller then runs the Python reference instead).
fn marshal_event<'py>(
    c: &Classes<'py>,
    tick: f64,
    ids: &mut Interner,
    item: &Obj<'py>,
) -> PyResult<Option<BookEv>> {
    if item.get_type().as_ptr() != c.event.as_ptr() {
        return Ok(None);
    }
    let ts = match exact_float(&c.fields[0].read(item)?) {
        Some(v) if v.is_finite() => v,
        _ => return Ok(None),
    };
    let et = c.fields[1].read(item)?;
    let kind = if same(&et, &c.kinds[0]) {
        Kind::Add
    } else if same(&et, &c.kinds[1]) {
        Kind::Cancel
    } else if same(&et, &c.kinds[2]) {
        Kind::Modify
    } else if same(&et, &c.kinds[3]) {
        Kind::Trade
    } else {
        return Ok(None);
    };
    let sd = c.fields[2].read(item)?;
    let side = if same(&sd, &c.sides[0]) {
        Side::Buy
    } else if same(&sd, &c.sides[1]) {
        Side::Sell
    } else {
        return Ok(None);
    };
    let price = match exact_float(&c.fields[3].read(item)?) {
        Some(v) if v.is_finite() && (v / tick).abs() < TICKS_LIMIT => v,
        _ => return Ok(None),
    };
    let size = match exact_float(&c.fields[4].read(item)?) {
        Some(v) if v.is_finite() => v,
        _ => return Ok(None),
    };
    let oid = c.fields[5].read(item)?;
    let id = if oid.is_none() {
        None
    } else {
        let Ok(s) = oid.cast_exact::<PyString>() else {
            return Ok(None);
        };
        let Ok(text) = s.to_str() else {
            return Ok(None);
        };
        if text.is_empty() {
            None // `event.order_id or ...` treats "" as missing
        } else {
            Some(ids.intern(text))
        }
    };
    Ok(Some(BookEv { ts, kind, side, price, size, id }))
}

// ---- Output ---------------------------------------------------------------

fn levels_out<'py>(py: Python<'py>, lv: &[(f64, Num)]) -> PyResult<Obj<'py>> {
    let mut v = Vec::with_capacity(lv.len());
    for &(p, s) in lv {
        v.push(tup(py, vec![fl(py, p), num(py, s)])?);
    }
    list(py, v)
}

fn snap_out<'py>(py: Python<'py>, s: &Snap) -> PyResult<Obj<'py>> {
    tup(py, vec![fl(py, s.ts), levels_out(py, &s.bids)?, levels_out(py, &s.asks)?, ofl(py, s.ltp), ofl(py, s.lts)])
}

/// `round(x, n) if x else None`
fn rounded<'py>(py: Python<'py>, x: Option<f64>, n: u32) -> Obj<'py> {
    ofl(py, x.filter(|&x| x != 0.0).map(|x| pf::py_round(x, n)))
}

/// The dict `obi_momentum_strategy` returns, with the timestamp `replay_session` adds.
fn signal_out<'py>(py: Python<'py>, g: &Signal) -> PyResult<Obj<'py>> {
    let d = PyDict::new(py);
    d.set_item(intern!(py, "signal"), if g.obi > 0.0 { intern!(py, "BUY") } else { intern!(py, "SELL") })?;
    d.set_item(intern!(py, "strength"), fl(py, pf::py_round(g.obi.abs(), 4)))?;
    d.set_item(intern!(py, "obi"), fl(py, pf::py_round(g.obi, 4)))?;
    d.set_item(intern!(py, "microprice"), rounded(py, g.microprice, 4))?;
    d.set_item(intern!(py, "spread_bps"), rounded(py, g.spread_bps, 2))?;
    d.set_item(intern!(py, "trade_imbalance"), ofl(py, g.trade_imbalance.map(|x| pf::py_round(x, 4))))?;
    d.set_item(intern!(py, "timestamp"), fl(py, g.ts))?;
    Ok(d.into_any())
}

fn replay_out<'py>(py: Python<'py>, out: &ReplayOut, ids: &Interner, strs: &mut Strs) -> PyResult<Vec<Obj<'py>>> {
    let mut snaps = Vec::with_capacity(out.snaps.len());
    for s in &out.snaps {
        snaps.push(snap_out(py, s)?);
    }
    let mut signals = Vec::with_capacity(out.signals.len());
    let mut placed = Vec::new();
    for (k, g) in out.signals.iter().enumerate() {
        signals.push(signal_out(py, g)?);
        if let Some((id, status)) = g.order {
            placed.push(tup(py, vec![int(py, k as i64), strs.get(py, ids, id), int(py, status as i64)])?);
        }
    }
    Ok(vec![
        int(py, out.total_events as i64),
        int(py, out.snapshots_generated as i64),
        int(py, out.strategy_signals as i64),
        int(py, out.trades_observed as i64),
        list(py, snaps)?,
        list(py, signals)?,
        list(py, placed)?,
    ])
}

/// Dense output indexes for the orders the state refers to.
struct OrderIndex {
    index: Vec<u32>,
    handles: Vec<u32>,
}

impl OrderIndex {
    fn of(&mut self, h: u32) -> i64 {
        let slot = &mut self.index[h as usize];
        if *slot == NONE {
            *slot = self.handles.len() as u32;
            self.handles.push(h);
        }
        *slot as i64
    }
}

fn order_out<'py>(py: Python<'py>, o: &Order, ids: &Interner, strs: &mut Strs) -> PyResult<Obj<'py>> {
    tup(
        py,
        vec![
            strs.get(py, ids, o.id),
            int(py, o.side as i64),
            int(py, o.otype as i64),
            num(py, o.quantity),
            ofl(py, o.limit_price),
            ofl(py, o.stop_price),
            int(py, o.tif as i64),
            fl(py, o.submitted_at),
            ofl(py, o.expires_at),
            int(py, o.owner as i64),
            int(py, o.status as i64),
            fl(py, o.filled),
            fl(py, o.avg),
            num(py, o.qa),
            num(py, o.qae),
            num(py, o.qap),
            ofl(py, o.entered),
            ofl(py, o.filled_at),
            ofl(py, o.active_at),
        ],
    )
}

fn det_out<'py>(py: Python<'py>, d: &Det) -> PyResult<Obj<'py>> {
    match *d {
        Det::Submitted { side, otype, quantity } => {
            tup(py, vec![int(py, 0), int(py, side as i64), int(py, otype as i64), num(py, quantity)])
        }
        Det::Rejected(r) => tup(py, vec![int(py, 1), int(py, r as i64)]),
        Det::Cash { cost, avail } => tup(py, vec![int(py, 2), fl(py, cost), fl(py, avail)]),
        Det::Empty => tup(py, vec![int(py, 3)]),
        Det::Fill { price, qty, side, taker, avg, quantity, cum, rem } => tup(
            py,
            vec![
                int(py, 4),
                fl(py, price),
                fl(py, qty),
                int(py, side as i64),
                boo(py, taker),
                fl(py, avg),
                num(py, quantity),
                fl(py, cum),
                fl(py, rem),
            ],
        ),
        Det::CancelWhy { why, filled } => tup(py, vec![int(py, 5), int(py, why as i64), fl(py, filled)]),
        Det::CancelFilled { filled } => tup(py, vec![int(py, 6), fl(py, filled)]),
        Det::Queued { price, quantity, queue_ahead } => {
            tup(py, vec![int(py, 7), ofl(py, price), fl(py, quantity), num(py, queue_ahead)])
        }
        Det::Triggered { price } => tup(py, vec![int(py, 8), fl(py, price)]),
        Det::InFlight { until } => tup(py, vec![int(py, 9), fl(py, until)]),
        Det::CancelInFlight => tup(py, vec![int(py, 10)]),
    }
}

fn event_out<'py>(py: Python<'py>, e: &Ev, ids: &Interner, strs: &mut Strs) -> PyResult<Obj<'py>> {
    tup(py, vec![fl(py, e.ts), int(py, e.etype as i64), strs.get(py, ids, e.id), det_out(py, &e.det)?])
}

/// Everything the exchange, its engine and its book hold after the run.
fn state_out<'py>(py: Python<'py>, sim: &Sim, strs: &mut Strs) -> PyResult<Obj<'py>> {
    let book = &sim.book;
    let ids = &book.ids;
    let mut oi = OrderIndex { index: vec![NONE; book.orders.len()], handles: Vec::new() };

    let history: Vec<Obj> = sim.hist.iter().map(|&h| int(py, oi.of(h))).collect();
    let mut sides = Vec::with_capacity(2);
    for side in [Side::Buy, Side::Sell] {
        let sb = &book.sides[side as usize];
        let mut lvls = Vec::with_capacity(sb.lv.len());
        for (k, &l) in sb.lv.iter().enumerate() {
            let level = &book.levels[l as usize];
            let members: Vec<Obj> = level.orders.iter().map(|&h| int(py, oi.of(h))).collect();
            lvls.push(tup(
                py,
                vec![int(py, sb.ticks[k]), fl(py, level.price), int(py, level.created as i64), list(py, members)?],
            )?);
        }
        sides.push(list(py, lvls)?);
    }
    let mut omap = Vec::with_capacity(book.omap.len());
    for (id, h) in book.omap.items() {
        omap.push(tup(py, vec![strs.get(py, ids, id), int(py, oi.of(h))])?);
    }
    let pending: Vec<Obj> = sim.pending_stops.iter().map(|&h| int(py, oi.of(h))).collect();
    let mut inflight = Vec::with_capacity(sim.inflight.len());
    for &(at, seq, h) in &sim.inflight {
        inflight.push(tup(py, vec![fl(py, at), int(py, seq as i64), int(py, oi.of(h))])?);
    }
    let mut orders = Vec::with_capacity(oi.handles.len());
    for k in 0..oi.handles.len() {
        orders.push(order_out(py, &book.orders[oi.handles[k] as usize], ids, strs)?);
    }

    let mut events = Vec::with_capacity(sim.evs.len());
    let mut engine_log = Vec::new();
    for (k, e) in sim.evs.iter().enumerate() {
        events.push(event_out(py, e, ids, strs)?);
        if e.engine {
            engine_log.push(int(py, k as i64));
        }
    }
    let mut fills = Vec::with_capacity(sim.fills.len());
    for f in &sim.fills {
        fills.push(tup(
            py,
            vec![
                strs.get(py, ids, f.id),
                fl(py, f.price),
                fl(py, f.qty),
                fl(py, f.ts),
                boo(py, f.partial),
                boo(py, f.taker),
                int(py, f.side as i64),
            ],
        )?);
    }
    let position = match &sim.pos {
        Some(p) => tup(py, vec![fl(py, p.quantity), fl(py, p.avg), fl(py, p.realized), fl(py, p.unrealized)])?,
        None => none(py),
    };
    let decision: Vec<Obj> = sim.decision_mid.iter().map(|&m| ofl(py, m)).collect();
    let mut arrival = Vec::with_capacity(sim.arrival_mid.len());
    for &(hi, m) in &sim.arrival_mid {
        arrival.push(tup(py, vec![int(py, hi as i64), ofl(py, m)])?);
    }
    let mut mids = Vec::with_capacity(sim.mid_history.len());
    for &(ts, m) in &sim.mid_history {
        mids.push(tup(py, vec![fl(py, ts), fl(py, m)])?);
    }
    let mut mce = Vec::with_capacity(sim.mce.len());
    for (hi, cost) in sim.mce.items() {
        mce.push(tup(py, vec![int(py, hi as i64), fl(py, cost)])?);
    }

    tup(
        py,
        vec![
            list(py, orders)?,
            sides.remove(0),
            sides.remove(0),
            list(py, omap)?,
            ofl(py, book.last_trade_price),
            ofl(py, book.last_trade_size),
            fl(py, book.last_event_time),
            list(py, engine_log)?,
            list(py, pending)?,
            boo(py, sim.pending_rebound),
            num(py, sim.cash),
            position,
            list(py, fills)?,
            list(py, history)?,
            list(py, events)?,
            list(py, decision)?,
            list(py, arrival)?,
            list(py, mids)?,
            list(py, inflight)?,
            list(py, mce)?,
            int(py, sim.seq as i64),
            int(py, sim.event_count as i64),
            fl(py, sim.now),
            boo(py, sim.has_expiring),
        ],
    )
}

// ---- Entry points -----------------------------------------------------------

/// `replay_session` over `events` (a list of `BookEvent`) with the built-in
/// OBI strategy (when `threshold` is given) and, when `exchange` is
/// `(latency_ms, latency_is_int, cash, cash_is_int)`, a fresh paper exchange.
/// Returns None, having done nothing, when an event is not exactly of the
/// types the port reproduces.
#[pyfunction]
#[pyo3(signature = (events, classes, tick, decimals, snapshot_interval, warmup, max_events, snapshot_levels,
                    threshold, quantity, quantity_int, passive, cancel_after, exchange, seed))]
#[allow(clippy::too_many_arguments)]
fn replay<'py>(
    py: Python<'py>,
    events: &Bound<'py, PyList>,
    classes: &Bound<'py, PyTuple>,
    tick: f64,
    decimals: u32,
    snapshot_interval: u64,
    warmup: f64,
    max_events: Option<u64>,
    snapshot_levels: usize,
    threshold: Option<f64>,
    quantity: f64,
    quantity_int: bool,
    passive: bool,
    cancel_after: Option<f64>,
    exchange: Option<(f64, bool, f64, bool)>,
    seed: u64,
) -> PyResult<Option<Obj<'py>>> {
    check_grid(tick, decimals)?;
    if snapshot_interval == 0 {
        return Err(PyValueError::new_err("snapshot_interval must be positive"));
    }
    let c = Classes::new(classes)?;
    let n = match max_events {
        Some(m) => m.min(events.len() as u64) as usize,
        None => events.len(),
    };
    let mut ids = Interner::new(seed, n);
    let mut strs = Strs::default();
    let mut evs = Vec::with_capacity(n);
    for k in 0..n {
        let item = events.get_item(k)?;
        match marshal_event(&c, tick, &mut ids, &item)? {
            Some(e) => evs.push(e),
            None => return Ok(None),
        }
    }
    let book = Book::new(tick, decimals, ids);
    let mut engine = match exchange {
        None => Engine::Book(book),
        Some((latency, latency_int, cash, cash_int)) => Engine::Sim(Box::new(Sim::new(
            book,
            Num { v: latency, int: latency_int },
            Num { v: cash, int: cash_int },
        ))),
    };
    let cfg = ReplayCfg {
        snapshot_interval,
        warmup,
        max_events,
        snapshot_levels,
        threshold,
        order_quantity: Num { v: quantity, int: quantity_int },
        passive,
        cancel_after,
    };
    let out = py.detach(|| guarded(|| run_replay(&evs, &cfg, &mut engine)))?;
    let mut items = replay_out(py, &out, &engine.book().ids, &mut strs)?;
    items.push(match &engine {
        Engine::Sim(sim) => state_out(py, sim, &mut strs)?,
        Engine::Book(_) => none(py),
    });
    Ok(Some(tup(py, items)?))
}

enum Op {
    Event(BookEv),
    Submit { side: Side, quantity: Num, otype: OType, limit: Option<f64>, stop: Option<f64>, tif: Tif, expires: Option<f64> },
    Cancel(u32),
    Advance(f64),
}

fn side_of(code: u8) -> Option<Side> {
    match code {
        0 => Some(Side::Buy),
        1 => Some(Side::Sell),
        _ => None,
    }
}

fn otype_of(code: u8) -> Option<OType> {
    match code {
        0 => Some(OType::Market),
        1 => Some(OType::Limit),
        2 => Some(OType::Stop),
        3 => Some(OType::StopLimit),
        _ => None,
    }
}

fn tif_of(code: u8) -> Option<Tif> {
    match code {
        0 => Some(Tif::Day),
        1 => Some(Tif::Gtc),
        2 => Some(Tif::Ioc),
        3 => Some(Tif::Fok),
        _ => None,
    }
}

/// Drive a fresh paper exchange through `ops` and return its state:
/// `(0, BookEvent)` is `on_market_event`, `(1, side, quantity, order_type,
/// limit_price, stop_price, time_in_force, expires_at)` is `submit_order`
/// (enum arguments as their codes), `(2, order_id)` is `cancel_order` and
/// `(3, timestamp)` is `advance_to`. Returns None, having done nothing, when
/// an argument is not exactly of the types the port reproduces.
#[pyfunction]
#[pyo3(signature = (ops, classes, tick, decimals, latency, latency_int, cash, cash_int, seed))]
#[allow(clippy::too_many_arguments)]
fn run_script<'py>(
    py: Python<'py>,
    ops: &Bound<'py, PyList>,
    classes: &Bound<'py, PyTuple>,
    tick: f64,
    decimals: u32,
    latency: f64,
    latency_int: bool,
    cash: f64,
    cash_int: bool,
    seed: u64,
) -> PyResult<Option<Obj<'py>>> {
    check_grid(tick, decimals)?;
    let c = Classes::new(classes)?;
    let mut ids = Interner::new(seed, ops.len());
    let mut strs = Strs::default();
    let mut parsed = Vec::with_capacity(ops.len());
    let price_ok = |p: Option<f64>| p.is_none_or(|p| (p / tick).abs() < TICKS_LIMIT);
    for item in ops.iter() {
        let t = item.cast::<PyTuple>()?;
        let code: u8 = t.get_item(0)?.extract()?;
        let op = match code {
            0 => match marshal_event(&c, tick, &mut ids, &t.get_item(1)?)? {
                Some(e) => Op::Event(e),
                None => return Ok(None),
            },
            1 => {
                if t.len() != 8 {
                    return Err(PyValueError::new_err("submit op has 8 fields"));
                }
                let side = side_of(t.get_item(1)?.extract()?);
                let quantity = number(&t.get_item(2)?).filter(|q| q.v.is_finite());
                let otype = otype_of(t.get_item(3)?.extract()?);
                let limit = opt_finite(&t.get_item(4)?).filter(|&p| price_ok(p));
                let stop = opt_finite(&t.get_item(5)?).filter(|&p| price_ok(p));
                let tif = tif_of(t.get_item(6)?.extract()?);
                let expires = opt_finite(&t.get_item(7)?);
                match (side, quantity, otype, limit, stop, tif, expires) {
                    (Some(side), Some(quantity), Some(otype), Some(limit), Some(stop), Some(tif), Some(expires)) => {
                        Op::Submit { side, quantity, otype, limit, stop, tif, expires }
                    }
                    _ => return Ok(None),
                }
            }
            2 => {
                let s = t.get_item(1)?;
                let Ok(s) = s.cast_exact::<PyString>() else {
                    return Ok(None);
                };
                Op::Cancel(ids.intern(s.to_str()?))
            }
            3 => match exact_float(&t.get_item(1)?) {
                Some(ts) if ts.is_finite() => Op::Advance(ts),
                _ => return Ok(None),
            },
            _ => return Err(PyValueError::new_err("unknown op")),
        };
        parsed.push(op);
    }
    let book = Book::new(tick, decimals, ids);
    let mut sim = Sim::new(book, Num { v: latency, int: latency_int }, Num { v: cash, int: cash_int });
    py.detach(|| {
        guarded(|| {
            for op in &parsed {
                match *op {
                    Op::Event(ref e) => sim.on_market_event(e),
                    Op::Submit { side, quantity, otype, limit, stop, tif, expires } => {
                        sim.submit(side, quantity, otype, limit, stop, tif, expires);
                    }
                    Op::Cancel(id) => sim.cancel(id),
                    Op::Advance(ts) => sim.advance_to(ts),
                }
            }
        })
    })?;
    Ok(Some(state_out(py, &sim, &mut strs)?))
}

// ---- Number helpers, checked against the interpreter at import ---------------

/// Builtin `sum()` of floats: `(value, is_int)`.
#[pyfunction]
fn py_sum(xs: Vec<f64>) -> (f64, bool) {
    let mut s = PySum::new();
    for x in xs {
        s.add(x);
    }
    let v = s.value();
    (v.v, v.int)
}

/// `round(x, ndigits)` of a float.
#[pyfunction]
fn py_round(x: f64, ndigits: u32) -> PyResult<f64> {
    if ndigits > pf::MAX_DECIMALS {
        return Err(PyValueError::new_err("ndigits must be at most 22"));
    }
    Ok(pf::py_round(x, ndigits))
}

/// `int(round(x))` of a float below 2**62 in magnitude.
#[pyfunction]
fn round_half_even(x: f64) -> PyResult<i64> {
    if !(x.abs() < TICKS_LIMIT) {
        return Err(PyValueError::new_err("x must be finite and below 2**62"));
    }
    Ok(pf::round_ticks(x))
}

/// Builtin `max(a, b)` of two floats.
#[pyfunction]
fn py_max(a: f64, b: f64) -> f64 {
    pf::py_max(a, b)
}

/// Builtin `min(a, b)` of two floats.
#[pyfunction]
fn py_min(a: f64, b: f64) -> f64 {
    pf::py_min(a, b)
}

/// Panic inside the guard, so tests can prove a panic reaches Python as
/// `CorePanic` (a `RuntimeError`) and not as PyO3's `PanicException`.
#[pyfunction]
fn _panic_probe(py: Python<'_>) -> PyResult<()> {
    py.detach(|| guarded(|| panic!("panic probe")))
}

#[pymodule]
fn _qs_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Bumped whenever the tuples above change shape.
    m.add("ABI", 2)?;
    m.add("CorePanic", m.py().get_type::<CorePanic>())?;
    m.add_function(wrap_pyfunction!(replay, m)?)?;
    m.add_function(wrap_pyfunction!(run_script, m)?)?;
    m.add_function(wrap_pyfunction!(py_sum, m)?)?;
    m.add_function(wrap_pyfunction!(py_round, m)?)?;
    m.add_function(wrap_pyfunction!(round_half_even, m)?)?;
    m.add_function(wrap_pyfunction!(py_max, m)?)?;
    m.add_function(wrap_pyfunction!(py_min, m)?)?;
    m.add_function(wrap_pyfunction!(_panic_probe, m)?)?;
    Ok(())
}
