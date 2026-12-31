// Additional terms under AGPL-3.0 section 7: see NOTICE
//! `matching_engine.py` and `paper_exchange.py`, ported statement for
//! statement: the MatchingEngine and the PaperExchange that drives it on the
//! simulation clock.
//!
//! Events are kept in one vector in the order of `PaperExchange.event_log`.
//! The engine's own `event_log` holds the same event objects in the same
//! relative order, minus the three kinds only the exchange creates (the
//! pre-trade rejection, the in-flight submission and the in-flight cancel),
//! so each event records whether the engine logged it too.
//!
//! `_working(side)` scans `order_history` for working orders in the
//! reference. Here an index of working orders per side, kept in
//! order-history order, is updated on every status change, so the sums over
//! working orders add the same terms in the same order without the scan.

use std::collections::BTreeSet;

use crate::book::{Book, BookEv, Kind, OType, Order, Owner, Side, Status, Tif};
use crate::pyds::{heap_pop, heap_push, heapify, HeapItem, ODict, NONE};
use crate::pyfloat::{py_max, py_min, Num, PySum, EPS};

/// The `ExchangeEventType` members that are ever emitted.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum EType {
    Submitted = 0,
    Accepted = 1,
    Queued = 2,
    Triggered = 3,
    PartiallyFilled = 4,
    Filled = 5,
    Cancelled = 6,
    Rejected = 7,
    Expired = 8,
}

/// The fixed rejection reasons; the Python side holds their text.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Reject {
    QtyNotPositive = 0,
    LimitNeedsPrice = 1,
    StopNeedsPrice = 2,
    /// "price must be positive and a multiple of the tick size {tick}"
    PriceOffGrid = 3,
    NoLiquidity = 4,
    FokShort = 5,
    /// The exchange's "sell quantity exceeds the sellable position ..."
    Short = 6,
}

/// The reason of a cancelled remainder.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum CancelWhy {
    MarketRemainder = 0,
    Ioc = 1,
    Fok = 2,
}

/// An event's `details` dict, one variant per shape the reference builds.
#[derive(Clone, Copy, Debug)]
pub enum Det {
    /// `{"side", "type", "quantity"}`
    Submitted { side: Side, otype: OType, quantity: Num },
    /// `{"reason"}`
    Rejected(Reject),
    /// `{"reason": "insufficient available cash: order needs {cost:.2f}, {avail:.2f} available"}`
    Cash { cost: f64, avail: f64 },
    /// `{}`
    Empty,
    /// `{"fill_price", "fill_quantity", "side", "liquidity", "avg_price",
    /// "quantity", "cumulative_filled", "remaining"}`; `avg` is the raw
    /// average the Python side rounds to 8 places.
    Fill { price: f64, qty: f64, side: Side, taker: bool, avg: f64, quantity: Num, cum: f64, rem: f64 },
    /// `{"reason", "filled_quantity"}`
    CancelWhy { why: CancelWhy, filled: f64 },
    /// `{"filled_quantity"}`
    CancelFilled { filled: f64 },
    /// `{"price", "quantity", "queue_ahead"}`
    Queued { price: Option<f64>, quantity: f64, queue_ahead: Num },
    /// `{"trigger_price"}`
    Triggered { price: f64 },
    /// `{"in_flight_until"}`
    InFlight { until: f64 },
    /// `{"reason": "cancelled in flight"}`
    CancelInFlight,
}

/// An `ExchangeEvent`; its symbol is always the exchange's.
#[derive(Clone, Copy, Debug)]
pub struct Ev {
    pub ts: f64,
    pub etype: EType,
    pub id: u32,
    pub det: Det,
    /// Also in `MatchingEngine.event_log`.
    pub engine: bool,
}

/// A `Fill` in `fill_history`.
#[derive(Clone, Copy, Debug)]
pub struct FillRec {
    pub id: u32,
    pub price: f64,
    pub qty: f64,
    pub ts: f64,
    pub partial: bool,
    pub taker: bool,
    pub side: Side,
}

/// A `PaperPosition`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Pos {
    pub quantity: f64,
    pub avg: f64,
    pub realized: f64,
    pub unrealized: f64,
}

impl Pos {
    /// `PaperPosition.apply_fill`.
    pub fn apply_fill(&mut self, fill_price: f64, fill_qty: f64, side: Side) {
        let signed = if side == Side::Buy { fill_qty } else { -fill_qty };
        if (self.quantity > 0.0 && signed < 0.0) || (self.quantity < 0.0 && signed > 0.0) {
            let close = py_min(signed.abs(), self.quantity.abs());
            let mut pnl = fill_price - self.avg;
            if self.quantity < 0.0 {
                pnl = -pnl;
            }
            self.realized += close * pnl;
            let remaining = signed.abs() - close;
            if remaining > 0.0 {
                self.quantity = if signed > 0.0 { remaining } else { -remaining };
                self.avg = fill_price;
            } else {
                self.quantity += signed;
                if self.quantity.abs() < 1e-10 {
                    self.quantity = 0.0;
                    self.avg = 0.0;
                }
            }
        } else {
            let total_cost = self.quantity.abs() * self.avg + fill_qty * fill_price;
            self.quantity += signed;
            if self.quantity.abs() > 0.0 {
                self.avg = total_cost / self.quantity.abs();
            }
        }
    }
}

/// The outcome of `_pretrade_reject_reason`.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Pretrade {
    Ok,
    Cash { cost: f64, avail: f64 },
    Short,
}

#[inline]
pub fn is_working(s: Status) -> bool {
    matches!(s, Status::Submitted | Status::Accepted | Status::Queued | Status::PartiallyFilled)
}

/// `(price or 0.0)`
#[inline]
fn or_zero(p: Option<f64>) -> f64 {
    match p {
        Some(p) if p != 0.0 => p,
        _ => 0.0,
    }
}

/// `min(a, b)` of possibly-int numbers: the first unless the second is less.
#[inline]
fn num_min(a: Num, b: Num) -> Num {
    if b.v < a.v {
        b
    } else {
        a
    }
}

/// `a - b`: an int when both are ints (the wrapper keeps ints below 2**53,
/// where the double difference is the exact int).
#[inline]
fn num_sub(a: Num, b: Num) -> Num {
    Num { v: a.v - b.v, int: a.int && b.int }
}

/// The paper exchange (with its matching engine and book).
pub struct Sim {
    pub book: Book,
    pub latency: Num,
    pub cash: Num,
    /// `engine._pending_stops`
    pub pending_stops: Vec<u32>,
    /// `positions[symbol]`, created by the first fill
    pub pos: Option<Pos>,
    pub fills: Vec<FillRec>,
    /// `order_history`, as order handles
    pub hist: Vec<u32>,
    pub evs: Vec<Ev>,
    /// `decision_mid`, by order-history index (every order has one)
    pub decision_mid: Vec<Option<f64>>,
    /// `arrival_mid` in insertion order: (order-history index, mid)
    pub arrival_mid: Vec<(u32, Option<f64>)>,
    pub mid_history: Vec<(f64, f64)>,
    pub inflight: Vec<HeapItem>,
    /// `_market_cost_estimate`, keyed by order-history index
    pub mce: ODict<f64>,
    pub seq: u64,
    pub event_count: u64,
    /// `_current_time`
    pub now: f64,
    pub has_expiring: bool,
    /// Whether `engine._pending_stops` was rebound to a new list (every
    /// stop check and every expiry pass rebinds it).
    pub pending_rebound: bool,
    /// `_by_id`: interned id -> order-history index
    by_id: Vec<u32>,
    working: [BTreeSet<u32>; 2],
    wflag: Vec<bool>,
}

impl Sim {
    pub fn new(book: Book, latency: Num, cash: Num) -> Sim {
        Sim {
            book,
            latency,
            cash,
            pending_stops: Vec::new(),
            pos: None,
            fills: Vec::new(),
            hist: Vec::new(),
            evs: Vec::new(),
            decision_mid: Vec::new(),
            arrival_mid: Vec::new(),
            mid_history: Vec::new(),
            inflight: Vec::new(),
            mce: ODict::new(),
            seq: 0,
            event_count: 0,
            now: 0.0,
            has_expiring: false,
            pending_rebound: false,
            by_id: Vec::new(),
            working: [BTreeSet::new(), BTreeSet::new()],
            wflag: Vec::new(),
        }
    }

    // ---- Status bookkeeping ---------------------------------------------

    /// Bring the working-order index in line with one order's status.
    fn sync(&mut self, h: u32) {
        let o = &self.book.orders[h as usize];
        let hi = o.hist;
        if hi == NONE {
            return;
        }
        let w = is_working(o.status);
        if self.wflag[hi as usize] != w {
            self.wflag[hi as usize] = w;
            let set = &mut self.working[o.side as usize];
            if w {
                set.insert(hi);
            } else {
                set.remove(&hi);
            }
        }
    }

    fn sync_touched(&mut self) {
        let mut touched = std::mem::take(&mut self.book.touched);
        for &h in &touched {
            self.sync(h);
        }
        touched.clear();
        self.book.touched = touched;
    }

    #[inline]
    fn set_status(&mut self, h: u32, s: Status) {
        self.book.orders[h as usize].status = s;
        self.sync(h);
    }

    /// Whether any order in `order_history` is working.
    #[inline]
    pub fn working_any(&self) -> bool {
        !self.working[0].is_empty() || !self.working[1].is_empty()
    }

    /// `_by_id.get(order_id)` as an order-history index.
    #[inline]
    pub fn by_id(&self, id: u32) -> Option<u32> {
        match self.by_id.get(id as usize) {
            Some(&hi) if hi != NONE => Some(hi),
            _ => None,
        }
    }

    #[inline]
    fn push(&mut self, ts: f64, etype: EType, id: u32, det: Det, engine: bool) {
        self.evs.push(Ev { ts, etype, id, det, engine });
    }

    // ---- MatchingEngine helpers -----------------------------------------

    /// `_fill_event`, from the order's state now.
    fn fill_event(&mut self, h: u32, price: f64, qty: f64, now: f64, taker: bool) {
        let o = &self.book.orders[h as usize];
        let etype = if o.status == Status::Filled { EType::Filled } else { EType::PartiallyFilled };
        let det = Det::Fill {
            price,
            qty,
            side: o.side,
            taker,
            avg: o.avg,
            quantity: o.quantity,
            cum: o.filled,
            rem: o.remaining(),
        };
        let id = o.id;
        self.push(now, etype, id, det, true);
    }

    /// `_reject`.
    fn reject(&mut self, h: u32, now: f64, why: Reject) {
        self.set_status(h, Status::Rejected);
        let id = self.book.orders[h as usize].id;
        self.push(now, EType::Rejected, id, Det::Rejected(why), true);
    }

    /// `_take`: one event per execution.
    fn take(&mut self, h: u32, now: f64, limit: Option<f64>) {
        let (side, remaining) = {
            let o = &self.book.orders[h as usize];
            (o.side, o.remaining())
        };
        let fills = self.book.consume_liquidity(side, remaining, now, limit, true);
        self.sync_touched();
        for f in &fills {
            self.book.orders[h as usize].record_fill(f.price, f.qty, now);
            self.sync(h);
            self.fill_event(h, f.price, f.qty, now, true);
        }
    }

    /// `_available`.
    fn available(&self, side: Side, limit: Option<f64>) -> f64 {
        let lv = &self.book.sides[side.other() as usize].lv;
        let mut total = 0.0;
        let n = lv.len();
        for k in 0..n {
            // ask_levels (ascending) for a buy, bid_levels (descending) for a sell
            let l = if side == Side::Buy { lv[k] } else { lv[n - 1 - k] };
            let price = self.book.levels[l as usize].price;
            if let Some(lp) = limit {
                if side == Side::Buy && price > lp + EPS {
                    break;
                }
                if side == Side::Sell && price < lp - EPS {
                    break;
                }
            }
            total += self.book.market_size(l).v;
        }
        total
    }

    /// `_is_marketable`.
    fn is_marketable(&self, h: u32) -> bool {
        let o = &self.book.orders[h as usize];
        let Some(lp) = o.limit_price else {
            return false;
        };
        if o.side == Side::Buy {
            match self.book.best_ask() {
                Some(ba) => lp >= ba - EPS,
                None => false,
            }
        } else {
            match self.book.best_bid() {
                Some(bb) => lp <= bb + EPS,
                None => false,
            }
        }
    }

    /// `_execute_market_order`.
    fn execute_market(&mut self, h: u32, now: f64) {
        self.take(h, now, None);
        let (filled, remaining, id) = {
            let o = &self.book.orders[h as usize];
            (o.filled, o.remaining(), o.id)
        };
        if filled <= EPS {
            self.reject(h, now, Reject::NoLiquidity);
            return;
        }
        if remaining > EPS {
            self.set_status(h, Status::Cancelled);
            self.push(
                now,
                EType::Cancelled,
                id,
                Det::CancelWhy { why: CancelWhy::MarketRemainder, filled },
                true,
            );
        }
    }

    /// `_execute_limit_order`.
    fn execute_limit(&mut self, h: u32, now: f64) {
        let (tif, side, limit, quantity) = {
            let o = &self.book.orders[h as usize];
            (o.tif, o.side, o.limit_price, o.quantity)
        };
        if tif == Tif::Fok && self.available(side, limit) + EPS < quantity.v {
            self.reject(h, now, Reject::FokShort);
            return;
        }
        if self.is_marketable(h) {
            self.take(h, now, limit);
        }
        if self.book.orders[h as usize].remaining() <= EPS {
            return;
        }
        if tif == Tif::Ioc || tif == Tif::Fok {
            self.set_status(h, Status::Cancelled);
            let (id, filled) = {
                let o = &self.book.orders[h as usize];
                (o.id, o.filled)
            };
            let why = if tif == Tif::Ioc { CancelWhy::Ioc } else { CancelWhy::Fok };
            self.push(now, EType::Cancelled, id, Det::CancelWhy { why, filled }, true);
            return;
        }
        self.book.add_order(h, now);
        self.sync(h);
        let (id, det) = {
            let o = &self.book.orders[h as usize];
            (o.id, Det::Queued { price: o.limit_price, quantity: o.remaining(), queue_ahead: o.qa })
        };
        self.push(now, EType::Queued, id, det, true);
    }

    // ---- MatchingEngine entry points ------------------------------------

    /// `MatchingEngine.submit_order`.
    fn engine_submit(&mut self, h: u32, now: f64) {
        let (id, side, otype, quantity, limit, stop) = {
            let o = &self.book.orders[h as usize];
            (o.id, o.side, o.otype, o.quantity, o.limit_price, o.stop_price)
        };
        self.push(now, EType::Submitted, id, Det::Submitted { side, otype, quantity }, true);
        // `any(p is not None and (p <= 0 or not is_on_grid(p)) ...)`; it has
        // no side effects, so evaluating it ahead of its branch is the same.
        let off_grid = |p: Option<f64>| match p {
            Some(p) => p <= 0.0 || !self.book.is_on_grid(p),
            None => false,
        };
        let bad_price = off_grid(limit) || off_grid(stop);
        if quantity.v <= 0.0 {
            self.reject(h, now, Reject::QtyNotPositive);
        } else if matches!(otype, OType::Limit | OType::StopLimit) && limit.is_none() {
            self.reject(h, now, Reject::LimitNeedsPrice);
        } else if matches!(otype, OType::Stop | OType::StopLimit) && stop.is_none() {
            self.reject(h, now, Reject::StopNeedsPrice);
        } else if bad_price {
            self.reject(h, now, Reject::PriceOffGrid);
        } else {
            self.set_status(h, Status::Accepted);
            self.push(now, EType::Accepted, id, Det::Empty, true);
            match otype {
                OType::Market => self.execute_market(h, now),
                OType::Limit => self.execute_limit(h, now),
                _ => self.pending_stops.push(h),
            }
        }
    }

    /// `MatchingEngine.cancel_order`.
    fn engine_cancel(&mut self, id: u32, now: f64) {
        let orders = &self.book.orders;
        if let Some(i) = self.pending_stops.iter().position(|&h| orders[h as usize].id == id) {
            let h = self.pending_stops[i];
            self.set_status(h, Status::Cancelled);
            self.pending_stops.remove(i);
            let oid = self.book.orders[h as usize].id;
            self.push(now, EType::Cancelled, oid, Det::Empty, true);
            return;
        }
        if let Some(h) = self.book.cancel_order(id) {
            self.sync(h);
            let (oid, filled) = {
                let o = &self.book.orders[h as usize];
                (o.id, o.filled)
            };
            self.push(now, EType::Cancelled, oid, Det::CancelFilled { filled }, true);
        }
    }

    /// `MatchingEngine.on_market_event`.
    fn engine_market(&mut self, event: &BookEv) {
        let now = event.ts;
        let fills = self.book.apply_market_event(event);
        self.sync_touched();
        for f in &fills {
            if let Some(h) = self.book.get_order(f.id) {
                self.fill_event(h, f.price, f.qty, now, false);
            }
        }
        if event.kind == Kind::Trade {
            self.check_stops(event.price, now);
        }
    }

    /// `_check_stop_triggers`.
    fn check_stops(&mut self, trade_price: f64, now: f64) {
        self.pending_rebound = true;
        if self.pending_stops.is_empty() {
            return;
        }
        let pending = std::mem::take(&mut self.pending_stops);
        let mut still = Vec::with_capacity(pending.len());
        for &h in &pending {
            let (side, stop, otype, id) = {
                let o = &self.book.orders[h as usize];
                (o.side, o.stop_price.expect("a pending stop has a stop price"), o.otype, o.id)
            };
            let triggered = if side == Side::Buy { trade_price >= stop - EPS } else { trade_price <= stop + EPS };
            if !triggered {
                still.push(h);
                continue;
            }
            self.push(now, EType::Triggered, id, Det::Triggered { price: trade_price }, true);
            if otype == OType::Stop {
                self.book.orders[h as usize].otype = OType::Market;
                self.execute_market(h, now);
            } else {
                self.book.orders[h as usize].otype = OType::Limit;
                self.execute_limit(h, now);
            }
        }
        self.pending_stops = still;
    }

    /// `MatchingEngine.expire_orders`.
    fn engine_expire(&mut self, now: f64) {
        // `list(self.book._orders.items())`: a snapshot, so an order the loop
        // drops from `_orders` is still visited, and `cancel_order(oid)`
        // looks the id up again.
        for (oid, h) in self.book.omap.items() {
            let due = {
                let o = &self.book.orders[h as usize];
                o.owner == Owner::Paper
                    && o.is_active()
                    && matches!(o.expires_at, Some(e) if e != 0.0 && now >= e)
            };
            if !due {
                continue;
            }
            if let Some(c) = self.book.cancel_order(oid) {
                self.sync(c);
                self.set_status(h, Status::Expired);
                let id = self.book.orders[h as usize].id;
                self.push(now, EType::Expired, id, Det::Empty, true);
            }
        }
        self.pending_rebound = true;
        let pending = std::mem::take(&mut self.pending_stops);
        let mut kept = Vec::with_capacity(pending.len());
        for &h in &pending {
            let due = matches!(self.book.orders[h as usize].expires_at, Some(e) if e != 0.0 && now >= e);
            if due {
                self.set_status(h, Status::Expired);
                let id = self.book.orders[h as usize].id;
                self.push(now, EType::Expired, id, Det::Empty, true);
            } else {
                kept.push(h);
            }
        }
        self.pending_stops = kept;
    }

    // ---- PaperExchange --------------------------------------------------

    /// `position_quantity`.
    #[inline]
    pub fn position_quantity(&self) -> f64 {
        match &self.pos {
            Some(p) => p.quantity,
            None => 0.0,
        }
    }

    /// `committed_cash`.
    pub fn committed_cash(&self) -> f64 {
        let mut total = 0.0;
        for &hi in &self.working[Side::Buy as usize] {
            let o = &self.book.orders[self.hist[hi as usize] as usize];
            if o.otype == OType::Market {
                total += self.mce.get(hi).unwrap_or(0.0);
            } else {
                let price = if o.limit_price.is_some() { o.limit_price } else { o.stop_price };
                total += o.remaining() * or_zero(price);
            }
        }
        total
    }

    /// `available_cash`.
    #[inline]
    pub fn available_cash(&self) -> f64 {
        self.cash.v - self.committed_cash()
    }

    /// `sellable_quantity`.
    pub fn sellable(&self) -> f64 {
        let mut s = PySum::new();
        for &hi in &self.working[Side::Sell as usize] {
            s.add(self.book.orders[self.hist[hi as usize] as usize].remaining());
        }
        self.position_quantity() - s.value().v
    }

    /// `_estimate_market_buy_cost`.
    fn estimate_market_buy_cost(&self, quantity: Num) -> Option<f64> {
        let mut remaining = quantity;
        let mut cost = 0.0;
        let mut last_price: Option<f64> = None;
        for &l in &self.book.sides[Side::Sell as usize].lv {
            let take = num_min(remaining, self.book.market_size(l));
            let price = self.book.levels[l as usize].price;
            cost += take.v * price;
            remaining = num_sub(remaining, take);
            last_price = Some(price);
            if remaining.v <= EPS {
                break;
            }
        }
        let last_price = last_price?;
        let rest = if remaining.v > 0.0 { remaining.v } else { 0.0 }; // max(0.0, remaining)
        Some(cost + rest * last_price)
    }

    /// `_pretrade_reject_reason` (`hi` is the order's order-history index).
    fn pretrade(&mut self, h: u32, hi: u32) -> Pretrade {
        let (side, otype, quantity, limit, stop) = {
            let o = &self.book.orders[h as usize];
            (o.side, o.otype, o.quantity, o.limit_price, o.stop_price)
        };
        if side == Side::Buy {
            let cost;
            if otype == OType::Market {
                match self.estimate_market_buy_cost(quantity) {
                    None => return Pretrade::Ok,
                    Some(c) => {
                        self.mce.set(hi, c);
                        cost = c;
                    }
                }
            } else {
                let price = if limit.is_some() { limit } else { stop };
                cost = quantity.v * or_zero(price);
            }
            let avail = self.available_cash();
            if cost > avail + 1e-6 {
                return Pretrade::Cash { cost, avail };
            }
        } else if quantity.v > self.sellable() + EPS {
            return Pretrade::Short;
        }
        Pretrade::Ok
    }

    /// `PaperExchange.submit_order`; returns the order's handle.
    #[allow(clippy::too_many_arguments)]
    pub fn submit(
        &mut self,
        side: Side,
        quantity: Num,
        otype: OType,
        limit: Option<f64>,
        stop: Option<f64>,
        tif: Tif,
        expires: Option<f64>,
    ) -> u32 {
        let hi = self.hist.len() as u32;
        let id = self.book.ids.intern(&format!("P{:08}", hi as u64 + 1));
        let mut order = Order::new(id, side, otype, quantity, limit, stop, tif, self.now, expires, Owner::Paper);
        order.hist = hi;
        let h = self.book.alloc_order(order);
        let reason = self.pretrade(h, hi);
        self.hist.push(h);
        if self.by_id.len() <= id as usize {
            self.by_id.resize(id as usize + 1, NONE);
        }
        self.by_id[id as usize] = hi;
        self.wflag.push(false);
        self.sync(h); // SUBMITTED: working from here on
        self.decision_mid.push(self.book.mid_price());
        match reason {
            Pretrade::Ok => {}
            Pretrade::Cash { cost, avail } => {
                self.set_status(h, Status::Rejected);
                let now = self.now;
                self.push(now, EType::Rejected, id, Det::Cash { cost, avail }, false);
                self.book.recycle();
                return h;
            }
            Pretrade::Short => {
                self.set_status(h, Status::Rejected);
                let now = self.now;
                self.push(now, EType::Rejected, id, Det::Rejected(Reject::Short), false);
                self.book.recycle();
                return h;
            }
        }
        self.has_expiring = self.has_expiring || expires.is_some();
        let active_at = self.now + self.latency.v / 1000.0;
        self.book.orders[h as usize].active_at = Some(active_at);
        if self.latency.v > 0.0 {
            heap_push(&mut self.inflight, (active_at, self.seq, h));
            self.seq += 1;
            let now = self.now;
            self.push(now, EType::Submitted, id, Det::InFlight { until: active_at }, false);
        } else {
            self.activate(h);
        }
        self.book.recycle();
        h
    }

    /// `_activate`.
    fn activate(&mut self, h: u32) {
        let (hi, active_at) = {
            let o = &self.book.orders[h as usize];
            (o.hist, o.active_at.expect("an activated order has active_at"))
        };
        let mid = self.book.mid_price();
        self.arrival_mid.push((hi, mid));
        let start = self.evs.len();
        self.engine_submit(h, active_at);
        self.settle(start);
        self.mce.pop(hi);
    }

    /// `PaperExchange.cancel_order`.
    pub fn cancel(&mut self, id: u32) {
        let orders = &self.book.orders;
        if let Some(i) = self.inflight.iter().position(|it| orders[it.2 as usize].id == id) {
            let (_, _, h) = self.inflight.remove(i);
            heapify(&mut self.inflight);
            self.set_status(h, Status::Cancelled);
            let hi = self.book.orders[h as usize].hist;
            self.mce.pop(hi);
            let now = self.now;
            self.push(now, EType::Cancelled, id, Det::CancelInFlight, false);
            self.book.recycle();
            return;
        }
        let now = self.now;
        self.engine_cancel(id, now);
        self.book.recycle();
    }

    /// `advance_to`.
    pub fn advance_to(&mut self, timestamp: f64) {
        while let Some(top) = self.inflight.first() {
            if !(top.0 <= timestamp + EPS) {
                break;
            }
            let (arrival, _, h) = heap_pop(&mut self.inflight);
            self.now = py_max(self.now, arrival);
            self.activate(h);
        }
        self.now = py_max(self.now, timestamp);
        if self.has_expiring {
            let start = self.evs.len();
            let now = self.now;
            self.engine_expire(now);
            self.settle(start);
        }
        self.book.recycle();
    }

    /// `PaperExchange.on_market_event`.
    pub fn on_market_event(&mut self, event: &BookEv) {
        self.advance_to(event.ts);
        self.event_count += 1;
        let start = self.evs.len();
        self.engine_market(event);
        self.settle(start);
        if let Some(mid) = self.book.mid_price() {
            let changed = match self.mid_history.last() {
                Some(&(_, last)) => last != mid,
                None => true,
            };
            if changed {
                self.mid_history.push((event.ts, mid));
            }
        }
        self.book.recycle();
    }

    /// `_settle` of the engine events from `start` on.
    fn settle(&mut self, start: usize) {
        for k in start..self.evs.len() {
            let ev = self.evs[k];
            if let Det::Fill { price, qty, side, taker, .. } = ev.det {
                self.apply_fill(ev.id, price, qty, side, ev.ts, taker);
            }
        }
    }

    /// `_apply_fill`.
    fn apply_fill(&mut self, id: u32, price: f64, qty: f64, side: Side, ts: f64, taker: bool) {
        self.pos.get_or_insert_with(Pos::default).apply_fill(price, qty, side);
        let delta = if side == Side::Buy { (-price) * qty } else { price * qty };
        self.cash = Num::f(self.cash.v + delta);
        let partial = match self.by_id(id) {
            Some(hi) => self.book.orders[self.hist[hi as usize] as usize].status != Status::Filled,
            None => false,
        };
        self.fills.push(FillRec { id, price, qty, ts, partial, taker, side });
    }
}
