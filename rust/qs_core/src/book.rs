// Additional terms under AGPL-3.0 section 7: see NOTICE
//! `backend/services/order_book.py`, ported statement for statement: Order,
//! LevelQueue and OrderBook.
//!
//! Python lists become vectors in the same order, the `_orders` dict an
//! `ODict` with dict iteration order, and object references become indexes
//! into an order arena. Every float is computed by the same operations in the
//! same order as the Python source, so the results are bit-identical. The
//! reference's quirks are reproduced on purpose, because they are its
//! behaviour: `LevelQueue.remove` removes the first order *with that id*
//! (which, after a duplicate ADD id, may be another order), `_prune` pops an
//! exhausted market order's id from `_orders` even when the id now maps to a
//! newer order, and `sum()` of an empty level is the int 0.

use crate::pyds::{Interner, ODict, NONE};
use crate::pyfloat::{num_max, py_max, py_min, py_round, round_ticks, Num, PySum, EPS};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Side {
    Buy = 0,
    Sell = 1,
}

impl Side {
    #[inline]
    pub fn other(self) -> Side {
        match self {
            Side::Buy => Side::Sell,
            Side::Sell => Side::Buy,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum OType {
    Market = 0,
    Limit = 1,
    Stop = 2,
    StopLimit = 3,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Status {
    Submitted = 0,
    Accepted = 1,
    Queued = 2,
    PartiallyFilled = 3,
    Filled = 4,
    Cancelled = 5,
    Rejected = 6,
    Expired = 7,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Tif {
    Day = 0,
    Gtc = 1,
    Ioc = 2,
    Fok = 3,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Owner {
    Market = 0,
    Paper = 1,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Kind {
    Add = 0,
    Cancel = 1,
    Modify = 2,
    Trade = 3,
}

/// A `BookEvent`; `id` is None for a missing or empty order id (the
/// reference tests it with `or` / `if`, so "" and None behave alike).
#[derive(Clone, Copy, Debug)]
pub struct BookEv {
    pub ts: f64,
    pub kind: Kind,
    pub side: Side,
    pub price: f64,
    pub size: f64,
    pub id: Option<u32>,
}

/// The `Order` dataclass, plus the bookkeeping that tells when the Python
/// object would have become garbage (no level and no `_orders` entry holds
/// it), so its arena slot can be reused.
#[derive(Clone, Debug)]
pub struct Order {
    pub id: u32,
    pub side: Side,
    pub otype: OType,
    pub quantity: Num,
    pub limit_price: Option<f64>,
    pub stop_price: Option<f64>,
    pub tif: Tif,
    pub submitted_at: f64,
    pub expires_at: Option<f64>,
    pub owner: Owner,
    pub status: Status,
    pub filled: f64,
    pub avg: f64,
    pub qa: Num,
    pub qae: Num,
    pub qap: Num,
    pub entered: Option<f64>,
    pub filled_at: Option<f64>,
    pub active_at: Option<f64>,
    /// Index in `PaperExchange.order_history` (NONE for market orders).
    pub hist: u32,
    pub level_refs: u32,
    pub mapped: bool,
    pub freed: bool,
}

impl Order {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        id: u32,
        side: Side,
        otype: OType,
        quantity: Num,
        limit_price: Option<f64>,
        stop_price: Option<f64>,
        tif: Tif,
        submitted_at: f64,
        expires_at: Option<f64>,
        owner: Owner,
    ) -> Order {
        Order {
            id,
            side,
            otype,
            quantity,
            limit_price,
            stop_price,
            tif,
            submitted_at,
            expires_at,
            owner,
            status: Status::Submitted,
            filled: 0.0,
            avg: 0.0,
            qa: Num::f(0.0),
            qae: Num::f(0.0),
            qap: Num::f(0.0),
            entered: None,
            filled_at: None,
            active_at: None,
            hist: NONE,
            level_refs: 0,
            mapped: false,
            freed: false,
        }
    }

    /// `remaining_quantity`.
    #[inline]
    pub fn remaining(&self) -> f64 {
        self.quantity.v - self.filled
    }

    /// `is_active`.
    #[inline]
    pub fn is_active(&self) -> bool {
        matches!(self.status, Status::Accepted | Status::Queued | Status::PartiallyFilled)
    }

    /// `record_fill`.
    #[inline]
    pub fn record_fill(&mut self, price: f64, quantity: f64, timestamp: f64) {
        let previous = self.filled;
        self.filled = previous + quantity;
        self.avg = (self.avg * previous + price * quantity) / self.filled;
        self.filled_at = Some(timestamp);
        self.status = if self.remaining() <= EPS {
            Status::Filled
        } else {
            Status::PartiallyFilled
        };
    }
}

/// A `Fill` as the book returns it; its consumers read only these fields.
#[derive(Clone, Copy, Debug)]
pub struct RFill {
    pub id: u32,
    pub price: f64,
    pub qty: f64,
}

/// A `LevelQueue`; `created` orders the `_bids` / `_asks` dicts.
pub struct Level {
    pub price: f64,
    pub ticks: i64,
    pub orders: Vec<u32>,
    pub created: u64,
}

/// One side: `_bid_ticks` / `_ask_ticks` (ascending) and, in step, the
/// level each tick maps to.
#[derive(Default)]
pub struct SideBook {
    pub ticks: Vec<i64>,
    pub lv: Vec<u32>,
}

pub struct Book {
    pub tick: f64,
    pub decimals: u32,
    pub sides: [SideBook; 2],
    pub levels: Vec<Level>,
    level_free: Vec<u32>,
    level_seq: u64,
    pub orders: Vec<Order>,
    order_free: Vec<u32>,
    order_pending_free: Vec<u32>,
    pub omap: ODict<u32>,
    pub last_trade_price: Option<f64>,
    pub last_trade_size: Option<f64>,
    pub last_event_time: f64,
    pub ids: Interner,
    /// Paper orders whose status a book method changed, for the exchange's
    /// working-order index.
    pub touched: Vec<u32>,
    scratch_ticks: Vec<i64>,
    scratch_orders: Vec<u32>,
}

impl Book {
    pub fn new(tick: f64, decimals: u32, ids: Interner) -> Book {
        Book {
            tick,
            decimals,
            sides: [SideBook::default(), SideBook::default()],
            levels: Vec::new(),
            level_free: Vec::new(),
            level_seq: 0,
            orders: Vec::new(),
            order_free: Vec::new(),
            order_pending_free: Vec::new(),
            omap: ODict::new(),
            last_trade_price: None,
            last_trade_size: None,
            last_event_time: 0.0,
            ids,
            touched: Vec::new(),
            scratch_ticks: Vec::new(),
            scratch_orders: Vec::new(),
        }
    }

    // ---- Tick grid ------------------------------------------------------

    #[inline]
    pub fn to_ticks(&self, price: f64) -> i64 {
        round_ticks(price / self.tick)
    }

    #[inline]
    pub fn from_ticks(&self, ticks: i64) -> f64 {
        py_round(ticks as f64 * self.tick, self.decimals)
    }

    #[inline]
    pub fn is_on_grid(&self, price: f64) -> bool {
        let units = price / self.tick;
        (units - units.round_ties_even()).abs() < 1e-6
    }

    // ---- Arena ----------------------------------------------------------

    pub fn alloc_order(&mut self, order: Order) -> u32 {
        if let Some(h) = self.order_free.pop() {
            self.orders[h as usize] = order;
            h
        } else {
            self.orders.push(order);
            (self.orders.len() - 1) as u32
        }
    }

    /// A market order nothing refers to any more is garbage in Python. Its
    /// slot is reused only after the current top-level call returns, so an
    /// index held across a call (as `list(self.book._orders.items())` holds
    /// objects) still reads the object it named.
    #[inline]
    fn maybe_free(&mut self, h: u32) {
        let o = &mut self.orders[h as usize];
        if o.owner == Owner::Market && o.level_refs == 0 && !o.mapped && !o.freed {
            o.freed = true;
            self.order_pending_free.push(h);
        }
    }

    /// Make the slots freed by the last top-level call reusable.
    pub fn recycle(&mut self) {
        self.order_free.append(&mut self.order_pending_free);
    }

    fn omap_set(&mut self, id: u32, h: u32) {
        if let Some(old) = self.omap.set(id, h) {
            if old != h {
                self.orders[old as usize].mapped = false;
                self.maybe_free(old);
            }
        }
        self.orders[h as usize].mapped = true;
    }

    fn omap_pop(&mut self, id: u32) {
        if let Some(old) = self.omap.pop(id) {
            self.orders[old as usize].mapped = false;
            self.maybe_free(old);
        }
    }

    /// `get_order`.
    #[inline]
    pub fn get_order(&self, id: u32) -> Option<u32> {
        self.omap.get(id)
    }

    // ---- Level bookkeeping ----------------------------------------------

    #[inline]
    fn find(&self, side: Side, ticks: i64) -> Result<usize, usize> {
        self.sides[side as usize].ticks.binary_search(&ticks)
    }

    /// `_level(side, ticks)`.
    #[inline]
    pub fn level(&self, side: Side, ticks: i64) -> Option<u32> {
        self.find(side, ticks).ok().map(|i| self.sides[side as usize].lv[i])
    }

    /// `_level(side, ticks, create=True)`.
    fn level_create(&mut self, side: Side, ticks: i64) -> u32 {
        match self.find(side, ticks) {
            Ok(i) => self.sides[side as usize].lv[i],
            Err(i) => {
                let price = self.from_ticks(ticks);
                let created = self.level_seq;
                self.level_seq += 1;
                let l = if let Some(l) = self.level_free.pop() {
                    let level = &mut self.levels[l as usize];
                    level.price = price;
                    level.ticks = ticks;
                    level.orders.clear();
                    level.created = created;
                    l
                } else {
                    self.levels.push(Level { price, ticks, orders: Vec::new(), created });
                    (self.levels.len() - 1) as u32
                };
                let side_book = &mut self.sides[side as usize];
                side_book.ticks.insert(i, ticks);
                side_book.lv.insert(i, l);
                l
            }
        }
    }

    fn level_delete(&mut self, side: Side, ticks: i64, l: u32) {
        if let Ok(i) = self.find(side, ticks) {
            let side_book = &mut self.sides[side as usize];
            side_book.ticks.remove(i);
            side_book.lv.remove(i);
        }
        self.level_free.push(l);
    }

    /// `LevelQueue.total_size`.
    pub fn total_size(&self, l: u32) -> Num {
        let mut s = PySum::new();
        for &h in &self.levels[l as usize].orders {
            s.add(self.orders[h as usize].remaining());
        }
        s.value()
    }

    /// `LevelQueue.market_size`.
    pub fn market_size(&self, l: u32) -> Num {
        let mut s = PySum::new();
        for &h in &self.levels[l as usize].orders {
            let o = &self.orders[h as usize];
            if o.owner == Owner::Market {
                s.add(o.remaining());
            }
        }
        s.value()
    }

    /// `LevelQueue.remove(order_id)`: the first order in the level with that
    /// id, which need not be the order the caller looked up.
    fn level_remove_first(&mut self, l: u32, id: u32) {
        let orders = &self.orders;
        let pos = self.levels[l as usize].orders.iter().position(|&h| orders[h as usize].id == id);
        if let Some(i) = pos {
            let h = self.levels[l as usize].orders.remove(i);
            self.orders[h as usize].level_refs -= 1;
            self.maybe_free(h);
        }
    }

    /// `LevelQueue.refresh_queue_positions`.
    fn refresh(&mut self, l: u32) {
        let Book { levels, orders, .. } = self;
        let mut ahead = 0.0f64;
        for &h in &levels[l as usize].orders {
            let o = &mut orders[h as usize];
            if o.owner == Owner::Paper {
                o.qa = Num::f(ahead);
                o.qap = num_max(o.qap, ahead);
            }
            ahead += o.remaining();
        }
    }

    /// `_prune`.
    pub fn prune(&mut self, side: Side, ticks: i64) {
        let Some(l) = self.level(side, ticks) else {
            return;
        };
        let mut level_orders = std::mem::take(&mut self.levels[l as usize].orders);
        let mut kept = 0usize;
        for i in 0..level_orders.len() {
            let h = level_orders[i];
            let (keep, owner, id) = {
                let o = &self.orders[h as usize];
                (o.remaining() > EPS && o.is_active(), o.owner, o.id)
            };
            if keep {
                level_orders[kept] = h;
                kept += 1;
            } else {
                self.orders[h as usize].level_refs -= 1;
                if owner == Owner::Market {
                    self.omap_pop(id);
                }
                self.maybe_free(h);
            }
        }
        level_orders.truncate(kept);
        let empty = level_orders.is_empty();
        self.levels[l as usize].orders = level_orders;
        self.refresh(l);
        if empty {
            self.level_delete(side, ticks, l);
        }
    }

    // ---- Sorted level accessors -----------------------------------------

    /// `best_bid` (the level price is `from_ticks` of the same ticks).
    #[inline]
    pub fn best_bid(&self) -> Option<f64> {
        self.sides[Side::Buy as usize].lv.last().map(|&l| self.levels[l as usize].price)
    }

    /// `best_ask`.
    #[inline]
    pub fn best_ask(&self) -> Option<f64> {
        self.sides[Side::Sell as usize].lv.first().map(|&l| self.levels[l as usize].price)
    }

    /// `mid_price`.
    #[inline]
    pub fn mid_price(&self) -> Option<f64> {
        match (self.best_bid(), self.best_ask()) {
            (Some(bb), Some(ba)) => Some((bb + ba) / 2.0),
            _ => None,
        }
    }

    /// `bid_levels` / `ask_levels` of one side, best first.
    pub fn levels_best_first(&self, side: Side) -> Vec<u32> {
        let lv = &self.sides[side as usize].lv;
        match side {
            Side::Buy => lv.iter().rev().copied().collect(),
            Side::Sell => lv.clone(),
        }
    }

    // ---- Resting orders -------------------------------------------------

    /// `add_order` (the timestamp is always the caller's clock here).
    pub fn add_order(&mut self, h: u32, timestamp: f64) {
        let (limit, owner, side) = {
            let o = &self.orders[h as usize];
            (o.limit_price, o.owner, o.side)
        };
        let Some(limit) = limit else {
            return; // market orders never rest
        };
        let ticks = self.to_ticks(limit);
        if owner == Owner::Market {
            let snapped = self.from_ticks(ticks);
            self.orders[h as usize].limit_price = Some(snapped);
        }
        let l = self.level_create(side, ticks);
        let ahead = self.total_size(l);
        let id = {
            let o = &mut self.orders[h as usize];
            o.qa = ahead;
            o.qae = ahead;
            o.qap = ahead;
            o.entered = Some(timestamp);
            if o.filled <= 0.0 {
                o.status = Status::Queued;
            }
            o.level_refs += 1;
            o.id
        };
        self.levels[l as usize].orders.push(h);
        self.omap_set(id, h);
    }

    /// `cancel_order`.
    pub fn cancel_order(&mut self, id: u32) -> Option<u32> {
        let h = self.omap.get(id)?;
        let (active, limit, side) = {
            let o = &self.orders[h as usize];
            (o.is_active(), o.limit_price, o.side)
        };
        let limit = match (active, limit) {
            (true, Some(p)) => p,
            _ => return None,
        };
        let ticks = self.to_ticks(limit);
        let l = self.level(side, ticks);
        self.orders[h as usize].status = Status::Cancelled;
        if let Some(l) = l {
            self.level_remove_first(l, id);
            self.prune(side, ticks);
        }
        Some(h)
    }

    // ---- Aggressive execution -------------------------------------------

    /// `consume_liquidity`.
    pub fn consume_liquidity(
        &mut self,
        side: Side,
        quantity: f64,
        timestamp: f64,
        limit_price: Option<f64>,
        skip_paper: bool,
    ) -> Vec<RFill> {
        let opposite = side.other();
        let mut ordered = std::mem::take(&mut self.scratch_ticks);
        ordered.clear();
        ordered.extend_from_slice(&self.sides[opposite as usize].ticks);
        if side == Side::Sell {
            ordered.reverse();
        }
        let limit_ticks = limit_price.map(|p| self.to_ticks(p));
        let mut fills: Vec<RFill> = Vec::new();
        let mut remaining = quantity;
        for &ticks in &ordered {
            if remaining <= EPS {
                break;
            }
            if let Some(lt) = limit_ticks {
                if side == Side::Buy && ticks > lt {
                    break;
                }
                if side == Side::Sell && ticks < lt {
                    break;
                }
            }
            let l = self.level(opposite, ticks).expect("a listed tick has a level");
            let price = self.levels[l as usize].price;
            let n = self.levels[l as usize].orders.len();
            for k in 0..n {
                if remaining <= EPS {
                    break;
                }
                let h = self.levels[l as usize].orders[k];
                let o = &mut self.orders[h as usize];
                if skip_paper && o.owner == Owner::Paper {
                    continue;
                }
                let qty = py_min(remaining, o.remaining());
                if qty <= EPS {
                    continue;
                }
                o.record_fill(price, qty, timestamp);
                remaining -= qty;
                let (id, paper) = (o.id, o.owner == Owner::Paper);
                fills.push(RFill { id, price, qty });
                if paper {
                    self.touched.push(h);
                }
            }
            self.prune(opposite, ticks);
        }
        self.scratch_ticks = ordered;
        if let Some(last) = fills.last() {
            self.last_trade_price = Some(last.price);
            let mut s = PySum::new();
            for f in &fills {
                s.add(f.qty);
            }
            self.last_trade_size = Some(s.value().v);
        }
        fills
    }

    // ---- Market data ----------------------------------------------------

    /// `apply_market_event`; returns the fills of resting paper orders.
    pub fn apply_market_event(&mut self, event: &BookEv) -> Vec<RFill> {
        self.last_event_time = event.ts;
        let ticks = self.to_ticks(event.price);
        match event.kind {
            Kind::Add => {
                if event.size > EPS {
                    let id = match event.id {
                        Some(id) => id,
                        None => self.ids.fresh_uuid(),
                    };
                    let price = self.from_ticks(ticks);
                    let h = self.alloc_order(Order::new(
                        id, event.side, OType::Limit, Num::f(event.size), Some(price), None, Tif::Gtc,
                        event.ts, None, Owner::Market,
                    ));
                    self.add_order(h, event.ts);
                }
                Vec::new()
            }
            Kind::Cancel | Kind::Modify => {
                let Some(l) = self.level(event.side, ticks) else {
                    if event.kind == Kind::Modify && event.size > EPS {
                        let add = BookEv { kind: Kind::Add, ..*event };
                        return self.apply_market_event(&add);
                    }
                    return Vec::new();
                };
                let known = event.id.and_then(|id| self.omap.get(id));
                let known_here = match known {
                    Some(k) => {
                        self.orders[k as usize].owner == Owner::Market
                            && self.levels[l as usize].orders.contains(&k)
                    }
                    None => false,
                };
                if let (true, Some(k)) = (known_here, known) {
                    if event.kind == Kind::Cancel {
                        let o = &mut self.orders[k as usize];
                        o.quantity = Num::f(py_max(o.filled, o.quantity.v - event.size));
                    } else if event.size <= self.orders[k as usize].remaining() {
                        let o = &mut self.orders[k as usize];
                        o.quantity = Num::f(o.filled + event.size); // a decrease keeps priority
                    } else {
                        let kid = self.orders[k as usize].id;
                        self.level_remove_first(l, kid); // an increase loses priority
                        let o = &mut self.orders[k as usize];
                        o.quantity = Num::f(o.filled + event.size);
                        o.level_refs += 1;
                        self.levels[l as usize].orders.push(k);
                    }
                } else {
                    let current = self.market_size(l).v;
                    let target = if event.kind == Kind::Cancel {
                        py_max(0.0, current - event.size)
                    } else {
                        event.size
                    };
                    if target < current {
                        self.reduce_market(l, current - target);
                    } else if target > current + EPS {
                        let id = match event.id {
                            Some(id) => id,
                            None => self.ids.fresh_uuid(),
                        };
                        let price = self.levels[l as usize].price;
                        let h = self.alloc_order(Order::new(
                            id, event.side, OType::Limit, Num::f(target - current), Some(price), None,
                            Tif::Gtc, event.ts, None, Owner::Market,
                        ));
                        self.add_order(h, event.ts);
                    }
                }
                self.prune(event.side, ticks);
                Vec::new()
            }
            Kind::Trade => {
                self.last_trade_price = Some(self.from_ticks(ticks));
                self.last_trade_size = Some(event.size);
                let passive = event.side.other();
                let mut path = std::mem::take(&mut self.scratch_ticks);
                path.clear();
                {
                    let keys = &self.sides[passive as usize].ticks;
                    if event.side == Side::Buy {
                        path.extend(keys.iter().copied().filter(|&t| t <= ticks));
                    } else {
                        path.extend(keys.iter().rev().copied().filter(|&t| t >= ticks));
                    }
                }
                let mut remaining = event.size;
                let mut fills: Vec<RFill> = Vec::new();
                for &level_ticks in &path {
                    if remaining <= EPS {
                        break;
                    }
                    let l = self.level(passive, level_ticks).expect("a listed tick has a level");
                    let price = self.levels[l as usize].price;
                    let n = self.levels[l as usize].orders.len();
                    for k in 0..n {
                        if remaining <= EPS {
                            break;
                        }
                        let h = self.levels[l as usize].orders[k];
                        let o = &mut self.orders[h as usize];
                        let qty = py_min(remaining, o.remaining());
                        if qty <= EPS {
                            continue;
                        }
                        remaining -= qty;
                        if o.owner == Owner::Paper {
                            o.record_fill(price, qty, event.ts);
                            fills.push(RFill { id: o.id, price, qty });
                            self.touched.push(h);
                        } else {
                            o.quantity = Num::f(o.quantity.v - qty);
                        }
                    }
                    self.prune(passive, level_ticks);
                }
                self.scratch_ticks = path;
                fills
            }
        }
    }

    /// `_reduce_market`.
    fn reduce_market(&mut self, l: u32, amount: f64) {
        let mut market = std::mem::take(&mut self.scratch_orders);
        market.clear();
        for &h in &self.levels[l as usize].orders {
            let o = &self.orders[h as usize];
            if o.owner == Owner::Market && o.remaining() > EPS {
                market.push(h);
            }
        }
        let mut s = PySum::new();
        for &h in &market {
            s.add(self.orders[h as usize].remaining());
        }
        let total = s.value().v;
        // `if total <= _EPS: return`, kept in that form so a NaN total
        // behaves as it does in Python (it does not return).
        if !(total <= EPS) {
            let share = py_min(1.0, amount / total);
            for &h in &market {
                let o = &mut self.orders[h as usize];
                o.quantity = Num::f(o.quantity.v - o.remaining() * share);
            }
        }
        self.scratch_orders = market;
    }

    // ---- Snapshot -------------------------------------------------------

    /// The levels of `snapshot(levels)`: (price, total_size), best first.
    pub fn snapshot_levels(&self, side: Side, n: usize, out: &mut Vec<(f64, Num)>) {
        let lv = &self.sides[side as usize].lv;
        match side {
            Side::Buy => {
                for &l in lv.iter().rev().take(n) {
                    out.push((self.levels[l as usize].price, self.total_size(l)));
                }
            }
            Side::Sell => {
                for &l in lv.iter().take(n) {
                    out.push((self.levels[l as usize].price, self.total_size(l)));
                }
            }
        }
    }
}
