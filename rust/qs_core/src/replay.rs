// Additional terms under AGPL-3.0 section 7: see NOTICE
//! `replay_session` of `l2_event_replay.py`, ported statement for statement,
//! with the built-in `obi_momentum_strategy` and the four microstructure
//! functions it calls.
//!
//! The snapshot history keeps only what the reference's list ends with:
//! it appends every snapshot and, past 500 entries, keeps the last 250, so
//! at the end it holds the most recent `len` snapshots for a `len` that the
//! same rule computes. A ring of the last 501 raw snapshots is enough to
//! hand those back; the Python side turns them into the same dicts with
//! `snapshot_to_dict`.

use std::collections::VecDeque;

use crate::book::{Book, BookEv, Kind, OType, Side, Status, Tif};
use crate::pyfloat::{Num, PySum};
use crate::sim::{is_working, Sim};

/// `ReplayConfig`, as the wrapper validated it, plus the strategy.
#[derive(Clone, Debug)]
pub struct ReplayCfg {
    pub snapshot_interval: u64,
    /// `i < warmup_events`, compared as doubles (exact for any event index)
    pub warmup: f64,
    pub max_events: Option<u64>,
    pub snapshot_levels: usize,
    /// The obi threshold of `obi_momentum_strategy`; None: no strategy.
    pub threshold: Option<f64>,
    pub order_quantity: Num,
    pub passive: bool,
    pub cancel_after: Option<f64>,
}

/// An `OrderBookSnapshot`.
#[derive(Clone, Debug, Default)]
pub struct Snap {
    pub ts: f64,
    pub bids: Vec<(f64, Num)>,
    pub asks: Vec<(f64, Num)>,
    pub ltp: Option<f64>,
    pub lts: Option<f64>,
}

/// A signal dict's raw values; the Python side rounds them as the strategy
/// does, adds the timestamp, and the order id and status when there is one.
#[derive(Clone, Copy, Debug)]
pub struct Signal {
    pub obi: f64,
    pub microprice: Option<f64>,
    pub spread_bps: Option<f64>,
    pub trade_imbalance: Option<f64>,
    pub ts: f64,
    pub order: Option<(u32, Status)>,
}

/// `TradeEvent`.
#[derive(Clone, Copy, Debug)]
struct TradeRec {
    ts: f64,
    size: f64,
    side: Side,
}

#[derive(Debug, Default)]
pub struct ReplayOut {
    pub total_events: u64,
    pub snapshots_generated: u64,
    pub strategy_signals: u64,
    pub trades_observed: u64,
    /// The final `snapshot_history`, oldest first.
    pub snaps: Vec<Snap>,
    pub signals: Vec<Signal>,
}

/// The book the replay drives: its own, or the exchange's.
pub enum Engine {
    Book(Book),
    Sim(Box<Sim>),
}

impl Engine {
    pub fn book(&self) -> &Book {
        match self {
            Engine::Book(b) => b,
            Engine::Sim(s) => &s.book,
        }
    }
}

const HIST_RING: usize = 501;

// ---- market_microstructure.py -------------------------------------------

/// `compute_order_book_imbalance(snap, levels=5)`.
pub fn order_book_imbalance(snap: &Snap) -> Option<f64> {
    let mut b = PySum::new();
    for &(_, size) in snap.bids.iter().take(5) {
        b.add(size.v);
    }
    let mut a = PySum::new();
    for &(_, size) in snap.asks.iter().take(5) {
        a.add(size.v);
    }
    let (bid_vol, ask_vol) = (b.value(), a.value());
    let total = bid_vol.v + ask_vol.v; // an int only when both are the int 0
    if total == 0.0 {
        return None;
    }
    Some((bid_vol.v - ask_vol.v) / total)
}

/// `compute_microprice`.
pub fn microprice(snap: &Snap) -> Option<f64> {
    let (b, a) = (snap.bids.first()?, snap.asks.first()?);
    let denom = b.1.v + a.1.v;
    if denom == 0.0 {
        return None;
    }
    Some((a.0 * b.1.v + b.0 * a.1.v) / denom)
}

/// `compute_spread_bps`.
pub fn spread_bps(snap: &Snap) -> Option<f64> {
    let (b, a) = (snap.bids.first()?, snap.asks.first()?);
    let spread = a.0 - b.0;
    let mid = (b.0 + a.0) / 2.0;
    if mid == 0.0 {
        return None;
    }
    Some((spread / mid) * 10_000.0)
}

/// `compute_trade_imbalance(trades, window_seconds=30.0)`.
fn trade_imbalance(trades: &VecDeque<TradeRec>) -> Option<f64> {
    let reference_time = trades.back()?.ts;
    let cutoff = reference_time - 30.0;
    let mut buy_vol = 0.0;
    let mut sell_vol = 0.0;
    for t in trades {
        if t.ts < cutoff {
            continue;
        }
        if t.side == Side::Buy {
            buy_vol += t.size;
        } else {
            sell_vol += t.size;
        }
    }
    let total = buy_vol + sell_vol;
    if total == 0.0 {
        return None;
    }
    Some((buy_vol - sell_vol) / total)
}

// ---- l2_event_replay.py -------------------------------------------------

/// `_order_for_signal`; returns the order's handle.
fn order_for_signal(sim: &mut Sim, buy: bool, cfg: &ReplayCfg) -> Option<u32> {
    if sim.working_any() {
        return None;
    }
    let held = sim.position_quantity();
    let (side, qty) = if buy && held <= 0.0 {
        (Side::Buy, cfg.order_quantity)
    } else if !buy && held > 0.0 {
        (Side::Sell, Num::f(held))
    } else {
        return None;
    };
    if cfg.passive {
        let price = if side == Side::Buy { sim.book.best_bid() } else { sim.book.best_ask() };
        let price = price?;
        Some(sim.submit(side, qty, OType::Limit, Some(price), None, Tif::Gtc, None))
    } else {
        Some(sim.submit(side, qty, OType::Market, None, None, Tif::Gtc, None))
    }
}

/// `replay_session`.
pub fn replay(events: &[BookEv], cfg: &ReplayCfg, engine: &mut Engine) -> ReplayOut {
    let mut out = ReplayOut::default();
    let mut ring: Vec<Snap> = Vec::new();
    let mut hist_len = 0usize;
    let mut recent: VecDeque<TradeRec> = VecDeque::with_capacity(101);
    // `working`: passive order id -> event index at submission, in insertion order
    let mut working: Vec<(u32, u64)> = Vec::new();

    for (i, event) in events.iter().enumerate() {
        let i = i as u64;
        if let Some(m) = cfg.max_events {
            if i >= m {
                break;
            }
        }
        out.total_events += 1;
        match engine {
            Engine::Sim(sim) => sim.on_market_event(event),
            Engine::Book(book) => {
                book.apply_market_event(event);
                book.recycle();
            }
        }

        if event.kind == Kind::Trade {
            out.trades_observed += 1;
            recent.push_back(TradeRec { ts: event.ts, size: event.size, side: event.side });
            if recent.len() > 100 {
                recent.pop_front();
            }
        }

        if let (Engine::Sim(sim), Some(cancel_after)) = (&mut *engine, cfg.cancel_after) {
            // `for oid, submitted_at in list(working.items())`, popping as it goes
            let mut k = 0;
            while k < working.len() {
                let (oid, submitted_at) = working[k];
                let alive = match sim.by_id(oid) {
                    Some(hi) => is_working(sim.book.orders[sim.hist[hi as usize] as usize].status),
                    None => false,
                };
                if !alive {
                    working.remove(k);
                } else if (i - submitted_at) as f64 >= cancel_after {
                    sim.cancel(oid);
                    working.remove(k);
                } else {
                    k += 1;
                }
            }
        }

        if (i + 1) % cfg.snapshot_interval != 0 {
            continue;
        }
        let slot = (out.snapshots_generated as usize) % HIST_RING;
        if ring.len() < HIST_RING {
            ring.push(Snap::default());
        }
        {
            let book = engine.book();
            let snap = &mut ring[slot];
            snap.ts = book.last_event_time;
            snap.bids.clear();
            snap.asks.clear();
            book.snapshot_levels(Side::Buy, cfg.snapshot_levels, &mut snap.bids);
            book.snapshot_levels(Side::Sell, cfg.snapshot_levels, &mut snap.asks);
            snap.ltp = book.last_trade_price;
            snap.lts = book.last_trade_size;
        }
        out.snapshots_generated += 1;
        hist_len += 1;
        if hist_len > 500 {
            hist_len = 250;
        }

        let Some(threshold) = cfg.threshold else {
            continue;
        };
        if (i as f64) < cfg.warmup {
            continue;
        }
        let snap = &ring[slot];
        let Some(obi) = order_book_imbalance(snap) else {
            continue;
        };
        let mp = microprice(snap);
        let sb = spread_bps(snap);
        let ti = trade_imbalance(&recent);
        if obi.abs() < threshold {
            continue;
        }
        out.strategy_signals += 1;
        let mut signal = Signal { obi, microprice: mp, spread_bps: sb, trade_imbalance: ti, ts: event.ts, order: None };
        if let Engine::Sim(sim) = engine {
            if let Some(h) = order_for_signal(sim, obi > 0.0, cfg) {
                let (id, status) = {
                    let o = &sim.book.orders[h as usize];
                    (o.id, o.status)
                };
                signal.order = Some((id, status));
                if cfg.passive {
                    working.push((id, i));
                }
            }
        }
        out.signals.push(signal);
    }

    let generated = out.snapshots_generated as usize;
    let mut snaps = Vec::with_capacity(hist_len);
    for g in generated - hist_len..generated {
        snaps.push(std::mem::take(&mut ring[g % HIST_RING]));
    }
    out.snaps = snaps;
    out
}
