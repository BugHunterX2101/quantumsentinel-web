// Additional terms under AGPL-3.0 section 7: see NOTICE
//! QuantumSentinel's native L2 core: the order book, matching engine, paper
//! exchange and replay loop of the research simulator, ported from
//! `backend/services/{order_book,matching_engine,paper_exchange,
//! l2_event_replay}.py` so that every value it produces is bit-identical to
//! the Python reference's (see `pyfloat` for the number semantics).
//!
//! The Python reference stays the specification and the fallback:
//! `backend/services/l2_native.py` runs this core only for inputs whose
//! behaviour it reproduces exactly, and only while the reference's source
//! is the source this port was made from.

pub mod book;
pub mod pyds;
pub mod pyfloat;
pub mod replay;
pub mod sim;

#[cfg(feature = "python")]
mod py;
