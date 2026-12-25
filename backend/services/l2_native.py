# Additional terms under AGPL-3.0 section 7: see NOTICE
"""QuantumSentinel — native (Rust) execution of the L2 replay.

``replay_session`` offers every run to :func:`replay` first. When the
compiled ``_qs_core`` module is available and the run is one the port
reproduces, the Rust core runs the whole replay with the GIL released and
this module rebuilds the reference's objects from its output: the same
``ReplayResult`` and the same exchange state, down to int-versus-float
types and dict order, so every later call on the exchange (portfolio,
analytics) gives what the Python reference would have given. For any other
run :func:`replay` returns None and the Python reference runs.

A run is one the port reproduces when:

* the strategy is None, ``ObiMomentum`` or ``obi_momentum_strategy`` itself;
* the exchange is None or a ``PaperExchange`` that has not been used;
* every input has exactly the types the port was verified on (exact floats,
  ints below 2**53, enum members by identity), which the core re-checks for
  every event.

Safeguards:

* the module is used only when its ``ABI`` matches and its number
  primitives (``sum``, ``round``, ``max``, ``min``) agree with the running
  interpreter;
* the reference code it reproduces is pinned by :data:`REFERENCE_SHA256`:
  an edit to that code turns the native path off until the parity tests
  are rerun against the port and the pin is updated;
* those functions and classes must still be the objects their modules
  define (a monkeypatch turns the native path off);
* a panic in the core (a port defect) discards its state, and in ``auto``
  mode the reference reruns the input.

``QS_L2_NATIVE`` selects the mode: ``auto`` (the default), ``off``, or
``require``, where an unavailable module, a changed reference or a core
error raises instead of falling back (eligible-or-not still decides which
runs are native).
"""

from __future__ import annotations

import ast
import builtins
import dis
import enum
import hashlib
import importlib
import importlib.machinery
import importlib.util
import inspect
import logging
import math
import os
import random
import sys
import threading
import types
from collections import Counter
from pathlib import Path

from backend.services import l2_event_replay as _ler
from backend.services import market_microstructure as _mm
from backend.services import matching_engine as _me
from backend.services import order_book as _ob
from backend.services import paper_exchange as _pe

log = logging.getLogger(__name__)

#: Shape of the tuples the core returns; must equal ``_qs_core.ABI``.
ABI = 1
MODE_ENV = "QS_L2_NATIVE"
MODES = ("auto", "off", "require")
#: SHA-256 of the reference code the port reproduces, as :func:`reference_hash`
#: computes it. Update it only after rerunning the parity tests on the port.
#: Set 2026-12-25 after, on this reference: 300 core replay seeds and 300
#: exchange-op scripts, 1000 end-to-end replay_session cases (off against
#: require, full state and later behaviour) and 21 run_strategy cases, all
#: identical; the same hash on Python 3.12, 3.13 and 3.14.
REFERENCE_SHA256 = "a4f9006ed8452bdabb7dd44c410a80dabeb23d73de701e638e423068fd63e958"
#: How runs were handled: "native", "fallback:<reason>", "panic".
STATS: Counter[str] = Counter()

_INT_LIMIT = 1 << 53   # an int the core takes must be exact as a double
_U63 = 1 << 63         # counts the core takes as u64 / usize

_TS, _BT = _mm.TradeSide, _mm.BookEventType
_OT, _TIF, _OW, _OS = _ob.OrderType, _ob.TimeInForce, _ob.Owner, _ob.OrderStatus
_ET = _me.ExchangeEventType

# The core's codes for the reference's enum members (part of the ABI).
_CLASSES = (_mm.BookEvent, _BT.ADD, _BT.CANCEL, _BT.MODIFY, _BT.TRADE, _TS.BUY, _TS.SELL)
_SIDES = (_TS.BUY, _TS.SELL)
_OTYPES = (_OT.MARKET, _OT.LIMIT, _OT.STOP, _OT.STOP_LIMIT)
_TIFS = (_TIF.DAY, _TIF.GTC, _TIF.IOC, _TIF.FOK)
_OWNERS = (_OW.MARKET, _OW.PAPER)
_STATUSES = (_OS.SUBMITTED, _OS.ACCEPTED, _OS.QUEUED, _OS.PARTIALLY_FILLED, _OS.FILLED,
             _OS.CANCELLED, _OS.REJECTED, _OS.EXPIRED)
_ETYPES = (_ET.ORDER_SUBMITTED, _ET.ORDER_ACCEPTED, _ET.ORDER_QUEUED, _ET.ORDER_TRIGGERED,
           _ET.ORDER_PARTIALLY_FILLED, _ET.ORDER_FILLED, _ET.ORDER_CANCELLED, _ET.ORDER_REJECTED,
           _ET.ORDER_EXPIRED)
_SIDE_VALUES = tuple(s.value for s in _SIDES)
_OTYPE_VALUES = tuple(t.value for t in _OTYPES)
# Rejection reasons by code; None is the tick-grid reason, which names the tick.
_REJECTED = ("quantity must be positive", "limit order requires limit_price",
             "stop order requires stop_price", None, "insufficient liquidity",
             "FOK - insufficient liquidity for full fill",
             "sell quantity exceeds the sellable position (no short selling)")
_CANCELLED = ("unfilled market remainder cancelled", "IOC remainder cancelled", "FOK remainder cancelled")


# ---------------------------------------------------------------------------
# Mode and module
# ---------------------------------------------------------------------------

_warned_mode: set[str] = set()


def mode() -> str:
    """The ``QS_L2_NATIVE`` mode; an unknown value counts as ``auto``."""
    value = os.environ.get(MODE_ENV, "auto").strip().lower() or "auto"
    if value in MODES:
        return value
    if value not in _warned_mode:
        _warned_mode.add(value)
        log.warning("%s=%r is not one of %s; using auto", MODE_ENV, value, "/".join(MODES))
    return "auto"


_load_lock = threading.Lock()
_loaded: dict = {}


def module():
    """``(module, None)`` when the core is usable, else ``(None, reason)``."""
    if "mod" not in _loaded:
        with _load_lock:
            if "mod" not in _loaded:
                mod, why = _load()
                _loaded["why"] = why
                _loaded["mod"] = mod
                if why:
                    log.info("native L2 core not used: %s", why)
    return _loaded["mod"], _loaded["why"]


def _load():
    try:
        mod = importlib.import_module("backend.services._qs_core")   # an in-place build
    except ImportError:
        try:
            mod = importlib.import_module("_qs_core")                  # the installed wheel
        except ImportError as exc:
            return None, f"not built ({exc})"
    if getattr(mod, "ABI", None) != ABI:
        return None, f"ABI {getattr(mod, 'ABI', None)!r}, expected {ABI}"
    why = _self_test(mod)
    if why:
        return None, f"number primitives differ from this interpreter: {why}"
    return mod, None


def _same(a, b) -> bool:
    if type(a) is not type(b):
        return False
    return a.hex() == b.hex() if type(a) is float else a == b


def _self_test(mod) -> str | None:
    """None when the core's sum/round/max/min agree with this interpreter."""
    rng = random.Random(20261221)
    pool = [0.0, -0.0, 0.1, 0.5, 1.5, 2.5, -2.5, 0.125, 0.375, 1.005, 2.675, 100.005, 1e15 + 0.5,
            2.0 ** 52 + 0.5, 1e16, 1e22, 1e-7, 5e-324, 2.2250738585072014e-308, 1.7976931348623157e308,
            -1.7976931348623157e308]
    pool += [k / 8 for k in range(-24, 25)]
    pool += [rng.uniform(-1e4, 1e4) for _ in range(60)]
    pool += [round(rng.uniform(0, 1000), rng.randint(0, 6)) for _ in range(60)]
    pool += [rng.gauss(0, 1) * 10.0 ** rng.randint(-30, 30) for _ in range(60)]
    pool += [rng.getrandbits(53) * 2.0 ** rng.randint(-80, 10) for _ in range(40)]
    for x in pool:
        if abs(x) < 2.0 ** 62 and mod.round_half_even(x) != int(round(x)):
            return f"int(round({x!r}))"
        for n in (0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 17, 20, 22):
            if not _same(mod.py_round(x, n), round(x, n)):
                return f"round({x!r}, {n})"
    edge = [0.0, -0.0, 1.0, -1.0, 1e-300, math.inf, -math.inf, math.nan]
    for a in edge + pool[:40]:
        for b in edge + pool[40:60]:
            if not _same(mod.py_max(a, b), max(a, b)) or not _same(mod.py_min(a, b), min(a, b)):
                return f"max/min({a!r}, {b!r})"
    lists = [[], [-0.0], [-0.0, -0.0], [0.1] * 10, [1e100, 1.0, -1e100], [1e16, 1.0, -1e16, 1.0],
             [math.inf, 1.0], [math.inf, -math.inf], [1e308, 1e308, -1e308], [math.nan, 1.0],
             [5e-324] * 3, [2.0 ** 53, 1.0, 1.0, 1.0], [-1e-300, 1e-300, -0.0]]
    lists += [[rng.choice(pool) for _ in range(rng.randint(1, 16))] for _ in range(300)]
    lists += [[round(rng.uniform(0.5, 200), 2) for _ in range(rng.randint(1, 40))] for _ in range(200)]
    for xs in lists:
        v, is_int = mod.py_sum(xs)
        s = sum(xs)
        if is_int != (type(s) is int) or not _same(v, float(s)):
            return f"sum({xs!r})"
    return None


# ---------------------------------------------------------------------------
# The reference the port reproduces
# ---------------------------------------------------------------------------

# The port reproduces these three modules whole, and of the other two these
# parts. The pin hashes exactly this code; the run-time check (below) also
# compares every global these parts' code can read.
_WHOLE = (_ob, _me, _pe)
_ROOTS = (
    (_ler, ("ReplayConfig", "ReplayResult", "L2EventStream", "replay_session", "_execution",
            "_order_for_signal", "ObiMomentum", "obi_momentum_strategy", "_WORKING_STATUSES")),
    (_mm, ("BookEventType", "TradeSide", "PriceLevel", "OrderBookSnapshot", "BookEvent", "TradeEvent",
           "compute_mid_price", "compute_spread", "compute_spread_bps", "compute_microprice",
           "compute_order_book_imbalance", "compute_trade_imbalance", "snapshot_to_dict")),
)
# Code the roots reach that the port does not reproduce, so the pin leaves
# it out (the run-time check still compares it): the stream's constructors
# build the event list both paths read, and snapshot_to_dict, which calls
# compute_microprice_deviation, runs in Python in both paths (the rebuild
# calls it). tests/test_l2_native.py requires the reach beyond the roots to
# be exactly this, so new reach is a decision, not an accident.
_UNPINNED = (
    (_ler, ("L2DataError", "generate_synthetic_l2", "validate_events")),
    (_mm, ("compute_microprice_deviation",)),
)
_ABSENT = object()


def _text(s: str) -> bytes:
    return s.replace("\r\n", "\n").replace("\r", "\n").encode("utf-8")


def reference_hash() -> str:
    """SHA-256 over the reference code the port reproduces, newline-normalised.

    The three whole modules' text, the source of each function and class in
    ``_ROOTS`` and the value of each other root. It reads only source and
    values, so every Python version computes the same hash.
    """
    h = hashlib.sha256()
    for mod in _WHOLE:
        h.update(mod.__name__.encode() + b"\0")
        h.update(_text(Path(mod.__file__).read_text(encoding="utf-8")) + b"\0")
    for mod, names in _ROOTS:
        g = vars(mod)
        for name in names:
            v = g[name]
            h.update(f"{mod.__name__}.{name}".encode() + b"\0")
            if isinstance(v, (types.FunctionType, type)):
                h.update(_text(inspect.getsource(v)) + b"\0")
            else:
                h.update(repr(_canon(v, {}, portable=True)).encode() + b"\0")
    return h.hexdigest()


# ---------------------------------------------------------------------------
# The reference must be the code its files define
# ---------------------------------------------------------------------------
#
# A function, class member or constant replaced at run time (a monkeypatch,
# a mock, a decorator) makes the reference compute something the port does
# not. The standard is a fresh copy of each module, executed from its file
# under a private name, with the names it imports from the other four bound
# to their copies: every global the reproduced code can read, and everything
# in the classes those modules define, must render the same in the live
# module as in the copy (functions by their bytecode, constants by value).
# The copies share the builtins and the standard library with the live
# code, so each builtin or standard-library function that code loads must
# instead come from its own module. After that, a run only checks that the
# same objects are still where they were, unchanged in place.

_PRISTINE = "_qs_l2_pristine_"


class _TooDeep(Exception):
    pass


def _parts() -> list:
    """``(module, roots)`` for the five modules; None means every global."""
    return [(m, None) for m in _WHOLE] + list(_ROOTS)


def _code_names(co, out: set) -> None:
    out.update(co.co_names)
    for c in co.co_consts:
        if type(c) is types.CodeType:
            _code_names(c, out)


def _codes(obj, g: dict, out: list) -> None:
    """Append to ``out`` the code of ``obj`` (a function, or a class's methods) that is defined in ``g``."""
    if isinstance(obj, (staticmethod, classmethod)):
        obj = obj.__func__
    if isinstance(obj, property):
        for f in (obj.fget, obj.fset, obj.fdel):
            if f is not None:
                _codes(f, g, out)
    elif type(obj) is types.FunctionType:
        if obj.__globals__ is g:
            out.append(obj.__code__)
        wrapped = obj.__dict__.get("__wrapped__")
        if wrapped is not None and wrapped is not obj:
            _codes(wrapped, g, out)
    elif isinstance(obj, type):
        for v in vars(obj).values():
            if isinstance(v, (types.FunctionType, staticmethod, classmethod, property)):
                _codes(v, g, out)


def _selection(mod, roots) -> tuple[list[str], list]:
    """The global names of ``mod`` to compare, sorted, and the code reached.

    The roots (every global that is not a dunder when ``roots`` is None),
    then transitively every name their code looks up and every base class
    of a selected class. Names that are not globals are kept too: in the
    copy they are absent, so a global added at run time that shadows a
    builtin is a difference. Attribute names among them only add a few
    harmless comparisons.
    """
    g = vars(mod)
    todo = [k for k in g if not k.startswith("__")] if roots is None else list(roots)
    seen: set[str] = set()
    codes: list = []
    while todo:
        k = todo.pop()
        if k in seen:
            continue
        seen.add(k)
        v = g.get(k, _ABSENT)
        mine: list = []
        _codes(v, g, mine)
        codes.extend(mine)
        found: set[str] = set()
        for co in mine:
            _code_names(co, found)
        if isinstance(v, type):
            found.update(b.__name__ for b in v.__mro__[1:] if g.get(b.__name__) is b)
        todo.extend(n for n in found if not n.startswith("__"))
    return sorted(seen), codes


def _reach_beyond_roots() -> dict:
    """``{module name: names}``: the functions and classes of the five modules the roots reach, unpinned.

    Pinned means defined in a whole module, or a root of the module that
    defines it.
    """
    pinned = {(m.__name__, n) for m, names in _ROOTS for n in names}
    open_homes = {m.__name__ for m, _names in _ROOTS}
    out = {}
    for mod, roots in _ROOTS:
        g = vars(mod)
        sel, _reached = _selection(mod, roots)
        out[mod.__name__] = tuple(sorted(
            k for k in sel
            if isinstance(g.get(k), (types.FunctionType, type)) and g[k].__module__ in open_homes
            and (g[k].__module__, g[k].__qualname__) not in pinned))
    return out


def _loads(co, names: set, attrs: set) -> None:
    """The globals ``co`` (and the code nested in it) loads by name, and the ``global.attribute`` pairs it reads."""
    prev = None
    for ins in dis.get_instructions(co):
        if ins.opname == "LOAD_GLOBAL":
            names.add(ins.argval)
        elif ins.opname in ("LOAD_ATTR", "LOAD_METHOD") and prev is not None and prev.opname == "LOAD_GLOBAL":
            attrs.add((prev.argval, ins.argval))
        prev = ins
    for c in co.co_consts:
        if type(c) is types.CodeType:
            _loads(c, names, attrs)


def _project(name: str) -> bool:
    return name.split(".")[0] == "backend" or name.startswith(_PRISTINE)


def _outside(mod, copy, codes: list) -> list:
    """``(label, mapping, key, home)`` for each builtin and standard-library attribute the code loads.

    Builtins it loads by name and attributes it reads from the standard
    modules it imports (``bisect.insort``, ``time.time``); ``home`` is the
    module the object must come from.
    """
    g = vars(copy)
    names: set = set()
    attrs: set = set()
    for co in codes:
        _loads(co, names, attrs)
    out = []
    table = vars(builtins)
    for n in sorted(names):
        if n not in g and n in table:
            out.append((f"builtins.{n}", table, n, "builtins"))
    for m, a in sorted(attrs):
        lib = g.get(m)
        if type(lib) is types.ModuleType and not _project(lib.__name__) and vars(mod).get(m) is lib:
            out.append((f"{mod.__name__}.{m}.{a}", vars(lib), a, lib.__name__))
    return out


def _home(obj) -> str | None:
    """The module a function or class comes from; None for any other object."""
    if type(obj) is types.BuiltinFunctionType:
        owner = obj.__self__
        if owner is None:
            return getattr(obj, "__module__", None)
        return owner.__name__ if type(owner) is types.ModuleType else type(owner).__module__
    if type(obj) is types.FunctionType or isinstance(obj, type):
        return obj.__module__
    return None


def _compiled(name: str) -> bool:
    """A C module of the interpreter (such as ``_bisect``, the accelerator of ``bisect``)."""
    m = sys.modules.get(name)
    return (name.startswith("_") and m is not None
            and (name in sys.builtin_module_names
                 or str(getattr(m, "__file__", "")).endswith(tuple(importlib.machinery.EXTENSION_SUFFIXES))))


def _own(obj, home: str) -> bool:
    """Whether ``obj`` is a function or class of module ``home`` (or of a C module), or plain data."""
    if obj is _ABSENT:
        return False
    h = _home(obj)
    if h is None:
        return not callable(obj)
    return h == home or _compiled(h)


def _canon(x, nmap: dict, depth: int = 0, portable: bool = False):
    """A comparable rendering of ``x``: functions by their code, data by value.

    Module names go through ``nmap`` (a copy's private name to the module's
    own). Anything callable that is not a function or a class (a mock, a
    partial, a builtin) renders by identity, so it equals only itself.
    ``portable`` renders functions and those callables by name instead, the
    same in every process and on every Python version.
    """
    if depth > 24:
        raise _TooDeep
    d = depth + 1
    t = type(x)
    if x is _ABSENT:
        return ("absent",)
    if t is str:
        # A class's __module__ in a copy is the copy's private name.
        return ("str", nmap.get(x, x))
    if t is type(None) or t is bool or t is int or t is bytes:
        return (t.__name__, x)
    if t is float:
        return ("float", x.hex())
    if t is complex:
        return ("complex", x.real.hex(), x.imag.hex())
    if t is tuple or t is list:
        return (t.__name__, *(_canon(v, nmap, d, portable) for v in x))
    if t is set or t is frozenset:
        return (t.__name__, *sorted(repr(_canon(v, nmap, d, portable)) for v in x))
    if t is dict or t is types.MappingProxyType:
        return (t.__name__, *((_canon(k, nmap, d, portable), _canon(v, nmap, d, portable)) for k, v in x.items()))
    if isinstance(x, enum.Enum):
        return ("enum", nmap.get(t.__module__, t.__module__), t.__qualname__, x.name)
    if isinstance(x, type):
        return ("class", nmap.get(x.__module__, x.__module__), x.__qualname__)
    if t is types.ModuleType:
        return ("module", nmap.get(x.__name__, x.__name__))
    if t is staticmethod or t is classmethod:
        return (t.__name__, _canon(x.__func__, nmap, d, portable))
    if t is property:
        return ("property", *(_canon(f, nmap, d, portable) for f in (x.fget, x.fset, x.fdel)))
    if t is types.FunctionType:
        name = ("function", nmap.get(x.__module__, x.__module__), x.__qualname__)
        if portable:
            return name
        return (*name, _canon_code(x.__code__, nmap, d), _canon(x.__defaults__, nmap, d),
                _canon(x.__kwdefaults__, nmap, d), _canon_closure(x, nmap, d), _canon(x.__dict__, nmap, d))
    if t is types.CodeType:
        return _canon_code(x, nmap, d)
    if t is types.MemberDescriptorType or t is types.GetSetDescriptorType:
        return (t.__name__, x.__name__, x.__objclass__.__qualname__)
    if callable(x):
        return ("callable", t.__module__, t.__qualname__) if portable else ("callable", id(x))
    state = {}
    for c in reversed(t.__mro__):
        slots = c.__dict__.get("__slots__", ())
        for k in (slots,) if isinstance(slots, str) else slots:
            if hasattr(x, k):
                state[k] = getattr(x, k)
    state.update(getattr(x, "__dict__", {}))
    return ("object", nmap.get(t.__module__, t.__module__), t.__qualname__,
            *((k, _canon(v, nmap, d, portable)) for k, v in sorted(state.items())))


def _canon_code(co, nmap: dict, depth: int):
    # Everything that decides what the code does; not its file name or line numbers.
    return ("code", co.co_name, co.co_qualname, co.co_argcount, co.co_posonlyargcount, co.co_kwonlyargcount,
            co.co_flags, co.co_code, co.co_exceptiontable, co.co_names, co.co_varnames, co.co_freevars,
            co.co_cellvars, *(_canon(c, nmap, depth + 1) for c in co.co_consts))


def _canon_closure(f, nmap: dict, depth: int):
    out = []
    for cell in f.__closure__ or ():
        try:
            v = cell.cell_contents
        except ValueError:   # an empty cell
            out.append(("empty",))
            continue
        # A set here is the recursion guard of a dataclass __repr__: run-time state, not code.
        out.append(("set",) if type(v) is set else _canon(v, nmap, depth + 1))
    return ("closure", *out)


def _entries(mod, name: str, selection, nmap: dict) -> list:
    """``(label, object, holder, key)`` for the selected globals of ``mod`` and the contents of the classes it defines.

    ``holder`` is the mapping the object is found in under ``key``, or (for
    an enum member's value) the member, whose attribute ``key`` it is.
    """
    g = vars(mod)
    out = []
    for k in selection:
        v = g.get(k, _ABSENT)
        out.append((k, v, g, k))
        if not isinstance(v, type) or nmap.get(v.__module__, v.__module__) != name:
            continue
        ns = vars(v)
        if issubclass(v, enum.Enum):
            # Members cannot be rebound; their values and the class's callables can differ.
            out.extend((f"{k}.{n}", m._value_, m, "_value_") for n, m in v.__members__.items())
            out.extend((f"{k}.{mk}", mv, ns, mk) for mk, mv in ns.items()
                       if (callable(mv) and not isinstance(mv, enum.Enum))
                       or isinstance(mv, (staticmethod, classmethod, property)))
        else:
            out.extend((f"{k}.{mk}", mv, ns, mk) for mk, mv in ns.items())
    return out


def _pristine_copies() -> dict:
    """Fresh copies of the five modules, executed from their files under private names.

    A copy imports the other four from the live modules; afterwards each
    name it imports from one of them is bound to that module's copy, so no
    live object (patched or not) stands in the standard.
    """
    order = (_mm, _ob, _me, _pe, _ler)
    copies = {}
    try:
        for mod in order:
            name = _PRISTINE + mod.__name__.replace(".", "_")
            spec = importlib.util.spec_from_file_location(name, mod.__file__)
            copy = importlib.util.module_from_spec(spec)
            sys.modules[name] = copy    # dataclasses read a class's module from here
            copies[mod.__name__] = copy
            spec.loader.exec_module(copy)
    finally:
        for copy in copies.values():
            sys.modules.pop(copy.__name__, None)
    for mod in order:
        g = vars(copies[mod.__name__])
        for node in ast.parse(Path(mod.__file__).read_text(encoding="utf-8")).body:
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module in copies:
                src = vars(copies[node.module])
                for a in node.names:
                    g[a.asname or a.name] = src[a.name]
    return copies


def _compare(mod, want: dict, got: dict, nmap: dict, whole: bool, outside: list) -> str | None:
    where = f"{mod.__name__}."
    added = sorted(got.keys() - want.keys())
    if whole:
        added += sorted(k for k in vars(mod) if not k.startswith("__") and k not in want)
    if added:
        return f"{where}{added[0]} was added at run time"
    for k, a in want.items():
        try:
            if k not in got:
                return f"{where}{k} was deleted at run time"
            if _canon(a, nmap) != _canon(got[k], {}):
                return f"{where}{k} is not what {Path(mod.__file__).name} defines (replaced at run time?)"
        except _TooDeep:
            return f"{where}{k} is nested too deeply to compare"
    for label, mapping, key, home in outside:
        if not _own(mapping.get(key, _ABSENT), home):
            return f"{label}, which {Path(mod.__file__).name} uses, is not from the {home} module (replaced at run time?)"
    return None


def _differences():
    """Compare the live reference with fresh copies of its files.

    Returns ``(watch, reason)``: what :func:`_unchanged` checks on later
    runs (taken before comparing), and None or the first difference found.
    """
    copies = _pristine_copies()
    nmap = {copy.__name__: live for live, copy in copies.items()}
    watch = _Watch()
    reason = None
    for mod, roots in _parts():
        copy = copies[mod.__name__]
        sel, codes = _selection(copy, roots)
        got = _entries(mod, mod.__name__, sel, {})
        outside = _outside(mod, copy, codes)
        watch.add(mod, roots is None, got, outside)
        if reason is None:
            want = {label: v for label, v, _h, _k in _entries(copy, mod.__name__, sel, nmap)}
            reason = _compare(mod, want, {label: v for label, v, _h, _k in got}, nmap, roots is None, outside)
    return watch, reason


def _cell(c):
    try:
        return c.cell_contents
    except ValueError:   # an empty cell
        return _ABSENT


class _Watch:
    """Where each compared object was found, and its parts that can change in place.

    :meth:`unchanged` is true while every object is still where it was, the
    whole modules and the classes have no member added, and no function's
    code, defaults or closure has been rebound.
    """

    def __init__(self):
        self.found = []    # (mapping, key, object)
        self.attrs = []    # (object, attribute, value)
        self.cells = []    # (cell, contents)
        self.sizes = []    # (mapping, number of entries)

    def add(self, mod, whole: bool, entries: list, outside: list) -> None:
        if whole:
            self.sizes.append((vars(mod), len(vars(mod))))
        for _label, v, holder, key in entries:
            if isinstance(holder, (dict, types.MappingProxyType)):
                self.found.append((holder, key, v))
            else:
                self.attrs.append((holder, key, v))
            if isinstance(v, type) and holder is vars(mod):
                self.sizes.append((vars(v), len(vars(v))))
            self._inside(v)
        for _label, mapping, key, _home in outside:
            self.found.append((mapping, key, mapping.get(key, _ABSENT)))

    def _inside(self, v) -> None:
        if isinstance(v, (staticmethod, classmethod)):
            v = v.__func__
        if isinstance(v, property):
            for f in (v.fget, v.fset, v.fdel):
                if f is not None:
                    self._inside(f)
        elif type(v) is types.FunctionType:
            for a in ("__code__", "__defaults__", "__kwdefaults__", "__dict__"):
                self.attrs.append((v, a, getattr(v, a)))
            d = v.__dict__
            self.sizes.append((d, len(d)))
            for k, x in d.items():
                self.found.append((d, k, x))
                if k == "__wrapped__" and x is not v:
                    self._inside(x)
            self.cells.extend((c, _cell(c)) for c in v.__closure__ or ())
        elif type(v) is dict:
            self.sizes.append((v, len(v)))
            self.found.extend((v, k, x) for k, x in v.items())

    def unchanged(self) -> bool:
        return (all(len(m) == n for m, n in self.sizes)
                and all(m.get(k, _ABSENT) is v for m, k, v in self.found)
                and all(getattr(o, a, _ABSENT) is v for o, a, v in self.attrs)
                and all(_cell(c) is v for c, v in self.cells))


_ref_lock = threading.Lock()
_ref_state: dict = {}


def _checked() -> str | None | bool:
    """The cached verdict when the compared objects are all still in place, else False."""
    last = _ref_state.get("checked")
    if last is None:
        return False
    watch, why = last
    return why if watch.unchanged() else False


def reference_intact() -> str | None:
    """None when the reference is the pinned code and unpatched, else why not."""
    verdict = _checked()
    if verdict is not False:
        return verdict
    with _ref_lock:
        verdict = _checked()
        if verdict is not False:
            return verdict
        try:
            watch, why = _differences()
        except Exception as exc:   # a reference file that no longer imports, say
            return f"the reference could not be compared with its files ({type(exc).__name__}: {exc})"
        if why is None:
            if "hash" not in _ref_state:
                _ref_state["hash"] = reference_hash()
            if _ref_state["hash"] != REFERENCE_SHA256:
                why = ("the reference code differs from the code the port was verified against "
                       "(rerun the parity tests, then update l2_native.REFERENCE_SHA256)")
        _ref_state["checked"] = (watch, why)
        return why


# ---------------------------------------------------------------------------
# Eligibility
# ---------------------------------------------------------------------------

def _num(x) -> bool:
    """An exact float that is finite, or an exact int the core holds exactly."""
    t = type(x)
    if t is float:
        return math.isfinite(x)
    return t is int and -_INT_LIMIT <= x <= _INT_LIMIT


def _good_tick(tick) -> bool:
    return type(tick) is float and math.isfinite(tick) and tick > 0


_fresh_attrs: dict = {}


def _attrs(kind: str) -> frozenset:
    if not _fresh_attrs:
        ex = _pe.PaperExchange(symbol="", tick_size=0.01)
        _fresh_attrs["exchange"] = frozenset(vars(ex))
        _fresh_attrs["book"] = frozenset(vars(ex.book))
        _fresh_attrs["engine"] = frozenset(vars(ex.engine))
    return _fresh_attrs[kind]


def _unused_exchange(ex) -> str | None:
    """None when ``ex`` is a plain PaperExchange in its initial state."""
    if type(ex) is not _pe.PaperExchange:
        return "exchange type"
    book, eng = ex.book, ex.engine
    if type(book) is not _ob.OrderBook or type(eng) is not _me.MatchingEngine or eng.book is not book:
        return "exchange parts"
    if (vars(ex).keys() != _attrs("exchange") or vars(book).keys() != _attrs("book")
            or vars(eng).keys() != _attrs("engine")):
        return "exchange attributes"
    containers = ((book._bids, dict), (book._asks, dict), (book._bid_ticks, list), (book._ask_ticks, list),
                  (book._orders, dict), (eng.event_log, list), (eng._pending_stops, list),
                  (ex.positions, dict), (ex.fill_history, list), (ex.order_history, list),
                  (ex.event_log, list), (ex.decision_mid, dict), (ex.arrival_mid, dict),
                  (ex.mid_history, list), (ex._by_id, dict), (ex._inflight, list),
                  (ex._market_cost_estimate, dict))
    for c, t in containers:
        if type(c) is not t or c:
            return "exchange used"
    if (book._last_trade_price is not None or book._last_trade_size is not None
            or type(book._last_event_time) is not float or book._last_event_time != 0.0
            or type(ex._current_time) is not float or ex._current_time != 0.0
            or type(ex._order_seq) is not int or ex._order_seq != 0
            or type(ex._seq) is not int or ex._seq != 0
            or type(ex._event_count) is not int or ex._event_count != 0
            or ex._has_expiring is not False):
        return "exchange used"
    if type(ex.symbol) is not str or type(book.symbol) is not str or book.symbol != ex.symbol:
        return "exchange symbol"
    if not _num(ex.latency_ms) or ex.latency_ms < 0:
        return "latency_ms"
    if not _num(ex.cash):
        return "cash"
    return None


def _arguments(stream, strategy_fn, config, exchange):
    """The core's arguments for this run, or why the port does not reproduce it."""
    if type(stream) is not _ler.L2EventStream or type(stream.events) is not list:
        return "stream"
    if type(config) is not _ler.ReplayConfig:
        return "config type"
    if strategy_fn is None:
        threshold = None
    elif type(strategy_fn) is _ler.ObiMomentum:
        threshold = strategy_fn.obi_threshold
    elif strategy_fn is _ler.obi_momentum_strategy and not strategy_fn.__kwdefaults__:
        threshold = (strategy_fn.__defaults__ or (None,))[0]
    else:
        return "strategy"
    if threshold is not None:
        if not _num(threshold):
            return "obi_threshold"
        threshold = float(threshold)
    interval = config.snapshot_interval
    if type(interval) is not int or not 0 < interval < _U63:
        return "snapshot_interval"
    if not _num(config.warmup_events):
        return "warmup_events"
    cap = config.max_events
    if cap is not None and (type(cap) is not int or not 0 <= cap < _U63):
        return "max_events"
    levels = config.snapshot_levels
    if type(levels) is not int or not 0 <= levels < _U63:
        return "snapshot_levels"
    qty = config.order_quantity
    if not _num(qty):
        return "order_quantity"
    if type(config.order_style) is not str:
        return "order_style"
    cancel_after = config.cancel_after_events
    if cancel_after is not None and (type(cancel_after) is not int or not 0 <= cancel_after <= _INT_LIMIT):
        return "cancel_after_events"
    if exchange is None:
        tick = config.tick_size
        if not _good_tick(tick):
            return "tick_size"
        decimals = _ob.OrderBook(tick_size=tick)._decimals
        venue = None
    else:
        why = _unused_exchange(exchange)
        if why:
            return why
        # replay_session trades on the exchange's own book: its tick, not the config's
        tick, decimals = exchange.book.tick_size, exchange.book._decimals
        if not _good_tick(tick):
            return "tick_size"
        latency, cash = exchange.latency_ms, exchange.cash
        venue = (float(latency), type(latency) is int, float(cash), type(cash) is int)
    if type(decimals) is not int or not 0 <= decimals <= 22:
        return "tick decimals"
    return (stream.events, _CLASSES, tick, decimals, interval, float(config.warmup_events), cap, levels,
            threshold, float(qty), type(qty) is int, config.order_style == "passive",
            None if cancel_after is None else float(cancel_after), venue,
            int.from_bytes(os.urandom(8), "little"))


# ---------------------------------------------------------------------------
# Rebuilding the reference's objects
# ---------------------------------------------------------------------------

def _details(det, tick) -> dict:
    code = det[0]
    if code == 4:
        _, price, qty, side, taker, avg, quantity, cum, rem = det
        return {"fill_price": price, "fill_quantity": qty, "side": _SIDE_VALUES[side],
                "liquidity": "taker" if taker else "maker", "avg_price": round(avg, 8),
                "quantity": quantity, "cumulative_filled": cum, "remaining": rem}
    if code == 0:
        return {"side": _SIDE_VALUES[det[1]], "type": _OTYPE_VALUES[det[2]], "quantity": det[3]}
    if code == 7:
        return {"price": det[1], "quantity": det[2], "queue_ahead": det[3]}
    if code == 1:
        reason = _REJECTED[det[1]]
        if reason is None:
            reason = f"price must be positive and a multiple of the tick size {tick}"
        return {"reason": reason}
    if code == 2:
        return {"reason": f"insufficient available cash: order needs {det[1]:.2f}, {det[2]:.2f} available"}
    if code == 3:
        return {}
    if code == 5:
        return {"reason": _CANCELLED[det[1]], "filled_quantity": det[2]}
    if code == 6:
        return {"filled_quantity": det[1]}
    if code == 8:
        return {"trigger_price": det[1]}
    if code == 9:
        return {"in_flight_until": det[1]}
    if code == 10:
        return {"reason": "cancelled in flight"}
    raise ValueError(f"unknown event detail code {code}")


def _signal(t) -> dict:
    obi, microprice, spread_bps, trade_imb, timestamp, order_id, status = t
    signal = {
        "signal": "BUY" if obi > 0 else "SELL",
        "strength": round(abs(obi), 4),
        "obi": round(obi, 4),
        "microprice": round(microprice, 4) if microprice else None,
        "spread_bps": round(spread_bps, 2) if spread_bps else None,
        "trade_imbalance": round(trade_imb, 4) if trade_imb is not None else None,
        "timestamp": timestamp,
    }
    if order_id is not None:
        signal["order_id"] = order_id
        signal["order_status"] = _STATUSES[status].value
    return signal


def _created(level) -> int:
    return level[2]


def _exchange_commit(ex, state):
    """Build the exchange's state from the core's; returns the function that installs it."""
    (orders_t, bids_t, asks_t, omap_t, ltp, lts, last_event_time, engine_log_t, pending_t, rebound,
     cash, position_t, fills_t, history_t, events_t, decision_t, arrival_t, mids, inflight_t, mce_t,
     seq, event_count, now, has_expiring) = state
    symbol, tick = ex.symbol, ex.book.tick_size
    Order, Fill, LevelQueue, ExchangeEvent = _ob.Order, _ob.Fill, _ob.LevelQueue, _me.ExchangeEvent
    sides, otypes, tifs, owners, statuses, etypes = _SIDES, _OTYPES, _TIFS, _OWNERS, _STATUSES, _ETYPES

    orders = [Order(order_id=o[0], symbol=symbol, side=sides[o[1]], order_type=otypes[o[2]], quantity=o[3],
                    limit_price=o[4], stop_price=o[5], time_in_force=tifs[o[6]], submitted_at=o[7],
                    expires_at=o[8], owner=owners[o[9]], status=statuses[o[10]], filled_quantity=o[11],
                    avg_fill_price=o[12], queue_ahead=o[13], queue_ahead_at_entry=o[14],
                    queue_ahead_peak=o[15], entered_book_at=o[16], filled_at=o[17], active_at=o[18])
              for o in orders_t]

    def side(levels_t):
        # levels_t is in ascending ticks (the sorted key list); the dict keeps creation order
        levels = {}
        for ticks, price, _created_seq, members in sorted(levels_t, key=_created):
            levels[ticks] = LevelQueue(price=price, ticks=ticks, orders=[orders[k] for k in members])
        return levels, [lv[0] for lv in levels_t]

    bids, bid_ticks = side(bids_t)
    asks, ask_ticks = side(asks_t)
    by_order_id = {oid: orders[k] for oid, k in omap_t}
    events = [ExchangeEvent(ts, etypes[et], oid, symbol, _details(det, tick)) for ts, et, oid, det in events_t]
    engine_log = [events[k] for k in engine_log_t]
    pending = [orders[k] for k in pending_t]
    fills = [Fill(oid, price, qty, ts, partial, taker, sides[s]) for oid, price, qty, ts, partial, taker, s
             in fills_t]
    history = [orders[k] for k in history_t]
    pids = [o.order_id for o in history]
    decision = dict(zip(pids, decision_t))
    arrival = {pids[i]: m for i, m in arrival_t}
    cost_estimates = {pids[i]: c for i, c in mce_t}
    by_id = dict(zip(pids, history))
    inflight = [(at, s, orders[k]) for at, s, k in inflight_t]
    position = None if position_t is None else _pe.PaperPosition(symbol, *position_t)

    def commit():
        book, eng = ex.book, ex.engine
        book._bids.update(bids)
        book._asks.update(asks)
        book._bid_ticks.extend(bid_ticks)
        book._ask_ticks.extend(ask_ticks)
        book._orders.update(by_order_id)
        book._last_trade_price = ltp
        book._last_trade_size = lts
        book._last_event_time = last_event_time
        eng.event_log.extend(engine_log)
        if rebound:
            eng._pending_stops = pending     # the reference rebinds the list
        else:
            eng._pending_stops.extend(pending)
        ex.cash = cash
        if position is not None:
            ex.positions[symbol] = position
        ex.fill_history.extend(fills)
        ex.order_history.extend(history)
        ex.event_log.extend(events)
        ex.decision_mid.update(decision)
        ex.arrival_mid.update(arrival)
        ex.mid_history.extend(mids)
        ex._by_id.update(by_id)
        ex._order_seq = len(history)
        ex._inflight.extend(inflight)
        ex._market_cost_estimate.update(cost_estimates)
        ex._seq = seq
        ex._event_count = event_count
        ex._current_time = now
        ex._has_expiring = has_expiring

    return commit


def _result(out, stream):
    total, snapshots, signals_n, trades, snaps, signals, _state = out
    result = _ler.ReplayResult(dataset_id=stream.dataset_id, dataset_hash=stream.dataset_hash,
                               data_source=stream.source)
    result.total_events = total
    result.snapshots_generated = snapshots
    result.strategy_signals = signals_n
    result.trades_observed = trades
    level, snapshot, to_dict = _mm.PriceLevel, _mm.OrderBookSnapshot, _ler.snapshot_to_dict
    result.snapshot_history = [
        to_dict(snapshot(ts, [level(p, s) for p, s in bids], [level(p, s) for p, s in asks], ltp, lts))
        for ts, bids, asks, ltp, lts in snaps
    ]
    result.signal_history = [_signal(t) for t in signals]
    return result


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def replay(stream, strategy_fn, config, exchange):
    """Run ``replay_session(stream, strategy_fn, config, exchange)`` natively.

    Returns the ``ReplayResult`` (the exchange, if any, then holds the state
    the reference would have left), or None, having changed nothing, when
    the Python reference must run instead.
    """
    m = mode()
    if m == "off":
        return None
    mod, why = module()
    if mod is None:
        if m == "require":
            raise RuntimeError(f"{MODE_ENV}=require, but the native L2 core is unavailable: {why}")
        STATS["fallback:unavailable"] += 1
        return None
    why = reference_intact()
    if why:
        if m == "require":
            raise RuntimeError(f"{MODE_ENV}=require, but {why}")
        STATS["fallback:reference"] += 1
        return None
    args = _arguments(stream, strategy_fn, config, exchange)
    if type(args) is str:
        STATS["fallback:" + args] += 1
        return None
    try:
        out = mod.replay(*args)
    except (mod.CorePanic, ValueError, TypeError, OverflowError):
        if m == "require":
            raise
        STATS["panic"] += 1
        log.exception("native L2 replay failed; rerunning it in Python")
        return None
    if out is None:   # an event is not exactly of the types the port reproduces
        STATS["fallback:event types"] += 1
        return None
    try:
        result = _result(out, stream)
        commit = None if exchange is None else _exchange_commit(exchange, out[6])
    except Exception:
        if m == "require":
            raise
        STATS["panic"] += 1
        log.exception("rebuilding the native L2 replay's state failed; rerunning it in Python")
        return None
    if commit is not None:
        commit()
        result.execution = _ler._execution(exchange, config)
    STATS["native"] += 1
    return result
